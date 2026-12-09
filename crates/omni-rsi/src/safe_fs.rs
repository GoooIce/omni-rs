//! Descriptor-anchored no-follow file access and selected-root alias verification.
//! Single source of truth for `openat(O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)`
//! traversal, bounded single-link reads, no-clobber publication, and alias-safe
//! selected-root resolution across `omni-rsi`.

use std::{
    ffi::OsStr,
    fs::{self, File},
    io::Read,
    path::{Component, Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
};

fn check_stop(stop: &AtomicBool) -> Result<(), String> {
    if stop.load(Ordering::Acquire) {
        Err("interrupted".into())
    } else {
        Ok(())
    }
}

/// An open directory descriptor opened step-by-step without following symlinks.
pub(crate) struct AnchoredDir(File);

impl AnchoredDir {
    pub(crate) fn as_file(&self) -> &File {
        &self.0
    }

    pub(crate) fn into_file(self) -> File {
        self.0
    }

    #[cfg(unix)]
    pub(crate) fn open_with_parent(path: &Path) -> Result<(Self, Self), String> {
        if path.as_os_str().is_empty() {
            return Err("empty directory path".into());
        }
        let mut directory =
            File::open(if path.is_absolute() { "/" } else { "." }).map_err(|e| e.to_string())?;
        let mut parent = directory.try_clone().map_err(|e| e.to_string())?;
        for component in path.components() {
            match component {
                Component::RootDir | Component::CurDir => (),
                Component::Normal(name) => {
                    let child = open_child_os(&directory, name, true)?;
                    parent = directory;
                    directory = child;
                }
                Component::ParentDir | Component::Prefix(_) => {
                    return Err("parent traversal or path prefix is unsupported".into());
                }
            }
        }
        if !directory.metadata().map_err(|e| e.to_string())?.is_dir() {
            return Err("path is not a directory".into());
        }
        Ok((Self(directory), Self(parent)))
    }

    #[cfg(not(unix))]
    pub(crate) fn open_with_parent(_: &Path) -> Result<(Self, Self), String> {
        Err("descriptor-anchored no-follow access requires Unix".into())
    }

    pub(crate) fn open(path: &Path) -> Result<Self, String> {
        Self::open_with_parent(path).map(|(dir, _)| dir)
    }

    /// Resolve aliases in ancestors of a caller-selected root, then open the
    /// resolved path step-by-step without following symlinks.
    pub(crate) fn open_selected(path: &Path) -> Result<Self, String> {
        Self::open(&resolve_selected_path(path, false)?)
    }

    pub(crate) fn open_dir(&self, name: &OsStr) -> Result<Self, String> {
        open_child_os(&self.0, name, true).map(Self)
    }

    #[cfg(test)]
    pub(crate) fn open_file(&self, name: &OsStr) -> Result<File, String> {
        open_child_os(&self.0, name, false)
    }
}

#[cfg(unix)]
pub(crate) fn open_child_io(
    directory: &File,
    name: &OsStr,
    is_directory: bool,
) -> std::io::Result<File> {
    use std::{
        ffi::CString,
        os::{
            fd::{AsRawFd, FromRawFd},
            unix::{ffi::OsStrExt, fs::MetadataExt},
        },
    };
    let name = CString::new(name.as_bytes())
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "invalid filename"))?;
    let mut stat: libc::stat = unsafe { std::mem::zeroed() };
    if unsafe {
        libc::fstatat(
            directory.as_raw_fd(),
            name.as_ptr(),
            &mut stat,
            libc::AT_SYMLINK_NOFOLLOW,
        )
    } != 0
    {
        return Err(std::io::Error::last_os_error());
    }
    let expected = if is_directory {
        libc::S_IFDIR
    } else {
        libc::S_IFREG
    };
    if stat.st_mode & libc::S_IFMT != expected {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            if is_directory {
                "symlink, special file, or unexpected entry type"
            } else {
                "symlink, special file, or not a regular file"
            },
        ));
    }
    let flags = libc::O_RDONLY
        | libc::O_NOFOLLOW
        | libc::O_NONBLOCK
        | libc::O_CLOEXEC
        | if is_directory { libc::O_DIRECTORY } else { 0 };
    // The returned descriptor is transferred into File exactly once.
    let fd = unsafe { libc::openat(directory.as_raw_fd(), name.as_ptr(), flags) };
    if fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    let file = unsafe { File::from_raw_fd(fd) };
    let metadata = file.metadata()?;
    if (is_directory && !metadata.is_dir())
        || (!is_directory && !metadata.is_file())
        || metadata.dev() != stat.st_dev as u64
        || metadata.ino() != stat.st_ino as u64
    {
        return Err(std::io::Error::other("path changed while opening"));
    }
    Ok(file)
}

#[cfg(not(unix))]
pub(crate) fn open_child_io(_: &File, _: &OsStr, _: bool) -> std::io::Result<File> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "descriptor-anchored no-follow access requires Unix",
    ))
}

pub(crate) fn open_child_os(
    directory: &File,
    name: &OsStr,
    is_directory: bool,
) -> Result<File, String> {
    open_child_io(directory, name, is_directory)
        .map_err(|error| format!("cannot open path without following links: {error}"))
}

/// Walk a slash-separated relative path beneath an anchored directory without
/// following symlinks, returning the final regular file descriptor.
pub(crate) fn open_relative_file(
    root: &File,
    relative: &str,
    stop: &AtomicBool,
) -> Result<File, String> {
    let mut directory = root.try_clone().map_err(|e| e.to_string())?;
    let mut components = relative.split('/').peekable();
    while let Some(component) = components.next() {
        check_stop(stop)?;
        if component.is_empty() || component == "." || component == ".." {
            return Err("invalid relative path component".into());
        }
        let is_dir = components.peek().is_some();
        directory = open_child_os(&directory, OsStr::new(component), is_dir)?;
    }
    if !directory.metadata().map_err(|e| e.to_string())?.is_file() {
        return Err("target path must be a regular file".into());
    }
    Ok(directory)
}

#[cfg(unix)]
pub(crate) fn same_single_link_file(before: &std::fs::Metadata, after: &std::fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    before.is_file()
        && after.is_file()
        && before.nlink() == 1
        && after.nlink() == 1
        && before.dev() == after.dev()
        && before.ino() == after.ino()
        && before.len() == after.len()
        && before.mtime() == after.mtime()
        && before.mtime_nsec() == after.mtime_nsec()
        && before.ctime() == after.ctime()
        && before.ctime_nsec() == after.ctime_nsec()
}

#[cfg(not(unix))]
pub(crate) fn same_single_link_file(_: &std::fs::Metadata, _: &std::fs::Metadata) -> bool {
    false
}

/// Read a single-link regular file relative to an anchored directory while
/// enforcing byte limits, optional cumulative budget, cancellation, and
/// before/after metadata stability.
pub(crate) fn read_single_link_child(
    directory: &File,
    name: &OsStr,
    limit: u64,
    remaining: Option<&mut u64>,
    stop: &AtomicBool,
) -> Result<Vec<u8>, String> {
    check_stop(stop)?;
    let mut file = open_child_os(directory, name, false)?;
    let before = file.metadata().map_err(|e| e.to_string())?;
    if !same_single_link_file(&before, &before) {
        return Err("artifact must be a single-link regular file".into());
    }
    if before.len() == 0 || before.len() > limit {
        return Err("invalid or oversized artifact".into());
    }
    if let Some(budget) = remaining {
        *budget = budget
            .checked_sub(before.len())
            .ok_or("artifact byte budget exceeded")?;
    }
    let mut bytes =
        Vec::with_capacity(usize::try_from(before.len()).map_err(|_| "artifact size overflow")?);
    let mut buffer = [0_u8; 64 * 1024];
    loop {
        check_stop(stop)?;
        let count = file.read(&mut buffer).map_err(|e| e.to_string())?;
        if count == 0 {
            break;
        }
        if (bytes.len() as u64)
            .checked_add(count as u64)
            .is_none_or(|n| n > limit || n > before.len())
        {
            return Err("artifact changed or exceeds its limit".into());
        }
        bytes.extend_from_slice(&buffer[..count]);
    }
    let after = file.metadata().map_err(|e| e.to_string())?;
    if bytes.len() as u64 != before.len() || !same_single_link_file(&before, &after) {
        return Err("artifact changed while reading".into());
    }
    check_stop(stop)?;
    Ok(bytes)
}

/// The caller selects a root; aliases in its parent are trusted, while its last
/// component and everything opened beneath it remain no-follow.
pub(crate) fn resolve_selected_path(path: &Path, missing_final: bool) -> Result<PathBuf, String> {
    if path.as_os_str().is_empty() {
        return Err("invalid selected path".into());
    }
    if path
        .components()
        .any(|part| matches!(part, Component::ParentDir))
    {
        return Err("parent traversal is not allowed".into());
    }
    let Some(name) = path.file_name() else {
        return fs::canonicalize(path).map_err(|e| e.to_string());
    };
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let resolved = fs::canonicalize(parent)
        .map_err(|e| e.to_string())?
        .join(name);
    match fs::symlink_metadata(&resolved) {
        Ok(metadata) if metadata.file_type().is_symlink() => {
            return Err("selected path final component is a symlink".into());
        }
        Ok(_) => (),
        Err(error) if missing_final && error.kind() == std::io::ErrorKind::NotFound => (),
        Err(error) => return Err(error.to_string()),
    }
    Ok(resolved)
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;

    #[test]
    fn anchored_dir_rejects_symlinks_hardlinks_and_fifos() {
        let dir = tempfile::tempdir().unwrap();
        let root = fs::canonicalize(dir.path()).unwrap();
        let file_path = root.join("ok.txt");
        fs::write(&file_path, b"hello").unwrap();
        symlink(&file_path, root.join("link.txt")).unwrap();
        fs::hard_link(&file_path, root.join("hard.txt")).unwrap();
        let fifo = root.join("pipe");
        let c_fifo = std::ffi::CString::new(fifo.as_os_str().as_encoded_bytes()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(c_fifo.as_ptr(), 0o600) }, 0);

        let anchored = AnchoredDir::open(&root).unwrap();
        let stop = AtomicBool::new(false);
        assert!(
            read_single_link_child(anchored.as_file(), OsStr::new("link.txt"), 64, None, &stop)
                .is_err()
        );
        assert!(
            read_single_link_child(anchored.as_file(), OsStr::new("hard.txt"), 64, None, &stop)
                .is_err()
        );
        // FIFO must fail closed immediately without blocking on open.
        assert!(anchored.open_file(OsStr::new("pipe")).is_err());
        fs::remove_file(root.join("hard.txt")).unwrap();
        assert_eq!(
            read_single_link_child(anchored.as_file(), OsStr::new("ok.txt"), 64, None, &stop)
                .unwrap(),
            b"hello"
        );
    }
}
