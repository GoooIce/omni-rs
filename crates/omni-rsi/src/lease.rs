//! Cooperative, process-scoped exclusive file leases backed by the shared
//! Burn-free [`omni_lfm3::lease::FileLease`], plus private state-directory creation.

use omni_lfm3::lease::FileLease;
use std::path::Path;

pub struct Lease(FileLease);

impl Lease {
    pub fn try_acquire(path: &Path) -> Result<Option<Self>, String> {
        FileLease::try_acquire(path)
            .map(|opt| opt.map(Self))
            .map_err(|e| e.to_string())
    }
}

#[cfg(unix)]
impl std::os::fd::AsRawFd for Lease {
    fn as_raw_fd(&self) -> std::os::fd::RawFd {
        self.0.as_raw_fd()
    }
}

/// Ensure a state directory exists with 0700 permissions on Unix.
pub fn ensure_private_dir(path: &Path) -> Result<(), String> {
    let mut builder = std::fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(path).map_err(|e| e.to_string())
}
