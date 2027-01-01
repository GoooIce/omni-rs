//! Length-prefixed binary/JSON `stdio` wire protocol and OS `fd 1` isolation for the
//! independent `Confucius4-R2T2` ASR sidecar child process (`asr-sidecar-worker`).
//!
//! Frame format: `[u8 kind][u32 le payload_len][payload_bytes]`
//!
//! - Zero extra crate dependencies (pure `std::io` + `serde_json`).
//! - Strict [`MAX_FRAME_PAYLOAD_BYTES`] (`16 MiB`) guard enforced before allocation on both
//!   encode and decode.
//! - On Unix, [`isolate_protocol_stdout`] duplicates `fd 1` with `FD_CLOEXEC` and redirects
//!   `fd 1 -> fd 2` (`stderr`, retrying on `EINTR`) before Burn/CubeCL/Metal initializes so
//!   native library prints or grandchildren can never corrupt the stream or pin EOF open.

use std::io::{self, ErrorKind, Read, Write};

use omni_r2t2::{Precision as R2t2Precision, StreamConfig};
use serde::{Deserialize, Serialize};

use super::R2t2SidecarBackend;

/// Hard upper bound (`16 MiB`) on any single wire frame payload to guard against malformed
/// streams or unbounded allocations.
pub const MAX_FRAME_PAYLOAD_BYTES: usize = 16 * 1024 * 1024;

/// Maximum `f32` PCM samples sent per `WarmupClip` frame (`65_536 * 4 = 256 KiB`).
pub const WARMUP_CLIP_CHUNK_SAMPLES: usize = 65_536;

/// Hard upper bound on cumulative `WarmupClip` samples accepted during handshake (`60 s` @ 16 kHz).
pub const MAX_WARMUP_CLIP_TOTAL_SAMPLES: usize = 16_000 * 60;

/// Wire frame discriminants.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameKind {
    // Parent -> Child
    Init = 1,
    WarmupClip = 2,
    InitComplete = 3,
    Push = 4,
    Finish = 5,
    Reset = 6,
    Shutdown = 7,
    // Child -> Parent
    Ready = 101,
    Transcript = 102,
    Error = 103,
}

impl TryFrom<u8> for FrameKind {
    type Error = io::Error;

    fn try_from(value: u8) -> io::Result<Self> {
        match value {
            1 => Ok(Self::Init),
            2 => Ok(Self::WarmupClip),
            3 => Ok(Self::InitComplete),
            4 => Ok(Self::Push),
            5 => Ok(Self::Finish),
            6 => Ok(Self::Reset),
            7 => Ok(Self::Shutdown),
            101 => Ok(Self::Ready),
            102 => Ok(Self::Transcript),
            103 => Ok(Self::Error),
            other => Err(io::Error::new(
                ErrorKind::InvalidData,
                format!("unknown R2T2 sidecar wire frame kind: {other}"),
            )),
        }
    }
}

/// JSON payload for [`FrameKind::Init`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SidecarInitRequest {
    pub model_dir: String,
    pub backend: R2t2SidecarBackend,
    pub precision: Option<R2t2Precision>,
    pub warmup: bool,
    pub stream_config: StreamConfig,
}

/// JSON payload for [`FrameKind::Ready`].
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct SidecarReadyResponse {
    pub load_ms: f64,
    pub warmup_ms: f64,
    pub warmup_tokens: usize,
    pub backend_label: String,
    pub precision: R2t2Precision,
    pub pid: u32,
}

/// JSON payload for [`FrameKind::Transcript`].
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct SidecarTranscriptPayload {
    pub turn_id: u64,
    pub turn_epoch: u64,
    pub text: String,
    pub is_final: bool,
    pub audio_ms: u64,
    pub elapsed_ms: f64,
    pub eou_ms: Option<f64>,
    pub decode_steps: usize,
}

/// JSON payload for [`FrameKind::Error`].
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct SidecarErrorPayload {
    pub turn_id: Option<u64>,
    pub message: String,
}

/// Typed Parent -> Child wire message.
#[derive(Clone, Debug)]
pub enum SidecarRequest {
    Init(SidecarInitRequest),
    WarmupClip(Vec<f32>),
    InitComplete,
    Push {
        turn_id: u64,
        turn_epoch: u64,
        pcm_16k: Vec<f32>,
    },
    Finish {
        turn_id: u64,
        turn_epoch: u64,
    },
    Reset {
        turn_epoch: u64,
    },
    Shutdown,
}

/// Typed Child -> Parent wire message.
#[derive(Clone, Debug, PartialEq)]
pub enum SidecarResponse {
    Ready(SidecarReadyResponse),
    Transcript(SidecarTranscriptPayload),
    Error(SidecarErrorPayload),
}

fn check_payload_len(payload_len: usize) -> io::Result<()> {
    if payload_len > MAX_FRAME_PAYLOAD_BYTES {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            format!(
                "R2T2 sidecar frame payload too large: {payload_len} bytes > limit {MAX_FRAME_PAYLOAD_BYTES} bytes"
            ),
        ));
    }
    Ok(())
}

/// Writes one raw `[u8 kind][u32 le payload_len][payload]` frame, rejecting payloads exceeding
/// [`MAX_FRAME_PAYLOAD_BYTES`].
pub fn write_raw_frame<W: Write>(w: &mut W, kind: FrameKind, payload: &[u8]) -> io::Result<()> {
    check_payload_len(payload.len())?;
    let len_u32 = u32::try_from(payload.len()).map_err(|_| {
        io::Error::new(
            ErrorKind::InvalidInput,
            "R2T2 sidecar frame payload length exceeds u32",
        )
    })?;
    let mut header = [0u8; 5];
    header[0] = kind as u8;
    header[1..5].copy_from_slice(&len_u32.to_le_bytes());
    w.write_all(&header)?;
    if !payload.is_empty() {
        w.write_all(payload)?;
    }
    Ok(())
}

/// Reads one raw `[u8 kind][u32 le payload_len][payload]` frame.
///
/// Returns `Ok(None)` on a clean EOF at a frame boundary. Enforces [`MAX_FRAME_PAYLOAD_BYTES`]
/// before allocating the payload buffer.
pub fn read_raw_frame<R: Read>(r: &mut R) -> io::Result<Option<(FrameKind, Vec<u8>)>> {
    let mut kind_byte = [0u8; 1];
    loop {
        match r.read(&mut kind_byte) {
            Ok(0) => return Ok(None),
            Ok(_) => break,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    let mut len_bytes = [0u8; 4];
    r.read_exact(&mut len_bytes)?;
    let kind = FrameKind::try_from(kind_byte[0])?;
    let payload_len = u32::from_le_bytes(len_bytes) as usize;
    if payload_len > MAX_FRAME_PAYLOAD_BYTES {
        return Err(io::Error::new(
            ErrorKind::InvalidData,
            format!(
                "R2T2 sidecar frame payload length {payload_len} exceeds limit {MAX_FRAME_PAYLOAD_BYTES}"
            ),
        ));
    }
    let mut payload = vec![0u8; payload_len];
    if payload_len > 0 {
        r.read_exact(&mut payload)?;
    }
    Ok(Some((kind, payload)))
}

fn encode_f32_le(samples: &[f32], out: &mut Vec<u8>) {
    out.reserve(samples.len().saturating_mul(4));
    for &s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
}

fn decode_f32_le(bytes: &[u8]) -> io::Result<Vec<f32>> {
    if !bytes.len().is_multiple_of(4) {
        return Err(io::Error::new(
            ErrorKind::InvalidData,
            format!(
                "R2T2 sidecar PCM byte length {} is not a multiple of 4",
                bytes.len()
            ),
        ));
    }
    let mut out = Vec::with_capacity(bytes.len() / 4);
    let (chunks, _) = bytes.as_chunks::<4>();
    for &chunk in chunks {
        let sample = f32::from_le_bytes(chunk);
        if !sample.is_finite() {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                "R2T2 sidecar PCM contains non-finite float (NaN or Inf)",
            ));
        }
        out.push(sample);
    }
    Ok(out)
}

/// Serializes and writes a Parent -> Child [`SidecarRequest`], checking
/// [`MAX_FRAME_PAYLOAD_BYTES`] strictly before allocating payload buffers.
pub fn write_request<W: Write>(w: &mut W, req: &SidecarRequest) -> io::Result<()> {
    match req {
        SidecarRequest::Init(init) => {
            let payload = serde_json::to_vec(init)
                .map_err(|e| io::Error::new(ErrorKind::InvalidData, e.to_string()))?;
            write_raw_frame(w, FrameKind::Init, &payload)
        }
        SidecarRequest::WarmupClip(samples) => {
            let payload_len = samples.len().checked_mul(4).ok_or_else(|| {
                io::Error::new(
                    ErrorKind::InvalidInput,
                    "R2T2 sidecar WarmupClip payload length overflow",
                )
            })?;
            check_payload_len(payload_len)?;
            let mut payload = Vec::with_capacity(payload_len);
            encode_f32_le(samples, &mut payload);
            write_raw_frame(w, FrameKind::WarmupClip, &payload)
        }
        SidecarRequest::InitComplete => write_raw_frame(w, FrameKind::InitComplete, &[]),
        SidecarRequest::Push {
            turn_id,
            turn_epoch,
            pcm_16k,
        } => {
            let payload_len = pcm_16k
                .len()
                .checked_mul(4)
                .and_then(|n| n.checked_add(16))
                .ok_or_else(|| {
                    io::Error::new(
                        ErrorKind::InvalidInput,
                        "R2T2 sidecar Push payload length overflow",
                    )
                })?;
            check_payload_len(payload_len)?;
            let mut payload = Vec::with_capacity(payload_len);
            payload.extend_from_slice(&turn_id.to_le_bytes());
            payload.extend_from_slice(&turn_epoch.to_le_bytes());
            encode_f32_le(pcm_16k, &mut payload);
            write_raw_frame(w, FrameKind::Push, &payload)
        }
        SidecarRequest::Finish {
            turn_id,
            turn_epoch,
        } => {
            let mut payload = [0u8; 16];
            payload[0..8].copy_from_slice(&turn_id.to_le_bytes());
            payload[8..16].copy_from_slice(&turn_epoch.to_le_bytes());
            write_raw_frame(w, FrameKind::Finish, &payload)
        }
        SidecarRequest::Reset { turn_epoch } => {
            write_raw_frame(w, FrameKind::Reset, &turn_epoch.to_le_bytes())
        }
        SidecarRequest::Shutdown => write_raw_frame(w, FrameKind::Shutdown, &[]),
    }
}

/// Reads and decodes one Parent -> Child [`SidecarRequest`], returning `Ok(None)` on clean EOF.
pub fn read_request<R: Read>(r: &mut R) -> io::Result<Option<SidecarRequest>> {
    let Some((kind, payload)) = read_raw_frame(r)? else {
        return Ok(None);
    };
    let req = match kind {
        FrameKind::Init => {
            let init: SidecarInitRequest = serde_json::from_slice(&payload)
                .map_err(|e| io::Error::new(ErrorKind::InvalidData, e.to_string()))?;
            SidecarRequest::Init(init)
        }
        FrameKind::WarmupClip => SidecarRequest::WarmupClip(decode_f32_le(&payload)?),
        FrameKind::InitComplete => {
            if !payload.is_empty() {
                return Err(io::Error::new(
                    ErrorKind::InvalidData,
                    "InitComplete frame must have empty payload",
                ));
            }
            SidecarRequest::InitComplete
        }
        FrameKind::Push => {
            if payload.len() < 16 {
                return Err(io::Error::new(
                    ErrorKind::InvalidData,
                    format!("Push frame truncated: {} bytes < 16", payload.len()),
                ));
            }
            let turn_id = u64::from_le_bytes(payload[0..8].try_into().unwrap());
            let turn_epoch = u64::from_le_bytes(payload[8..16].try_into().unwrap());
            let pcm_16k = decode_f32_le(&payload[16..])?;
            SidecarRequest::Push {
                turn_id,
                turn_epoch,
                pcm_16k,
            }
        }
        FrameKind::Finish => {
            if payload.len() != 16 {
                return Err(io::Error::new(
                    ErrorKind::InvalidData,
                    format!("Finish frame must be 16 bytes, got {}", payload.len()),
                ));
            }
            let turn_id = u64::from_le_bytes(payload[0..8].try_into().unwrap());
            let turn_epoch = u64::from_le_bytes(payload[8..16].try_into().unwrap());
            SidecarRequest::Finish {
                turn_id,
                turn_epoch,
            }
        }
        FrameKind::Reset => {
            if payload.len() != 8 {
                return Err(io::Error::new(
                    ErrorKind::InvalidData,
                    format!("Reset frame must be 8 bytes, got {}", payload.len()),
                ));
            }
            let turn_epoch = u64::from_le_bytes(payload[0..8].try_into().unwrap());
            SidecarRequest::Reset { turn_epoch }
        }
        FrameKind::Shutdown => {
            if !payload.is_empty() {
                return Err(io::Error::new(
                    ErrorKind::InvalidData,
                    "Shutdown frame must have empty payload",
                ));
            }
            SidecarRequest::Shutdown
        }
        FrameKind::Ready | FrameKind::Transcript | FrameKind::Error => {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                format!("unexpected child-to-parent frame kind on request stream: {kind:?}"),
            ));
        }
    };
    Ok(Some(req))
}

/// Serializes and writes a Child -> Parent [`SidecarResponse`].
pub fn write_response<W: Write>(w: &mut W, resp: &SidecarResponse) -> io::Result<()> {
    match resp {
        SidecarResponse::Ready(ready) => {
            let payload = serde_json::to_vec(ready)
                .map_err(|e| io::Error::new(ErrorKind::InvalidData, e.to_string()))?;
            write_raw_frame(w, FrameKind::Ready, &payload)
        }
        SidecarResponse::Transcript(tr) => {
            let payload = serde_json::to_vec(tr)
                .map_err(|e| io::Error::new(ErrorKind::InvalidData, e.to_string()))?;
            write_raw_frame(w, FrameKind::Transcript, &payload)
        }
        SidecarResponse::Error(err) => {
            let payload = serde_json::to_vec(err)
                .map_err(|e| io::Error::new(ErrorKind::InvalidData, e.to_string()))?;
            write_raw_frame(w, FrameKind::Error, &payload)
        }
    }
}

/// Reads and decodes one Child -> Parent [`SidecarResponse`], returning `Ok(None)` on clean EOF.
pub fn read_response<R: Read>(r: &mut R) -> io::Result<Option<SidecarResponse>> {
    let Some((kind, payload)) = read_raw_frame(r)? else {
        return Ok(None);
    };
    let resp = match kind {
        FrameKind::Ready => {
            let ready: SidecarReadyResponse = serde_json::from_slice(&payload)
                .map_err(|e| io::Error::new(ErrorKind::InvalidData, e.to_string()))?;
            SidecarResponse::Ready(ready)
        }
        FrameKind::Transcript => {
            let tr: SidecarTranscriptPayload = serde_json::from_slice(&payload)
                .map_err(|e| io::Error::new(ErrorKind::InvalidData, e.to_string()))?;
            SidecarResponse::Transcript(tr)
        }
        FrameKind::Error => {
            let err: SidecarErrorPayload = serde_json::from_slice(&payload)
                .map_err(|e| io::Error::new(ErrorKind::InvalidData, e.to_string()))?;
            SidecarResponse::Error(err)
        }
        FrameKind::Init
        | FrameKind::WarmupClip
        | FrameKind::InitComplete
        | FrameKind::Push
        | FrameKind::Finish
        | FrameKind::Reset
        | FrameKind::Shutdown => {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                format!("unexpected parent-to-child frame kind on response stream: {kind:?}"),
            ));
        }
    };
    Ok(Some(resp))
}

/// Duplicates a Unix file descriptor with `FD_CLOEXEC` atomically via `F_DUPFD_CLOEXEC` on
/// macOS/BSD/Linux (falling back to `dup` + `F_SETFD(FD_CLOEXEC)` on other Unix targets).
#[cfg(unix)]
fn dup_fd_cloexec(fd: std::ffi::c_int) -> io::Result<std::fs::File> {
    use std::ffi::c_int;
    use std::os::fd::FromRawFd;

    unsafe extern "C" {
        fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
        #[cfg(not(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "freebsd",
            target_os = "netbsd",
            target_os = "openbsd",
            target_os = "linux"
        )))]
        fn dup(fd: c_int) -> c_int;
    }

    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "openbsd"
    ))]
    {
        const F_DUPFD_CLOEXEC: c_int = 67;
        // SAFETY: `fcntl(fd, F_DUPFD_CLOEXEC, 3)` atomically allocates a fresh fd >= 3 with
        // `FD_CLOEXEC` set so no grandchild process can inherit the protocol pipe write end.
        let proto_fd = unsafe { fcntl(fd, F_DUPFD_CLOEXEC, 3 as c_int) };
        if proto_fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `proto_fd` is newly created and uniquely owned by this `File`.
        Ok(unsafe { std::fs::File::from_raw_fd(proto_fd) })
    }

    #[cfg(target_os = "linux")]
    {
        const F_DUPFD_CLOEXEC: c_int = 1030;
        // SAFETY: `fcntl(fd, F_DUPFD_CLOEXEC, 3)` atomically allocates a fresh fd >= 3 with
        // `FD_CLOEXEC` set so no grandchild process can inherit the protocol pipe write end.
        let proto_fd = unsafe { fcntl(fd, F_DUPFD_CLOEXEC, 3 as c_int) };
        if proto_fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `proto_fd` is newly created and uniquely owned by this `File`.
        Ok(unsafe { std::fs::File::from_raw_fd(proto_fd) })
    }

    #[cfg(not(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "openbsd",
        target_os = "linux"
    )))]
    {
        const F_SETFD: c_int = 2;
        const FD_CLOEXEC: c_int = 1;
        // SAFETY: `dup(fd)` duplicates the valid descriptor into a newly owned fd.
        let proto_fd = unsafe { dup(fd) };
        if proto_fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: Wrapping immediately guarantees close on error below.
        let proto_file = unsafe { std::fs::File::from_raw_fd(proto_fd) };
        // SAFETY: Sets `FD_CLOEXEC` on our newly owned descriptor.
        if unsafe { fcntl(proto_fd, F_SETFD, FD_CLOEXEC) } < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(proto_file)
    }
}

/// Duplicates OS `fd 1` (`stdout`) to an owned private [`std::fs::File`] with `FD_CLOEXEC` for
/// protocol framing and redirects `fd 1 -> fd 2` (`stderr`, retrying on `EINTR`) so any
/// subsequent Rust `println!` or native Metal/wgpu/CubeCL C prints route safely to `stderr`
/// without corrupting the binary wire stream or leaking the write end to grandchildren.
#[cfg(unix)]
pub fn isolate_protocol_stdout() -> io::Result<std::fs::File> {
    use std::ffi::c_int;

    unsafe extern "C" {
        fn dup2(oldfd: c_int, newfd: c_int) -> c_int;
    }

    const STDOUT_FD: c_int = 1;
    const STDERR_FD: c_int = 2;

    let _ = io::stdout().flush();
    let proto_file = dup_fd_cloexec(STDOUT_FD)?;

    loop {
        // SAFETY: `dup2(2, 1)` atomically redirects fd 1 to stderr (fd 2), leaving `proto_file`
        // as the sole `FD_CLOEXEC`-protected handle to the parent-connected stdout pipe.
        if unsafe { dup2(STDERR_FD, STDOUT_FD) } >= 0 {
            return Ok(proto_file);
        }
        let err = io::Error::last_os_error();
        if err.kind() != ErrorKind::Interrupted {
            return Err(err);
        }
    }
}

/// Explicit non-Unix fallback declining subprocess OS `fd 1` isolation cleanly so
/// `--features native` compiles across platforms.
#[cfg(not(unix))]
pub fn isolate_protocol_stdout() -> io::Result<std::fs::File> {
    Err(io::Error::new(
        ErrorKind::Unsupported,
        "R2T2 subprocess OS fd 1 stdout isolation requires a Unix target",
    ))
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;
    use crate::transcriber::default_r2t2_sidecar_stream_config;

    #[test]
    fn wire_request_and_response_roundtrip_all_variants() {
        let mut req_buf = Vec::new();
        let init = SidecarInitRequest {
            model_dir: "/models/Confucius4-R2T2".into(),
            backend: R2t2SidecarBackend::Metal,
            precision: Some(R2t2Precision::F16),
            warmup: true,
            stream_config: default_r2t2_sidecar_stream_config(),
        };
        let pcm = vec![0.0_f32, 0.25, -0.5, 0.999_25];
        write_request(&mut req_buf, &SidecarRequest::Init(init.clone())).unwrap();
        write_request(&mut req_buf, &SidecarRequest::WarmupClip(pcm.clone())).unwrap();
        write_request(&mut req_buf, &SidecarRequest::InitComplete).unwrap();
        write_request(
            &mut req_buf,
            &SidecarRequest::Push {
                turn_id: 7,
                turn_epoch: 3,
                pcm_16k: pcm.clone(),
            },
        )
        .unwrap();
        write_request(
            &mut req_buf,
            &SidecarRequest::Finish {
                turn_id: 7,
                turn_epoch: 3,
            },
        )
        .unwrap();
        write_request(&mut req_buf, &SidecarRequest::Reset { turn_epoch: 4 }).unwrap();
        write_request(&mut req_buf, &SidecarRequest::Shutdown).unwrap();

        let mut reader = Cursor::new(req_buf);
        match read_request(&mut reader).unwrap().unwrap() {
            SidecarRequest::Init(got) => {
                assert_eq!(got.model_dir, init.model_dir);
                assert_eq!(got.backend, R2t2SidecarBackend::Metal);
                assert_eq!(got.precision, Some(R2t2Precision::F16));
                assert!(got.warmup);
                assert_eq!(got.stream_config.chunk_ms, 160);
            }
            other => panic!("expected Init, got {other:?}"),
        }
        match read_request(&mut reader).unwrap().unwrap() {
            SidecarRequest::WarmupClip(got) => assert_eq!(got, pcm),
            other => panic!("expected WarmupClip, got {other:?}"),
        }
        assert!(matches!(
            read_request(&mut reader).unwrap().unwrap(),
            SidecarRequest::InitComplete
        ));
        match read_request(&mut reader).unwrap().unwrap() {
            SidecarRequest::Push {
                turn_id,
                turn_epoch,
                pcm_16k,
            } => {
                assert_eq!(turn_id, 7);
                assert_eq!(turn_epoch, 3);
                assert_eq!(pcm_16k, pcm);
            }
            other => panic!("expected Push, got {other:?}"),
        }
        assert!(matches!(
            read_request(&mut reader).unwrap().unwrap(),
            SidecarRequest::Finish {
                turn_id: 7,
                turn_epoch: 3
            }
        ));
        assert!(matches!(
            read_request(&mut reader).unwrap().unwrap(),
            SidecarRequest::Reset { turn_epoch: 4 }
        ));
        assert!(matches!(
            read_request(&mut reader).unwrap().unwrap(),
            SidecarRequest::Shutdown
        ));
        assert!(read_request(&mut reader).unwrap().is_none());

        let mut resp_buf = Vec::new();
        let ready = SidecarReadyResponse {
            load_ms: 6120.4,
            warmup_ms: 9410.2,
            warmup_tokens: 107,
            backend_label: "metal".into(),
            precision: R2t2Precision::F16,
            pid: 4242,
        };
        let transcript = SidecarTranscriptPayload {
            turn_id: 7,
            turn_epoch: 3,
            text: "打开设置里的代理".into(),
            is_final: true,
            audio_ms: 2400,
            elapsed_ms: 312.5,
            eou_ms: Some(64.2),
            decode_steps: 12,
        };
        let err = SidecarErrorPayload {
            turn_id: Some(7),
            message: "synthetic error".into(),
        };
        write_response(&mut resp_buf, &SidecarResponse::Ready(ready.clone())).unwrap();
        write_response(
            &mut resp_buf,
            &SidecarResponse::Transcript(transcript.clone()),
        )
        .unwrap();
        write_response(&mut resp_buf, &SidecarResponse::Error(err.clone())).unwrap();

        let mut resp_reader = Cursor::new(resp_buf);
        assert_eq!(
            read_response(&mut resp_reader).unwrap(),
            Some(SidecarResponse::Ready(ready))
        );
        assert_eq!(
            read_response(&mut resp_reader).unwrap(),
            Some(SidecarResponse::Transcript(transcript))
        );
        assert_eq!(
            read_response(&mut resp_reader).unwrap(),
            Some(SidecarResponse::Error(err))
        );
        assert_eq!(read_response(&mut resp_reader).unwrap(), None);
    }

    #[test]
    fn wire_rejects_oversized_frames_corrupt_headers_non_finite_and_truncated_payloads() {
        // Decode-side oversized length header must fail before allocation.
        let mut oversized_hdr = [0u8; 5];
        oversized_hdr[0] = FrameKind::Push as u8;
        let bad_len = (MAX_FRAME_PAYLOAD_BYTES as u32) + 1;
        oversized_hdr[1..5].copy_from_slice(&bad_len.to_le_bytes());
        let err = read_raw_frame(&mut Cursor::new(&oversized_hdr)).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidData);
        assert!(err.to_string().contains("exceeds limit"));

        // Encode-side oversized payload must also be rejected before writing.
        let big = vec![0u8; MAX_FRAME_PAYLOAD_BYTES + 1];
        let mut out = Vec::new();
        let write_err = write_raw_frame(&mut out, FrameKind::Push, &big).unwrap_err();
        assert_eq!(write_err.kind(), ErrorKind::InvalidInput);
        assert!(out.is_empty());

        // Typed write_request must reject oversized WarmupClip/Push before payload allocation.
        let oversized_samples = vec![0.0_f32; (MAX_FRAME_PAYLOAD_BYTES / 4) + 1];
        let clip_err =
            write_request(&mut out, &SidecarRequest::WarmupClip(oversized_samples)).unwrap_err();
        assert_eq!(clip_err.kind(), ErrorKind::InvalidInput);
        assert!(out.is_empty());

        let oversized_push_samples = vec![0.0_f32; MAX_FRAME_PAYLOAD_BYTES / 4];
        let push_over_err = write_request(
            &mut out,
            &SidecarRequest::Push {
                turn_id: 1,
                turn_epoch: 0,
                pcm_16k: oversized_push_samples,
            },
        )
        .unwrap_err();
        assert_eq!(push_over_err.kind(), ErrorKind::InvalidInput);
        assert!(out.is_empty());

        // Unknown frame kind rejected.
        let unknown = [250u8, 0, 0, 0, 0];
        let kind_err = read_raw_frame(&mut Cursor::new(&unknown)).unwrap_err();
        assert_eq!(kind_err.kind(), ErrorKind::InvalidData);

        // Truncated header mid-frame returns UnexpectedEof (distinct from clean boundary EOF).
        let truncated = [FrameKind::InitComplete as u8, 0, 0];
        let eof_err = read_raw_frame(&mut Cursor::new(&truncated)).unwrap_err();
        assert_eq!(eof_err.kind(), ErrorKind::UnexpectedEof);

        // Non-multiple-of-4 PCM length rejected on WarmupClip and Push.
        let mut bad_clip = Vec::new();
        write_raw_frame(&mut bad_clip, FrameKind::WarmupClip, &[0u8; 6]).unwrap();
        let err = read_request(&mut Cursor::new(&bad_clip)).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidData);
        assert!(err.to_string().contains("multiple of 4"));

        let mut bad_push_pcm = Vec::new();
        write_raw_frame(&mut bad_push_pcm, FrameKind::Push, &[0u8; 19]).unwrap();
        let err = read_request(&mut Cursor::new(&bad_push_pcm)).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidData);
        assert!(err.to_string().contains("multiple of 4"));

        // Non-finite PCM floats (NaN, +Inf, -Inf) rejected on decode.
        for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut buf = Vec::new();
            write_request(
                &mut buf,
                &SidecarRequest::Push {
                    turn_id: 1,
                    turn_epoch: 0,
                    pcm_16k: vec![0.1, bad_val, -0.1],
                },
            )
            .unwrap();
            let err = read_request(&mut Cursor::new(&buf)).unwrap_err();
            assert_eq!(err.kind(), ErrorKind::InvalidData);
            assert!(err.to_string().contains("non-finite"));
        }

        // Truncated / malformed Push (< 16 bytes), Finish (!= 16 bytes), Reset (!= 8 bytes),
        // and non-empty InitComplete / Shutdown frames rejected.
        for (kind, payload_len) in [
            (FrameKind::Push, 12usize),
            (FrameKind::Finish, 8),
            (FrameKind::Finish, 20),
            (FrameKind::Reset, 4),
            (FrameKind::Reset, 12),
            (FrameKind::InitComplete, 1),
            (FrameKind::Shutdown, 1),
        ] {
            let mut buf = Vec::new();
            write_raw_frame(&mut buf, kind, &vec![0u8; payload_len]).unwrap();
            let err = read_request(&mut Cursor::new(&buf)).unwrap_err();
            assert_eq!(
                err.kind(),
                ErrorKind::InvalidData,
                "expected InvalidData for {kind:?} with {payload_len} bytes"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn dup_fd_cloexec_sets_fd_cloexec_flag_on_duplicated_descriptor() {
        use std::ffi::c_int;
        use std::os::fd::AsRawFd;

        unsafe extern "C" {
            fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
        }
        const F_GETFD: c_int = 1;
        const FD_CLOEXEC: c_int = 1;

        let duplicated = dup_fd_cloexec(2).expect("dup stderr with FD_CLOEXEC");
        let raw_fd = duplicated.as_raw_fd();
        assert!(raw_fd >= 3, "duplicated fd must be >= 3, got {raw_fd}");
        // SAFETY: `raw_fd` is owned and open for the lifetime of `duplicated`.
        let flags = unsafe { fcntl(raw_fd, F_GETFD) };
        assert!(flags >= 0, "F_GETFD failed");
        assert_ne!(
            flags & FD_CLOEXEC,
            0,
            "FD_CLOEXEC must be set on duplicated protocol descriptor"
        );
    }
}
