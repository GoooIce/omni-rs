//! Length-prefixed binary/JSON `stdio` wire protocol and OS `fd 1` isolation for the
//! independent `Confucius4-R2T2` ASR sidecar child process (`asr-sidecar-worker`).
//!
//! Frame format: `[u8 kind][u32 le payload_len][payload_bytes]`
//!
//! - Zero extra crate dependencies (pure `std::io` + `serde_json`).
//! - Strict [`MAX_FRAME_PAYLOAD_BYTES`] (`16 MiB`) guard enforced before allocation on decode
//!   and before transmission on encode.
//! - On Unix, [`isolate_protocol_stdout`] duplicates `fd 1` and redirects `fd 1 -> fd 2`
//!   (`stderr`) before Burn/CubeCL/Metal initializes so native library or Rust `println!` output
//!   can never corrupt the binary framing stream.

use std::io::{self, ErrorKind, Read, Write};

use omni_r2t2::{Precision as R2t2Precision, StreamConfig};
use serde::{Deserialize, Serialize};

/// Hard upper bound (`16 MiB`) on any single wire frame payload to guard against malformed
/// streams or unbounded allocations.
pub const MAX_FRAME_PAYLOAD_BYTES: usize = 16 * 1024 * 1024;

/// Maximum `f32` PCM samples sent per `WarmupClip` frame (`65_536 * 4 = 256 KiB`).
pub const WARMUP_CLIP_CHUNK_SAMPLES: usize = 65_536;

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
    pub backend: String,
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

/// Writes one raw `[u8 kind][u32 le payload_len][payload]` frame, rejecting payloads exceeding
/// [`MAX_FRAME_PAYLOAD_BYTES`].
pub fn write_raw_frame<W: Write>(w: &mut W, kind: FrameKind, payload: &[u8]) -> io::Result<()> {
    if payload.len() > MAX_FRAME_PAYLOAD_BYTES {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            format!(
                "R2T2 sidecar frame payload too large: {} bytes > limit {} bytes",
                payload.len(),
                MAX_FRAME_PAYLOAD_BYTES
            ),
        ));
    }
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
        out.push(f32::from_le_bytes(chunk));
    }
    Ok(out)
}

/// Serializes and writes a Parent -> Child [`SidecarRequest`].
pub fn write_request<W: Write>(w: &mut W, req: &SidecarRequest) -> io::Result<()> {
    match req {
        SidecarRequest::Init(init) => {
            let payload = serde_json::to_vec(init)
                .map_err(|e| io::Error::new(ErrorKind::InvalidData, e.to_string()))?;
            write_raw_frame(w, FrameKind::Init, &payload)
        }
        SidecarRequest::WarmupClip(samples) => {
            let mut payload = Vec::with_capacity(samples.len().saturating_mul(4));
            encode_f32_le(samples, &mut payload);
            write_raw_frame(w, FrameKind::WarmupClip, &payload)
        }
        SidecarRequest::InitComplete => write_raw_frame(w, FrameKind::InitComplete, &[]),
        SidecarRequest::Push {
            turn_id,
            turn_epoch,
            pcm_16k,
        } => {
            let mut payload = Vec::with_capacity(16 + pcm_16k.len().saturating_mul(4));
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

/// Duplicates OS `fd 1` (`stdout`) to an owned private [`std::fs::File`] for protocol framing
/// and redirects `fd 1 -> fd 2` (`stderr`) so any subsequent Rust `println!` or native
/// Metal/wgpu/CubeCL C prints route safely to `stderr` without corrupting the binary wire stream.
#[cfg(unix)]
pub fn isolate_protocol_stdout() -> io::Result<std::fs::File> {
    use std::ffi::c_int;
    use std::os::fd::FromRawFd;

    unsafe extern "C" {
        fn dup(fd: c_int) -> c_int;
        fn dup2(oldfd: c_int, newfd: c_int) -> c_int;
    }

    const STDOUT_FD: c_int = 1;
    const STDERR_FD: c_int = 2;

    let _ = io::stdout().flush();

    // SAFETY: `dup(1)` duplicates the valid standard output descriptor into a brand-new owned fd.
    let proto_fd = unsafe { dup(STDOUT_FD) };
    if proto_fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `proto_fd` was just returned by `dup(1)` and is uniquely owned by this `File`.
    // Wrapping immediately guarantees the fd is closed if `dup2` fails below.
    let proto_file = unsafe { std::fs::File::from_raw_fd(proto_fd) };

    // SAFETY: `dup2(2, 1)` atomically redirects fd 1 to stderr (fd 2), leaving `proto_fd` as
    // the sole handle to the parent-connected stdout pipe.
    if unsafe { dup2(STDERR_FD, STDOUT_FD) } < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(proto_file)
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
            backend: "metal".into(),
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
                assert_eq!(got.backend, "metal");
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
    fn wire_rejects_oversized_frames_and_corrupt_headers() {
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

        // Unknown frame kind rejected.
        let unknown = [250u8, 0, 0, 0, 0];
        let kind_err = read_raw_frame(&mut Cursor::new(&unknown)).unwrap_err();
        assert_eq!(kind_err.kind(), ErrorKind::InvalidData);

        // Truncated header mid-frame returns UnexpectedEof (distinct from clean boundary EOF).
        let truncated = [FrameKind::InitComplete as u8, 0, 0];
        let eof_err = read_raw_frame(&mut Cursor::new(&truncated)).unwrap_err();
        assert_eq!(eof_err.kind(), ErrorKind::UnexpectedEof);
    }
}
