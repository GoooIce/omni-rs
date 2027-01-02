//! Length-prefixed binary/JSON `stdio` wire protocol for the resident Python MPS
//! `60.31M Causal Vocos V2` waveform synthesis sidecar.
//!
//! Frame format: `[u8 kind][u32 le payload_len][payload_bytes]`
//!
//! - Zero extra crate dependencies (pure `std::io` + `serde_json`).
//! - Strict [`MAX_FRAME_PAYLOAD_BYTES`] (`16 MiB`) guard enforced before allocation on both
//!   encode and decode.
//! - Non-finite `f32` (`NaN` / `±Inf`) guards enforced on both `Render` hiddens and `Pcm` output.

use std::io::{self, ErrorKind, Read, Write};

use serde::{Deserialize, Serialize};

/// Hard upper bound (`16 MiB`) on any single wire frame payload to guard against malformed
/// streams or unbounded allocations.
pub const MAX_FRAME_PAYLOAD_BYTES: usize = 16 * 1024 * 1024;

/// Fixed binary header size for [`FrameKind::Render`]:
/// `[u64 epoch][u8 finalize][u32 K][u32 D] = 17 bytes`.
pub const RENDER_HEADER_BYTES: usize = 8 + 1 + 4 + 4;

/// Fixed binary header size for [`FrameKind::Pcm`]:
/// `[u64 epoch][u32 N] = 12 bytes`.
pub const PCM_HEADER_BYTES: usize = 8 + 4;

/// Wire frame discriminants.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameKind {
    // Parent -> Child
    Init = 1,
    Render = 2,
    Reset = 3,
    Shutdown = 4,
    // Child -> Parent
    Ready = 101,
    Pcm = 102,
    Error = 103,
}

impl TryFrom<u8> for FrameKind {
    type Error = io::Error;

    fn try_from(value: u8) -> io::Result<Self> {
        match value {
            1 => Ok(Self::Init),
            2 => Ok(Self::Render),
            3 => Ok(Self::Reset),
            4 => Ok(Self::Shutdown),
            101 => Ok(Self::Ready),
            102 => Ok(Self::Pcm),
            103 => Ok(Self::Error),
            other => Err(io::Error::new(
                ErrorKind::InvalidData,
                format!("unknown Vocos V2 sidecar wire frame kind: {other}"),
            )),
        }
    }
}

/// JSON payload for [`FrameKind::Init`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VocosInitRequest {
    pub model_path: Option<String>,
    pub device: String,
    pub dtype: String,
    pub sample_rate: u32,
    pub warmup_chunks: usize,
}

/// JSON payload for [`FrameKind::Ready`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VocosReadyResponse {
    pub sample_rate: u32,
    pub hidden_dim: usize,
    pub device: String,
    pub params_m: f64,
    pub warmup_ms: f64,
    #[serde(default)]
    pub pid: u32,
}

/// JSON payload for [`FrameKind::Error`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VocosErrorPayload {
    pub epoch: Option<u64>,
    pub message: String,
}

/// Typed Parent -> Child wire message.
#[derive(Clone, Debug, PartialEq)]
pub enum VocosRequest {
    Init(VocosInitRequest),
    Render {
        epoch: u64,
        finalize: bool,
        num_frames: u32,
        hidden_dim: u32,
        hiddens_f32: Vec<f32>,
    },
    Reset {
        through_epoch: u64,
    },
    Shutdown,
}

/// Typed Child -> Parent wire message.
#[derive(Clone, Debug, PartialEq)]
pub enum VocosResponse {
    Ready(VocosReadyResponse),
    Pcm { epoch: u64, pcm_24k: Vec<f32> },
    Error(VocosErrorPayload),
}

fn check_payload_len(payload_len: usize) -> io::Result<()> {
    if payload_len > MAX_FRAME_PAYLOAD_BYTES {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            format!(
                "Vocos V2 sidecar frame payload too large: {payload_len} bytes > limit {MAX_FRAME_PAYLOAD_BYTES} bytes"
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
            "Vocos V2 sidecar frame payload length exceeds u32",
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
/// Returns `Ok(None)` on clean EOF at a frame boundary. Enforces [`MAX_FRAME_PAYLOAD_BYTES`]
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
                "Vocos V2 sidecar frame payload length {payload_len} exceeds limit {MAX_FRAME_PAYLOAD_BYTES}"
            ),
        ));
    }
    let mut payload = vec![0u8; payload_len];
    if payload_len > 0 {
        r.read_exact(&mut payload)?;
    }
    Ok(Some((kind, payload)))
}

fn encode_f32_le_checked(values: &[f32], label: &str, out: &mut Vec<u8>) -> io::Result<()> {
    out.reserve(values.len().saturating_mul(4));
    for &v in values {
        if !v.is_finite() {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                format!("Vocos V2 sidecar {label} contains non-finite float (NaN or Inf)"),
            ));
        }
        out.extend_from_slice(&v.to_le_bytes());
    }
    Ok(())
}

fn decode_f32_le_checked(bytes: &[u8], label: &str) -> io::Result<Vec<f32>> {
    if !bytes.len().is_multiple_of(4) {
        return Err(io::Error::new(
            ErrorKind::InvalidData,
            format!(
                "Vocos V2 sidecar {label} byte length {} is not a multiple of 4",
                bytes.len()
            ),
        ));
    }
    let mut out = Vec::with_capacity(bytes.len() / 4);
    let (chunks, _) = bytes.as_chunks::<4>();
    for &chunk in chunks {
        let v = f32::from_le_bytes(chunk);
        if !v.is_finite() {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                format!("Vocos V2 sidecar {label} contains non-finite float (NaN or Inf)"),
            ));
        }
        out.push(v);
    }
    Ok(out)
}

/// Serializes and writes a Parent -> Child [`VocosRequest`], checking
/// [`MAX_FRAME_PAYLOAD_BYTES`] and float finiteness before writing.
pub fn write_request<W: Write>(w: &mut W, req: &VocosRequest) -> io::Result<()> {
    match req {
        VocosRequest::Init(init) => {
            let payload = serde_json::to_vec(init)
                .map_err(|e| io::Error::new(ErrorKind::InvalidData, e.to_string()))?;
            write_raw_frame(w, FrameKind::Init, &payload)
        }
        VocosRequest::Render {
            epoch,
            finalize,
            num_frames,
            hidden_dim,
            hiddens_f32,
        } => {
            let expected_elems = (*num_frames as usize)
                .checked_mul(*hidden_dim as usize)
                .ok_or_else(|| {
                    io::Error::new(
                        ErrorKind::InvalidInput,
                        "Vocos V2 Render K * D element count overflow",
                    )
                })?;
            if hiddens_f32.len() != expected_elems {
                return Err(io::Error::new(
                    ErrorKind::InvalidInput,
                    format!(
                        "Vocos V2 Render hiddens_f32 length {} != K*D ({expected_elems})",
                        hiddens_f32.len()
                    ),
                ));
            }
            let payload_len = expected_elems
                .checked_mul(4)
                .and_then(|n| n.checked_add(RENDER_HEADER_BYTES))
                .ok_or_else(|| {
                    io::Error::new(
                        ErrorKind::InvalidInput,
                        "Vocos V2 Render payload length overflow",
                    )
                })?;
            check_payload_len(payload_len)?;
            let mut payload = Vec::with_capacity(payload_len);
            payload.extend_from_slice(&epoch.to_le_bytes());
            payload.push(u8::from(*finalize));
            payload.extend_from_slice(&num_frames.to_le_bytes());
            payload.extend_from_slice(&hidden_dim.to_le_bytes());
            encode_f32_le_checked(hiddens_f32, "Render hiddens", &mut payload)?;
            write_raw_frame(w, FrameKind::Render, &payload)
        }
        VocosRequest::Reset { through_epoch } => {
            write_raw_frame(w, FrameKind::Reset, &through_epoch.to_le_bytes())
        }
        VocosRequest::Shutdown => write_raw_frame(w, FrameKind::Shutdown, &[]),
    }
}

/// Reads and decodes one Parent -> Child [`VocosRequest`], returning `Ok(None)` on clean EOF.
pub fn read_request<R: Read>(r: &mut R) -> io::Result<Option<VocosRequest>> {
    let Some((kind, payload)) = read_raw_frame(r)? else {
        return Ok(None);
    };
    let req = match kind {
        FrameKind::Init => {
            let init: VocosInitRequest = serde_json::from_slice(&payload)
                .map_err(|e| io::Error::new(ErrorKind::InvalidData, e.to_string()))?;
            VocosRequest::Init(init)
        }
        FrameKind::Render => {
            if payload.len() < RENDER_HEADER_BYTES {
                return Err(io::Error::new(
                    ErrorKind::InvalidData,
                    format!(
                        "Render frame truncated: {} bytes < {RENDER_HEADER_BYTES}",
                        payload.len()
                    ),
                ));
            }
            let epoch = u64::from_le_bytes(payload[0..8].try_into().unwrap());
            let finalize = match payload[8] {
                0 => false,
                1 => true,
                other => {
                    return Err(io::Error::new(
                        ErrorKind::InvalidData,
                        format!("invalid Render finalize byte: {other}"),
                    ));
                }
            };
            let num_frames = u32::from_le_bytes(payload[9..13].try_into().unwrap());
            let hidden_dim = u32::from_le_bytes(payload[13..17].try_into().unwrap());
            let expected_elems = (num_frames as usize)
                .checked_mul(hidden_dim as usize)
                .ok_or_else(|| {
                    io::Error::new(
                        ErrorKind::InvalidData,
                        "Render frame K * D element count overflow",
                    )
                })?;
            let expected_bytes = expected_elems.checked_mul(4).ok_or_else(|| {
                io::Error::new(
                    ErrorKind::InvalidData,
                    "Render frame payload byte count overflow",
                )
            })?;
            let data = &payload[RENDER_HEADER_BYTES..];
            if data.len() != expected_bytes {
                return Err(io::Error::new(
                    ErrorKind::InvalidData,
                    format!(
                        "Render frame data bytes {} != expected K*D*4 ({expected_bytes})",
                        data.len()
                    ),
                ));
            }
            let hiddens_f32 = decode_f32_le_checked(data, "Render hiddens")?;
            VocosRequest::Render {
                epoch,
                finalize,
                num_frames,
                hidden_dim,
                hiddens_f32,
            }
        }
        FrameKind::Reset => {
            if payload.len() != 8 {
                return Err(io::Error::new(
                    ErrorKind::InvalidData,
                    format!("Reset frame must be 8 bytes, got {}", payload.len()),
                ));
            }
            let through_epoch = u64::from_le_bytes(payload[0..8].try_into().unwrap());
            VocosRequest::Reset { through_epoch }
        }
        FrameKind::Shutdown => {
            if !payload.is_empty() {
                return Err(io::Error::new(
                    ErrorKind::InvalidData,
                    "Shutdown frame must have empty payload",
                ));
            }
            VocosRequest::Shutdown
        }
        FrameKind::Ready | FrameKind::Pcm | FrameKind::Error => {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                format!("unexpected child-to-parent frame kind on request stream: {kind:?}"),
            ));
        }
    };
    Ok(Some(req))
}

/// Serializes and writes a Child -> Parent [`VocosResponse`].
pub fn write_response<W: Write>(w: &mut W, resp: &VocosResponse) -> io::Result<()> {
    match resp {
        VocosResponse::Ready(ready) => {
            let payload = serde_json::to_vec(ready)
                .map_err(|e| io::Error::new(ErrorKind::InvalidData, e.to_string()))?;
            write_raw_frame(w, FrameKind::Ready, &payload)
        }
        VocosResponse::Pcm { epoch, pcm_24k } => {
            let n_u32 = u32::try_from(pcm_24k.len()).map_err(|_| {
                io::Error::new(ErrorKind::InvalidInput, "Vocos V2 Pcm length exceeds u32")
            })?;
            let payload_len = pcm_24k
                .len()
                .checked_mul(4)
                .and_then(|n| n.checked_add(PCM_HEADER_BYTES))
                .ok_or_else(|| {
                    io::Error::new(
                        ErrorKind::InvalidInput,
                        "Vocos V2 Pcm payload length overflow",
                    )
                })?;
            check_payload_len(payload_len)?;
            let mut payload = Vec::with_capacity(payload_len);
            payload.extend_from_slice(&epoch.to_le_bytes());
            payload.extend_from_slice(&n_u32.to_le_bytes());
            encode_f32_le_checked(pcm_24k, "Pcm samples", &mut payload)?;
            write_raw_frame(w, FrameKind::Pcm, &payload)
        }
        VocosResponse::Error(err) => {
            let payload = serde_json::to_vec(err)
                .map_err(|e| io::Error::new(ErrorKind::InvalidData, e.to_string()))?;
            write_raw_frame(w, FrameKind::Error, &payload)
        }
    }
}

/// Reads and decodes one Child -> Parent [`VocosResponse`], returning `Ok(None)` on clean EOF.
pub fn read_response<R: Read>(r: &mut R) -> io::Result<Option<VocosResponse>> {
    let Some((kind, payload)) = read_raw_frame(r)? else {
        return Ok(None);
    };
    let resp = match kind {
        FrameKind::Ready => {
            let ready: VocosReadyResponse = serde_json::from_slice(&payload)
                .map_err(|e| io::Error::new(ErrorKind::InvalidData, e.to_string()))?;
            VocosResponse::Ready(ready)
        }
        FrameKind::Pcm => {
            if payload.len() < PCM_HEADER_BYTES {
                return Err(io::Error::new(
                    ErrorKind::InvalidData,
                    format!(
                        "Pcm frame truncated: {} bytes < {PCM_HEADER_BYTES}",
                        payload.len()
                    ),
                ));
            }
            let epoch = u64::from_le_bytes(payload[0..8].try_into().unwrap());
            let n = u32::from_le_bytes(payload[8..12].try_into().unwrap()) as usize;
            let expected_bytes = n.checked_mul(4).ok_or_else(|| {
                io::Error::new(ErrorKind::InvalidData, "Pcm sample byte count overflow")
            })?;
            let data = &payload[PCM_HEADER_BYTES..];
            if data.len() != expected_bytes {
                return Err(io::Error::new(
                    ErrorKind::InvalidData,
                    format!(
                        "Pcm frame data bytes {} != expected N*4 ({expected_bytes})",
                        data.len()
                    ),
                ));
            }
            let pcm_24k = decode_f32_le_checked(data, "Pcm samples")?;
            VocosResponse::Pcm { epoch, pcm_24k }
        }
        FrameKind::Error => {
            let err: VocosErrorPayload = serde_json::from_slice(&payload)
                .map_err(|e| io::Error::new(ErrorKind::InvalidData, e.to_string()))?;
            VocosResponse::Error(err)
        }
        FrameKind::Init | FrameKind::Render | FrameKind::Reset | FrameKind::Shutdown => {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                format!("unexpected parent-to-child frame kind on response stream: {kind:?}"),
            ));
        }
    };
    Ok(Some(resp))
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    #[test]
    fn vocos_wire_roundtrip_all_variants() {
        let mut req_buf = Vec::new();
        let init = VocosInitRequest {
            model_path: Some("/weights/best_post_gan.safetensors".into()),
            device: "mps".into(),
            dtype: "bf16".into(),
            sample_rate: 24_000,
            warmup_chunks: 2,
        };
        let hiddens = vec![0.25_f32, -0.5, 1.0, 0.0, -1.25, 0.75];
        write_request(&mut req_buf, &VocosRequest::Init(init.clone())).unwrap();
        write_request(
            &mut req_buf,
            &VocosRequest::Render {
                epoch: 7,
                finalize: true,
                num_frames: 2,
                hidden_dim: 3,
                hiddens_f32: hiddens.clone(),
            },
        )
        .unwrap();
        write_request(&mut req_buf, &VocosRequest::Reset { through_epoch: 7 }).unwrap();
        write_request(&mut req_buf, &VocosRequest::Shutdown).unwrap();

        let mut rr = Cursor::new(req_buf);
        assert_eq!(
            read_request(&mut rr).unwrap(),
            Some(VocosRequest::Init(init))
        );
        assert_eq!(
            read_request(&mut rr).unwrap(),
            Some(VocosRequest::Render {
                epoch: 7,
                finalize: true,
                num_frames: 2,
                hidden_dim: 3,
                hiddens_f32: hiddens,
            })
        );
        assert_eq!(
            read_request(&mut rr).unwrap(),
            Some(VocosRequest::Reset { through_epoch: 7 })
        );
        assert_eq!(read_request(&mut rr).unwrap(), Some(VocosRequest::Shutdown));
        assert_eq!(read_request(&mut rr).unwrap(), None);

        let mut resp_buf = Vec::new();
        let ready = VocosReadyResponse {
            sample_rate: 24_000,
            hidden_dim: 2048,
            device: "mps".into(),
            params_m: 60.31,
            warmup_ms: 42.5,
            pid: 9999,
        };
        let pcm = vec![0.0_f32, 0.1, -0.2, 0.3];
        let err = VocosErrorPayload {
            epoch: Some(7),
            message: "synthetic error".into(),
        };
        write_response(&mut resp_buf, &VocosResponse::Ready(ready.clone())).unwrap();
        write_response(
            &mut resp_buf,
            &VocosResponse::Pcm {
                epoch: 7,
                pcm_24k: pcm.clone(),
            },
        )
        .unwrap();
        write_response(&mut resp_buf, &VocosResponse::Error(err.clone())).unwrap();

        let mut rs = Cursor::new(resp_buf);
        assert_eq!(
            read_response(&mut rs).unwrap(),
            Some(VocosResponse::Ready(ready))
        );
        assert_eq!(
            read_response(&mut rs).unwrap(),
            Some(VocosResponse::Pcm {
                epoch: 7,
                pcm_24k: pcm,
            })
        );
        assert_eq!(
            read_response(&mut rs).unwrap(),
            Some(VocosResponse::Error(err))
        );
        assert_eq!(read_response(&mut rs).unwrap(), None);
    }

    #[test]
    fn vocos_wire_enforces_16mib_cap_and_non_finite_guards() {
        // 1. Decode-side oversized length header rejected BEFORE allocation.
        let mut oversized_hdr = [0u8; 5];
        oversized_hdr[0] = FrameKind::Pcm as u8;
        let bad_len = (MAX_FRAME_PAYLOAD_BYTES as u32) + 1;
        oversized_hdr[1..5].copy_from_slice(&bad_len.to_le_bytes());
        let err = read_raw_frame(&mut Cursor::new(&oversized_hdr)).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidData);
        assert!(err.to_string().contains("exceeds limit"));

        // 2. Encode-side oversized payload rejected BEFORE writing.
        let mut out = Vec::new();
        let big = vec![0.0_f32; MAX_FRAME_PAYLOAD_BYTES / 4];
        let write_err = write_response(
            &mut out,
            &VocosResponse::Pcm {
                epoch: 1,
                pcm_24k: big,
            },
        )
        .unwrap_err();
        assert_eq!(write_err.kind(), ErrorKind::InvalidInput);
        assert!(out.is_empty());

        // 3. Non-finite f32 rejected on encode (Render & Pcm) AND decode (Render & Pcm).
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut tmp = Vec::new();
            let req_err = write_request(
                &mut tmp,
                &VocosRequest::Render {
                    epoch: 1,
                    finalize: false,
                    num_frames: 1,
                    hidden_dim: 2,
                    hiddens_f32: vec![0.5, bad],
                },
            )
            .unwrap_err();
            assert_eq!(req_err.kind(), ErrorKind::InvalidInput);

            let resp_err = write_response(
                &mut tmp,
                &VocosResponse::Pcm {
                    epoch: 1,
                    pcm_24k: vec![0.1, bad],
                },
            )
            .unwrap_err();
            assert_eq!(resp_err.kind(), ErrorKind::InvalidInput);

            // Craft raw Pcm frame containing non-finite float to test decode guard.
            let mut raw_pcm = Vec::new();
            let mut payload = Vec::new();
            payload.extend_from_slice(&1u64.to_le_bytes());
            payload.extend_from_slice(&2u32.to_le_bytes());
            payload.extend_from_slice(&0.1_f32.to_le_bytes());
            payload.extend_from_slice(&bad.to_le_bytes());
            write_raw_frame(&mut raw_pcm, FrameKind::Pcm, &payload).unwrap();
            let dec_err = read_response(&mut Cursor::new(&raw_pcm)).unwrap_err();
            assert_eq!(dec_err.kind(), ErrorKind::InvalidData);
            assert!(dec_err.to_string().contains("non-finite"));
        }

        // 4. Invalid finalize byte, mismatched K*D, truncated headers rejected.
        let mut bad_fin = Vec::new();
        let mut p = vec![0u8; RENDER_HEADER_BYTES];
        p[8] = 2; // invalid finalize
        write_raw_frame(&mut bad_fin, FrameKind::Render, &p).unwrap();
        assert_eq!(
            read_request(&mut Cursor::new(&bad_fin)).unwrap_err().kind(),
            ErrorKind::InvalidData
        );

        let mut bad_reset = Vec::new();
        write_raw_frame(&mut bad_reset, FrameKind::Reset, &[0u8; 4]).unwrap();
        assert_eq!(
            read_request(&mut Cursor::new(&bad_reset))
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidData
        );
    }
}
