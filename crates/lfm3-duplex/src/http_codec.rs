//! Zero-dependency neutral HTTP/1.1 head/request framing, response writing, RFC 4648 Base64,
//! and little-endian signed 16-bit PCM encoding helpers shared by `serve-p1a` and legacy `demo`.

use std::{
    collections::HashMap,
    io::{BufRead, BufReader, Read, Write},
};

use serde_json::Value;

use crate::error::{DuplexError, Result};

/// Maximum HTTP/1.1 request-line + header byte budget for `read_http_request`.
pub const MAX_HTTP_HEADER_BYTES: usize = 64 * 1024;
/// Maximum HTTP/1.1 request body byte budget for `read_http_request`.
pub const MAX_HTTP_BODY_BYTES: usize = 4 * 1024 * 1024;

/// Parsed HTTP/1.1 request line and lowercased headers (without consuming any body or upgraded
/// WebSocket frame bytes that follow `\r\n\r\n`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HttpHead {
    pub method: String,
    pub path: String,
    pub headers: HashMap<String, String>,
}

/// Parsed HTTP/1.1 request (head + exact `Content-Length` body).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HttpRequest {
    pub method: String,
    pub path: String,
    pub headers: HashMap<String, String>,
    pub body: Vec<u8>,
}

const B64_TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Standard RFC 4648 base64 encoder with `=` padding (zero external dependencies).
pub fn base64_encode(input: &[u8]) -> String {
    if input.is_empty() {
        return String::new();
    }
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = if chunk.len() > 1 {
            u32::from(chunk[1])
        } else {
            0
        };
        let b2 = if chunk.len() > 2 {
            u32::from(chunk[2])
        } else {
            0
        };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(B64_TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(B64_TABLE[((triple >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(B64_TABLE[((triple >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(B64_TABLE[(triple & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn b64_val(byte: u8) -> Option<u8> {
    match byte {
        b'A'..=b'Z' => Some(byte - b'A'),
        b'a'..=b'z' => Some(byte - b'a' + 26),
        b'0'..=b'9' => Some(byte - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

/// Standard RFC 4648 base64 decoder (ignores ASCII whitespace, rejects invalid bytes/lengths).
pub fn base64_decode(input: &str) -> Result<Vec<u8>> {
    let clean: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if clean.is_empty() {
        return Ok(Vec::new());
    }
    if !clean.len().is_multiple_of(4) {
        return Err(DuplexError::Protocol(format!(
            "invalid base64 length {} (must be a multiple of 4)",
            clean.len()
        )));
    }
    let mut out = Vec::with_capacity((clean.len() / 4) * 3);
    let (quads, _) = clean.as_chunks::<4>();
    for (idx, quad) in quads.iter().enumerate() {
        let is_last = (idx + 1) * 4 == clean.len();
        let pad = quad.iter().rev().take_while(|&&b| b == b'=').count();
        if pad > 2 || (pad > 0 && !is_last) {
            return Err(DuplexError::Protocol("invalid base64 padding".into()));
        }
        let a = b64_val(quad[0])
            .ok_or_else(|| DuplexError::Protocol("invalid base64 character".into()))?;
        let b = b64_val(quad[1])
            .ok_or_else(|| DuplexError::Protocol("invalid base64 character".into()))?;
        let c = if quad[2] == b'=' {
            0
        } else {
            b64_val(quad[2])
                .ok_or_else(|| DuplexError::Protocol("invalid base64 character".into()))?
        };
        let d = if quad[3] == b'=' {
            0
        } else {
            b64_val(quad[3])
                .ok_or_else(|| DuplexError::Protocol("invalid base64 character".into()))?
        };
        let triple =
            (u32::from(a) << 18) | (u32::from(b) << 12) | (u32::from(c) << 6) | u32::from(d);
        out.push(((triple >> 16) & 0xFF) as u8);
        if pad < 2 {
            out.push(((triple >> 8) & 0xFF) as u8);
        }
        if pad == 0 {
            out.push((triple & 0xFF) as u8);
        }
    }
    Ok(out)
}

/// Encodes `f32` PCM (`[-1.0, 1.0]`) as little-endian signed 16-bit PCM bytes.
pub fn pcm_f32_to_le_i16_bytes(samples: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(samples.len() * 2);
    for &sample in samples {
        let clamped = if sample.is_finite() {
            sample.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let q = (clamped * 32_767.0).round() as i16;
        bytes.extend_from_slice(&q.to_le_bytes());
    }
    bytes
}

/// Decodes little-endian signed 16-bit PCM bytes into normalized `f32` samples (`[-1.0, 1.0]`).
pub fn pcm_le_i16_bytes_to_f32(bytes: &[u8]) -> Result<Vec<f32>> {
    if !bytes.len().is_multiple_of(2) {
        return Err(DuplexError::Audio(format!(
            "binary PCM payload must have an even byte length, got {}",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    let (pairs, _) = bytes.as_chunks::<2>();
    for pair in pairs {
        out.push(f32::from(i16::from_le_bytes(*pair)) / 32_768.0);
    }
    Ok(out)
}

/// Quantizes mono `f32` PCM (`[-1.0, 1.0]`) into little-endian signed 16-bit PCM base64.
pub fn pcm_f32_to_i16_b64(samples: &[f32]) -> String {
    base64_encode(&pcm_f32_to_le_i16_bytes(samples))
}

/// Decodes little-endian signed 16-bit PCM base64 into normalized `f32` samples (`[-1.0, 1.0]`).
pub fn pcm_i16_b64_to_f32(b64: &str) -> Result<Vec<f32>> {
    let bytes = base64_decode(b64)?;
    pcm_le_i16_bytes_to_f32(&bytes)
}

fn read_bounded_line<R: BufRead>(reader: &mut R, max_bytes: usize) -> Result<Option<String>> {
    let mut raw = Vec::new();
    let mut limited = reader.take((max_bytes.saturating_add(1)) as u64);
    let n = limited
        .read_until(b'\n', &mut raw)
        .map_err(|e| DuplexError::Protocol(format!("HTTP read failed: {e}")))?;
    if n == 0 {
        return Ok(None);
    }
    if raw.len() > max_bytes {
        return Err(DuplexError::Protocol(format!(
            "HTTP headers exceed {max_bytes} byte cap"
        )));
    }
    let line = String::from_utf8(raw)
        .map_err(|e| DuplexError::Protocol(format!("non-UTF-8 HTTP headers: {e}")))?;
    Ok(Some(line))
}

/// Reads and parses an HTTP/1.1 request line and headers from `reader` up through the blank
/// `\r\n` terminator without consuming any bytes belonging to the request body or upgraded
/// WebSocket stream. Returns `Ok(None)` on clean EOF before any bytes arrive.
pub fn read_http_head<R: BufRead>(
    reader: &mut R,
    max_header_bytes: usize,
) -> Result<Option<HttpHead>> {
    let Some(request_line) = read_bounded_line(reader, max_header_bytes)? else {
        return Ok(None);
    };
    let mut total_bytes = request_line.len();
    let trimmed = request_line.trim_end_matches(['\r', '\n']);
    let mut parts = trimmed.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| DuplexError::Protocol("missing HTTP method".into()))?
        .to_string();
    let raw_target = parts
        .next()
        .ok_or_else(|| DuplexError::Protocol("missing HTTP path".into()))?;
    let path = raw_target
        .split('?')
        .next()
        .unwrap_or(raw_target)
        .to_string();

    let mut headers = HashMap::new();
    loop {
        let remaining = max_header_bytes.saturating_sub(total_bytes);
        let Some(line) = read_bounded_line(reader, remaining)? else {
            return Err(DuplexError::Protocol(
                "unexpected EOF while reading HTTP headers".into(),
            ));
        };
        total_bytes += line.len();
        if total_bytes > max_header_bytes {
            return Err(DuplexError::Protocol(format!(
                "HTTP headers exceed {max_header_bytes} byte cap"
            )));
        }
        let t = line.trim_end_matches(['\r', '\n']);
        if t.is_empty() {
            break;
        }
        if let Some((k, v)) = t.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    Ok(Some(HttpHead {
        method,
        path,
        headers,
    }))
}

/// Parses one complete HTTP/1.1 request (request line, headers, and exact `Content-Length` body).
/// Returns `Ok(None)` when the peer cleanly closes before sending any bytes.
pub fn read_http_request<R: Read>(reader: &mut R) -> Result<Option<HttpRequest>> {
    let mut buffered = BufReader::new(reader);
    let Some(head) = read_http_head(&mut buffered, MAX_HTTP_HEADER_BYTES)? else {
        return Ok(None);
    };

    let content_length: usize = match head.headers.get("content-length") {
        Some(v) => v
            .parse::<usize>()
            .map_err(|e| DuplexError::Protocol(format!("invalid Content-Length '{v}': {e}")))?,
        None => 0,
    };
    if content_length > MAX_HTTP_BODY_BYTES {
        return Err(DuplexError::Protocol(format!(
            "HTTP body length {content_length} exceeds {MAX_HTTP_BODY_BYTES} byte cap"
        )));
    }

    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        buffered
            .read_exact(&mut body)
            .map_err(|e| DuplexError::Protocol(format!("read HTTP body: {e}")))?;
    }

    Ok(Some(HttpRequest {
        method: head.method,
        path: head.path,
        headers: head.headers,
        body,
    }))
}

/// Writes an HTTP/1.1 response with `Content-Type`, `Content-Length`, `Cache-Control`, and
/// `Connection: close`.
pub fn write_http_response<W: Write>(
    writer: &mut W,
    status: u16,
    reason: &str,
    content_type: &str,
    cache_control: &str,
    body: &[u8],
) -> std::io::Result<()> {
    write!(
        writer,
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: {cache_control}\r\nConnection: close\r\n\r\n",
        body.len()
    )?;
    writer.write_all(body)?;
    writer.flush()
}

/// Writes a UTF-8 JSON HTTP/1.1 response with `Cache-Control: no-store`.
pub fn write_json_response<W: Write>(
    writer: &mut W,
    status: u16,
    reason: &str,
    payload: &Value,
) -> std::io::Result<()> {
    let bytes = serde_json::to_vec(payload).unwrap_or_else(|_| b"{}".to_vec());
    write_http_response(
        writer,
        status,
        reason,
        "application/json; charset=utf-8",
        "no-store",
        &bytes,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn base64_encode_decode_handles_rfc4648_vectors_whitespace_and_rejections() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"foob"), "Zm9vYg==");
        assert_eq!(base64_encode(b"fooba"), "Zm9vYmE=");
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");

        assert_eq!(base64_decode("Zm9v\r\n YmFy\t").unwrap(), b"foobar");
        assert!(base64_decode("abc").is_err());
        assert!(base64_decode("ab$d").is_err());
        assert!(base64_decode("Zg==Zg==").is_err());
        assert!(base64_decode("Z===").is_err());
    }

    #[test]
    fn pcm_i16_bytes_and_b64_roundtrip_and_clamp_non_finite() {
        let src = [-1.5_f32, -0.5, 0.0, f32::NAN, f32::NEG_INFINITY, 0.5, 1.5];
        let raw = pcm_f32_to_le_i16_bytes(&src);
        let dec = pcm_le_i16_bytes_to_f32(&raw).unwrap();
        let expected = [-1.0_f32, -0.5, 0.0, 0.0, 0.0, 0.5, 1.0];
        for (a, b) in dec.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 2e-4, "got {a} expected {b}");
        }

        let b64 = pcm_f32_to_i16_b64(&[-0.25, 0.75]);
        let dec_b64 = pcm_i16_b64_to_f32(&b64).unwrap();
        assert_eq!(dec_b64.len(), 2);
        assert!((dec_b64[0] + 0.25).abs() < 2e-4);
        assert!((dec_b64[1] - 0.75).abs() < 2e-4);

        assert!(pcm_le_i16_bytes_to_f32(&[1, 2, 3]).is_err());
        assert!(pcm_i16_b64_to_f32(&base64_encode(&[1, 2, 3])).is_err());
    }

    #[test]
    fn read_http_head_preserves_pipelined_ws_bytes_and_enforces_header_cap() {
        let mut wire = Vec::new();
        wire.extend_from_slice(
            b"GET /ws?token=abc HTTP/1.1\r\nHost: 127.0.0.1:8765\r\nUpgrade: WebSocket\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n",
        );
        wire.extend_from_slice(b"WS_TAIL_BYTES");

        let mut reader = BufReader::new(Cursor::new(wire));
        let head = read_http_head(&mut reader, 4096)
            .expect("read head")
            .expect("some head");
        assert_eq!(head.method, "GET");
        assert_eq!(head.path, "/ws");
        assert_eq!(
            head.headers.get("upgrade").map(String::as_str),
            Some("WebSocket")
        );
        assert_eq!(
            head.headers.get("sec-websocket-key").map(String::as_str),
            Some("dGhlIHNhbXBsZSBub25jZQ==")
        );

        let mut tail = Vec::new();
        reader.read_to_end(&mut tail).expect("read tail");
        assert_eq!(tail, b"WS_TAIL_BYTES");

        // Header cap rejects an oversized single line even without a newline terminator.
        let oversized = vec![b'A'; 2048];
        let mut over_reader = BufReader::new(Cursor::new(oversized));
        assert!(read_http_head(&mut over_reader, 128).is_err());

        // Mid-header EOF is rejected; clean empty EOF yields Ok(None).
        let mut truncated =
            BufReader::new(Cursor::new(b"GET / HTTP/1.1\r\nHost: x\r\n".as_slice()));
        assert!(read_http_head(&mut truncated, 4096).is_err());

        let mut empty = BufReader::new(Cursor::new(Vec::<u8>::new()));
        assert!(read_http_head(&mut empty, 4096).unwrap().is_none());
    }

    #[test]
    fn read_http_request_and_write_json_response_work_end_to_end() {
        let body = br#"{"ping":true}"#;
        let raw = format!(
            "POST /api/ping?x=1 HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n",
            body.len()
        );
        let mut wire = raw.into_bytes();
        wire.extend_from_slice(body);

        let mut cur = Cursor::new(wire);
        let req = read_http_request(&mut cur)
            .expect("parse req")
            .expect("some req");
        assert_eq!(req.method, "POST");
        assert_eq!(req.path, "/api/ping");
        assert_eq!(req.body, body);

        let mut out = Vec::new();
        write_json_response(&mut out, 200, "OK", &serde_json::json!({"ok": true})).unwrap();
        let rendered = String::from_utf8(out).unwrap();
        assert!(rendered.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(rendered.contains("Content-Type: application/json; charset=utf-8\r\n"));
        assert!(rendered.ends_with("\r\n\r\n{\"ok\":true}"));
    }
}
