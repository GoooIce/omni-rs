//! Zero-dependency HTTP/1.1 head parsing, response writing, RFC 4648 Base64 encoding,
//! and little-endian signed 16-bit PCM encoding helpers used by `serve-p1a`.

use std::collections::HashMap;

use serde_json::Value;
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncReadExt, AsyncWrite, AsyncWriteExt};

use crate::error::{DuplexError, Result};

/// Parsed HTTP/1.1 request line and lowercased headers (without consuming any body or upgraded
/// WebSocket frame bytes that follow `\r\n\r\n`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HttpHead {
    pub method: String,
    pub path: String,
    pub headers: HashMap<String, String>,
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

fn parse_request_line(request_line: &str) -> Result<(String, String)> {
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
    Ok((method, path))
}

async fn read_bounded_line_async<R: AsyncBufRead + Unpin>(
    reader: &mut R,
    max_bytes: usize,
) -> Result<Option<String>> {
    let mut raw = Vec::new();
    let mut limited = AsyncReadExt::take(reader, (max_bytes.saturating_add(1)) as u64);
    let n = limited
        .read_until(b'\n', &mut raw)
        .await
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

/// Reads and parses an HTTP/1.1 request line and headers from an async `reader` up through the
/// blank `\r\n` terminator without consuming any bytes belonging to the request body or upgraded
/// WebSocket stream. Returns `Ok(None)` on clean EOF before any bytes arrive.
pub async fn read_http_head_async<R: AsyncBufRead + Unpin>(
    reader: &mut R,
    max_header_bytes: usize,
) -> Result<Option<HttpHead>> {
    let Some(request_line) = read_bounded_line_async(reader, max_header_bytes).await? else {
        return Ok(None);
    };
    let mut total_bytes = request_line.len();
    let (method, path) = parse_request_line(&request_line)?;

    let mut headers = HashMap::new();
    loop {
        let remaining = max_header_bytes.saturating_sub(total_bytes);
        let Some(line) = read_bounded_line_async(reader, remaining).await? else {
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

/// Reads an optional HTTP/1.1 request body bounded by `max_body_bytes` according to the
/// `Content-Length` header. Returns an empty `Vec` when `Content-Length` is omitted or `0`.
pub async fn read_http_body_async<R: AsyncBufRead + Unpin>(
    reader: &mut R,
    headers: &HashMap<String, String>,
    max_body_bytes: usize,
) -> Result<Vec<u8>> {
    let Some(raw_len) = headers.get("content-length") else {
        return Ok(Vec::new());
    };
    let len: usize = raw_len.trim().parse().map_err(|_| {
        DuplexError::Protocol(format!("invalid Content-Length header: {raw_len:?}"))
    })?;
    if len > max_body_bytes {
        return Err(DuplexError::Protocol(format!(
            "HTTP body length {len} exceeds {max_body_bytes} byte cap"
        )));
    }
    if len == 0 {
        return Ok(Vec::new());
    }
    let mut buf = vec![0u8; len];
    reader
        .read_exact(&mut buf)
        .await
        .map_err(|e| DuplexError::Protocol(format!("HTTP body read failed: {e}")))?;
    Ok(buf)
}

fn format_http_header(
    status: u16,
    reason: &str,
    content_type: &str,
    cache_control: &str,
    content_len: usize,
) -> String {
    format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {content_len}\r\nCache-Control: {cache_control}\r\nConnection: close\r\n\r\n"
    )
}

/// Writes an HTTP/1.1 response with `Content-Type`, `Content-Length`, `Cache-Control`, and
/// `Connection: close` over a `tokio::io::AsyncWrite` stream.
pub async fn write_http_response_async<W: AsyncWrite + Unpin>(
    writer: &mut W,
    status: u16,
    reason: &str,
    content_type: &str,
    cache_control: &str,
    body: &[u8],
) -> std::io::Result<()> {
    let head = format_http_header(status, reason, content_type, cache_control, body.len());
    writer.write_all(head.as_bytes()).await?;
    writer.write_all(body).await?;
    writer.flush().await
}

/// Writes a UTF-8 JSON HTTP/1.1 response with `Cache-Control: no-store` over `tokio::io::AsyncWrite`.
pub async fn write_json_response_async<W: AsyncWrite + Unpin>(
    writer: &mut W,
    status: u16,
    reason: &str,
    payload: &Value,
) -> std::io::Result<()> {
    let bytes = serde_json::to_vec(payload).unwrap_or_else(|_| b"{}".to_vec());
    write_http_response_async(
        writer,
        status,
        reason,
        "application/json; charset=utf-8",
        "no-store",
        &bytes,
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn base64_encode_matches_rfc4648_vectors() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"foob"), "Zm9vYg==");
        assert_eq!(base64_encode(b"fooba"), "Zm9vYmE=");
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
    }

    #[test]
    fn pcm_i16_bytes_roundtrip_clamps_non_finite_and_rejects_odd_length() {
        let src = [-1.5_f32, -0.5, 0.0, f32::NAN, f32::NEG_INFINITY, 0.5, 1.5];
        let raw = pcm_f32_to_le_i16_bytes(&src);
        let dec = pcm_le_i16_bytes_to_f32(&raw).unwrap();
        let expected = [-1.0_f32, -0.5, 0.0, 0.0, 0.0, 0.5, 1.0];
        for (a, b) in dec.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 2e-4, "got {a} expected {b}");
        }
        assert!(pcm_le_i16_bytes_to_f32(&[1, 2, 3]).is_err());
    }

    #[tokio::test]
    async fn read_http_head_async_preserves_pipelined_ws_bytes_and_enforces_header_cap() {
        let mut wire = Vec::new();
        wire.extend_from_slice(
            b"GET /ws?token=abc HTTP/1.1\r\nHost: 127.0.0.1:8765\r\nUpgrade: WebSocket\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n",
        );
        wire.extend_from_slice(b"WS_TAIL_BYTES");

        let mut reader = tokio::io::BufReader::new(Cursor::new(wire));
        let head = read_http_head_async(&mut reader, 4096)
            .await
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
        reader.read_to_end(&mut tail).await.expect("read tail");
        assert_eq!(tail, b"WS_TAIL_BYTES");

        // Header cap rejects an oversized single line even without a newline terminator.
        let oversized = vec![b'A'; 2048];
        let mut over_reader = tokio::io::BufReader::new(Cursor::new(oversized));
        assert!(read_http_head_async(&mut over_reader, 128).await.is_err());

        // Mid-header EOF is rejected; clean empty EOF yields Ok(None).
        let mut truncated =
            tokio::io::BufReader::new(Cursor::new(b"GET / HTTP/1.1\r\nHost: x\r\n".as_slice()));
        assert!(read_http_head_async(&mut truncated, 4096).await.is_err());

        let mut empty = tokio::io::BufReader::new(Cursor::new(Vec::<u8>::new()));
        assert!(
            read_http_head_async(&mut empty, 4096)
                .await
                .unwrap()
                .is_none()
        );
    }

    #[tokio::test]
    async fn write_json_response_async_emits_expected_http_headers_and_body() {
        let mut out = Vec::new();
        write_json_response_async(&mut out, 200, "OK", &serde_json::json!({"ok": true}))
            .await
            .unwrap();
        let rendered = String::from_utf8(out).unwrap();
        assert!(rendered.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(rendered.contains("Content-Type: application/json; charset=utf-8\r\n"));
        assert!(rendered.contains("Cache-Control: no-store\r\n"));
        assert!(rendered.ends_with("\r\n\r\n{\"ok\":true}"));
    }

    #[tokio::test]
    async fn read_http_body_async_reads_exact_length_and_enforces_cap() {
        let payload = br#"{"path":"profile.json"}"#;
        let wire = format!(
            "POST /api/harness/reload HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
            payload.len(),
            std::str::from_utf8(payload).unwrap()
        );
        let mut reader = tokio::io::BufReader::new(Cursor::new(wire.into_bytes()));
        let head = read_http_head_async(&mut reader, 4096)
            .await
            .unwrap()
            .unwrap();
        let body = read_http_body_async(&mut reader, &head.headers, 1024)
            .await
            .unwrap();
        assert_eq!(body, payload);

        // Oversized Content-Length rejected cleanly.
        let mut big_headers = HashMap::new();
        big_headers.insert("content-length".into(), "4096".into());
        let mut empty = tokio::io::BufReader::new(Cursor::new(Vec::<u8>::new()));
        assert!(
            read_http_body_async(&mut empty, &big_headers, 128)
                .await
                .is_err()
        );

        // Missing Content-Length yields empty body.
        let empty_headers = HashMap::new();
        assert!(
            read_http_body_async(&mut empty, &empty_headers, 128)
                .await
                .unwrap()
                .is_empty()
        );
    }
}
