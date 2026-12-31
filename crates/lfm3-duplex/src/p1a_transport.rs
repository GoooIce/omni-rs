//! Crate-private HTTP/1.1 + RFC 6455 WebSocket transport codec and response builders for
//! `serve-p1a` (ADR-0021, zero external networking crates beyond workspace `tokio`).
//!
//! Encapsulates:
//! - Pure-Rust SHA-1 (`RFC 3174`) and `Sec-WebSocket-Accept` handshake computation (`RFC 6455`);
//! - Async `tokio` frame read/write codec with payload size bounds, fragmentation reassembly,
//!   and `WS_WRITE_TIMEOUT` enforcement;
//! - HTTP/1.1 request routing and response construction for `/`, `/index.html`, `/api/health`,
//!   `OPTIONS`, `GET /ws` upgrade validation, `400`/`404`/`426`/`503` error replies, and
//!   connection-takeover (`superseded`) close framing.

use std::{future::Future, time::Duration};

use serde_json::{Value, json};
use tokio::{
    io::{
        AsyncBufRead, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt,
        BufReader as TokioBufReader,
    },
    net::tcp::OwnedReadHalf,
    sync::mpsc as tokio_mpsc,
};

use crate::{
    http_codec::{
        base64_encode, pcm_f32_to_le_i16_bytes, read_http_body_async, read_http_head_async,
        write_http_response_async, write_json_response_async,
    },
    p1a_protocol::P1aServerMessage,
    p1a_server::P1aServerPush,
};

const P1A_UI_HTML: &str = include_str!("p1a_ui.html");
const WS_GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
pub(crate) const MAX_HTTP_HEADER_BYTES: usize = 32 * 1024;
pub(crate) const MAX_HTTP_BODY_BYTES: usize = 16 * 1024;
pub(crate) const MAX_WS_PAYLOAD_BYTES: usize = 256 * 1024;
pub(crate) const HTTP_TIMEOUT: Duration = Duration::from_secs(15);
pub(crate) const WS_WRITE_TIMEOUT: Duration = Duration::from_secs(15);
pub(crate) const WS_INBOUND_CHANNEL_CAP: usize = 64;

/// Pure-Rust SHA-1 (RFC 3174) used exclusively for the RFC 6455 `Sec-WebSocket-Accept` handshake.
pub(crate) fn sha1_digest(data: &[u8]) -> [u8; 20] {
    let mut h0: u32 = 0x6745_2301;
    let mut h1: u32 = 0xEFCD_AB89;
    let mut h2: u32 = 0x98BA_DCFE;
    let mut h3: u32 = 0x1032_5476;
    let mut h4: u32 = 0xC3D2_E1F0;

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity(data.len() + 72);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 80];
    let (blocks, _) = msg.as_chunks::<64>();
    for chunk in blocks {
        let (words, _) = chunk.as_chunks::<4>();
        for (i, word) in words.iter().enumerate() {
            w[i] = u32::from_be_bytes(*word);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let (mut a, mut b, mut c, mut d, mut e) = (h0, h1, h2, h3, h4);
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5A82_7999),
                20..=39 => (b ^ c ^ d, 0x6ED9_EBA1),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDC),
                _ => (b ^ c ^ d, 0xCA62_C1D6),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }
        h0 = h0.wrapping_add(a);
        h1 = h1.wrapping_add(b);
        h2 = h2.wrapping_add(c);
        h3 = h3.wrapping_add(d);
        h4 = h4.wrapping_add(e);
    }

    let mut out = [0u8; 20];
    out[0..4].copy_from_slice(&h0.to_be_bytes());
    out[4..8].copy_from_slice(&h1.to_be_bytes());
    out[8..12].copy_from_slice(&h2.to_be_bytes());
    out[12..16].copy_from_slice(&h3.to_be_bytes());
    out[16..20].copy_from_slice(&h4.to_be_bytes());
    out
}

/// Computes the RFC 6455 `Sec-WebSocket-Accept` header value from a client `Sec-WebSocket-Key`.
pub(crate) fn ws_accept_key(client_key: &str) -> String {
    let mut combined = String::with_capacity(client_key.len() + WS_GUID.len());
    combined.push_str(client_key.trim());
    combined.push_str(WS_GUID);
    let digest = sha1_digest(combined.as_bytes());
    base64_encode(&digest)
}

/// Builds the exact HTTP/1.1 `101 Switching Protocols` response for an RFC 6455 upgrade.
pub(crate) fn build_ws_handshake_response(client_key: &str) -> String {
    let accept = ws_accept_key(client_key);
    format!(
        "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n"
    )
}

/// Writes the RFC 6455 `101 Switching Protocols` upgrade response under [`WS_WRITE_TIMEOUT`].
pub(crate) async fn write_ws_handshake_async<W: AsyncWrite + Unpin>(
    writer: &mut W,
    client_key: &str,
) -> std::io::Result<()> {
    let handshake = build_ws_handshake_response(client_key);
    write_ws_with_timeout(async {
        writer.write_all(handshake.as_bytes()).await?;
        writer.flush().await
    })
    .await
}

/// Decoded RFC 6455 WebSocket message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum WsMessage {
    Text(String),
    Binary(Vec<u8>),
    Ping(Vec<u8>),
    Pong(Vec<u8>),
    Close,
}

async fn read_single_ws_frame_async<R: AsyncRead + Unpin>(
    reader: &mut R,
) -> std::io::Result<Option<(bool, u8, Vec<u8>)>> {
    let mut hdr = [0u8; 2];
    match reader.read_exact(&mut hdr).await {
        Ok(_) => {}
        Err(e)
            if matches!(
                e.kind(),
                std::io::ErrorKind::UnexpectedEof
                    | std::io::ErrorKind::ConnectionReset
                    | std::io::ErrorKind::BrokenPipe
            ) =>
        {
            return Ok(None);
        }
        Err(e) => return Err(e),
    }

    let fin = (hdr[0] & 0x80) != 0;
    let opcode = hdr[0] & 0x0F;
    let masked = (hdr[1] & 0x80) != 0;
    let len7 = hdr[1] & 0x7F;
    let payload_len: usize = match len7 {
        0..=125 => usize::from(len7),
        126 => {
            let mut ext = [0u8; 2];
            reader.read_exact(&mut ext).await?;
            usize::from(u16::from_be_bytes(ext))
        }
        127 => {
            let mut ext = [0u8; 8];
            reader.read_exact(&mut ext).await?;
            let raw = u64::from_be_bytes(ext);
            usize::try_from(raw).map_err(|_| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, "ws frame length overflow")
            })?
        }
        _ => unreachable!(),
    };
    if payload_len > MAX_WS_PAYLOAD_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("ws payload {payload_len} exceeds cap {MAX_WS_PAYLOAD_BYTES}"),
        ));
    }

    let mask_key = if masked {
        let mut mk = [0u8; 4];
        reader.read_exact(&mut mk).await?;
        Some(mk)
    } else {
        None
    };

    let mut payload = vec![0u8; payload_len];
    if payload_len > 0 {
        reader.read_exact(&mut payload).await?;
    }
    if let Some(mk) = mask_key {
        for (i, b) in payload.iter_mut().enumerate() {
            *b ^= mk[i & 3];
        }
    }
    Ok(Some((fin, opcode, payload)))
}

/// Reads one complete RFC 6455 WebSocket message (reassembling fragmented text/binary frames)
/// from `tokio::io::AsyncRead`.
pub(crate) async fn read_ws_message_async<R: AsyncRead + Unpin>(
    reader: &mut R,
) -> std::io::Result<Option<WsMessage>> {
    let mut frag_opcode: Option<u8> = None;
    let mut frag_buf: Vec<u8> = Vec::new();

    loop {
        let Some((fin, opcode, payload)) = read_single_ws_frame_async(reader).await? else {
            return Ok(None);
        };
        match opcode {
            0x8 => return Ok(Some(WsMessage::Close)),
            0x9 => return Ok(Some(WsMessage::Ping(payload))),
            0xA => return Ok(Some(WsMessage::Pong(payload))),
            0x1 | 0x2 => {
                if fin {
                    return match opcode {
                        0x1 => {
                            let s = String::from_utf8(payload).map_err(|e| {
                                std::io::Error::new(std::io::ErrorKind::InvalidData, e)
                            })?;
                            Ok(Some(WsMessage::Text(s)))
                        }
                        _ => Ok(Some(WsMessage::Binary(payload))),
                    };
                }
                frag_opcode = Some(opcode);
                frag_buf = payload;
            }
            0x0 => {
                let Some(orig_op) = frag_opcode else {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "unexpected continuation frame",
                    ));
                };
                if frag_buf.len() + payload.len() > MAX_WS_PAYLOAD_BYTES {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "fragmented ws message exceeds cap",
                    ));
                }
                frag_buf.extend_from_slice(&payload);
                if fin {
                    return match orig_op {
                        0x1 => {
                            let s = String::from_utf8(frag_buf).map_err(|e| {
                                std::io::Error::new(std::io::ErrorKind::InvalidData, e)
                            })?;
                            Ok(Some(WsMessage::Text(s)))
                        }
                        _ => Ok(Some(WsMessage::Binary(frag_buf))),
                    };
                }
            }
            other => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("unsupported ws opcode 0x{other:x}"),
                ));
            }
        }
    }
}

/// Writes an unmasked server-to-client RFC 6455 frame over `tokio::io::AsyncWrite`.
pub(crate) async fn write_ws_frame_async<W: AsyncWrite + Unpin>(
    writer: &mut W,
    opcode: u8,
    payload: &[u8],
) -> std::io::Result<()> {
    let mut header = [0u8; 10];
    header[0] = 0x80 | (opcode & 0x0F);
    let len = payload.len();
    let hdr_len = if len <= 125 {
        header[1] = len as u8;
        2
    } else if len <= u16::MAX as usize {
        header[1] = 126;
        header[2..4].copy_from_slice(&(len as u16).to_be_bytes());
        4
    } else {
        header[1] = 127;
        header[2..10].copy_from_slice(&(len as u64).to_be_bytes());
        10
    };
    writer.write_all(&header[..hdr_len]).await?;
    if !payload.is_empty() {
        writer.write_all(payload).await?;
    }
    writer.flush().await
}

pub(crate) async fn write_ws_text_async<W: AsyncWrite + Unpin>(
    writer: &mut W,
    text: &str,
) -> std::io::Result<()> {
    write_ws_frame_async(writer, 0x1, text.as_bytes()).await
}

pub(crate) async fn write_ws_binary_async<W: AsyncWrite + Unpin>(
    writer: &mut W,
    data: &[u8],
) -> std::io::Result<()> {
    write_ws_frame_async(writer, 0x2, data).await
}

pub(crate) async fn write_ws_pong_async<W: AsyncWrite + Unpin>(
    writer: &mut W,
    payload: &[u8],
) -> std::io::Result<()> {
    write_ws_frame_async(writer, 0xA, payload).await
}

pub(crate) async fn write_ws_close_async<W: AsyncWrite + Unpin>(
    writer: &mut W,
) -> std::io::Result<()> {
    write_ws_frame_async(writer, 0x8, &1000u16.to_be_bytes()).await
}

pub(crate) async fn write_ws_with_timeout<F>(fut: F) -> std::io::Result<()>
where
    F: Future<Output = std::io::Result<()>>,
{
    tokio::time::timeout(WS_WRITE_TIMEOUT, fut)
        .await
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::TimedOut, "ws write timed out"))?
}

pub(crate) async fn write_ws_server_msg_async<W: AsyncWrite + Unpin>(
    writer: &mut W,
    msg: &P1aServerMessage,
) -> std::io::Result<()> {
    let text = msg
        .to_json_string()
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    write_ws_with_timeout(write_ws_text_async(writer, &text)).await
}

pub(crate) fn pcm_i16_to_le_bytes(samples: &[i16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

pub(crate) async fn write_chunk_audio_async<W: AsyncWrite + Unpin>(
    writer: &mut W,
    pcm_24k: Option<&[f32]>,
) -> std::io::Result<()> {
    if let Some(samples) = pcm_24k
        && !samples.is_empty()
    {
        let raw = pcm_f32_to_le_i16_bytes(samples);
        write_ws_with_timeout(write_ws_binary_async(writer, &raw)).await?;
    }
    Ok(())
}

#[allow(dead_code)]
pub(crate) async fn write_server_push_async<W: AsyncWrite + Unpin>(
    writer: &mut W,
    push: &P1aServerPush,
) -> std::io::Result<()> {
    match push {
        P1aServerPush::Message(msg) => write_ws_server_msg_async(writer, msg).await,
        P1aServerPush::AudioPcm24k(pcm_24k) => {
            write_chunk_audio_async(writer, Some(pcm_24k.as_slice())).await
        }
        P1aServerPush::AudioPcm24kI16(pcm_i16) => {
            if pcm_i16.is_empty() {
                return Ok(());
            }
            let raw = pcm_i16_to_le_bytes(pcm_i16);
            write_ws_with_timeout(write_ws_binary_async(writer, &raw)).await
        }
    }
}

/// Sends the standard `superseded` control frame followed by a normal WebSocket close frame.
pub(crate) async fn send_superseded_and_close_async<W: AsyncWrite + Unpin>(writer: &mut W) {
    let notice = P1aServerMessage::superseded(
        "A newer WebSocket session took ownership of the live P1a engine.",
    );
    let _ = write_ws_server_msg_async(writer, &notice).await;
    let _ = write_ws_with_timeout(write_ws_close_async(writer)).await;
}

/// Spawns a cancellation-safe WS frame reader task feeding a bounded channel so `tokio::select!`
/// never drops a partially read RFC 6455 frame when a push event or supersede fires.
pub(crate) fn spawn_ws_reader_task_generic<R>(
    mut reader: R,
) -> (
    tokio_mpsc::Receiver<std::io::Result<Option<WsMessage>>>,
    tokio::task::JoinHandle<()>,
)
where
    R: AsyncRead + Unpin + Send + 'static,
{
    let (ws_in_tx, ws_in_rx) =
        tokio_mpsc::channel::<std::io::Result<Option<WsMessage>>>(WS_INBOUND_CHANNEL_CAP);
    let reader_task = tokio::spawn(async move {
        loop {
            let res = read_ws_message_async(&mut reader).await;
            let stop = matches!(res, Ok(None) | Ok(Some(WsMessage::Close)) | Err(_));
            if ws_in_tx.send(res).await.is_err() || stop {
                break;
            }
        }
    });
    (ws_in_rx, reader_task)
}

#[allow(dead_code)]
pub(crate) fn spawn_ws_reader_task(
    reader: TokioBufReader<OwnedReadHalf>,
) -> (
    tokio_mpsc::Receiver<std::io::Result<Option<WsMessage>>>,
    tokio::task::JoinHandle<()>,
) {
    spawn_ws_reader_task_generic(reader)
}

/// Writes the HTTP `503 Service Unavailable` JSON payload when the connection cap is reached.
pub(crate) async fn write_service_unavailable_async<W: AsyncWrite + Unpin>(writer: &mut W) {
    let _ = tokio::time::timeout(
        HTTP_TIMEOUT,
        write_json_response_async(
            writer,
            503,
            "Service Unavailable",
            &json!({ "ok": false, "error": "too many concurrent connections" }),
        ),
    )
    .await;
}

/// Structured JSON HTTP reply returned by async control endpoints such as `POST /api/harness/reload`.
pub(crate) struct HttpJsonReply {
    pub(crate) status: u16,
    pub(crate) reason: &'static str,
    pub(crate) payload: Value,
}

/// Handles one incoming HTTP/1.1 connection: serves `/`, `/index.html`, `/api/health`,
/// `POST /api/harness/reload`, `OPTIONS`, and error responses (`400`, `404`, `405`, `426`)
/// directly under [`HTTP_TIMEOUT`], or returns `Some(client_ws_key)` when the request is a
/// valid RFC 6455 `GET /ws` upgrade.
pub(crate) async fn serve_http_or_validate_ws_upgrade_with_reload<R, W, F, RF, RFut>(
    reader: &mut R,
    writer: &mut W,
    build_health: F,
    on_harness_reload: RF,
) -> Option<String>
where
    R: AsyncBufRead + Unpin,
    W: AsyncWrite + Unpin,
    F: FnOnce() -> Value,
    RF: FnOnce(Vec<u8>) -> RFut,
    RFut: Future<Output = HttpJsonReply>,
{
    let req = match tokio::time::timeout(
        HTTP_TIMEOUT,
        read_http_head_async(reader, MAX_HTTP_HEADER_BYTES),
    )
    .await
    {
        Ok(Ok(Some(req))) => req,
        Ok(Ok(None)) | Err(_) => return None,
        Ok(Err(err)) => {
            let _ = tokio::time::timeout(
                HTTP_TIMEOUT,
                write_json_response_async(
                    writer,
                    400,
                    "Bad Request",
                    &json!({ "ok": false, "error": err.to_string() }),
                ),
            )
            .await;
            return None;
        }
    };

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/") | ("GET", "/index.html") => {
            let _ = tokio::time::timeout(
                HTTP_TIMEOUT,
                write_http_response_async(
                    writer,
                    200,
                    "OK",
                    "text/html; charset=utf-8",
                    "no-cache",
                    P1A_UI_HTML.as_bytes(),
                ),
            )
            .await;
            None
        }
        ("GET", "/api/health") => {
            let payload = build_health();
            let _ = tokio::time::timeout(
                HTTP_TIMEOUT,
                write_json_response_async(writer, 200, "OK", &payload),
            )
            .await;
            None
        }
        ("POST", "/api/harness/reload") => {
            let body = match tokio::time::timeout(
                HTTP_TIMEOUT,
                read_http_body_async(reader, &req.headers, MAX_HTTP_BODY_BYTES),
            )
            .await
            {
                Ok(Ok(bytes)) => bytes,
                Ok(Err(err)) => {
                    let _ = tokio::time::timeout(
                        HTTP_TIMEOUT,
                        write_json_response_async(
                            writer,
                            400,
                            "Bad Request",
                            &json!({ "ok": false, "status": "failed", "error": err.to_string() }),
                        ),
                    )
                    .await;
                    return None;
                }
                Err(_) => return None,
            };
            let reply = on_harness_reload(body).await;
            let _ = tokio::time::timeout(
                HTTP_TIMEOUT,
                write_json_response_async(writer, reply.status, reply.reason, &reply.payload),
            )
            .await;
            None
        }
        (_, "/api/harness/reload") if req.method != "OPTIONS" => {
            let _ = tokio::time::timeout(
                HTTP_TIMEOUT,
                write_json_response_async(
                    writer,
                    405,
                    "Method Not Allowed",
                    &json!({ "ok": false, "error": "use POST /api/harness/reload" }),
                ),
            )
            .await;
            None
        }
        ("GET", "/ws") => {
            let is_ws = req
                .headers
                .get("upgrade")
                .map(|v| v.eq_ignore_ascii_case("websocket"))
                .unwrap_or(false);
            let Some(ws_key) = req.headers.get("sec-websocket-key").cloned() else {
                let _ = tokio::time::timeout(
                    HTTP_TIMEOUT,
                    write_json_response_async(
                        writer,
                        400,
                        "Bad Request",
                        &json!({ "ok": false, "error": "missing Sec-WebSocket-Key header" }),
                    ),
                )
                .await;
                return None;
            };
            if !is_ws {
                let _ = tokio::time::timeout(
                    HTTP_TIMEOUT,
                    write_json_response_async(
                        writer,
                        426,
                        "Upgrade Required",
                        &json!({ "ok": false, "error": "expected Upgrade: websocket" }),
                    ),
                )
                .await;
                return None;
            }
            Some(ws_key)
        }
        ("OPTIONS", _) => {
            let _ = tokio::time::timeout(
                HTTP_TIMEOUT,
                write_http_response_async(writer, 204, "No Content", "text/plain", "no-store", b""),
            )
            .await;
            None
        }
        _ => {
            let _ = tokio::time::timeout(
                HTTP_TIMEOUT,
                write_json_response_async(
                    writer,
                    404,
                    "Not Found",
                    &json!({ "ok": false, "error": format!("route not found: {} {}", req.method, req.path) }),
                ),
            )
            .await;
            None
        }
    }
}

#[cfg(test)]
pub(crate) async fn serve_http_or_validate_ws_upgrade<R, W, F>(
    reader: &mut R,
    writer: &mut W,
    build_health: F,
) -> Option<String>
where
    R: AsyncBufRead + Unpin,
    W: AsyncWrite + Unpin,
    F: FnOnce() -> Value,
{
    serve_http_or_validate_ws_upgrade_with_reload(reader, writer, build_health, |_| async {
        HttpJsonReply {
            status: 501,
            reason: "Not Implemented",
            payload: json!({ "ok": false, "error": "reload handler not configured" }),
        }
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn handshake_response_matches_rfc6455_wire_format() {
        let rendered = build_ws_handshake_response("dGhlIHNhbXBsZSBub25jZQ==");
        assert_eq!(
            rendered,
            "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=\r\n\r\n"
        );
    }

    #[tokio::test]
    async fn http_dispatch_serves_ui_health_options_errors_and_ws_upgrade() {
        // 1. Static UI HTML
        let mut reader =
            TokioBufReader::new(Cursor::new(b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n"));
        let mut out = Vec::new();
        assert!(
            serve_http_or_validate_ws_upgrade(&mut reader, &mut out, || json!({"ok": true}))
                .await
                .is_none()
        );
        let ui_resp = String::from_utf8(out).unwrap();
        assert!(ui_resp.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(ui_resp.contains("Content-Type: text/html; charset=utf-8\r\n"));
        assert!(ui_resp.contains("Cache-Control: no-cache\r\n"));

        // 2. /api/health
        let mut reader = TokioBufReader::new(Cursor::new(
            b"GET /api/health HTTP/1.1\r\nHost: localhost\r\n\r\n",
        ));
        let mut out = Vec::new();
        assert!(
            serve_http_or_validate_ws_upgrade(&mut reader, &mut out, || {
                json!({"ok": true, "protocol": "p1a_continuous"})
            })
            .await
            .is_none()
        );
        let health_resp = String::from_utf8(out).unwrap();
        assert!(health_resp.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(health_resp.contains("\"protocol\":\"p1a_continuous\""));

        // 3. Missing Sec-WebSocket-Key -> 400
        let mut reader = TokioBufReader::new(Cursor::new(
            b"GET /ws HTTP/1.1\r\nUpgrade: websocket\r\n\r\n",
        ));
        let mut out = Vec::new();
        assert!(
            serve_http_or_validate_ws_upgrade(&mut reader, &mut out, || json!({}))
                .await
                .is_none()
        );
        let resp400 = String::from_utf8(out).unwrap();
        assert!(resp400.starts_with("HTTP/1.1 400 Bad Request\r\n"));
        assert!(resp400.contains("missing Sec-WebSocket-Key header"));

        // 4. Missing Upgrade: websocket -> 426
        let mut reader = TokioBufReader::new(Cursor::new(
            b"GET /ws HTTP/1.1\r\nSec-WebSocket-Key: abc==\r\n\r\n",
        ));
        let mut out = Vec::new();
        assert!(
            serve_http_or_validate_ws_upgrade(&mut reader, &mut out, || json!({}))
                .await
                .is_none()
        );
        let resp426 = String::from_utf8(out).unwrap();
        assert!(resp426.starts_with("HTTP/1.1 426 Upgrade Required\r\n"));

        // 5. Valid WS upgrade -> returns key
        let mut reader = TokioBufReader::new(Cursor::new(
            b"GET /ws HTTP/1.1\r\nUpgrade: WebSocket\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n",
        ));
        let mut out = Vec::new();
        let key = serve_http_or_validate_ws_upgrade(&mut reader, &mut out, || json!({})).await;
        assert_eq!(key.as_deref(), Some("dGhlIHNhbXBsZSBub25jZQ=="));
        assert!(out.is_empty());

        // 6. OPTIONS -> 204 and unknown -> 404
        let mut reader = TokioBufReader::new(Cursor::new(b"OPTIONS /api/health HTTP/1.1\r\n\r\n"));
        let mut out = Vec::new();
        assert!(
            serve_http_or_validate_ws_upgrade(&mut reader, &mut out, || json!({}))
                .await
                .is_none()
        );
        assert!(
            String::from_utf8(out)
                .unwrap()
                .starts_with("HTTP/1.1 204 No Content\r\n")
        );

        let mut reader = TokioBufReader::new(Cursor::new(b"GET /nope HTTP/1.1\r\n\r\n"));
        let mut out = Vec::new();
        assert!(
            serve_http_or_validate_ws_upgrade(&mut reader, &mut out, || json!({}))
                .await
                .is_none()
        );
        assert!(
            String::from_utf8(out)
                .unwrap()
                .starts_with("HTTP/1.1 404 Not Found\r\n")
        );
    }

    #[tokio::test]
    async fn superseded_helper_emits_typed_superseded_and_close_frames() {
        let mut wire = Vec::new();
        send_superseded_and_close_async(&mut wire).await;
        let mut cur = Cursor::new(wire);
        let Some(WsMessage::Text(text)) = read_ws_message_async(&mut cur).await.unwrap() else {
            panic!("expected text superseded message");
        };
        let parsed: P1aServerMessage = serde_json::from_str(&text).unwrap();
        assert!(matches!(parsed, P1aServerMessage::Superseded { .. }));
        assert_eq!(
            read_ws_message_async(&mut cur).await.unwrap(),
            Some(WsMessage::Close)
        );
    }
}
