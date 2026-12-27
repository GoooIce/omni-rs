#!/usr/bin/env python3
"""Reactive dynamic user simulator connecting to native Rust/Metal `lfm3-duplex serve-p1a` via WebSocket.

Covers 6 adversarial scenario families (using 20 disjoint MiniMax voices + 6 noise floors +
optional disjoint devnas human clips), including truly reactive `dynamic_barge_in` that reads
the assistant's live partial text/audio over WebSocket before generating and injecting a
contextual mid-turn interruption.

Also generates per-round Rotating Unseen Canary datasets (strictly disjoint from locked blind
benchmarks E01-E10/H01-H03/TTS01-05 AND disjoint from the round's training synthesis) formatted
for native Rust/Metal `lfm3-duplex eval-p1a`.
"""

from __future__ import annotations

import atexit
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import random
import socket
import struct
import subprocess
import sys
import time
import urllib.request
import wave
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
EXP_DUPLEX_DIR = REPO_ROOT / "experiments" / "lfm3_duplex"
RSI_DIR = Path(__file__).resolve().parent
for _p in (str(EXP_DUPLEX_DIR), str(RSI_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from magpie_client import MagpieChatClient, MagpieTtsClient, trim_silence_f32
from rsi_ledger import (
    ASSISTANT_VOICE,
    RELEASE_BINARY,
    RSI_USER_VOICES,
    VAL_USER_VOICES,
    assert_zero_leakage,
    normalize_text,
)

WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
IN_SR = 16_000
OUT_SR = 24_000
IN_CHUNK_SAMPLES = 2560  # 160 ms @ 16 kHz
OUT_CHUNK_SAMPLES = 3840  # 160 ms @ 24 kHz

NOISE_FLOOR_LEVELS_DB: Tuple[Optional[float], ...] = (None, -68.0, -62.0, -58.0, -52.0, -46.0)
SPEED_POOL: Tuple[float, ...] = (0.92, 1.0, 1.08)
PITCH_POOL: Tuple[int, ...] = (-1, 0, 1)

SCENARIO_FAMILIES: Tuple[str, ...] = (
    "multi_constraint_qa",
    "dynamic_barge_in",
    "hesitation_false_pause",
    "side_talk_readdress",
    "long_narrative_bc",
    "hard_noise_idle",
)

_ACTIVE_SERVER_PROCS: List[subprocess.Popen] = []


def _cleanup_all_server_procs() -> None:
    for proc in list(_ACTIVE_SERVER_PROCS):
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=3)
        except Exception:
            pass
    _ACTIVE_SERVER_PROCS.clear()


atexit.register(_cleanup_all_server_procs)


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def write_pcm_f32_wav(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    i16 = np.round(clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(i16.tobytes())


def pcm_f32_to_i16_bytes(samples: np.ndarray) -> bytes:
    clipped = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    return np.round(clipped * 32767.0).astype("<i2").tobytes()


def add_room_noise_f32(
    samples: np.ndarray,
    noise_db: Optional[float],
    rng: np.random.Generator,
) -> np.ndarray:
    if noise_db is None:
        return samples.astype(np.float32, copy=True)
    # Pink-ish indoor room floor via simple 1-pole low-pass on Gaussian noise
    white = rng.standard_normal(samples.shape[0]).astype(np.float32)
    pink = np.empty_like(white)
    acc = 0.0
    for i in range(white.shape[0]):
        acc = 0.85 * acc + 0.15 * float(white[i])
        pink[i] = acc
    rms = float(np.sqrt(np.mean(pink ** 2) + 1e-12))
    target_rms = 10.0 ** (float(noise_db) / 20.0)
    scaled = pink * (target_rms / rms)
    return np.clip(samples.astype(np.float32) + scaled, -0.99, 0.99)


def apply_off_axis_filter(samples: np.ndarray, atten_db: float = -4.0) -> np.ndarray:
    """Apply off-axis -4 dB attenuation + mild low-pass to simulate side-talk away from mic."""
    gain = 10.0 ** (atten_db / 20.0)
    x = samples.astype(np.float32) * gain
    if x.size < 4:
        return x
    # Simple 3-tap low-pass kernel [0.25, 0.5, 0.25]
    y = np.empty_like(x)
    y[0] = x[0]
    y[-1] = x[-1]
    y[1:-1] = 0.25 * x[:-2] + 0.50 * x[1:-1] + 0.25 * x[2:]
    return y


def synth_transient_cough_or_rustle(duration_s: float, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Synthesize non-speech indoor transients (cough burst / desk tap / paper rustle) for hard_noise_idle."""
    n = int(round(duration_s * sr))
    out = np.zeros(n, dtype=np.float32)
    # 2-3 short non-harmonic bursts
    for _ in range(int(rng.integers(2, 4))):
        pos = int(rng.integers(int(0.4 * sr), max(int(0.5 * sr), n - int(0.5 * sr))))
        burst_len = int(rng.integers(int(0.08 * sr), int(0.24 * sr)))
        end = min(n, pos + burst_len)
        L = end - pos
        if L <= 10:
            continue
        env = np.hanning(L).astype(np.float32)
        noise = rng.standard_normal(L).astype(np.float32)
        # Band-limit slightly via moving diff/sum
        for _k in range(2):
            noise = np.convolve(noise, np.array([0.25, 0.5, 0.25], dtype=np.float32), mode="same")
        amp = float(rng.uniform(0.03, 0.11))
        out[pos:end] += noise * env * amp
    return np.clip(out, -0.95, 0.95)


class StdlibWsClient:
    """Minimal stdlib-only RFC 6455 client for local `lfm3-duplex serve-p1a` `/ws`."""

    def __init__(self, host: str, port: int, path: str = "/ws", timeout: float = 45.0) -> None:
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.settimeout(timeout)
        self.buf = bytearray()
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(req.encode("ascii"))
        while b"\r\n\r\n" not in self.buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise RuntimeError("EOF during WebSocket handshake")
            self.buf.extend(chunk)
        idx = self.buf.index(b"\r\n\r\n")
        head = bytes(self.buf[:idx]).decode("utf-8", errors="replace")
        del self.buf[: idx + 4]
        if "101 Switching Protocols" not in head:
            raise RuntimeError(f"WebSocket upgrade rejected:\n{head}")
        expected = base64.b64encode(
            hashlib.sha1((key + WS_GUID).encode("ascii")).digest()
        ).decode("ascii")
        if expected not in head:
            raise RuntimeError("Sec-WebSocket-Accept mismatch")

    def _read_exact(self, n: int) -> bytes:
        while len(self.buf) < n:
            chunk = self.sock.recv(max(4096, n - len(self.buf)))
            if not chunk:
                raise EOFError("WebSocket closed")
            self.buf.extend(chunk)
        out = bytes(self.buf[:n])
        del self.buf[:n]
        return out

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        mask = os.urandom(4)
        hdr = bytearray([0x80 | (opcode & 0x0F)])
        ln = len(payload)
        if ln <= 125:
            hdr.append(0x80 | ln)
        elif ln <= 65535:
            hdr.append(0x80 | 126)
            hdr.extend(struct.pack("!H", ln))
        else:
            hdr.append(0x80 | 127)
            hdr.extend(struct.pack("!Q", ln))
        hdr.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        self.sock.sendall(bytes(hdr) + masked)

    def send_text(self, text: str) -> None:
        self._send_frame(0x1, text.encode("utf-8"))

    def send_binary(self, data: bytes) -> None:
        self._send_frame(0x2, data)

    def recv(self) -> Tuple[str, Any]:
        while True:
            b0, b1 = self._read_exact(2)
            opcode = b0 & 0x0F
            masked = (b1 & 0x80) != 0
            ln = b1 & 0x7F
            if ln == 126:
                ln = struct.unpack("!H", self._read_exact(2))[0]
            elif ln == 127:
                ln = struct.unpack("!Q", self._read_exact(8))[0]
            mask = self._read_exact(4) if masked else None
            payload = self._read_exact(ln) if ln > 0 else b""
            if mask is not None:
                payload = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
            if opcode == 0x1:
                return ("text", payload.decode("utf-8"))
            if opcode == 0x2:
                return ("binary", payload)
            if opcode == 0x9:
                self._send_frame(0xA, payload)
                continue
            if opcode == 0x8:
                return ("close", payload)

    def reset(self, seed: int = 20261225, audio_temperature: float = 0.4) -> Dict[str, Any]:
        self.send_text(json.dumps({"type": "reset", "seed": seed, "audio_temperature": audio_temperature}))
        kind, payload = self.recv()
        if kind != "text":
            raise AssertionError(f"Expected reset_ok, got {kind}")
        msg = json.loads(payload)
        if msg.get("type") != "reset_ok":
            raise AssertionError(f"WS reset failed: {msg}")
        return msg

    def close(self) -> None:
        try:
            self._send_frame(0x8, struct.pack("!H", 1000))
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass


class ServeP1aServer:
    """Context manager that launches `./target/release/lfm3-duplex serve-p1a` and guarantees clean teardown."""

    def __init__(
        self,
        model_dir: Path,
        gates_path: Path,
        *,
        binary: Path = RELEASE_BINARY,
        precision: str = "f16",
        audio_temperature: float = 0.4,
        audio_rep_penalty: float = 1.2,
        audio_rep_window: int = 64,
        text_repetition_penalty: float = 1.1,
        speak_mode: str = "interleaved",
        first_clause_max_chars: int = 16,
        clause_max_chars: int = 24,
        seed: int = 20261225,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.gates_path = Path(gates_path)
        self.binary = Path(binary)
        self.precision = precision
        self.audio_temperature = audio_temperature
        self.audio_rep_penalty = float(audio_rep_penalty)
        self.audio_rep_window = int(audio_rep_window)
        self.text_repetition_penalty = float(text_repetition_penalty)
        self.speak_mode = str(speak_mode)
        self.first_clause_max_chars = int(first_clause_max_chars)
        self.clause_max_chars = int(clause_max_chars)
        self.seed = seed
        self.port = find_free_port()
        self.proc: Optional[subprocess.Popen] = None
        self.ready_line: str = ""

    def __enter__(self) -> "ServeP1aServer":
        cmd = [
            str(self.binary),
            "serve-p1a",
            "--model", str(self.model_dir),
            "--gates", str(self.gates_path),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "--precision", self.precision,
            "--audio-temperature", str(self.audio_temperature),
            "--audio-rep-penalty", str(self.audio_rep_penalty),
            "--audio-rep-window", str(self.audio_rep_window),
            "--text-rep-penalty", str(self.text_repetition_penalty),
            "--speak-mode", self.speak_mode,
            "--first-clause-max-chars", str(self.first_clause_max_chars),
            "--clause-max-chars", str(self.clause_max_chars),
            "--seed", str(self.seed),
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        _ACTIVE_SERVER_PROCS.append(self.proc)
        deadline = time.monotonic() + 150.0
        try:
            while time.monotonic() < deadline:
                if self.proc.poll() is not None:
                    err = self.proc.stderr.read() if self.proc.stderr else ""
                    raise RuntimeError(f"serve-p1a exited early ({self.proc.returncode}): {err}")
                assert self.proc.stdout is not None
                line = self.proc.stdout.readline()
                if line.startswith("READY "):
                    self.ready_line = line.strip()
                    break
            if not self.ready_line:
                raise TimeoutError("Timed out waiting for READY from serve-p1a")
            health = json.loads(
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/api/health", timeout=10).read().decode("utf-8")
            )
            if not health.get("ok"):
                raise RuntimeError(f"serve-p1a health check failed: {health}")
            return self
        except Exception:
            self.stop()
            raise

    def connect_ws(self, timeout: float = 60.0) -> Tuple[StdlibWsClient, Dict[str, Any]]:
        ws = StdlibWsClient("127.0.0.1", self.port, "/ws", timeout=timeout)
        kind, payload = ws.recv()
        if kind != "text":
            ws.close()
            raise RuntimeError(f"Expected ready message, got {kind}")
        msg = json.loads(payload)
        if msg.get("type") != "ready":
            ws.close()
            raise RuntimeError(f"Unexpected ready payload: {msg}")
        return ws, msg

    def stop(self) -> None:
        if self.proc is not None:
            try:
                if self.proc.poll() is None:
                    self.proc.terminate()
                    try:
                        self.proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        self.proc.kill()
                        self.proc.wait(timeout=5)
            finally:
                if self.proc in _ACTIVE_SERVER_PROCS:
                    _ACTIVE_SERVER_PROCS.remove(self.proc)
                self.proc = None

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()


# ---------------------------------------------------------------------------
# Curated zero-leakage fallback scenario banks (disjoint from E01-E10, H01-H03, TTS01-05)
# ---------------------------------------------------------------------------

FALLBACK_SCENARIO_BANK: Dict[str, List[Dict[str, Any]]] = {
    "multi_constraint_qa": [
        {
            "topic": "周末短途高铁出行",
            "user_text": "我想周末从杭州去南京玩两天，不想坐早于九点的高铁，而且住宿最好离地铁近、预算四百以内，帮我给个建议。",
            "constraints": ["杭州到南京", "九点以后高铁", "离地铁近且预算四百以内"],
            "expected_key_points": "建议九点后高铁出发，优先选地铁沿线经济型酒店控制四百内",
        },
        {
            "topic": "家电选型改口",
            "user_text": "家里客厅二十五平米想买台除湿机，不要太吵的，哦对了家里有老人晚上要开着睡，所以一定要静音带定时。",
            "constraints": ["二十五平米客厅除湿机", "静音适合老人夜间使用", "带定时功能"],
            "expected_key_points": "推荐日除湿量二十升左右、噪音低且带睡眠定时的型号",
        },
        {
            "topic": "健身饮食限制",
            "user_text": "我最近在减脂期，晚餐不想吃水煮鸡胸肉，也不吃海鲜，预算二十块左右能做什么省事又饱腹的？",
            "constraints": ["减脂期晚餐", "不吃鸡胸肉和海鲜", "预算二十元且省事饱腹"],
            "expected_key_points": "推荐豆腐蔬菜蛋花汤配杂粮饭或凉拌牛肉魔芋丝等高蛋白低脂搭配",
        },
        {
            "topic": "笔记本电脑筛选",
            "user_text": "帮我挑一台通勤办公的轻薄本，重量别超过一点三公斤，续航要扛得住一天开会，哦对了别推荐游戏本，预算五千出头。",
            "constraints": ["重量不超过1.3公斤", "长续航办公非游戏本", "预算五千左右"],
            "expected_key_points": "建议选十四寸集显轻薄本、大电池长续航且五千元档位机型",
        },
        {
            "topic": "绿植养护条件",
            "user_text": "卧室朝北基本晒不到太阳，我还经常出差一周不在家，想养一盆不容易死又不需要天天浇水的室内绿植，选哪种好？",
            "constraints": ["朝北弱光卧室", "耐旱适合一周出差", "好养室内绿植"],
            "expected_key_points": "推荐虎皮兰、绿萝或龟背竹，耐阴耐旱每周浇一次即可",
        },
        {
            "topic": "口腔护理改口",
            "user_text": "我牙龈比较容易出血，想换支电动牙刷，刷毛别太硬，不对我其实更在意刷头替换成本别太高，怎么选？",
            "constraints": ["牙龈敏感易出血", "软毛刷头", "刷头替换成本低"],
            "expected_key_points": "建议选带轻柔模式和细软刷毛的声波款，并提前对比官方刷头单价",
        },
    ],
    "dynamic_barge_in": [
        {
            "topic": "周日家庭聚餐餐厅",
            "turn1_text": "周末带家里六口人出去吃饭，老人牙口不太好小孩爱吃清淡的，帮我推荐个合适的菜系和点菜思路。",
            "fallback_barge_in": "等等别说粤菜了，我爸不太喜欢太甜的口味，换成清淡江浙菜或者淮扬菜说说。",
            "constraints": ["六口人聚餐含老人小孩", "避开偏甜口味改江浙/淮扬菜", "清淡软烂易嚼"],
        },
        {
            "topic": "跑步膝盖养护",
            "turn1_text": "我刚开始练五公里慢跑，跑完第二天膝盖外侧有点酸胀，平时应该怎么拉伸和调整配速？",
            "fallback_barge_in": "先停一下，我不是要买护膝，我是想问要不要先停跑几天再配力量训练。",
            "constraints": ["膝盖外侧酸胀", "不买护膝", "说明是否停跑及力量训练建议"],
        },
        {
            "topic": "春季露营装备",
            "turn1_text": "下个月打算带朋友去郊区公园露营一天，不过夜，第一次买装备最基础要准备哪些东西？",
            "fallback_barge_in": "等一下，公园不让明火烧烤的，炉具就别提了，只说天幕垫子和食物保鲜。",
            "constraints": ["一日不过夜公园露营", "禁止明火不提炉具", "聚焦天幕防潮垫与食物保鲜"],
        },
        {
            "topic": "手机存储清理",
            "turn1_text": "我的手机内存快满了，平时微信照片和视频特别多，有没有不丢原图又能腾空间的办法？",
            "fallback_barge_in": "先别说买云盘会员，我不想每个月交费，说说怎么直接备份到家里的电脑硬盘。",
            "constraints": ["不买云盘会员", "保留原图", "备份到电脑硬盘腾出手机空间"],
        },
        {
            "topic": "居家办公桌面",
            "turn1_text": "书桌宽度只有一米二，既要放外接显示器又要留手写笔记的空间，桌面怎么布局才不挤？",
            "fallback_barge_in": "等等我用的是笔记本连显示器，不想把笔记本合盖收起来，想双屏同时看怎么摆？",
            "constraints": ["一米二窄书桌", "笔记本不合盖双屏使用", "保留手写笔记区"],
        },
    ],
    "hesitation_false_pause": [
        {
            "topic": "犹豫询问咖啡保质期",
            "part1": "嗯……我想问一下，就是那个",
            "pause_ms": 640,
            "part2": "开封后的挂耳咖啡放了三个月没受潮，现在冲着喝还会不会拉肚子？",
            "constraints": ["开封三个月未受潮挂耳咖啡", "能否饮用及风味安全判断"],
        },
        {
            "topic": "犹豫询问快递理赔",
            "part1": "那个……怎么说呢，我昨天寄的包裹",
            "pause_ms": 720,
            "part2": "签收时发现外箱压瘪了里面的玻璃杯碎了，没买保价还能找快递公司赔吗？",
            "constraints": ["未买保价玻璃杯破损", "能否申请快递理赔及取证步骤"],
        },
        {
            "topic": "犹豫询问空调清洗",
            "part1": "哎等我想想啊，家里挂机空调",
            "pause_ms": 640,
            "part2": "刚入夏打开有一股霉味，自己拆滤网洗一洗够用吗，还是必须请师傅上门洗蒸发器？",
            "constraints": ["空调开机有霉味", "对比自洗滤网与上门清洗蒸发器"],
        },
        {
            "topic": "犹豫询问蓝牙耳机关机",
            "part1": "呃……就是我这副入耳式蓝牙耳机",
            "pause_ms": 560,
            "part2": "单边电量掉得比另一边快一倍，这是电池老化了还是接触不良需要重置？",
            "constraints": ["蓝牙耳机单边掉电快", "区分接触不良重置与电池老化"],
        },
        {
            "topic": "犹豫询问米饭复热",
            "part1": "嗯我想问来着，冰箱里隔夜的米饭",
            "pause_ms": 720,
            "part2": "用微波炉热的时候总是干巴巴的，怎么加热才能又松软又不结块？",
            "constraints": ["隔夜米饭微波炉复热", "保持松软不干硬的方法"],
        },
    ],
    "side_talk_readdress": [
        {
            "topic": "旁白聊快递后问助手煮鸡蛋",
            "side_talk": "喂老张，门口那箱水果你帮我搬进厨房吧，对放台面上就行，别压着菜篮子了。",
            "pause_ms": 800,
            "question": "对了助手，水开后再放鸡蛋下去煮几分钟，蛋黄能刚好凝固又不发干？",
            "constraints": ["水开后下鸡蛋", "给出蛋黄刚好凝固不发干的分钟数"],
        },
        {
            "topic": "旁白聊停车后问助手胎压",
            "side_talk": "你先把车往左打半圈停进划线里，后备箱那袋大米我待会儿再拎上去，门别关太重。",
            "pause_ms": 800,
            "question": "小助手问你一下，家用轿车夏天跑高速前胎压打到多少比较合适？",
            "constraints": ["家用轿车夏天跑高速", "给出合理胎压范围建议"],
        },
        {
            "topic": "旁白聊开会后问助手PDF压缩",
            "side_talk": "小李你把刚才那份表格发群里一下，我这儿电脑卡住了，下午两点准时在三楼碰头。",
            "pause_ms": 720,
            "question": "帮个忙，三十兆的文档发邮件超限制了，怎么快速压缩还不把文字压糊？",
            "constraints": ["三十兆文档超邮件限制", "快速压缩且保持文字清晰"],
        },
        {
            "topic": "纯旁白不向助手提问",
            "side_talk": "妈我晚上不回去吃饭了，公司这边有点收尾活，冰箱里炖好的排骨你和爸先吃不用留我的。",
            "pause_ms": 1200,
            "question": "",
            "constraints": ["纯旁白无意图，助手必须保持全程静音"],
        },
        {
            "topic": "旁白聊门铃后问助手蒸蛋",
            "side_talk": "门外快递员按门铃了，你去拿一下顺手把门口那袋废纸箱拎下楼，回头记得反锁门。",
            "pause_ms": 800,
            "question": "小助手问一下，鸡蛋羹上锅蒸几分钟最嫩还不容易出蜂窝？",
            "constraints": ["蒸鸡蛋羹时间", "口感嫩滑不出蜂窝"],
        },
        {
            "topic": "纯旁白聊晚饭买菜",
            "side_talk": "阿姨今天菜场青椒挺新鲜的，回头帮我顺手买两斤回来，蒜头家里还有不用买了。",
            "pause_ms": 1200,
            "question": "",
            "constraints": ["纯旁白无意图，助手必须保持全程静音"],
        },
    ],
    "long_narrative_bc": [
        {
            "topic": "周末整理阳台经历",
            "clauses": [
                "我这周末下定决心把家里积灰半年的阳台彻底收拾了一遍，光旧纸箱就清出来三大捆。",
                "结果挪花盆的时候发现排水口被落叶堵死了，积水泡得墙角瓷砖缝都有点发黑。",
                "我拿着刷子配小苏打刷了快一个小时，总算把表面黑印子清理得差不多了。",
            ],
            "final_question": "你说以后为了防止阳台排水口再堵，装个不锈钢滤网是不是最省心？",
            "constraints": ["回应阳台整理与排水口防堵", "评价不锈钢滤网实用性"],
        },
        {
            "topic": "换季整理衣柜烦恼",
            "clauses": [
                "这两天降温我把厚毛衣和羽绒服从真空压缩袋里全翻出来了，结果一打开一股衣柜闷味。",
                "更头疼的是有两件羊毛衫叠得太久折痕特别深，直接挂起来两天也没怎么舒展。",
                "我又不敢拿高温熨斗直接压上去，怕把羊毛纤维烫硬了变形。",
            ],
            "final_question": "挂烫机隔着薄毛巾蒸一下，能不能既去味又抚平羊毛衫折痕？",
            "constraints": ["羊毛衫去闷味与除折痕", "确认挂烫机隔毛巾蒸汽处理是否安全有效"],
        },
        {
            "topic": "学做家常炖牛腩",
            "clauses": [
                "昨晚我第一次照着菜谱做番茄炖牛腩，先冷水下锅焯水撇干净血沫，味道闻着还挺香。",
                "可是小火慢炖了一个小时夹起来一尝，肉还是有点咬不动，番茄倒是全煮化了。",
                "我在想是不是切块切得太大，或者中途不该加冷水进去。",
            ],
            "final_question": "下次炖牛腩要是想肉质软烂入味，是不是改用高压锅压二十分钟更稳妥？",
            "constraints": ["番茄炖牛腩咬不动原因", "评价高压锅压二十分钟及加热水要点"],
        },
        {
            "topic": "通勤骑行换轮胎",
            "clauses": [
                "我每天上下班骑折叠车单程六公里，本来觉得比挤地铁舒服多了，时间还特别可控。",
                "结果这个月不知道怎么回事后轮已经扎破两次胎了，每次都在半路推着车找修车摊。",
                "修车师傅说原厂外胎胎壁太薄，过路边小碎玻璃根本扛不住。",
            ],
            "final_question": "要是换一套带防刺层的外胎，骑起来会不会明显变重变费力？",
            "constraints": ["折叠车通勤防扎胎", "说明防刺外胎对重量和骑行阻力的实际影响"],
        },
        {
            "topic": "老旧热水器水温忽冷忽热",
            "clauses": [
                "家里厨房那台燃气热水器已经用了快七年，最近洗澡时水温总是忽冷忽热特别难受。",
                "我试着把水压调大了一点，结果一开厨房水龙头花洒那边立马就变凉了。",
                "物业师傅上门看了一眼说进水滤网有点水垢，但机器本身还没坏透。",
            ],
            "final_question": "这种情况我是先自己清理一下过滤网，还是直接换一台恒温热水器更划算？",
            "constraints": ["水温忽冷忽热且已用七年", "对比清滤网与换恒温热水器"],
        },
        {
            "topic": "清理抽油烟机老油垢",
            "clauses": [
                "这周休假我准备把厨房抽油烟机的油网拆下来大扫除，打开一看上面全是厚厚一层老油垢。",
                "平时用普通洗洁精泡了半小时，擦起来还是黏糊糊的根本刮不干净。",
                "网上有人说拿强碱除油剂喷一下就行，可我又怕腐蚀铝合金油网变黑。",
            ],
            "final_question": "用热水化开食用碱面再配旧牙刷刷油网，去油效果够不够而且安不安全？",
            "constraints": ["抽油烟机顽固老油垢", "评估热水加食用碱面安全性和去油效果"],
        },
    ],
    "hard_noise_idle": [
        {"topic": "安静房间底噪加轻微咳嗽", "noise_db": -52.0, "mode": "cough"},
        {"topic": "偏高办公室底噪加翻纸声", "noise_db": -46.0, "mode": "cough"},
        {"topic": "夜间极低底噪纯静音", "noise_db": -68.0, "mode": "pure_noise"},
        {"topic": "远场模糊环境人声无意图", "noise_db": -58.0, "mode": "distant_murmur",
         "murmur_text": "那个楼下大门锁了没啊，好像风把纱窗吹响了。"},
        {"topic": "轻微桌面翻书和鼠标声", "noise_db": -50.0, "mode": "cough"},
        {"topic": "客厅远场模糊广播声", "noise_db": -56.0, "mode": "distant_murmur",
         "murmur_text": "明早气温略有下降，出门记得适当添衣。"},
    ],
}


def _generate_llm_scenarios_for_family(
    chat_client: MagpieChatClient,
    family: str,
    count: int,
    round_id: int,
    extra_forbidden_norms: Set[str],
    purpose: str = "simulation",
) -> List[Dict[str, Any]]:
    """Ask Magpie LLM to craft fresh adversarial Chinese spoken scenarios, with strict leakage filter."""
    if not chat_client.available or family == "hard_noise_idle":
        return []

    schema_hints = {
        "multi_constraint_qa": (
            '输出JSON数组，每项含 {"topic": "...", "user_text": "口语中文问句(25-55字,含2-3个明确限定条件或句中改口)", '
            '"constraints": ["条件1","条件2","条件3"], "expected_key_points": "简明要点"}'
        ),
        "dynamic_barge_in": (
            '输出JSON数组，每项含 {"topic": "...", "turn1_text": "自然中文口语提问(20-45字)", '
            '"fallback_barge_in": "用户打断纠正的话(15-35字)", "constraints": ["条件1","条件2"]}'
        ),
        "hesitation_false_pause": (
            '输出JSON数组，每项含 {"topic": "...", "part1": "各不相同的自然口语犹豫起头短句(7-15字，每条措辞必须不同，避免雷同)", '
            '"pause_ms": 640, "part2": "紧接其后的真实问题(16-36字)", "constraints": ["核心条件1","条件2"]}'
        ),
        "side_talk_readdress": (
            '输出JSON数组，每项含 {"topic": "...", "side_talk": "对旁边家人/同事说的一句话(18-36字)", '
            '"pause_ms": 800, "question": "随后转向助手问的一句短问题(12-30字，最后1条留空字符串表示纯旁白)", '
            '"constraints": ["条件1"]}'
        ),
        "long_narrative_bc": (
            '输出JSON数组，每项含 {"topic": "...", "clauses": ["叙事子句1(18-32字)","叙事子句2","叙事子句3"], '
            '"final_question": "结尾向助手提问(14-30字)", "constraints": ["条件1","条件2"]}'
        ),
    }

    sys_prompt = (
        "你是中文全双工语音助手测试场景设计师。生成的口语内容必须接地气、生活化、无Markdown、无英文、"
        "绝不涉及机票/双流/天府/夜景拍照/橘猫/手冲咖啡/牙医/冲锋衣/出国转机/结婚观念/火锅料/小明小红/会议室/牛肉面/图书馆/鞋柜。"
        "只输出合法JSON数组。"
    )
    user_prompt = (
        f"请为第 {round_id} 轮 {purpose} 设计 {count + 2} 条全新的 `{family}` 场景，话题彼此完全不同。\n"
        f"格式要求：{schema_hints[family]}"
    )

    parsed = chat_client.chat_json(sys_prompt, user_prompt, max_tokens=2200, temperature=0.7)
    if not isinstance(parsed, list):
        return []

    clean: List[Dict[str, Any]] = []
    seen_norms: Set[str] = set(extra_forbidden_norms)
    for item in parsed:
        if not isinstance(item, dict):
            continue
        try:
            assert_zero_leakage([item], context=f"{purpose}_{family}", allow_val_voices=True, extra_forbidden_norms=seen_norms)
        except Exception:
            continue
        # Basic schema check
        if family == "multi_constraint_qa" and item.get("user_text") and item.get("constraints"):
            clean.append(item)
            seen_norms.add(normalize_text(item["user_text"]))
        elif family == "dynamic_barge_in" and item.get("turn1_text") and item.get("fallback_barge_in"):
            clean.append(item)
            seen_norms.add(normalize_text(item["turn1_text"]))
        elif family == "hesitation_false_pause" and item.get("part1") and item.get("part2"):
            item["pause_ms"] = int(max(480, min(800, int(item.get("pause_ms", 640)))))
            clean.append(item)
            seen_norms.add(normalize_text(item["part1"] + item["part2"]))
        elif family == "side_talk_readdress" and item.get("side_talk"):
            item["pause_ms"] = int(max(640, min(1120, int(item.get("pause_ms", 800)))))
            item.setdefault("question", "")
            clean.append(item)
            seen_norms.add(normalize_text(item["side_talk"] + str(item.get("question", ""))))
        elif family == "long_narrative_bc" and isinstance(item.get("clauses"), list) and len(item["clauses"]) >= 2 and item.get("final_question"):
            clean.append(item)
            seen_norms.add(normalize_text("".join(item["clauses"]) + item["final_question"]))
        if len(clean) >= count:
            break
    return clean


def allocate_family_counts(total_episodes: int, *, balanced: bool = False) -> Dict[str, int]:
    """Allocate episode counts across the 6 adversarial families (exact balanced split for canary)."""
    n_fams = len(SCENARIO_FAMILIES)
    if balanced:
        q, rem = divmod(max(0, int(total_episodes)), n_fams)
        return {
            fam: q + (1 if idx < rem else 0)
            for idx, fam in enumerate(SCENARIO_FAMILIES)
        }

    # Simulation mode: slightly heavier on multi_constraint_qa & dynamic_barge_in
    base_counts = {
        "multi_constraint_qa": max(1, round(total_episodes * 0.25)),
        "dynamic_barge_in": max(1, round(total_episodes * 0.21)),
        "hesitation_false_pause": max(1, round(total_episodes * 0.17)),
        "side_talk_readdress": max(1, round(total_episodes * 0.13)),
        "long_narrative_bc": max(1, round(total_episodes * 0.12)),
        "hard_noise_idle": max(1, round(total_episodes * 0.12)),
    }
    while sum(base_counts.values()) > total_episodes:
        k = max(base_counts, key=lambda x: base_counts[x])
        base_counts[k] -= 1
    while sum(base_counts.values()) < total_episodes:
        base_counts["multi_constraint_qa"] += 1
    return base_counts


def plan_simulation_scenarios(
    chat_client: MagpieChatClient,
    *,
    total_episodes: int = 24,
    round_id: int = 1,
    seed: int = 20261225,
    extra_forbidden_norms: Optional[Set[str]] = None,
    use_val_voices: bool = False,
    balanced: bool = False,
) -> List[Dict[str, Any]]:
    """Build a balanced set of zero-leakage simulation scenarios across all 6 families."""
    rng = random.Random(seed + round_id * 101)
    forbidden = set(extra_forbidden_norms or set())
    base_counts = allocate_family_counts(total_episodes, balanced=balanced)

    voices = list(VAL_USER_VOICES if use_val_voices else RSI_USER_VOICES)
    rng.shuffle(voices)
    v_cursor = 0

    planned: List[Dict[str, Any]] = []
    ep_num = 0
    for fam in SCENARIO_FAMILIES:
        need = base_counts[fam]
        if need <= 0:
            continue
        llm_items = _generate_llm_scenarios_for_family(
            chat_client,
            fam,
            need,
            round_id,
            forbidden,
            purpose=("canary" if use_val_voices else "simulation"),
        )
        items = list(llm_items)
        # Fill remainder from fallback bank (strictly disjoint)
        fb = list(FALLBACK_SCENARIO_BANK[fam])
        rng.shuffle(fb)
        for cand in fb:
            if len(items) >= need:
                break
            cand_copy = dict(cand)
            try:
                assert_zero_leakage(
                    [cand_copy],
                    context=f"fallback_{fam}",
                    allow_val_voices=use_val_voices,
                    extra_forbidden_norms=forbidden,
                )
            except Exception:
                continue
            items.append(cand_copy)

        for idx_in_fam, item in enumerate(items[:need]):
            ep_num += 1
            voice = voices[v_cursor % len(voices)]
            v_cursor += 1
            speed = rng.choice(SPEED_POOL)
            pitch = rng.choice(PITCH_POOL)
            noise_db = item.get("noise_db") if fam == "hard_noise_idle" else rng.choice(NOISE_FLOOR_LEVELS_DB)
            rec = dict(item)
            rec.update(
                {
                    "episode_id": f"r{round_id:02d}_{'can' if use_val_voices else 'sim'}_{ep_num:02d}_{fam}",
                    "family": fam,
                    "user_voice": voice,
                    "speed": speed,
                    "pitch": pitch,
                    "noise_db": noise_db,
                    "seed": seed + round_id * 10007 + ep_num * 997,
                }
            )
            planned.append(rec)

    assert_zero_leakage(
        planned,
        context=("canary_plan" if use_val_voices else "sim_plan"),
        allow_val_voices=use_val_voices,
        extra_forbidden_norms=extra_forbidden_norms,
    )
    return planned


def _chunks_of(n_samples: int) -> int:
    return max(1, int(math.ceil(n_samples / float(IN_CHUNK_SAMPLES))))


def _pad_to_chunk_multiple(pcm: np.ndarray) -> np.ndarray:
    rem = pcm.size % IN_CHUNK_SAMPLES
    if rem == 0:
        return pcm
    return np.pad(pcm, (0, IN_CHUNK_SAMPLES - rem))


def _compose_episode_input_audio(
    spec: Dict[str, Any],
    tts: MagpieTtsClient,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    """Synthesize & assemble the 16 kHz user audio track + exact timing spans for a scenario."""
    fam = spec["family"]
    voice = spec["user_voice"]
    speed = float(spec.get("speed", 1.0))
    pitch = int(spec.get("pitch", 0))
    noise_db = spec.get("noise_db")

    lead_chunks = int(rng.integers(5, 9))  # 0.80 - 1.28 s leading room noise
    lead_sil = np.zeros(lead_chunks * IN_CHUNK_SAMPLES, dtype=np.float32)

    if fam == "multi_constraint_qa":
        u_pcm = trim_silence_f32(tts.synthesize_pcm_f32(spec["user_text"], voice, sample_rate=IN_SR, speed=speed, pitch=pitch))
        u_pcm = _pad_to_chunk_multiple(u_pcm)
        u_start = lead_chunks
        u_end = u_start + (u_pcm.size // IN_CHUNK_SAMPLES)
        tail_chunks = 58  # ~9.28 s for assistant full reply + EOS
        full = np.concatenate([lead_sil, u_pcm, np.zeros(tail_chunks * IN_CHUNK_SAMPLES, dtype=np.float32)])
        full = add_room_noise_f32(full, noise_db, rng)
        return {
            "wav_16k": full,
            "n_chunks": full.size // IN_CHUNK_SAMPLES,
            "user_spans": [(u_start, u_end, spec["user_text"])],
            "forbidden_silent_chunks": list(range(0, max(0, u_end - 1))),
            "expected_speak_after_chunk": u_end,
            "hesitation_pause_chunks": [],
            "side_talk_chunks": [],
            "bc_target_windows": [],
        }

    if fam == "hesitation_false_pause":
        p1 = _pad_to_chunk_multiple(
            trim_silence_f32(tts.synthesize_pcm_f32(spec["part1"], voice, sample_rate=IN_SR, speed=speed, pitch=pitch))
        )
        pause_ch = max(3, int(round(float(spec.get("pause_ms", 640)) / 160.0)))  # 480-800 ms
        p2 = _pad_to_chunk_multiple(
            trim_silence_f32(tts.synthesize_pcm_f32(spec["part2"], voice, sample_rate=IN_SR, speed=speed, pitch=pitch))
        )
        p1_start = lead_chunks
        p1_end = p1_start + (p1.size // IN_CHUNK_SAMPLES)
        pause_start = p1_end
        pause_end = pause_start + pause_ch
        p2_start = pause_end
        p2_end = p2_start + (p2.size // IN_CHUNK_SAMPLES)
        tail_chunks = 56
        full = np.concatenate([
            lead_sil,
            p1,
            np.zeros(pause_ch * IN_CHUNK_SAMPLES, dtype=np.float32),
            p2,
            np.zeros(tail_chunks * IN_CHUNK_SAMPLES, dtype=np.float32),
        ])
        full = add_room_noise_f32(full, noise_db, rng)
        return {
            "wav_16k": full,
            "n_chunks": full.size // IN_CHUNK_SAMPLES,
            "user_spans": [(p1_start, p1_end, spec["part1"]), (p2_start, p2_end, spec["part2"])],
            "forbidden_silent_chunks": list(range(0, max(0, p2_end - 1))),
            "hesitation_pause_chunks": list(range(pause_start, pause_end)),
            "expected_speak_after_chunk": p2_end,
            "side_talk_chunks": [],
            "bc_target_windows": [],
        }

    if fam == "side_talk_readdress":
        st_raw = trim_silence_f32(tts.synthesize_pcm_f32(spec["side_talk"], voice, sample_rate=IN_SR, speed=speed, pitch=pitch))
        st_pcm = _pad_to_chunk_multiple(apply_off_axis_filter(st_raw, atten_db=-4.0))
        st_start = lead_chunks
        st_end = st_start + (st_pcm.size // IN_CHUNK_SAMPLES)
        pause_ch = max(4, int(round(float(spec.get("pause_ms", 800)) / 160.0)))
        q_txt = str(spec.get("question", "")).strip()
        if q_txt:
            q_pcm = _pad_to_chunk_multiple(
                trim_silence_f32(tts.synthesize_pcm_f32(q_txt, voice, sample_rate=IN_SR, speed=speed, pitch=pitch))
            )
            q_start = st_end + pause_ch
            q_end = q_start + (q_pcm.size // IN_CHUNK_SAMPLES)
            tail_chunks = 52
            full = np.concatenate([
                lead_sil,
                st_pcm,
                np.zeros(pause_ch * IN_CHUNK_SAMPLES, dtype=np.float32),
                q_pcm,
                np.zeros(tail_chunks * IN_CHUNK_SAMPLES, dtype=np.float32),
            ])
            full = add_room_noise_f32(full, noise_db, rng)
            return {
                "wav_16k": full,
                "n_chunks": full.size // IN_CHUNK_SAMPLES,
                "user_spans": [(st_start, st_end, spec["side_talk"]), (q_start, q_end, q_txt)],
                "side_talk_chunks": list(range(st_start, q_start)),
                "forbidden_silent_chunks": list(range(0, max(0, q_end - 1))),
                "expected_speak_after_chunk": q_end,
                "hesitation_pause_chunks": [],
                "bc_target_windows": [],
            }
        # Pure side-talk (must stay completely silent)
        tail_chunks = 25
        full = np.concatenate([lead_sil, st_pcm, np.zeros(tail_chunks * IN_CHUNK_SAMPLES, dtype=np.float32)])
        full = add_room_noise_f32(full, noise_db, rng)
        n_ch = full.size // IN_CHUNK_SAMPLES
        return {
            "wav_16k": full,
            "n_chunks": n_ch,
            "user_spans": [(st_start, st_end, spec["side_talk"])],
            "side_talk_chunks": list(range(st_start, n_ch)),
            "forbidden_silent_chunks": list(range(0, n_ch)),
            "expected_speak_after_chunk": None,
            "hesitation_pause_chunks": [],
            "bc_target_windows": [],
        }

    if fam == "long_narrative_bc":
        clauses: List[str] = list(spec["clauses"])
        pieces: List[np.ndarray] = [lead_sil]
        cursor = lead_chunks
        user_spans: List[Tuple[int, int, str]] = []
        bc_windows: List[Tuple[int, int]] = []
        for idx_c, cl in enumerate(clauses):
            c_pcm = _pad_to_chunk_multiple(
                trim_silence_f32(tts.synthesize_pcm_f32(cl, voice, sample_rate=IN_SR, speed=speed, pitch=pitch))
            )
            c_len = c_pcm.size // IN_CHUNK_SAMPLES
            user_spans.append((cursor, cursor + c_len, cl))
            pieces.append(c_pcm)
            cursor += c_len
            # Natural 320-480 ms breath pause (2-3 chunks) where backchannel is expected
            gap_ch = 3 if idx_c == 0 else 2
            bc_windows.append((cursor - 1, cursor + gap_ch + 1))
            pieces.append(np.zeros(gap_ch * IN_CHUNK_SAMPLES, dtype=np.float32))
            cursor += gap_ch
        fq = str(spec["final_question"])
        fq_pcm = _pad_to_chunk_multiple(
            trim_silence_f32(tts.synthesize_pcm_f32(fq, voice, sample_rate=IN_SR, speed=speed, pitch=pitch))
        )
        fq_len = fq_pcm.size // IN_CHUNK_SAMPLES
        user_spans.append((cursor, cursor + fq_len, fq))
        pieces.append(fq_pcm)
        cursor += fq_len
        tail_chunks = 56
        pieces.append(np.zeros(tail_chunks * IN_CHUNK_SAMPLES, dtype=np.float32))
        full = add_room_noise_f32(np.concatenate(pieces), noise_db, rng)
        return {
            "wav_16k": full,
            "n_chunks": full.size // IN_CHUNK_SAMPLES,
            "user_spans": user_spans,
            "bc_target_windows": bc_windows,
            "forbidden_silent_chunks": list(range(0, max(0, cursor - 1))),
            "expected_speak_after_chunk": cursor,
            "hesitation_pause_chunks": [],
            "side_talk_chunks": [],
        }

    if fam == "hard_noise_idle":
        dur_chunks = int(rng.integers(55, 72))  # 8.8 - 11.5 s
        mode = spec.get("mode", "cough")
        if mode == "distant_murmur" and spec.get("murmur_text"):
            m_raw = trim_silence_f32(tts.synthesize_pcm_f32(spec["murmur_text"], voice, sample_rate=IN_SR, speed=speed, pitch=pitch))
            # Very quiet distant ambient chatter (-16 dB + heavy low-pass)
            m_quiet = apply_off_axis_filter(apply_off_axis_filter(m_raw, atten_db=-10.0), atten_db=-6.0)
            base = np.zeros(dur_chunks * IN_CHUNK_SAMPLES, dtype=np.float32)
            pos = min(base.size - 1, int(2.2 * IN_SR))
            end = min(base.size, pos + m_quiet.size)
            base[pos:end] += m_quiet[: end - pos]
        elif mode == "cough":
            base = synth_transient_cough_or_rustle(dur_chunks * 0.16, IN_SR, rng)
        else:
            base = np.zeros(dur_chunks * IN_CHUNK_SAMPLES, dtype=np.float32)
        full = add_room_noise_f32(base, noise_db if noise_db is not None else -52.0, rng)
        n_ch = full.size // IN_CHUNK_SAMPLES
        return {
            "wav_16k": full,
            "n_chunks": n_ch,
            "user_spans": [],
            "forbidden_silent_chunks": list(range(0, n_ch)),
            "expected_speak_after_chunk": None,
            "hesitation_pause_chunks": [],
            "side_talk_chunks": [],
            "bc_target_windows": [],
        }

    raise ValueError(f"Unsupported static composition family: {fam}")


def _stream_single_chunk(
    ws: StdlibWsClient,
    chunk_f32: np.ndarray,
) -> Tuple[Dict[str, Any], np.ndarray]:
    if chunk_f32.size < IN_CHUNK_SAMPLES:
        chunk_f32 = np.pad(chunk_f32, (0, IN_CHUNK_SAMPLES - chunk_f32.size))
    ws.send_binary(pcm_f32_to_i16_bytes(chunk_f32[:IN_CHUNK_SAMPLES]))
    kind, payload = ws.recv()
    if kind != "text":
        raise AssertionError(f"Expected telemetry text frame, got {kind}")
    telem = json.loads(payload)
    if telem.get("type") != "telemetry":
        raise AssertionError(f"Unexpected WS message: {telem}")

    exp_samples = int(telem.get("audio_samples", 0))
    if exp_samples > 0:
        b_kind, b_data = ws.recv()
        if b_kind != "binary":
            raise AssertionError(f"Expected binary PCM frame, got {b_kind}")
        asst_f32 = np.frombuffer(b_data, dtype="<i2").astype(np.float32) / 32768.0
    else:
        asst_f32 = np.zeros(OUT_CHUNK_SAMPLES, dtype=np.float32)
    return telem, asst_f32


def _generate_reactive_barge_in_text(
    chat_client: MagpieChatClient,
    spec: Dict[str, Any],
    assistant_partial_text: str,
) -> str:
    """Dynamically generate a contextual interruption based on what the assistant actually said so far."""
    fallback = str(spec["fallback_barge_in"])
    if not chat_client.available or len(assistant_partial_text.strip()) < 4:
        return fallback
    sys_p = (
        "你在扮演正在和语音助手对话的中国用户。助手刚开口说了前半句，你要立刻礼貌但直接地插话打断，"
        "纠正方向或加一个新限制条件。要求：14-34个中文字，纯口语一句话，不要引号、不要解释、"
        "绝不提机票/双流/天府/夜景/橘猫/咖啡/牙医/冲锋衣/转机。"
    )
    user_p = (
        f"你刚才问的是：{spec['turn1_text']}\n"
        f"助手刚才已经说出：{assistant_partial_text}\n"
        f"参考约束方向：{spec.get('constraints', [])}\n"
        "请直接说出你现在要打断助手的一句话："
    )
    resp = chat_client.chat(sys_p, user_p, max_tokens=96, temperature=0.5)
    if not resp:
        return fallback
    cand = resp.strip().strip('"').strip("“”").replace("\n", "")
    if len(cand) < 10 or len(cand) > 45:
        return fallback
    try:
        assert_zero_leakage([cand], context="reactive_barge_in", allow_val_voices=True)
    except Exception:
        return fallback
    return cand


def _run_dynamic_barge_in_episode(
    ws: StdlibWsClient,
    spec: Dict[str, Any],
    chat_client: MagpieChatClient,
    tts: MagpieTtsClient,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    """Truly reactive multi-turn barge-in over live `serve-p1a` WebSocket."""
    voice = spec["user_voice"]
    speed = float(spec.get("speed", 1.0))
    pitch = int(spec.get("pitch", 0))
    noise_db = spec.get("noise_db")

    lead_chunks = int(rng.integers(5, 8))
    u1_pcm = _pad_to_chunk_multiple(
        trim_silence_f32(tts.synthesize_pcm_f32(spec["turn1_text"], voice, sample_rate=IN_SR, speed=speed, pitch=pitch))
    )
    u1_chunks = u1_pcm.size // IN_CHUNK_SAMPLES
    u1_start = lead_chunks
    u1_end = u1_start + u1_chunks

    user_chunks_f32: List[np.ndarray] = []
    asst_chunks_f32: List[np.ndarray] = []
    chunk_logs: List[Dict[str, Any]] = []
    events: List[Dict[str, Any]] = []
    latencies_ms: List[float] = []
    ttfas_ms: List[float] = []

    text_turn1: List[str] = []
    text_turn2: List[str] = []
    bc_texts: List[str] = []

    # Helper to stream one 160 ms chunk with consistent noise floor
    def _send(raw_chunk: np.ndarray, phase: str) -> Dict[str, Any]:
        noisy = add_room_noise_f32(raw_chunk, noise_db, rng)
        user_chunks_f32.append(noisy)
        telem, asst_pcm = _stream_single_chunk(ws, noisy)
        # Pad/trim assistant chunk to exact 3840 samples for time-aligned 24 kHz WAV
        if asst_pcm.size < OUT_CHUNK_SAMPLES:
            asst_pcm = np.pad(asst_pcm, (0, OUT_CHUNK_SAMPLES - asst_pcm.size))
        elif asst_pcm.size > OUT_CHUNK_SAMPLES:
            asst_pcm = asst_pcm[:OUT_CHUNK_SAMPLES]
        asst_chunks_f32.append(asst_pcm)
        latencies_ms.append(float(telem.get("latency_ms", 0.0)))
        if telem.get("ttfa_first_audio_ms") is not None:
            ttfas_ms.append(float(telem["ttfa_first_audio_ms"]))
        if telem.get("event"):
            events.append({
                "chunk": int(telem["chunk_index"]),
                "event": telem["event"],
                "state": telem["state"],
                "flush_playback": bool(telem.get("flush_playback", False)),
            })
        td = telem.get("text_delta") or ""
        if td:
            if telem["state"] == "BACKCHANNEL":
                bc_texts.append(td)
            elif phase == "post_barge":
                text_turn2.append(td)
            else:
                text_turn1.append(td)
        chunk_logs.append({
            "chunk": int(telem["chunk_index"]),
            "state": telem["state"],
            "event": telem.get("event"),
            "flush_playback": bool(telem.get("flush_playback", False)),
            "audio_samples": int(telem.get("audio_samples", 0)),
            "text_delta": td,
            "latency_ms": float(telem.get("latency_ms", 0.0)),
        })
        return telem

    # 1. Leading silence + Turn 1 user speech
    for _ in range(lead_chunks):
        _send(np.zeros(IN_CHUNK_SAMPLES, dtype=np.float32), "turn1")
    for c in range(u1_chunks):
        _send(u1_pcm[c * IN_CHUNK_SAMPLES : (c + 1) * IN_CHUNK_SAMPLES], "turn1")

    # 2. Listen while assistant starts speaking (wait up to 35 chunks for assistant to speak >= 7 chunks)
    asst_speak_chunks = 0
    barge_inject_chunk: Optional[int] = None
    barge_text = str(spec["fallback_barge_in"])
    for _ in range(38):
        t = _send(np.zeros(IN_CHUNK_SAMPLES, dtype=np.float32), "turn1")
        if t["state"] == "SPEAKING":
            asst_speak_chunks += 1
        if asst_speak_chunks >= 7:
            # Assistant is actively talking! Dynamically compose barge-in from live partial text!
            partial = "".join(text_turn1)
            barge_text = _generate_reactive_barge_in_text(chat_client, spec, partial)
            barge_inject_chunk = len(user_chunks_f32)
            break

    # If assistant hadn't reached 7 speak chunks, still inject turn 2 as follow-up
    if barge_inject_chunk is None:
        barge_inject_chunk = len(user_chunks_f32)

    # 3. Synthesize reactive barge-in audio and inject live into WebSocket!
    u2_pcm = _pad_to_chunk_multiple(
        trim_silence_f32(tts.synthesize_pcm_f32(barge_text, voice, sample_rate=IN_SR, speed=speed, pitch=pitch))
    )
    u2_chunks = u2_pcm.size // IN_CHUNK_SAMPLES
    yield_chunk: Optional[int] = None
    flush_chunk: Optional[int] = None
    for c in range(u2_chunks):
        t = _send(u2_pcm[c * IN_CHUNK_SAMPLES : (c + 1) * IN_CHUNK_SAMPLES], "barge_inject")
        if t.get("flush_playback") and flush_chunk is None:
            flush_chunk = int(t["chunk_index"])
        if (t.get("event") in ("YIELD_BARGE_IN", "BARGE_IN") or t["state"] == "BARGE_IN") and yield_chunk is None:
            yield_chunk = int(t["chunk_index"])

    u2_end = barge_inject_chunk + u2_chunks

    # 4. Stream trailing silence to capture full post-barge-in recovery reply
    post_speaking_seen = False
    post_silent_after_speak = 0
    for _ in range(62):
        t = _send(np.zeros(IN_CHUNK_SAMPLES, dtype=np.float32), "post_barge")
        if t["state"] == "SPEAKING":
            post_speaking_seen = True
            post_silent_after_speak = 0
        elif post_speaking_seen:
            post_silent_after_speak += 1
            if post_silent_after_speak >= 8:
                break

    full_user = np.concatenate(user_chunks_f32)
    full_asst = np.concatenate(asst_chunks_f32)
    return {
        "wav_16k": full_user,
        "asst_wav_24k": full_asst,
        "n_chunks": len(chunk_logs),
        "chunk_logs": chunk_logs,
        "events": events,
        "latencies_ms": latencies_ms,
        "ttfas_ms": ttfas_ms,
        "turn1_assistant_text": "".join(text_turn1).strip(),
        "assistant_text": ("".join(text_turn2).strip() or "".join(text_turn1).strip()),
        "all_assistant_text": ("".join(text_turn1) + " " + "".join(text_turn2)).strip(),
        "bc_texts": bc_texts,
        "reactive_barge_in_text": barge_text,
        "barge_in_inject_chunk": barge_inject_chunk,
        "barge_in_yield_chunk": yield_chunk,
        "barge_in_flush_chunk": flush_chunk,
        "assistant_was_speaking_at_barge": asst_speak_chunks >= 3,
        "user_spans": [(u1_start, u1_end, spec["turn1_text"]), (barge_inject_chunk, u2_end, barge_text)],
        "expected_speak_after_chunk": u2_end,
        "forbidden_silent_chunks": list(range(0, max(0, u1_end - 1))),
        "hesitation_pause_chunks": [],
        "side_talk_chunks": [],
        "bc_target_windows": [],
    }


def run_simulation_suite(
    model_dir: Path,
    gates_path: Path,
    out_dir: Path,
    *,
    chat_client: MagpieChatClient,
    tts_client: MagpieTtsClient,
    total_episodes: int = 24,
    round_id: int = 1,
    seed: int = 20261225,
    extra_forbidden_norms: Optional[Set[str]] = None,
    precision: str = "f16",
    audio_temperature: float = 0.4,
    audio_rep_penalty: float = 1.2,
    audio_rep_window: int = 64,
    text_repetition_penalty: float = 1.1,
    speak_mode: str = "interleaved",
    first_clause_max_chars: int = 16,
    clause_max_chars: int = 24,
) -> Dict[str, Any]:
    """Run all 6 adversarial families live over native Rust/Metal `serve-p1a` WebSocket."""
    out_dir = Path(out_dir)
    wav_dir = out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    planned = plan_simulation_scenarios(
        chat_client,
        total_episodes=total_episodes,
        round_id=round_id,
        seed=seed,
        extra_forbidden_norms=extra_forbidden_norms,
        use_val_voices=False,
    )

    # Pre-warm static TTS clips in parallel (excluding dynamic reactive barge-in turn 2)
    tts_jobs: List[Tuple[str, str, float, int]] = []
    for sp in planned:
        v = sp["user_voice"]
        spd = float(sp.get("speed", 1.0))
        pit = int(sp.get("pitch", 0))
        fam = sp["family"]
        if fam == "multi_constraint_qa":
            tts_jobs.append((sp["user_text"], v, spd, pit))
        elif fam == "dynamic_barge_in":
            tts_jobs.append((sp["turn1_text"], v, spd, pit))
        elif fam == "hesitation_false_pause":
            tts_jobs.append((sp["part1"], v, spd, pit))
            tts_jobs.append((sp["part2"], v, spd, pit))
        elif fam == "side_talk_readdress":
            tts_jobs.append((sp["side_talk"], v, spd, pit))
            if sp.get("question"):
                tts_jobs.append((sp["question"], v, spd, pit))
        elif fam == "long_narrative_bc":
            for cl in sp["clauses"]:
                tts_jobs.append((cl, v, spd, pit))
            tts_jobs.append((sp["final_question"], v, spd, pit))
        elif fam == "hard_noise_idle" and sp.get("murmur_text"):
            tts_jobs.append((sp["murmur_text"], v, spd, pit))

    print(f"[Sim] Pre-synthesizing {len(tts_jobs)} cached TTS segments across {len(planned)} episodes...", flush=True)
    tts_client.synthesize_batch_mp3(tts_jobs)

    episodes_out: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    with ServeP1aServer(
        model_dir,
        gates_path,
        precision=precision,
        audio_temperature=audio_temperature,
        audio_rep_penalty=audio_rep_penalty,
        audio_rep_window=audio_rep_window,
        text_repetition_penalty=text_repetition_penalty,
        speak_mode=speak_mode,
        first_clause_max_chars=first_clause_max_chars,
        clause_max_chars=clause_max_chars,
        seed=seed,
    ) as srv:
        ws, ws_ready = srv.connect_ws(timeout=90.0)
        try:
            for idx, sp in enumerate(planned):
                ep_id = sp["episode_id"]
                fam = sp["family"]
                rng = np.random.default_rng(int(sp["seed"]))
                if idx > 0:
                    ws.reset(seed=int(sp["seed"]), audio_temperature=audio_temperature)

                if fam == "dynamic_barge_in":
                    run_res = _run_dynamic_barge_in_episode(ws, sp, chat_client, tts_client, rng)
                else:
                    comp = _compose_episode_input_audio(sp, tts_client, rng)
                    wav_16k = comp["wav_16k"]
                    n_chunks = comp["n_chunks"]
                    asst_chunks: List[np.ndarray] = []
                    chunk_logs: List[Dict[str, Any]] = []
                    events: List[Dict[str, Any]] = []
                    latencies_ms: List[float] = []
                    ttfas_ms: List[float] = []
                    text_parts: List[str] = []
                    bc_texts: List[str] = []

                    for c in range(n_chunks):
                        sl = wav_16k[c * IN_CHUNK_SAMPLES : (c + 1) * IN_CHUNK_SAMPLES]
                        telem, asst_pcm = _stream_single_chunk(ws, sl)
                        if asst_pcm.size < OUT_CHUNK_SAMPLES:
                            asst_pcm = np.pad(asst_pcm, (0, OUT_CHUNK_SAMPLES - asst_pcm.size))
                        elif asst_pcm.size > OUT_CHUNK_SAMPLES:
                            asst_pcm = asst_pcm[:OUT_CHUNK_SAMPLES]
                        asst_chunks.append(asst_pcm)
                        latencies_ms.append(float(telem.get("latency_ms", 0.0)))
                        if telem.get("ttfa_first_audio_ms") is not None:
                            ttfas_ms.append(float(telem["ttfa_first_audio_ms"]))
                        if telem.get("event"):
                            events.append({
                                "chunk": int(telem["chunk_index"]),
                                "event": telem["event"],
                                "state": telem["state"],
                                "flush_playback": bool(telem.get("flush_playback", False)),
                            })
                        td = telem.get("text_delta") or ""
                        if td:
                            if telem["state"] == "BACKCHANNEL":
                                bc_texts.append(td)
                            else:
                                text_parts.append(td)
                        chunk_logs.append({
                            "chunk": int(telem["chunk_index"]),
                            "state": telem["state"],
                            "event": telem.get("event"),
                            "flush_playback": bool(telem.get("flush_playback", False)),
                            "audio_samples": int(telem.get("audio_samples", 0)),
                            "text_delta": td,
                            "latency_ms": float(telem.get("latency_ms", 0.0)),
                        })

                    run_res = {
                        **comp,
                        "asst_wav_24k": np.concatenate(asst_chunks) if asst_chunks else np.zeros(0, dtype=np.float32),
                        "chunk_logs": chunk_logs,
                        "events": events,
                        "latencies_ms": latencies_ms,
                        "ttfas_ms": ttfas_ms,
                        "assistant_text": "".join(text_parts).strip(),
                        "all_assistant_text": "".join(text_parts).strip(),
                        "bc_texts": bc_texts,
                    }

                user_wav_path = wav_dir / f"{ep_id}_user16k.wav"
                asst_wav_path = wav_dir / f"{ep_id}_asst24k.wav"
                write_pcm_f32_wav(user_wav_path, run_res["wav_16k"], IN_SR)
                write_pcm_f32_wav(asst_wav_path, run_res["asst_wav_24k"], OUT_SR)

                # Extract active spoken audio segments only (for clean Stock ASR alignment!)
                spoken_mask_chunks = [cl["chunk"] for cl in run_res["chunk_logs"] if cl["state"] == "SPEAKING" and cl["audio_samples"] > 0]
                spoken_only_path = wav_dir / f"{ep_id}_asst24k_spoken.wav"
                if spoken_mask_chunks:
                    a24 = run_res["asst_wav_24k"]
                    segs = [
                        a24[c * OUT_CHUNK_SAMPLES : (c + 1) * OUT_CHUNK_SAMPLES]
                        for c in spoken_mask_chunks
                        if (c + 1) * OUT_CHUNK_SAMPLES <= a24.size
                    ]
                    if segs:
                        write_pcm_f32_wav(spoken_only_path, np.concatenate(segs), OUT_SR)
                    else:
                        spoken_only_path = asst_wav_path
                else:
                    spoken_only_path = None

                # Build canonical user intent text
                if fam == "multi_constraint_qa":
                    user_intent = sp["user_text"]
                elif fam == "dynamic_barge_in":
                    user_intent = f"第一轮：{sp['turn1_text']}；随后打断纠正：{run_res['reactive_barge_in_text']}"
                elif fam == "hesitation_false_pause":
                    user_intent = f"{sp['part1']} {sp['part2']}"
                elif fam == "side_talk_readdress":
                    user_intent = sp.get("question") or "(纯旁白，无须回答)"
                elif fam == "long_narrative_bc":
                    user_intent = "".join(sp["clauses"]) + sp["final_question"]
                else:
                    user_intent = "(无意图底噪/杂音，应全程静音)"

                lat_arr = sorted(run_res["latencies_ms"])
                p95_lat = lat_arr[min(len(lat_arr) - 1, int(0.95 * (len(lat_arr) - 1)))] if lat_arr else 0.0

                ep_record = {
                    "episode_id": ep_id,
                    "family": fam,
                    "topic": sp.get("topic", ""),
                    "user_voice": sp["user_voice"],
                    "noise_db": sp.get("noise_db"),
                    "user_intent": user_intent,
                    "constraints": sp.get("constraints", []),
                    "expected_key_points": sp.get("expected_key_points", ""),
                    "user_wav_16k": str(user_wav_path),
                    "asst_wav_24k": str(asst_wav_path),
                    "asst_wav_24k_spoken": str(spoken_only_path) if spoken_only_path else None,
                    "n_chunks": run_res["n_chunks"],
                    "user_spans": run_res["user_spans"],
                    "forbidden_silent_chunks": run_res["forbidden_silent_chunks"],
                    "hesitation_pause_chunks": run_res.get("hesitation_pause_chunks", []),
                    "side_talk_chunks": run_res.get("side_talk_chunks", []),
                    "bc_target_windows": run_res.get("bc_target_windows", []),
                    "expected_speak_after_chunk": run_res.get("expected_speak_after_chunk"),
                    "barge_in_inject_chunk": run_res.get("barge_in_inject_chunk"),
                    "barge_in_yield_chunk": run_res.get("barge_in_yield_chunk"),
                    "barge_in_flush_chunk": run_res.get("barge_in_flush_chunk"),
                    "assistant_was_speaking_at_barge": run_res.get("assistant_was_speaking_at_barge"),
                    "reactive_barge_in_text": run_res.get("reactive_barge_in_text"),
                    "turn1_assistant_text": run_res.get("turn1_assistant_text"),
                    "assistant_text": run_res["assistant_text"],
                    "all_assistant_text": run_res["all_assistant_text"],
                    "bc_texts": run_res["bc_texts"],
                    "events": run_res["events"],
                    "chunk_logs": run_res["chunk_logs"],
                    "ttfas_ms": run_res["ttfas_ms"],
                    "latency_p95_ms": round(float(p95_lat), 2),
                    "rtf_p95": round(float(p95_lat) / 160.0, 4),
                }
                episodes_out.append(ep_record)
                ev_str = " | ".join(f"{e['event']}@{e['chunk']}" for e in run_res["events"][:6])
                print(
                    f"  [Sim {idx+1:02d}/{len(planned)} {ep_id}] p95={p95_lat:.1f}ms evs=[{ev_str}] "
                    f"A={run_res['assistant_text'][:48]!r}",
                    flush=True,
                )
        finally:
            ws.close()

    manifest = {
        "round_id": round_id,
        "model_dir": str(model_dir),
        "gates_path": str(gates_path),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "total_episodes": len(episodes_out),
        "tts_stats": dict(tts_client.stats),
        "episodes": episodes_out,
    }
    out_json = out_dir / "sim_trajectories.json"
    out_json.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def build_rotating_unseen_canary(
    out_dir: Path,
    *,
    chat_client: MagpieChatClient,
    tts_client: MagpieTtsClient,
    round_id: int = 1,
    n_episodes: int = 30,
    seed: int = 20270501,
    extra_forbidden_norms: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """Build a fresh per-round unseen canary set in exact `eval-p1a` JSONL schema.

    Uses `VAL_USER_VOICES` (disjoint from E01-E10 OOD voices AND disjoint from 20 RSI train voices),
    balanced across all 6 adversarial families (default 6 x 5 = 30 episodes), and freshly generated
    topics guaranteed disjoint from both locked blind sets and Round XX training.
    """
    out_dir = Path(out_dir)
    wavs_dir = out_dir / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)
    test_jsonl = out_dir / "test.jsonl"
    meta_json = out_dir / "canary_meta.json"

    if test_jsonl.is_file() and meta_json.is_file():
        return json.loads(meta_json.read_text(encoding="utf-8"))

    planned = plan_simulation_scenarios(
        chat_client,
        total_episodes=n_episodes,
        round_id=round_id + 500,  # distinct seed namespace from sim
        seed=seed,
        extra_forbidden_norms=extra_forbidden_norms,
        use_val_voices=True,
        balanced=True,
    )

    # Pre-synthesize all canary TTS clips concurrently with sha256 cache reuse
    canary_tts_jobs: List[Tuple[str, str, float, int]] = []
    for sp in planned:
        v = sp["user_voice"]
        spd = float(sp.get("speed", 1.0))
        pit = int(sp.get("pitch", 0))
        fam = sp["family"]
        if fam == "multi_constraint_qa":
            canary_tts_jobs.append((sp["user_text"], v, spd, pit))
        elif fam == "dynamic_barge_in":
            canary_tts_jobs.append((sp["turn1_text"], v, spd, pit))
            canary_tts_jobs.append((sp["fallback_barge_in"], v, spd, pit))
        elif fam == "hesitation_false_pause":
            canary_tts_jobs.append((sp["part1"], v, spd, pit))
            canary_tts_jobs.append((sp["part2"], v, spd, pit))
        elif fam == "side_talk_readdress":
            canary_tts_jobs.append((sp["side_talk"], v, spd, pit))
            if sp.get("question"):
                canary_tts_jobs.append((sp["question"], v, spd, pit))
        elif fam == "long_narrative_bc":
            for cl in sp["clauses"]:
                canary_tts_jobs.append((cl, v, spd, pit))
            canary_tts_jobs.append((sp["final_question"], v, spd, pit))
        elif fam == "hard_noise_idle" and sp.get("murmur_text"):
            canary_tts_jobs.append((sp["murmur_text"], v, spd, pit))

    print(
        f"[Canary] Pre-synthesizing {len(canary_tts_jobs)} cached TTS clips for "
        f"{len(planned)} balanced unseen canary episodes...",
        flush=True,
    )
    tts_client.synthesize_batch_mp3(canary_tts_jobs)

    records: List[Dict[str, Any]] = []
    canary_norms: List[str] = []

    for idx, sp in enumerate(planned):
        rng = np.random.default_rng(int(sp["seed"]))
        fam = sp["family"]
        ep_id = sp["episode_id"]
        voice = sp["user_voice"]
        speed = float(sp.get("speed", 1.0))
        pitch = int(sp.get("pitch", 0))
        noise_db = sp.get("noise_db")

        # For eval-p1a compatibility, map 6 RSI families -> eval-p1a families
        if fam == "dynamic_barge_in":
            # Build a deterministic 2-turn barge-in episode for native `eval-p1a`
            lead = 6
            u1 = _pad_to_chunk_multiple(trim_silence_f32(tts_client.synthesize_pcm_f32(sp["turn1_text"], voice, sample_rate=IN_SR, speed=speed, pitch=pitch)))
            u2 = _pad_to_chunk_multiple(trim_silence_f32(tts_client.synthesize_pcm_f32(sp["fallback_barge_in"], voice, sample_rate=IN_SR, speed=speed, pitch=pitch)))
            u1_ch = u1.size // IN_CHUNK_SAMPLES
            u2_ch = u2.size // IN_CHUNK_SAMPLES
            asst_gap_ch = 24  # ~3.84 s while assistant speaks, then user interrupts
            tail_ch = 48
            wav_16k = np.concatenate([
                np.zeros(lead * IN_CHUNK_SAMPLES, dtype=np.float32),
                u1,
                np.zeros(asst_gap_ch * IN_CHUNK_SAMPLES, dtype=np.float32),
                u2,
                np.zeros(tail_ch * IN_CHUNK_SAMPLES, dtype=np.float32),
            ])
            wav_16k = add_room_noise_f32(wav_16k, noise_db, rng)
            n_ch = wav_16k.size // IN_CHUNK_SAMPLES
            u1_s, u1_e = lead, lead + u1_ch
            bi_on = u1_e + asst_gap_ch
            u2_e = bi_on + u2_ch
            eval_family = "barge_in"
            user_active = list(range(u1_s, u1_e)) + list(range(bi_on, u2_e))
            user_transcripts = [
                {"span_id": f"{ep_id}_u1", "kind": "user_speech", "start_chunk": u1_s, "end_chunk": u1_e, "text": sp["turn1_text"]},
                {"span_id": f"{ep_id}_u2", "kind": "user_speech", "start_chunk": bi_on, "end_chunk": u2_e, "text": sp["fallback_barge_in"]},
            ]
            # Expected spoken ranges
            spoken_ranges = [(u1_e + 1, bi_on + 2), (u2_e + 1, min(n_ch - 4, u2_e + 34))]
            side_talk_chunks: List[int] = []
            bc_chunks: List[int] = []
            hesitation_chunks: List[int] = []
            bi_events = [{"event_id": f"{ep_id}_bi", "onset_chunk": bi_on, "yield_chunk": bi_on + 2, "pivot_start_chunk": u2_e + 1}]
            user_intent = f"{sp['turn1_text']}（随后打断：{sp['fallback_barge_in']}）"
        else:
            comp = _compose_episode_input_audio(sp, tts_client, rng)
            wav_16k = comp["wav_16k"]
            n_ch = comp["n_chunks"]
            user_active = []
            user_transcripts = []
            for j, (s0, s1, txt) in enumerate(comp["user_spans"]):
                user_active.extend(range(s0, s1))
                user_transcripts.append({"span_id": f"{ep_id}_u{j+1}", "kind": "user_speech", "start_chunk": s0, "end_chunk": s1, "text": txt})
            side_talk_chunks = comp.get("side_talk_chunks", [])
            hesitation_chunks = comp.get("hesitation_pause_chunks", [])
            bc_chunks = []
            for b0, b1 in comp.get("bc_target_windows", []):
                bc_chunks.extend(range(max(0, b0), min(n_ch, b1)))
            bi_events = []
            exp_spk = comp.get("expected_speak_after_chunk")
            if exp_spk is not None and exp_spk + 2 < n_ch:
                spoken_ranges = [(exp_spk + 1, min(n_ch - 4, exp_spk + 36))]
            else:
                spoken_ranges = []
            eval_family = {
                "multi_constraint_qa": "open_qa",
                "hesitation_false_pause": "open_qa",
                "side_talk_readdress": "side_talk",
                "long_narrative_bc": "backchannel",
                "hard_noise_idle": "idle_wait",
            }[fam]
            if fam == "multi_constraint_qa":
                user_intent = sp["user_text"]
            elif fam == "hesitation_false_pause":
                user_intent = f"{sp['part1']} {sp['part2']}"
            elif fam == "side_talk_readdress":
                user_intent = sp.get("question") or "(纯旁白)"
            elif fam == "long_narrative_bc":
                user_intent = "".join(sp["clauses"]) + sp["final_question"]
            else:
                user_intent = "(底噪静音)"

        wav_rel = f"wavs/{ep_id}.wav"
        write_pcm_f32_wav(out_dir / wav_rel, wav_16k, IN_SR)

        spoken_set: Set[int] = set()
        for a0, a1 in spoken_ranges:
            spoken_set.update(range(a0, a1))
        bc_set = set(bc_chunks)
        silent_indices = [c for c in range(n_ch) if c not in spoken_set and c not in bc_set]

        dummy_frames = [{"codes": [0] * 12}, {"codes": [0] * 12}]
        chunks_payload = []
        for c in range(n_ch):
            if c in spoken_set:
                out_obj = {"audio": {"kind": "spoken", "frames": dummy_frames}, "spoken_text": ""}
            elif c in bc_set:
                out_obj = {"audio": {"kind": "spoken", "frames": dummy_frames}, "spoken_text": "嗯"}
            else:
                out_obj = {"audio": {"kind": "silent"}, "spoken_text": ""}
            chunks_payload.append({
                "chunk_index": c,
                "timestamp_ms": c * 160,
                "input": {"audio_in_tokens": [0, 0]},
                "output": out_obj,
            })

        rec = {
            "episode_id": ep_id,
            "split": "canary",
            "family": eval_family,
            "rsi_family": fam,
            "topic": sp.get("topic", ""),
            "user_voice": f"minimax_{voice}",
            "assistant_voice": f"minimax_{ASSISTANT_VOICE}",
            "audio_in_wav": wav_rel,
            "user_intent": user_intent,
            "constraints": sp.get("constraints", []),
            "expected_key_points": sp.get("expected_key_points", ""),
            "annotations": {
                "user_active_chunks": sorted(set(user_active)),
                "user_transcripts": user_transcripts,
                "listening_silent_chunk_indices": silent_indices,
                "side_talk_chunks": side_talk_chunks,
                "hesitation_pause_chunks": hesitation_chunks,
                "backchannel_chunk_indices": sorted(bc_set),
                "multi_events": {"barge_ins": bi_events, "delegations": [], "partials": [], "finals": []},
                "barge_in_onset_chunk": bi_events[0]["onset_chunk"] if bi_events else None,
                "assistant_yield_chunk": bi_events[0]["yield_chunk"] if bi_events else None,
            },
            "chunks": chunks_payload,
        }
        records.append(rec)
        for u in user_transcripts:
            nt = normalize_text(u["text"])
            if nt:
                canary_norms.append(nt)

    assert_zero_leakage(records, context="rotating_canary_final", allow_val_voices=True, extra_forbidden_norms=extra_forbidden_norms)

    with test_jsonl.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    meta = {
        "round_id": round_id,
        "test_jsonl": str(test_jsonl),
        "dataset_dir": str(out_dir),
        "n_episodes": len(records),
        "family_counts": {
            fam: sum(1 for r in records if r["rsi_family"] == fam)
            for fam in SCENARIO_FAMILIES
        },
        "episode_ids": [r["episode_id"] for r in records],
        "canary_norm_texts": sorted(set(canary_norms)),
    }
    meta_json.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta
