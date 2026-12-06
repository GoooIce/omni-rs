"""Deterministic All-Omni Trilingual (ZH / EN / JA) dataset & media generator.

Covers all 5 LFM3-Omni modalities across Chinese, English, and Japanese with
strictly disjoint splits (`train=0`, `val=1_000_000`, `test=2_000_000`):
  1. `text_reason`  : multi-step Python trace / graph walk / register machine (ZH/EN/JA)
  2. `image_reason` : bar-chart ledger arithmetic + colored shape-number grid (ZH/EN/JA)
  3. `audio_asr`    : natural sentences spoken in ZH/EN/JA (disjoint train/test pools)
  4. `audio_qa`     : spoken 3-step mental math & state updates in ZH/EN/JA
  5. `video_av`     : 6-frame @ 2fps MP4 + soundtrack (multi-frame + audio-visual)
  6. `speech_out`   : official TTS & Interleaved prompts in ZH/EN/JA (disjoint pools)
  7. `text_ret`     : general bilingual/trilingual QA, translation & coding retention

TTS backend auto-selects:
  - `edge-tts` (Colab/Linux neural voices: Xiaoxiao ZH, Jenny EN, Nanami JA)
  - macOS `say` (Tingting ZH, Samantha EN, Kyoko JA)
  - `gtts` fallback if `edge-tts` is unavailable on Linux.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import io
import json
import os
import platform
import random
import re
import shutil
import subprocess
import tempfile
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SPLIT_SEED: Dict[str, int] = {
    "train": 0,
    "val": 1_000_000,
    "test": 2_000_000,
}

LANGS: Tuple[str, ...] = ("zh", "en", "ja")

LANG_NAMES: Dict[str, Dict[str, str]] = {
    "zh": {"asr": "Chinese", "tts": "Chinese"},
    "en": {"asr": "English", "tts": "American English"},
    "ja": {"asr": "Japanese", "tts": "Japanese"},
}

EDGE_VOICES: Dict[str, str] = {
    "zh": "zh-CN-XiaoxiaoNeural",
    "en": "en-US-JennyNeural",
    "ja": "ja-JP-NanamiNeural",
}

MAC_VOICES: Dict[str, str] = {
    "zh": "Tingting",
    "en": "Samantha",
    "ja": "Kyoko",
}

FONT_CANDIDATES: Tuple[str, ...] = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)


def _find_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in FONT_CANDIDATES:
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# 1. Text Multi-Step Latent Reasoning (ZH / EN / JA)
# ---------------------------------------------------------------------------


def gen_text_trace(rng: random.Random, lang: str, difficulty: str = "medium") -> Dict[str, str]:
    a = rng.randint(1, 9)
    b = [rng.randint(1, 5) for _ in range(3)]
    lines = [f"a = {a}", f"b = {b}"]
    n_ops = rng.randint(2, 3) if difficulty == "easy" else rng.randint(3, 5)
    for _ in range(n_ops):
        kind = rng.choice(["for", "if", "append", "mod"])
        if kind == "for":
            k = rng.randint(2, 4)
            step = rng.randint(1, 3)
            body = rng.choice(["a = a + i", f"a = a + i * {step}", "b.append(a + i)", "a = a - i"])
            lines.extend([f"for i in range({k}):", f"    {body}"])
        elif kind == "if":
            c = rng.randint(2, 4)
            lines.extend(
                [
                    f"if a % {c} == 0:",
                    f"    a = a + {rng.randint(1, 5)}",
                    "else:",
                    f"    a = a - {rng.randint(1, 4)}",
                ]
            )
        elif kind == "append":
            lines.append(f"b.append(a + {rng.randint(1, 4)})")
        else:
            m = rng.choice([5, 7, 9, 11])
            lines.append(f"a = (a * {rng.randint(2, 3)} + {rng.randint(1, 5)}) % {m}")

    expr = rng.choice(["a", "a + len(b)", "a + b[-1]", "a + sum(b)"])
    lines.append(f"print({expr})")
    code = "\n".join(lines)
    buf = io.StringIO()
    exec(
        code,
        {
            "__builtins__": {"range": range, "len": len, "sum": sum},
            "print": lambda *x: buf.write(" ".join(map(str, x))),
        },
    )
    ans = buf.getvalue().strip()
    if lang == "zh":
        prompt = f"追踪下面 Python 代码的执行结果，只回复最终打印的整数。\n```python\n{code}\n```"
    elif lang == "ja":
        prompt = f"次のPythonコードの実行結果を追跡し、出力される整数のみを答えてください。\n```python\n{code}\n```"
    else:
        prompt = f"Trace the Python code and reply with only the printed integer.\n```python\n{code}\n```"
    return {"modality": "text_reason", "subtask": "trace", "lang": lang, "prompt": prompt, "answer": ans}


def gen_text_graph(rng: random.Random, lang: str) -> Dict[str, str]:
    if rng.random() < 0.5:
        n = rng.randint(6, 10)
        perm = list(range(n))
        rng.shuffle(perm)
        nxt = {i: perm[i] for i in range(n)}
        start = rng.randrange(n)
        hops = rng.randint(3, 6)
        cur = start
        for _ in range(hops):
            cur = nxt[cur]
        mapping = ", ".join(f"{k}->{nxt[k]}" for k in range(n))
        if lang == "zh":
            prompt = f"给定指针映射（{mapping}），从节点 {start} 出发连续跳转 {hops} 步。只回复最终节点编号整数。"
        elif lang == "ja":
            prompt = f"ポインタ写像（{mapping}）が与えられています。ノード {start} から {hops} 回移動した後の最終ノード番号を整数のみで答えてください。"
        else:
            prompt = f"Given the pointer map ({mapping}), start at node {start} and follow {hops} hops. Reply with only the final node integer."
        return {"modality": "text_reason", "subtask": "graph", "lang": lang, "prompt": prompt, "answer": str(cur)}

    n = rng.randint(6, 10)
    edges = set()
    for u in range(n):
        for _ in range(rng.randint(1, 2)):
            v = rng.randrange(n)
            if v != u:
                edges.add((u, v))
    edges_sorted = sorted(edges)
    s, t = rng.sample(range(n), 2)
    adj: Dict[int, List[int]] = {u: [] for u in range(n)}
    for u, v in edges_sorted:
        adj[u].append(v)
    dist = {s: 0}
    frontier = [s]
    while frontier:
        nf = []
        for u in frontier:
            for v in adj[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1
                    nf.append(v)
        frontier = nf
    ans = str(dist.get(t, -1))
    edge_str = ", ".join(f"{u}->{v}" for u, v in edges_sorted)
    if lang == "zh":
        prompt = f"有向图节点 0..{n - 1} 的边为：{edge_str}。从 {s} 到 {t} 的最短路径长度是多少（不可达回复 -1）？只回复整数。"
    elif lang == "ja":
        prompt = f"ノード 0..{n - 1} の有向グラフの辺は {edge_str} です。{s} から {t} への最短経路長（到達不可なら -1）を整数のみで答えてください。"
    else:
        prompt = f"Directed graph on nodes 0..{n - 1} with edges: {edge_str}. What is the shortest path length from {s} to {t} (reply -1 if unreachable)? Reply with only the integer."
    return {"modality": "text_reason", "subtask": "graph", "lang": lang, "prompt": prompt, "answer": ans}


def gen_text_register(rng: random.Random, lang: str) -> Dict[str, str]:
    regs = {f"R{i}": rng.randint(1, 9) for i in range(4)}
    names = ["R0", "R1", "R2", "R3"]
    init_line = f"R0={regs['R0']}, R1={regs['R1']}, R2={regs['R2']}, R3={regs['R3']}"
    steps_lines = [init_line]
    for idx in range(1, rng.randint(4, 6) + 1):
        dst, src = rng.choice(names), rng.choice(names)
        op = rng.choice(["add", "sub", "mul_mod", "swap"])
        if op == "add":
            k = rng.randint(1, 5)
            regs[dst] = regs[dst] + regs[src] + k
            steps_lines.append(f"{idx}. {dst} = {dst} + {src} + {k}")
        elif op == "sub":
            regs[dst] = regs[dst] - regs[src]
            steps_lines.append(f"{idx}. {dst} = {dst} - {src}")
        elif op == "mul_mod":
            m = rng.choice([7, 11, 13])
            regs[dst] = (regs[dst] * 2 + regs[src]) % m
            steps_lines.append(f"{idx}. {dst} = ({dst} * 2 + {src}) % {m}")
        else:
            other = rng.choice([r for r in names if r != dst])
            regs[dst], regs[other] = regs[other], regs[dst]
            steps_lines.append(f"{idx}. swap({dst}, {other})")
    target = rng.choice(names)
    prog = "\n".join(steps_lines)
    if lang == "zh":
        prompt = f"按顺序执行下面寄存器程序，只回复寄存器 {target} 的最终整数值。\n{prog}"
    elif lang == "ja":
        prompt = f"次のレジスタプログラムを順に実行し、レジスタ {target} の最終的な整数値のみを答えてください。\n{prog}"
    else:
        prompt = f"Execute the register program step by step and reply with only the final integer value of {target}.\n{prog}"
    return {"modality": "text_reason", "subtask": "register", "lang": lang, "prompt": prompt, "answer": str(regs[target])}


# ---------------------------------------------------------------------------
# 2. Image Multi-Step Visual Reasoning (ZH / EN / JA)
# ---------------------------------------------------------------------------

CHART_LABELS: Dict[str, List[Tuple[str, str, str, str]]] = {
    "zh": [
        ("苹果", "香蕉", "橙子", "葡萄"),
        ("北京", "上海", "广州", "成都"),
        ("周一", "周二", "周三", "周四"),
        ("甲组", "乙组", "丙组", "丁组"),
    ],
    "en": [
        ("Apple", "Banana", "Orange", "Grape"),
        ("North", "South", "East", "West"),
        ("Mon", "Tue", "Wed", "Thu"),
        ("TeamA", "TeamB", "TeamC", "TeamD"),
    ],
    "ja": [
        ("りんご", "バナナ", "みかん", "ぶどう"),
        ("東京", "大阪", "京都", "札幌"),
        ("月曜", "火曜", "水曜", "木曜"),
        ("A班", "B班", "C班", "D班"),
    ],
}

COLOR_INFO: List[Tuple[Tuple[int, int, int], Dict[str, str]]] = [
    ((220, 68, 55), {"zh": "红色", "en": "red", "ja": "赤色"}),
    ((52, 120, 224), {"zh": "蓝色", "en": "blue", "ja": "青色"}),
    ((46, 168, 86), {"zh": "绿色", "en": "green", "ja": "緑色"}),
]

SHAPE_NAMES: List[Tuple[str, Dict[str, str]]] = [
    ("circle", {"zh": "圆形", "en": "circles", "ja": "丸"}),
    ("square", {"zh": "方形", "en": "squares", "ja": "四角"}),
]


def _render_bar_chart(path: Path, labels: Sequence[str], values: Sequence[int], lang: str) -> None:
    img = Image.new("RGB", (448, 320), (250, 250, 252))
    draw = ImageDraw.Draw(img)
    font_title = _find_font(22)
    font_lbl = _find_font(18)
    title = {"zh": "数据统计图", "en": "Category Counts", "ja": "カテゴリ集計"}[lang]
    draw.text((24, 14), title, fill=(25, 25, 30), font=font_title)

    palette = [(66, 133, 244), (234, 67, 53), (52, 168, 83), (251, 188, 5)]
    max_v = max(values) + 5
    base_y = 264
    top_y = 64
    bar_w = 64
    gap = 34
    start_x = 46

    draw.line([(32, base_y), (420, base_y)], fill=(90, 90, 100), width=2)
    for i, (lbl, val) in enumerate(zip(labels, values)):
        x0 = start_x + i * (bar_w + gap)
        h = int((val / max_v) * (base_y - top_y))
        y0 = base_y - max(10, h)
        draw.rectangle([x0, y0, x0 + bar_w, base_y], fill=palette[i % len(palette)], outline=(40, 40, 45), width=2)
        draw.text((x0 + 14, y0 - 26), str(val), fill=(20, 20, 25), font=font_lbl)
        draw.text((x0 + 4, base_y + 10), lbl, fill=(30, 30, 35), font=font_lbl)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def _render_shape_grid(
    path: Path,
    cells: Sequence[Tuple[int, str, int]],  # (color_idx, shape, number)
) -> None:
    img = Image.new("RGB", (420, 336), (252, 252, 252))
    draw = ImageDraw.Draw(img)
    font_num = _find_font(24)
    cw, ch = 120, 96
    ox, oy = 30, 24
    for idx, (cidx, shape, num) in enumerate(cells):
        r, c = divmod(idx, 3)
        x0 = ox + c * cw + 14
        y0 = oy + r * ch + 10
        x1 = x0 + 84
        y1 = y0 + 74
        rgb = COLOR_INFO[cidx][0]
        if shape == "circle":
            draw.ellipse([x0, y0, x1, y1], fill=rgb, outline=(30, 30, 30), width=2)
        else:
            draw.rectangle([x0, y0, x1, y1], fill=rgb, outline=(30, 30, 30), width=2)
        draw.text((x0 + 28, y0 + 22), str(num), fill=(255, 255, 255), font=font_num)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def gen_image_item(rng: random.Random, lang: str, img_path: Path) -> Dict[str, str]:
    sys_prompt = "Answer questions about the provided image. Base every answer only on what can be seen."
    if rng.random() < 0.55:
        labels = list(rng.choice(CHART_LABELS[lang]))
        values = [rng.randint(5, 45) for _ in range(4)]
        _render_bar_chart(img_path, labels, values, lang)
        op = rng.choice(["add_sub", "top2_sum", "max_min"])
        if op == "add_sub":
            i, j, k = rng.sample(range(4), 3)
            ans = values[i] + values[j] - values[k]
            if lang == "zh":
                q = f"看图计算：{labels[i]} 加上 {labels[j]} 再减去 {labels[k]} 等于多少？只回复整数。"
            elif lang == "ja":
                q = f"図を見て計算してください：{labels[i]} に {labels[j]} を足して {labels[k]} を引いた値はいくつですか？整数のみで答えてください。"
            else:
                q = f"From the chart, compute {labels[i]} + {labels[j]} - {labels[k]}. Reply with only the integer."
        elif op == "top2_sum":
            svals = sorted(values, reverse=True)
            ans = svals[0] + svals[1]
            if lang == "zh":
                q = "看图计算数值最大的两项之和是多少？只回复整数。"
            elif lang == "ja":
                q = "図の中で最も大きい2つの値の合計はいくつですか？整数のみで答えてください。"
            else:
                q = "What is the sum of the two largest values in the chart? Reply with only the integer."
        else:
            ans = max(values) - min(values)
            if lang == "zh":
                q = "看图计算最大值与最小值之差是多少？只回复整数。"
            elif lang == "ja":
                q = "図の最大値と最小値の差はいくつですか？整数のみで答えてください。"
            else:
                q = "What is the difference between the largest and smallest values in the chart? Reply with only the integer."
        return {
            "modality": "image_reason",
            "subtask": f"chart_{op}",
            "lang": lang,
            "system": sys_prompt,
            "image": str(img_path),
            "prompt": q,
            "answer": str(ans),
        }

    # Shape-number 3x3 grid conditional sum
    target_c = rng.randrange(len(COLOR_INFO))
    target_s_idx = rng.randrange(len(SHAPE_NAMES))
    target_shape = SHAPE_NAMES[target_s_idx][0]
    cells: List[Tuple[int, str, int]] = []
    # Guarantee 2-4 matching targets
    match_positions = set(rng.sample(range(9), rng.randint(2, 4)))
    for pos in range(9):
        num = rng.randint(1, 15)
        if pos in match_positions:
            cells.append((target_c, target_shape, num))
        else:
            c = rng.randrange(len(COLOR_INFO))
            s = rng.choice(["circle", "square"])
            if c == target_c and s == target_shape:
                c = (c + 1) % len(COLOR_INFO)
            cells.append((c, s, num))
    _render_shape_grid(img_path, cells)
    ans = sum(num for (c, s, num) in cells if c == target_c and s == target_shape)
    cname = COLOR_INFO[target_c][1][lang]
    sname = SHAPE_NAMES[target_s_idx][1][lang]
    if lang == "zh":
        q = f"把图中所有{cname}{sname}里面的数字加起来，总和是多少？只回复整数。"
    elif lang == "ja":
        q = f"図の中のすべての{cname}の{sname}に書かれた数字の合計はいくつですか？整数のみで答えてください。"
    else:
        q = f"Add up all numbers inside the {cname} {sname} in the image. Reply with only the integer."
    return {
        "modality": "image_reason",
        "subtask": "grid_sum",
        "lang": lang,
        "system": sys_prompt,
        "image": str(img_path),
        "prompt": q,
        "answer": str(ans),
    }


# ---------------------------------------------------------------------------
# 3. Trilingual ASR & Speech-Out Sentences (Disjoint Train vs Test Pools)
# ---------------------------------------------------------------------------

ASR_TRAIN_SENTENCES: Dict[str, List[str]] = {
    "zh": [
        "今天早晨的阳光照在湖面上显得格外明亮。",
        "请帮我把明天上午九点的会议改到下午两点。",
        "这款本地推理引擎可以直接在笔记本电脑上离线运行。",
        "雨停之后山谷里升起了一层薄薄的白色雾气。",
        "我们需要在发布版本之前完成全部数值回归测试。",
        "火车站东出口左转两百米就能看到公交站台。",
        "厨师在汤里加入了新鲜的姜片和少许胡椒粉。",
        "数据缓存机制可以显著减少重复计算带来的延迟。",
        "今年秋天的银杏叶比往年黄得更早一些。",
        "请在提交代码前检查格式化工具是否全部通过。",
        "图书馆三楼的阅览室每天晚上十点准时关闭。",
        "这台服务器配备了充足的显存来加载多模态模型。",
        "微风吹过稻田发出沙沙的声响非常治愈。",
        "我们计划在周末骑自行车沿着河边绿道逛一圈。",
        "请确认音频采样率已经统一转换为一万六千赫兹。",
        "昨晚的雷阵雨把空气中的灰尘冲洗得干干净净。",
        "团队决定把核心模块的接口拆分成更清晰的层次。",
        "超市门口新开的面包店每天下午都会烤法棍。",
        "通过增加中间层的循环次数可以加深模型隐式推理。",
        "请把实验记录和评估报告整理到指定输出目录。",
        "早班飞机因为大雾延误了大约四十分钟起飞。",
        "这首钢琴曲的旋律轻柔而富有节奏变化。",
        "系统检测到磁盘空间不足时会自动暂停后台任务。",
        "他在笔记本上认真记下了每一组对照实验的参数。",
        "清晨的咖啡香气让整个工作室都清醒了许多。",
        "博物馆正在展出两百年前的航海地图和罗盘。",
        "不要忘记在离开实验室前关闭空调和电源。",
        "语音编码器将连续波形压缩成离散的声学码本。",
        "公园里的荷花盛开吸引了不少摄影爱好者。",
        "我们用统一的校验脚本验证了所有权重文件的哈希值。",
    ],
    "en": [
        "The morning sunlight reflected brightly across the quiet mountain lake.",
        "Please reschedule tomorrow's nine o'clock design review to two in the afternoon.",
        "This local inference engine runs multimodal models completely offline on a laptop.",
        "A thin layer of white mist rose from the valley right after the rain stopped.",
        "We must finish every numerical regression test before tagging the release.",
        "Turn left at the east station exit and walk two hundred meters to the bus stop.",
        "The chef added fresh sliced ginger and a pinch of black pepper to the broth.",
        "Prefix caching significantly reduces latency by avoiding redundant computation.",
        "The ginkgo leaves turned bright yellow earlier than usual this autumn.",
        "Please make sure the code formatter passes before committing your changes.",
        "The reading room on the third floor of the library closes promptly at ten.",
        "This workstation has plenty of unified memory for large multimodal checkpoints.",
        "A gentle breeze moved across the rice fields with a calm rustling sound.",
        "We plan to ride bicycles along the riverside trail this coming weekend.",
        "Verify that every input audio clip is resampled to sixteen kilohertz mono.",
        "Last night's thunderstorm washed the dust completely out of the city air.",
        "The team refactored the core module into cleaner and smaller interfaces.",
        "The new bakery near the market bakes sourdough loaves every afternoon.",
        "Looping the middle transformer layers increases effective depth without extra weights.",
        "Save all evaluation reports and training logs inside the artifacts directory.",
        "The early morning flight was delayed forty minutes due to dense coastal fog.",
        "The piano piece moved gently from a quiet opening into a lively finale.",
        "Background training pauses automatically whenever the user returns to the keyboard.",
        "He wrote down the exact hyperparameters for each ablation arm in his notebook.",
        "The aroma of freshly brewed coffee filled the small engineering studio.",
        "The maritime museum is displaying compasses and charts from two centuries ago.",
        "Remember to switch off the studio lights and monitors before locking up.",
        "The audio codec compresses raw waveforms into discrete acoustic codebook frames.",
        "Blooming lotus flowers in the park attracted photographers all afternoon.",
        "Our verification script checks the cryptographic digest of every adapter file.",
    ],
    "ja": [
        "今朝の太陽の光が静かな湖面に明るく反射しています。",
        "明日の午前九時の会議を午後二時に変更してください。",
        "このローカル推論エンジンはノートパソコン上でオフライン動作します。",
        "雨がやんだ直後に谷間から薄い白い霧が立ち上りました。",
        "リリース前にすべての数値回帰テストを完了する必要があります。",
        "駅の東口を出て左へ二百メートル歩くとバス停が見えます。",
        "料理長はスープに新鮮な生姜と少しの黒胡椒を加えました。",
        "キャッシュ機構によって重複計算の遅延を大きく減らせます。",
        "今年の秋は例年より早くイチョウの葉が黄色く色づきました。",
        "コードをコミットする前にフォーマッタの検査を通してください。",
        "図書館三階の閲覧室は毎晩十時に閉館します。",
        "このマシンにはマルチモーダルモデルを載せる十分なメモリがあります。",
        "穏やかな風が田んぼを吹き抜けて心地よい音を立てています。",
        "今週末は川沿いのサイクリングコースを走る予定です。",
        "入力音声はすべて一万六千ヘルツのモノラルに変換してください。",
        "昨夜の雷雨で街の空気の埃がきれいに洗い流されました。",
        "チームは中核モジュールのインターフェースをより明確に整理しました。",
        "市場の近くにできたパン屋は毎午後フランスパンを焼いています。",
        "中間層を繰り返し実行すると重みを増やさず計算深度を深められます。",
        "実験ログと評価レポートはすべて指定フォルダに保存してください。",
        "早朝の便は濃い霧のため約四十分遅れて離陸しました。",
        "そのピアノ曲は静かな旋律から軽やかな展開へと移り変わります。",
        "ユーザーが戻るとバックグラウンド学習は自動的に一時停止します。",
        "彼は各アブレーション実験の設定値を丁寧にノートへ記録しました。",
        "淹れたてのコーヒーの香りが小さな開発室に広がっています。",
        "博物館では二百年前の航海図と羅針盤が展示されています。",
        "退室する前に照明と電源を切るのを忘れないでください。",
        "音声コーデックは連続波形を離散的なコードブックに変換します。",
        "公園の蓮の花が満開になり多くの写真家が訪れました。",
        "検証スクリプトですべての重みファイルのハッシュ値を確認しました。",
    ],
}

ASR_TEST_SENTENCES: Dict[str, List[str]] = {
    "zh": [
        "今天下午三点半我们在会议室讨论模型评测方案。",
        "海风轻轻吹拂着岸边的松树发出低沉的涛声。",
        "请把这段中文和日语的测试样本分别保存好。",
        "新修的跨海大桥大大缩短了两座城市之间的通勤时间。",
        "他在白板上画出了三混合架构每一层的连接方式。",
        "傍晚的晚霞把整片天空染成了温暖的橘红色。",
        "这个开源适配器只有三十兆字节却能提升多步推理。",
        "请注意保持麦克风距离嘴巴大约二十厘米左右。",
        "秋风起时山坡上的枫叶渐渐变成深红色。",
        "本地语音合成可以在生成第一帧后立刻开始播放。",
        "明天预报有小雪出门记得多穿一件防风外套。",
        "我们对比了单轮推理与三轮循环推理在复杂任务上的差异。",
        "茶馆里的茉莉花茶散发着淡淡的清香。",
        "这组对照实验证明了跨轮隐藏状态传递的实际作用。",
        "请检查网络连接并确认云端计算实例已经就绪。",
    ],
    "en": [
        "We are meeting in the conference room at three thirty to review the benchmark.",
        "The ocean breeze moved through the pine trees along the rocky shoreline.",
        "Please store the Chinese and Japanese evaluation samples in separate folders.",
        "The new suspension bridge greatly shortened the commute between both cities.",
        "She sketched every layer of the tri-hybrid architecture across the whiteboard.",
        "The evening sunset painted the entire western sky in warm orange tones.",
        "This lightweight adapter is thirty megabytes yet improves multi-step reasoning.",
        "Keep the microphone roughly twenty centimeters away for clean voice capture.",
        "Maple leaves along the hillside gradually turned deep crimson in October.",
        "Streaming speech synthesis begins audio playback right after the first frame.",
        "Light snow is forecast tomorrow so remember to bring a windproof jacket.",
        "We compared single-pass inference against three-pass recurrence on hard tasks.",
        "The jasmine tea in the quiet teahouse gave off a delicate floral aroma.",
        "This controlled ablation confirmed the causal effect of cross-pass state sharing.",
        "Check the connection status and verify that the cloud runtime is ready.",
    ],
    "ja": [
        "今日の午後三時半に会議室で評価計画を話し合います。",
        "海風が岸辺の松林を吹き抜けて穏やかな波音が聞こえます。",
        "中国語と日本語のテストデータを別々のフォルダに保存してください。",
        "新しい橋の開通によって二つの都市の移動時間が大きく縮まりました。",
        "彼女はホワイトボードにハイブリッド構造の各層を丁寧に描きました。",
        "夕焼けが空全体を暖かいオレンジ色に染めています。",
        "この軽量アダプタは三十メガバイトで多段階推論を改善します。",
        "明瞭に録音するためマイクは口元から二十センチほど離してください。",
        "秋風が吹くころ山肌の紅葉が深い赤色に変わります。",
        "ストリーミング音声合成は最初のフレーム直後から再生を始めます。",
        "明日は小雪の予報なので防風ジャケットを持って出かけてください。",
        "単一パス推論と三回ループ推論の精度差を複雑な課題で比較しました。",
        "静かな茶室で淹れたジャスミン茶がほのかに香ります。",
        "この対照実験によりパス間の状態伝達が有効であることを確認しました。",
        "接続状態を確認してクラウド計算環境が起動しているか見てください。",
    ],
}

SPEECH_OUT_TRAIN_TEXTS: Dict[str, List[str]] = {
    "zh": [
        "欢迎体验本地多模态语音助手。",
        "今天的天气非常晴朗，适合出门散步。",
        "请稍等片刻，我正在为你整理实验结果。",
        "这条路线全程大约需要二十五分钟。",
        "保持充足的睡眠有助于提高工作效率。",
        "我们已经完成了全部三语回归测试。",
        "傍晚时分公园里的微风让人感到舒适。",
        "如果你有任何问题，随时可以继续向我提问。",
        "感谢你的耐心等待，报告已经准备好了。",
    ],
    "en": [
        "Welcome to the local multimodal voice assistant.",
        "The weather is bright and sunny today, perfect for a walk.",
        "Please wait a moment while I organize your benchmark results.",
        "This route takes about twenty-five minutes from start to finish.",
        "Getting enough sleep helps keep your focus sharp all day.",
        "We have completed all three-language regression checks.",
        "The cool evening breeze in the park feels very refreshing.",
        "Feel free to ask another question whenever you are ready.",
        "Thank you for waiting, your summary report is ready now.",
    ],
    "ja": [
        "ローカルのマルチモーダル音声アシスタントへようこそ。",
        "今日はよく晴れていて散歩にぴったりの天気です。",
        "実験結果をまとめていますので少々お待ちください。",
        "このルートは全体でおよそ二十五分かかります。",
        "十分な睡眠をとると集中力を保ちやすくなります。",
        "三言語すべての回帰テストが完了しました。",
        "夕方の公園に吹く涼しい風がとても気持ちいいです。",
        "ほかに質問があればいつでも気軽に聞いてください。",
        "お待たせしました、レポートの準備が整いました。",
    ],
}

SPEECH_OUT_TEST_TEXTS: Dict[str, List[str]] = {
    "zh": [
        "你好，我是一名人工智能助手，很高兴认识你。",
        "明天上午的日程已经为你安排妥当。",
        "这座城市的地铁线路覆盖了主要商圈和机场。",
        "实验显示循环深度能显著提升多步状态追踪能力。",
        "请把重要文件及时备份到安全的位置。",
        "秋天的山林层林尽染，景色非常迷人。",
        "语音输出与文字内容应当保持清晰一致。",
        "祝你今天一切顺利，工作愉快。",
        "我们下次见面再详细讨论后续优化计划。",
    ],
    "en": [
        "Hello, I am an AI assistant, and I am glad to meet you.",
        "Your schedule for tomorrow morning has been arranged cleanly.",
        "The subway network connects the main business districts and the airport.",
        "Our experiments show that recurrent depth improves multi-step state tracking.",
        "Please back up important project files to a safe location.",
        "The autumn forest looks stunning with its bright red and gold leaves.",
        "Spoken output and written text should stay clear and well aligned.",
        "I hope you have a smooth and productive day ahead.",
        "Let us discuss the next optimization plan in detail next time.",
    ],
    "ja": [
        "こんにちは、私は人工知能アシスタントです。お会いできて嬉しいです。",
        "明日の午前の予定はすでに整理してあります。",
        "この街の地下鉄は主要な商業地区と空港を結んでいます。",
        "実験ではループ深度が多段階の状態追跡を改善することが分かりました。",
        "大切なファイルは安全な場所へ早めにバックアップしてください。",
        "秋の山林は赤や金色に色づいてとても美しい景色です。",
        "音声出力とテキストの内容は明瞭に一致している必要があります。",
        "今日も一日順調で充実した時間になりますように。",
        "次の最適化計画についてはまた今度詳しく話し合いましょう。",
    ],
}

INTERLEAVED_TRAIN_PROMPTS: Dict[str, List[str]] = {
    "zh": ["请用一句话介绍一下什么是机器学习。", "用简短的话鼓励一下正在写代码的朋友。", "说一句简短的早安问候。"],
    "en": ["Explain machine learning in one short sentence.", "Give a brief word of encouragement to a tired developer.", "Say a short and friendly good morning greeting."],
    "ja": ["機械学習を一言でわかりやすく説明してください。", "コードを書いている友人に短い励ましの言葉をかけてください。", "短くて明るい朝の挨拶をしてください。"],
}

INTERLEAVED_TEST_PROMPTS: Dict[str, List[str]] = {
    "zh": ["请用一句简短的中文打招呼。", "用一句话说明为什么要做单元测试。", "给今天下班的人说一句轻松的祝福。"],
    "en": ["Say hello in one friendly sentence.", "Explain in one sentence why unit tests matter.", "Wish someone a relaxing evening after work in one sentence."],
    "ja": ["短い日本語で挨拶してください。", "単体テストが大切な理由を一文で説明してください。", "仕事を終えた人にリラックスできる一言を添えてください。"],
}

TEXT_RET_TRAIN: Dict[str, List[str]] = {
    "zh": [
        "用两句话解释为什么深度学习模型需要残差连接。",
        "把下面这句话改写得更正式：这个方案挺靠谱的，咱们明天就开工吧。",
        "简要说明哈希表和平衡二叉树在查找复杂度上的区别。",
        "给出一个用 SQL 统计每个部门员工平均工资的查询语句。",
        "为什么在自回归语言模型推理时需要使用 KV 缓存？请简短说明。",
        "请用三点概括 Git rebase 和 Git merge 的主要区别。",
        "如果一个三角形三条边分别是 3、4、5，它的面积是多少？简述理由。",
        "给出一条查看 macOS 当前磁盘使用情况的终端命令并解释参数。",
        "用通俗的语言说明什么是浮点数的精度误差。",
        "列举三种常见的哈希或对称加密算法并说明用途。",
        "翻译成英文：今天天气很晴朗，适合去公园散步。",
        "翻译成日文：请问最近的地铁站在哪里？",
        "用 Python 写一个判断素数的简短函数。",
        "简述 HTTP 404 和 503 状态码的区别。",
        "什么是死锁？说出一种常见的避免方法。",
    ],
    "en": [
        "Explain why the sky appears blue in two concise sentences.",
        "Summarize the difference between TCP and UDP in one short paragraph.",
        "Write a Python function `is_palindrome(s)` ignoring case and punctuation.",
        "What is the capital of Japan and what island is it located on?",
        "Give three practical tips for debugging a memory leak in Rust.",
        "List four common HTTP status codes and what each means.",
        "Explain what a mutex deadlock is and one way to prevent it.",
        "What is the difference between a process and a thread?",
        "Write a concise haiku about autumn rain in the mountains.",
        "Explain the concept of idempotency in REST API design.",
        "What causes the four seasons on Earth?",
        "Briefly describe how binary search works and its time complexity.",
        "Explain the role of DNS when you open a website in a browser.",
        "Translate into Chinese: Good engineering values clarity over cleverness.",
        "Translate into Japanese: Thank you for your help with this project.",
    ],
    "ja": [
        "深層学習で残差接続が重要な理由を二文で説明してください。",
        "TCPとUDPの主な違いを短くまとめてください。",
        "ハッシュテーブルと二分探索木の探索計算量の違いを簡潔に説明してください。",
        "推論時にKVキャッシュを使う理由をわかりやすく教えてください。",
        "Gitのrebaseとmergeの違いを三つのポイントで挙げてください。",
        "HTTPステータスコード404と503の違いは何ですか？",
        "プロセスとスレッドの違いを一段落で説明してください。",
        "REST APIにおける冪等性とは何か簡潔に説明してください。",
        "Pythonでリストの重複を取り除く短い関数を書いてください。",
        "浮動小数点数の誤差が生じる理由を簡単に教えてください。",
        "中国語に翻訳してください：明日の午後にお会いしましょう。",
        "英語に翻訳してください：この手順は再現性が高く安全です。",
        "二分探索の仕組みと計算量を短く説明してください。",
        "秋の山の雨をテーマに短い俳句を一句作ってください。",
        "デッドロックとは何か、予防策を一つ挙げて説明してください。",
    ],
}

TEXT_RET_TEST: Dict[str, List[str]] = {
    "zh": [
        "简要说明卷积层与自注意力层在感受野上的主要区别。",
        "把下面句子翻译成日文：非常感谢你今天的耐心解答。",
        "把下面句子翻译成英文：本地推理能够更好地保护用户隐私。",
        "用两句话解释什么是梯度裁剪以及它解决什么问题。",
        "写一段简短的 SQL，查询订单金额大于 100 的前十条记录。",
        "为什么深层网络常在残差分支前加 RMSNorm？",
        "请用简洁的语言区分并发（concurrency）和并行（parallelism）。",
        "给一个初学 Rust 的开发者提两条关于所有权的实用建议。",
        "什么是滑动窗口注意力？它如何降低显存占用？",
        "简述 JSON 和 TOML 配置文件各自的适用场景。",
    ],
    "en": [
        "Briefly compare the receptive fields of depthwise convolution and self-attention.",
        "Translate into Chinese: Local inference protects user privacy and works offline.",
        "Translate into Japanese: Please check the report before the meeting starts.",
        "Explain in two sentences what gradient clipping does during training.",
        "Write a short SQL query to fetch the top ten orders above 100 dollars.",
        "Why do modern transformers apply RMSNorm before residual sublayers?",
        "Distinguish concurrency from parallelism in two clear sentences.",
        "Give two concise tips on Rust ownership for someone coming from Python.",
        "What is sliding-window attention and how does it bound KV cache size?",
        "Compare JSON and YAML as configuration formats in one short paragraph.",
    ],
    "ja": [
        "畳み込み層と自己注意機構の受容野の違いを短く説明してください。",
        "中国語に翻訳してください：ローカル推論はオフラインでも安全に動作します。",
        "英語に翻訳してください：テスト結果を確認してから公開しましょう。",
        "勾配クリッピングの目的を二文でわかりやすく説明してください。",
        "金額が100を超える注文の上位10件を取得する短いSQLを書いてください。",
        "現代のTransformerでRMSNormがよく使われる理由を簡単に教えてください。",
        "並行処理と並列処理の違いを二文で明確に説明してください。",
        "Rustの所有権を学ぶ初心者へ実用的な助言を二つ挙げてください。",
        "スライディングウィンドウ注意がKVキャッシュを抑える仕組みを説明してください。",
        "設定ファイルとしてのJSONとTOMLの使い分けを短くまとめてください。",
    ],
}


# ---------------------------------------------------------------------------
# 4. Audio-In Spoken Mental Math & Video+Soundtrack Generators
# ---------------------------------------------------------------------------


def gen_audio_qa_spec(rng: random.Random, lang: str) -> Tuple[str, str, str]:
    """Return (spoken_script, user_question, exact_int_answer)."""
    start = rng.randint(5, 25)
    a = rng.randint(2, 12)
    b = rng.randint(2, 9)
    mult = rng.choice([2, 3])
    op_kind = rng.choice(["add_sub_mul", "add_mul_sub"])
    if op_kind == "add_sub_mul":
        ans = (start + a - b) * mult
        if lang == "zh":
            spoken = f"初始数字是 {start}。第一步加上 {a}，第二步减去 {b}，第三步乘以 {mult}。最后的结果是多少？"
            q = "请根据听到的语音计算最终结果，只回复整数。"
        elif lang == "ja":
            spoken = f"最初の数字は {start} です。まず {a} を足して、次に {b} を引き、最後に {mult} を掛けます。最終的な答えはいくつですか？"
            q = "音声の問題を計算し、最終的な整数のみを答えてください。"
        else:
            spoken = f"Start with the number {start}. First add {a}, then subtract {b}, and finally multiply by {mult}. What is the final number?"
            q = "Compute the final number from the spoken problem. Reply with only the integer."
    else:
        ans = (start + a) * mult - b
        if lang == "zh":
            spoken = f"现在有数字 {start}。先加上 {a}，然后把结果乘以 {mult}，最后再减去 {b}。最终数值是多少？"
            q = "请根据听到的语音计算最终结果，只回复整数。"
        elif lang == "ja":
            spoken = f"数字 {start} から始めます。まず {a} を足し、その結果に {mult} を掛けてから、最後に {b} を引きます。答えはいくつですか？"
            q = "音声の問題を計算し、最終的な整数のみを答えてください。"
        else:
            spoken = f"Begin with {start}. Add {a}, multiply the result by {mult}, and then subtract {b}. What is the final value?"
            q = "Compute the final number from the spoken problem. Reply with only the integer."
    return spoken, q, str(ans)


def _render_video_frame_sequence(
    frame_dir: Path,
    mode: str,
    cards: Sequence[Tuple[int, int]],  # [(color_idx, number), ...] length 3
    lang: str,
) -> List[Path]:
    """Render 6 frames (3s @ 2fps: 2 identical frames per 1-second scene)."""
    frame_dir.mkdir(parents=True, exist_ok=True)
    font_big = _find_font(44)
    font_lbl = _find_font(22)
    paths: List[Path] = []
    step_labels = {
        "zh": ["第1秒", "第2秒", "第3秒"],
        "en": ["Step 1", "Step 2", "Step 3"],
        "ja": ["ステップ1", "ステップ2", "ステップ3"],
    }[lang]

    for scene_idx, (cidx, num) in enumerate(cards):
        rgb = COLOR_INFO[cidx][0]
        cname = COLOR_INFO[cidx][1][lang]
        img = Image.new("RGB", (320, 240), (245, 247, 250))
        draw = ImageDraw.Draw(img)
        draw.text((18, 12), step_labels[scene_idx], fill=(35, 35, 45), font=font_lbl)
        draw.rounded_rectangle([56, 56, 264, 198], radius=18, fill=rgb, outline=(30, 30, 35), width=3)
        draw.text((126, 84), str(num), fill=(255, 255, 255), font=font_big)
        draw.text((112, 206), cname, fill=(30, 30, 35), font=font_lbl)
        for dup in range(2):
            fidx = scene_idx * 2 + dup
            fp = frame_dir / f"frame_{fidx:02d}.png"
            img.save(fp)
            paths.append(fp)
    return paths


def _synth_tts_wav(text: str, lang: str, wav_path: Path, backend: str) -> None:
    """Synthesize a clean 16 kHz mono WAV clip."""
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    if wav_path.is_file() and wav_path.stat().st_size > 1000:
        return
    with tempfile.TemporaryDirectory() as td:
        if backend == "edge":
            import edge_tts

            mp3_path = Path(td) / "raw.mp3"

            async def _run():
                comm = edge_tts.Communicate(text, EDGE_VOICES[lang])
                await comm.save(str(mp3_path))

            asyncio.run(_run())
            src_audio = mp3_path
        elif backend == "say":
            aiff_path = Path(td) / "raw.aiff"
            subprocess.run(
                ["say", "-v", MAC_VOICES[lang], "-o", str(aiff_path), text],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            src_audio = aiff_path
        else:
            from gtts import gTTS

            mp3_path = Path(td) / "raw.mp3"
            gTTS(text=text, lang=lang).save(str(mp3_path))
            src_audio = mp3_path

        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(src_audio),
                "-ac",
                "1",
                "-ar",
                "16000",
                "-sample_fmt",
                "s16",
                str(wav_path),
            ],
            check=True,
        )


def _mux_video_mp4(frame_dir: Path, wav_path: Optional[Path], mp4_path: Path) -> None:
    """Mux 6 frames @ 2fps + optional WAV into a 3-second MP4 compatible with lfm3-omni."""
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    if mp4_path.is_file() and mp4_path.stat().st_size > 1000:
        return
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-framerate",
        "2",
        "-i",
        str(frame_dir / "frame_%02d.png"),
    ]
    if wav_path is not None:
        cmd.extend(["-i", str(wav_path), "-c:a", "aac", "-ar", "16000", "-ac", "1"])
    cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "2", "-t", "3.0", str(mp4_path)])
    subprocess.run(cmd, check=True)


def detect_tts_backend() -> str:
    try:
        import edge_tts  # noqa: F401

        return "edge"
    except Exception:
        pass
    if platform.system() == "Darwin" and shutil.which("say"):
        return "say"
    try:
        import gtts  # noqa: F401

        return "gtts"
    except Exception:
        raise RuntimeError("No TTS backend found: install edge-tts (recommended on Linux/Colab) or run on macOS")


def build_omni_suite(
    out_dir: Path | str,
    *,
    text_train_per_lang: int = 800,
    text_test_per_lang: int = 60,
    img_train_per_lang: int = 60,
    img_test_per_lang: int = 30,
    audio_qa_train_per_lang: int = 30,
    audio_qa_test_per_lang: int = 15,
    video_train_per_lang: int = 30,
    video_test_per_lang: int = 15,
    tts_backend: Optional[str] = None,
    workers: int = 8,
    build_mp4: bool = True,
) -> Path:
    """Materialize the complete trilingual All-Omni train & test suites on disk."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    backend = tts_backend or detect_tts_backend()
    print(f"Building All-Omni trilingual suite in {root} (tts_backend={backend})", flush=True)

    tts_jobs: List[Tuple[str, str, Path]] = []
    mp4_jobs: List[Tuple[Path, Optional[Path], Path]] = []

    def _build_split_data(split: str) -> Dict[str, List[Dict[str, object]]]:
        rng = random.Random(SPLIT_SEED[split])
        is_train = split == "train"
        data: Dict[str, List[Dict[str, object]]] = {
            "text_reason": [],
            "image_reason": [],
            "audio_asr": [],
            "audio_qa": [],
            "video_av": [],
            "speech_out": [],
            "text_ret": [],
        }

        # 1. Text reasoning (ZH / EN / JA)
        n_txt = text_train_per_lang if is_train else text_test_per_lang
        for lang in LANGS:
            for i in range(n_txt):
                mod = i % 3
                if mod == 0:
                    data["text_reason"].append(gen_text_trace(rng, lang, "easy" if i % 2 == 0 else "medium"))
                elif mod == 1:
                    data["text_reason"].append(gen_text_graph(rng, lang))
                else:
                    data["text_reason"].append(gen_text_register(rng, lang))
        rng.shuffle(data["text_reason"])

        # 2. Image reasoning (ZH / EN / JA)
        n_img = img_train_per_lang if is_train else img_test_per_lang
        for lang in LANGS:
            for i in range(n_img):
                p = root / "media" / split / "images" / f"{lang}_{i:03d}.png"
                data["image_reason"].append(gen_image_item(rng, lang, p))

        # 3. Audio-In ASR (ZH / EN / JA)
        asr_pool = ASR_TRAIN_SENTENCES if is_train else ASR_TEST_SENTENCES
        for lang in LANGS:
            for i, sent in enumerate(asr_pool[lang]):
                wp = root / "media" / split / "asr" / f"{lang}_{i:03d}.wav"
                tts_jobs.append((sent, lang, wp))
                data["audio_asr"].append(
                    {
                        "modality": "audio_asr",
                        "lang": lang,
                        "system": f"Perform ASR in {LANG_NAMES[lang]['asr']}.",
                        "audio": str(wp),
                        "reference": sent,
                    }
                )

        # 4. Audio-In Spoken Multi-Step QA (ZH / EN / JA)
        n_aqa = audio_qa_train_per_lang if is_train else audio_qa_test_per_lang
        for lang in LANGS:
            for i in range(n_aqa):
                spoken, q, ans = gen_audio_qa_spec(rng, lang)
                wp = root / "media" / split / "audio_qa" / f"{lang}_{i:03d}.wav"
                tts_jobs.append((spoken, lang, wp))
                data["audio_qa"].append(
                    {
                        "modality": "audio_qa",
                        "lang": lang,
                        "system": "Answer questions about the provided audio clip. Base every answer only on what can be heard.",
                        "audio": str(wp),
                        "spoken_script": spoken,
                        "prompt": q,
                        "answer": ans,
                    }
                )

        # 5. Video (+ Soundtrack) Temporal & Cross-Modal AV Reasoning (ZH / EN / JA)
        n_vid = video_train_per_lang if is_train else video_test_per_lang
        for lang in LANGS:
            for i in range(n_vid):
                fdir = root / "media" / split / "videos" / f"{lang}_{i:03d}_frames"
                mp4_p = root / "media" / split / "videos" / f"{lang}_{i:03d}.mp4"
                wav_p = root / "media" / split / "videos" / f"{lang}_{i:03d}.wav"
                colors = rng.sample([0, 1, 2], 3)
                nums = [rng.randint(3, 25) for _ in range(3)]
                cards = list(zip(colors, nums))
                frames = _render_video_frame_sequence(fdir, "av", cards, lang)

                if i % 2 == 0:
                    # Pure multi-frame temporal reasoning (+ neutral spoken narration of step labels)
                    ans = nums[0] + nums[1] + nums[2]
                    if lang == "zh":
                        narration = "请依次观看三张卡片上的数字。"
                        q = "把视频中依次出现的三个数字全部相加，总和是多少？只回复整数。"
                    elif lang == "ja":
                        narration = "三枚のカードの数字を順番に見てください。"
                        q = "動画に順番に表示される三つの数字の合計はいくつですか？整数のみで答えてください。"
                    else:
                        narration = "Watch the three numbered cards shown in sequence."
                        q = "Add up all three numbers shown across the video frames. Reply with only the integer."
                    subtask = "video_sum"
                else:
                    # Cross-modal Audio-Visual: voiceover picks two colors to add!
                    c_a_idx, c_b_idx = rng.sample(range(3), 2)
                    c_a_name = COLOR_INFO[colors[c_a_idx]][1][lang]
                    c_b_name = COLOR_INFO[colors[c_b_idx]][1][lang]
                    extra = rng.randint(1, 9)
                    ans = nums[c_a_idx] + nums[c_b_idx] + extra
                    if lang == "zh":
                        narration = f"请把{c_a_name}卡片的数字和{c_b_name}卡片的数字相加，再加上 {extra}。"
                        q = "请同时结合画面与语音指令计算最终结果，只回复整数。"
                    elif lang == "ja":
                        narration = f"{c_a_name}のカードの数字と{c_b_name}のカードの数字を足して、さらに {extra} を足してください。"
                        q = "映像と音声の両方の指示に従って計算し、整数のみで答えてください。"
                    else:
                        narration = f"Add the number on the {c_a_name} card and the number on the {c_b_name} card, then add {extra}."
                        q = "Follow the spoken instruction using the cards shown in the video. Reply with only the integer."
                    subtask = "video_av_cross"

                tts_jobs.append((narration, lang, wav_p))
                if build_mp4:
                    mp4_jobs.append((fdir, wav_p, mp4_p))
                data["video_av"].append(
                    {
                        "modality": "video_av",
                        "subtask": subtask,
                        "lang": lang,
                        "frames": [str(fp) for fp in frames],
                        "audio": str(wav_p),
                        "mp4": str(mp4_p),
                        "narration": narration,
                        "prompt": q,
                        "answer": str(ans),
                    }
                )

        # 6. Speech-Out (TTS + Interleaved) in ZH / EN / JA
        tts_pool = SPEECH_OUT_TRAIN_TEXTS if is_train else SPEECH_OUT_TEST_TEXTS
        inter_pool = INTERLEAVED_TRAIN_PROMPTS if is_train else INTERLEAVED_TEST_PROMPTS
        for lang in LANGS:
            for sent in tts_pool[lang]:
                data["speech_out"].append(
                    {
                        "modality": "speech_out",
                        "mode": "audio",
                        "lang": lang,
                        "system": f"Perform TTS in {LANG_NAMES[lang]['tts']} using a female voice.",
                        "prompt": sent,
                        "reference": sent,
                    }
                )
            for p in inter_pool[lang]:
                data["speech_out"].append(
                    {
                        "modality": "speech_out",
                        "mode": "interleaved",
                        "lang": lang,
                        "system": "Respond with interleaved text and audio.",
                        "prompt": p,
                    }
                )

        # 7. General Text Retention (ZH / EN / JA)
        ret_pool = TEXT_RET_TRAIN if is_train else TEXT_RET_TEST
        for lang in LANGS:
            for p in ret_pool[lang]:
                data["text_ret"].append({"modality": "text_ret", "lang": lang, "prompt": p})

        return data

    train_data = _build_split_data("train")
    test_data = _build_split_data("test")

    # Synthesize all TTS audio clips in parallel
    print(f"Synthesizing {len(tts_jobs)} trilingual WAV clips via {backend}...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_synth_tts_wav, text, lang, wp, backend) for (text, lang, wp) in tts_jobs]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()

    if build_mp4 and mp4_jobs:
        print(f"Muxing {len(mp4_jobs)} audio-visual MP4 clips via ffmpeg...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_mux_video_mp4, fd, wp, mp) for (fd, wp, mp) in mp4_jobs]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()

    (root / "train.json").write_text(json.dumps(train_data, indent=2, ensure_ascii=False) + "\n")
    (root / "test.json").write_text(json.dumps(test_data, indent=2, ensure_ascii=False) + "\n")

    summary = {
        "train": {k: len(v) for k, v in train_data.items()},
        "test": {k: len(v) for k, v in test_data.items()},
        "test_total": sum(len(v) for v in test_data.values()),
    }
    (root / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print("Suite summary:", json.dumps(summary), flush=True)
    return root


# ---------------------------------------------------------------------------
# Scoring helpers (CER / WER / exact integer)
# ---------------------------------------------------------------------------


def extract_integer(text: str) -> str:
    cleaned = text.strip()
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>")[-1].strip()
    matches = re.findall(r"-?\d+", cleaned)
    return matches[-1] if matches else cleaned


def _edit_distance(a: Sequence[str], b: Sequence[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, start=1):
        curr = [i]
        for j, y in enumerate(b, start=1):
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if x == y else 1)))
        prev = curr
    return prev[-1]


def normalize_for_cer(text: str) -> List[str]:
    text = unicodedata.normalize("NFKC", text).lower()
    return [c for c in text if c.isalnum()]


def normalize_for_wer(text: str) -> List[str]:
    text = unicodedata.normalize("NFKC", text).lower()
    return re.findall(r"[a-z0-9']+", text)


def compute_asr_error_rate(reference: str, hypothesis: str, lang: str) -> float:
    if lang == "en":
        ref = normalize_for_wer(reference)
        hyp = normalize_for_wer(hypothesis)
    else:
        ref = normalize_for_cer(reference)
        hyp = normalize_for_cer(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return _edit_distance(ref, hyp) / float(len(ref))


def load_wav_16k(path: str | Path) -> np.ndarray:
    """Read a 16 kHz mono 16-bit PCM WAV into float32 [-1, 1]."""
    import wave

    with wave.open(str(path), "rb") as wf:
        assert wf.getframerate() == 16000 and wf.getnchannels() == 1
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Build All-Omni Trilingual (ZH/EN/JA) dataset")
    ap.add_argument("--out", default="artifacts/looplfm3/omni_suite")
    ap.add_argument("--tts-backend", default=None, choices=["edge", "say", "gtts"])
    ap.add_argument("--no-mp4", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    build_omni_suite(args.out, tts_backend=args.tts_backend, workers=args.workers, build_mp4=not args.no_mp4)
