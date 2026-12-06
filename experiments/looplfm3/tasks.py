"""Deterministic Gate 1 synthetic latent-reasoning tasks + bilingual retention bank.

Splits are keyed by strictly disjoint seed offsets:
    train = 0, val = 1_000_000, test = 2_000_000.

Direct answers only (no chain-of-thought) so extra recurrent passes in the
24-layer LFM3 backbone must carry multi-step state in latent representations.
"""

from __future__ import annotations

import io
import random
import re
from typing import Dict, List

SPLIT_SEED: Dict[str, int] = {
    "train": 0,
    "val": 1_000_000,
    "test": 2_000_000,
}


def gen_trace(rng: random.Random, difficulty: str = "medium") -> Dict[str, str]:
    """Multi-step Python state tracing; exact printed integer."""
    a = rng.randint(1, 9)
    b = [rng.randint(1, 5) for _ in range(3)]
    lines = [f"a = {a}", f"b = {b}"]
    n_ops = rng.randint(2, 3) if difficulty == "easy" else rng.randint(3, 5)
    kinds = ["for", "if", "append", "mod"]
    for _ in range(n_ops):
        kind = rng.choice(kinds)
        if kind == "for":
            k = rng.randint(2, 4)
            step = rng.randint(1, 3)
            body = rng.choice(
                [
                    "a = a + i",
                    f"a = a + i * {step}",
                    "b.append(a + i)",
                    "a = a - i",
                ]
            )
            lines.append(f"for i in range({k}):")
            lines.append(f"    {body}")
        elif kind == "if":
            c = rng.randint(2, 4)
            add_v = rng.randint(1, 5)
            sub_v = rng.randint(1, 4)
            lines.append(f"if a % {c} == 0:")
            lines.append(f"    a = a + {add_v}")
            lines.append("else:")
            lines.append(f"    a = a - {sub_v}")
        elif kind == "append":
            lines.append(f"b.append(a + {rng.randint(1, 4)})")
        else:
            m = rng.choice([5, 7, 9, 11])
            mul_v = rng.randint(2, 3)
            add_v = rng.randint(1, 5)
            lines.append(f"a = (a * {mul_v} + {add_v}) % {m}")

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
    answer = buf.getvalue().strip()
    prompt = (
        "Trace the Python code and reply with only the printed integer.\n"
        f"```python\n{code}\n```"
    )
    return {"task": "trace", "prompt": prompt, "answer": answer}


def gen_graph(rng: random.Random) -> Dict[str, str]:
    """Pointer-chain walk or directed graph BFS shortest-path distance."""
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
        prompt = (
            f"Given the pointer map ({mapping}), start at node {start} and follow {hops} hops. "
            "Reply with only the final node integer."
        )
        return {"task": "graph", "prompt": prompt, "answer": str(cur)}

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
        nxt_f = []
        for u in frontier:
            for v in adj[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1
                    nxt_f.append(v)
        frontier = nxt_f
    ans = str(dist.get(t, -1))
    edge_str = ", ".join(f"{u}->{v}" for u, v in edges_sorted)
    prompt = (
        f"Directed graph on nodes 0..{n - 1} with edges: {edge_str}. "
        f"What is the shortest path length from {s} to {t} (reply -1 if unreachable)? "
        "Reply with only the integer."
    )
    return {"task": "graph", "prompt": prompt, "answer": ans}


def gen_register(rng: random.Random) -> Dict[str, str]:
    """Multi-step register machine (4 registers, 4-6 sequential dependencies)."""
    regs = {"R0": rng.randint(1, 9), "R1": rng.randint(1, 9), "R2": rng.randint(1, 9), "R3": rng.randint(1, 9)}
    names = ["R0", "R1", "R2", "R3"]
    lines = [f"Init: R0={regs['R0']}, R1={regs['R1']}, R2={regs['R2']}, R3={regs['R3']}"]
    steps = rng.randint(4, 6)
    for idx in range(1, steps + 1):
        dst = rng.choice(names)
        src = rng.choice(names)
        op = rng.choice(["add", "sub", "mul_mod", "swap"])
        if op == "add":
            k = rng.randint(1, 5)
            regs[dst] = regs[dst] + regs[src] + k
            lines.append(f"{idx}. {dst} = {dst} + {src} + {k}")
        elif op == "sub":
            regs[dst] = regs[dst] - regs[src]
            lines.append(f"{idx}. {dst} = {dst} - {src}")
        elif op == "mul_mod":
            m = rng.choice([7, 11, 13])
            regs[dst] = (regs[dst] * 2 + regs[src]) % m
            lines.append(f"{idx}. {dst} = ({dst} * 2 + {src}) % {m}")
        else:
            other = rng.choice([r for r in names if r != dst])
            regs[dst], regs[other] = regs[other], regs[dst]
            lines.append(f"{idx}. swap({dst}, {other})")
    target = rng.choice(names)
    prompt = (
        "Execute the register program step by step and reply with only the final integer value of "
        f"{target}.\n" + "\n".join(lines)
    )
    return {"task": "register", "prompt": prompt, "answer": str(regs[target])}


RETENTION_PROMPTS: List[str] = [
    "Explain why the sky appears blue in two concise sentences.",
    "Summarize the difference between TCP and UDP in one short paragraph.",
    "Write a Python function `is_palindrome(s)` that ignores case and non-alphanumeric characters.",
    "What is the capital of Japan and what island is it located on?",
    "Give three practical tips for debugging a memory leak in a Rust program.",
    "Translate into English: 今天天气很晴朗，适合去公园散步。",
    "用两句话解释为什么深度学习模型需要残差连接。",
    "把下面这句话改写得更正式：这个方案挺靠谱的，咱们明天就开工吧。",
    "简要说明哈希表和平衡二叉树在查找复杂度上的区别。",
    "给出一个用 SQL 统计每个部门员工平均工资的查询语句。",
    "List four common HTTP status codes and what each means.",
    "Explain what a mutex deadlock is and one way to prevent it.",
    "为什么在自回归语言模型推理时需要使用 KV 缓存？请简短说明。",
    "What is the difference between a process and a thread?",
    "Write a concise haiku about autumn rain in the mountains.",
    "请用三点概括 Git rebase 和 Git merge 的主要区别。",
    "Explain the concept of idempotency in REST API design.",
    "如果一个三角形三条边分别是 3、4、5，它的面积是多少？简述理由。",
    "What causes seasons on Earth?",
    "给出一条查看 macOS 当前磁盘使用情况的终端命令并解释参数。",
    "Briefly describe how binary search works and its time complexity.",
    "用通俗的语言说明什么是浮点数的精度误差。",
    "Explain the role of DNS when you open a website in a browser.",
    "列举三种常见的对称加密或哈希算法，并说明它们各自的主要用途。",
]


def build_split(split: str, n_per_task: int) -> List[Dict[str, str]]:
    if split not in SPLIT_SEED:
        raise ValueError(f"Unknown split {split!r}")
    rng = random.Random(SPLIT_SEED[split])
    items: List[Dict[str, str]] = []
    for i in range(n_per_task):
        items.append(gen_trace(rng, difficulty="easy" if i % 2 == 0 else "medium"))
        items.append(gen_graph(rng))
        items.append(gen_register(rng))
    rng.shuffle(items)
    return items


def extract_integer_answer(text: str) -> str:
    """Extract the final integer answer from a direct response."""
    cleaned = text.strip()
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>")[-1].strip()
    matches = re.findall(r"-?\d+", cleaned)
    return matches[-1] if matches else cleaned
