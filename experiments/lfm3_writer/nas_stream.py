"""Zero-local-prose NAS streaming reader & cache mirror over SSH (`devnas`).

- Never writes raw book prose to Mac local disk.
- Ships `cleaning.py` over SSH stdin to run identical Stage 1 cleaning & fingerprinting directly on
  `devnas` (`uv run --no-project --with pyarrow python -`), returning only non-prose candidate JSONL.
- Streams individual books' 10 selected chapters into Mac RAM on demand and verifies chapter SHA-256s.
- Mirrors non-prose metadata JSON files atomically to NAS `_reer_cache/`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shlex
import subprocess
from typing import Any, Mapping, Protocol, Sequence

from experiments.lfm3_writer.cleaning import (
    BookCandidate,
    CleanedChapter,
    extract_proper_nouns,
    winnow_shingle_hashes,
)

DEFAULT_NAS_HOST = "devnas"
DEFAULT_NAS_CORPUS_ROOT = "/volume1/dataset/lfm3_writer_corpus"
DEFAULT_NAS_REER_CACHE_ROOT = "/volume1/dataset/lfm3_writer_corpus/_reer_cache"


class CorpusReader(Protocol):
    def scan_stage1(
        self,
        *,
        lainka_max_files: int = 40,
        zmxieli_shards: Sequence[str] = ("data/train-00000-of-00083.parquet",),
    ) -> dict[str, Any]: ...

    def extract_fingerprints_for_manifest(self, manifest: Mapping[str, Any]) -> dict[str, dict[str, Any]]: ...

    def fetch_book_chapters(self, book_entry: Mapping[str, Any]) -> list[CleanedChapter]: ...


def build_nas_ssh_command(
    host: str = DEFAULT_NAS_HOST,
    *,
    needs_pyarrow: bool = False,
) -> list[str]:
    """Construct a safe non-interactive SSH command to execute a stdin Python worker on NAS."""
    if needs_pyarrow:
        remote = "/home/devnas/.local/bin/uv run --no-project --with pyarrow python -"
    else:
        remote = "python3 -"
    return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", host, remote]


class LocalFixtureReader:
    """In-memory fixture reader for offline unit and CLI tests (zero network/NAS dependency)."""

    def __init__(
        self,
        books_chapters: Mapping[str, Sequence[CleanedChapter]],
        scan_result: Mapping[str, Any] | None = None,
    ) -> None:
        self._books = {k: list(v) for k, v in books_chapters.items()}
        self._scan_result = dict(scan_result or {})

    def scan_stage1(
        self,
        *,
        lainka_max_files: int = 40,
        zmxieli_shards: Sequence[str] = ("data/train-00000-of-00083.parquet",),
    ) -> dict[str, Any]:
        return dict(self._scan_result)

    def extract_fingerprints_for_manifest(self, manifest: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for rows in manifest.get("splits", {}).values():
            for row in rows:
                bid = str(row["book_id"])
                if bid in self._books:
                    joined = "\n".join(c.body for c in self._books[bid])
                    out[bid] = {
                        "winnow_hashes": winnow_shingle_hashes(joined),
                        "proper_nouns": extract_proper_nouns(joined),
                    }
        return out

    def fetch_book_chapters(self, book_entry: Mapping[str, Any]) -> list[CleanedChapter]:
        bid = str(book_entry["book_id"])
        if bid not in self._books:
            raise KeyError(f"fixture book_id not found: {bid}")
        chapters = list(self._books[bid])
        expected_shas = book_entry.get("chapter_sha256s") or []
        if expected_shas:
            if len(chapters) != len(expected_shas):
                raise ValueError(f"{bid}: chapter count mismatch {len(chapters)} != {len(expected_shas)}")
            for ch, exp in zip(chapters, expected_shas):
                if ch.sha256 != exp:
                    raise ValueError(f"{bid}: sha256 mismatch {ch.sha256} != {exp}")
        return chapters


# --- Remote NAS worker scripts (executed in-process on devnas; emit ONLY JSON to stdout) ---

_REMOTE_SCAN_DRIVER = r'''
import collections, hashlib, json, os, re, sys, types
from pathlib import Path
import pyarrow.parquet as pq

# Load exact cleaning.py code shipped from Mac
CLEANING_SRC = __CLEANING_SRC__
CFG = json.loads(__CFG_JSON__)
BASE = Path(CFG["nas_root"])

mod = types.ModuleType("cleaning")
sys.modules["cleaning"] = mod
exec(compile(CLEANING_SRC, "cleaning.py", "exec"), mod.__dict__)

reject_counts = collections.Counter()
source_files = {}

def emit(obj):
    sys.stdout.write(json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n")

def process_book(
    *,
    book_id,
    source,
    shard,
    raw_title,
    raw_input,
    encoding="utf-8",
    is_protection=False,
    nsfw_source=False,
    locator=None,
    orig_chapter_offsets=None,
):
    res = mod.clean_and_extract_chapters(
        raw_input,
        source=source,
        raw_title=raw_title,
        encoding=encoding,
        is_protection=is_protection,
    )
    if not res.eligible:
        reject_counts[f"{source}:{res.reject_reason}"] += 1
        return
    joined = "\n".join(c.body for c in res.selected_chapters)
    loc = dict(locator or {})
    if orig_chapter_offsets is not None:
        loc["selected_line_offsets"] = [orig_chapter_offsets[c.source_index] for c in res.selected_chapters]
    emit({
        "kind": "candidate",
        "is_protection": is_protection,
        "book_id": book_id,
        "source": source,
        "shard": shard,
        "raw_title": raw_title,
        "norm_title": mod.normalize_title(raw_title),
        "track": res.track,
        "first_chapter_num": res.first_chapter_num,
        "chapter_indices": [c.source_index for c in res.selected_chapters],
        "chapter_char_counts": [len(c.body) for c in res.selected_chapters],
        "chapter_sha256s": [c.sha256 for c in res.selected_chapters],
        "fffd_ratio": res.fffd_rate,
        "encoding": encoding,
        "nsfw_source": nsfw_source,
        "minhash": mod.minhash_signature(joined),
        "locator": loc,
    })

# 1. jetaudio (Stage 1: 5 parquet shards)
stage1_meta_path = BASE / "_logs" / "stage1_manifest.json"
stage1_meta = json.loads(stage1_meta_path.read_text(encoding="utf-8")) if stage1_meta_path.is_file() else {}
je_shards = stage1_meta.get("jetaudio_stage1_shards") or [
    "books/1-32.parquet",
    "books/100017-100048.parquet",
    "books/100049-100080.parquet",
    "books/100081-100112.parquet",
    "books/100113-100144.parquet",
]
source_files["jetaudio"] = list(je_shards)
for shard in je_shards:
    fpath = BASE / "jetaudio_chinese_web_novels" / shard
    if not fpath.is_file():
        continue
    pf = pq.ParquetFile(fpath)
    tbl = pf.read(columns=["name", "author", "text"])
    names = tbl["name"].to_pylist()
    texts = tbl["text"].to_pylist()
    for row_idx, (name, ch_list) in enumerate(zip(names, texts)):
        if not isinstance(ch_list, list) or len(ch_list) < 10:
            reject_counts["jetaudio:raw_lt10"] += 1
            continue
        pairs = [((c.get("chapter") or ""), (c.get("content") or "")) for c in ch_list if isinstance(c, dict)]
        shard_tag = Path(shard).stem.replace("-", "_")
        process_book(
            book_id=f"jetaudio_{shard_tag}_r{row_idx:04d}",
            source="jetaudio",
            shard=shard,
            raw_title=str(name or f"jetaudio_{row_idx}"),
            raw_input=pairs,
            locator={"kind": "jetaudio_parquet", "file": f"jetaudio_chinese_web_novels/{shard}", "row_idx": row_idx},
        )

# 2. wdndev (Stage 1: data/webnovel_9.jsonl) with exact byte offsets per chapter (cap 25 ch/book in RAM)
wd_rel = "data/webnovel_9.jsonl"
source_files["wdndev"] = [wd_rel]
wd_path = BASE / "wdndev_webnovel_chinese" / wd_rel
wd_groups = collections.defaultdict(list)
with wd_path.open("rb") as fh:
    while True:
        off = fh.tell()
        raw_line = fh.readline()
        if not raw_line:
            break
        try:
            obj = json.loads(raw_line.decode("utf-8"))
        except Exception:
            reject_counts["wdndev:bad_json"] += 1
            continue
        title = str(obj.get("title") or "").strip()
        if not title:
            continue
        bucket = wd_groups[title]
        if len(bucket) < 25:
            bucket.append((off, str(obj.get("chapter") or ""), str(obj.get("text") or "")))

for b_idx, title in enumerate(sorted(wd_groups.keys())):
    rows = wd_groups[title]
    if len(rows) < 10:
        reject_counts["wdndev:raw_lt10"] += 1
        continue
    offsets = [r[0] for r in rows]
    pairs = [(r[1], r[2]) for r in rows]
    process_book(
        book_id=f"wdndev_s9_b{b_idx:04d}",
        source="wdndev",
        shard=wd_rel,
        raw_title=title,
        raw_input=pairs,
        locator={"kind": "wdndev_jsonl", "file": f"wdndev_webnovel_chinese/{wd_rel}"},
        orig_chapter_offsets=offsets,
    )
del wd_groups

# 3. zmxieli (Stage 1: data/train-00000-of-00083.parquet, optional extra shards if requested)
zm_shards = list(CFG.get("zmxieli_shards") or ["data/train-00000-of-00083.parquet"])
source_files["zmxieli"] = zm_shards
for shard in zm_shards:
    fpath = BASE / "zmxieli_chinese_webnovels" / shard
    if not fpath.is_file():
        continue
    pf = pq.ParquetFile(fpath)
    shard_tag = Path(shard).stem.split("-")[1] if "-" in Path(shard).stem else Path(shard).stem
    for rg_idx in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg_idx, columns=["id", "filename", "encoding", "text"])
        ids = tbl["id"].to_pylist()
        fnames = tbl["filename"].to_pylist()
        encs = tbl["encoding"].to_pylist()
        texts = tbl["text"].to_pylist()
        for row_in_rg, (rid, fn, enc, txt) in enumerate(zip(ids, fnames, encs, texts)):
            if not txt or len(txt) < 15000:
                reject_counts["zmxieli:book_too_short"] += 1
                continue
            process_book(
                book_id=f"zmxieli_{shard_tag}_id{rid}",
                source="zmxieli",
                shard=shard,
                raw_title=str(fn or f"zmxieli_{rid}"),
                raw_input=txt,
                encoding=str(enc or "utf-8"),
                nsfw_source=True,
                locator={
                    "kind": "zmxieli_parquet",
                    "file": f"zmxieli_chinese_webnovels/{shard}",
                    "row_group": rg_idx,
                    "row_in_group": row_in_rg,
                    "row_id": int(rid),
                },
            )

# 4. lainka0o0 (Stage 1 deterministic rule from stage1_fetch.py, expandable if requested)
l_root = BASE / "lainka0o0_nonH_collect"
lainka_max = int(CFG.get("lainka_max_files", 40))
by_dir = collections.defaultdict(list)
for fp in l_root.rglob("*.txt"):
    if ".cache" in fp.parts:
        continue
    rel = fp.relative_to(l_root).as_posix()
    if "/" not in rel:
        continue
    d = rel.split("/")[0]
    sz = fp.stat().st_size
    if sz >= 1024 * 1024:
        by_dir[d].append((sz, rel))

picked_l = []
# Phase A: reproduce exact stage1_fetch.py rule (4 smallest >=1 MiB per C..N, capped at 40)
for d in ("C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N"):
    cands = sorted(by_dir.get(d, []), key=lambda x: (x[0], x[1]))
    for _, rel in cands[:4]:
        picked_l.append(rel)
picked_l = picked_l[:40]
if lainka_max > len(picked_l):
    seen = set(picked_l)
    # Deterministic round-robin across all letter dirs sorted by (size, rel)
    queues = {d: [rel for _, rel in sorted(v, key=lambda x: (x[0], x[1])) if rel not in seen] for d, v in sorted(by_dir.items())}
    while len(picked_l) < lainka_max:
        progressed = False
        for d in sorted(queues.keys()):
            if len(picked_l) >= lainka_max:
                break
            if queues[d]:
                picked_l.append(queues[d].pop(0))
                progressed = True
        if not progressed:
            break

source_files["lainka0o0"] = list(picked_l)
for idx, rel in enumerate(picked_l):
    fp = l_root / rel
    raw_bytes = fp.read_bytes()
    txt, enc = mod.decode_bytes_clean(raw_bytes)
    if txt is None:
        reject_counts["lainka0o0:corrupt_encoding"] += 1
        continue
    stem_hash = hashlib.sha256(rel.encode("utf-8")).hexdigest()[:10]
    process_book(
        book_id=f"lainka0o0_{stem_hash}",
        source="lainka0o0",
        shard=rel,
        raw_title=fp.stem,
        raw_input=txt,
        encoding=enc,
        locator={"kind": "txt_file", "file": f"lainka0o0_nonH_collect/{rel}", "encoding": enc},
    )

# 5. webnovelbench (full_novel_data.json, 4334 books)
wn_rel = "full_novel_data.json"
source_files["webnovelbench"] = [wn_rel]
wn_list = json.loads((BASE / "webnovelbench" / wn_rel).read_text(encoding="utf-8"))
for idx, item in enumerate(wn_list):
    chs = item.get("chapters") or []
    if len(chs) < 10:
        reject_counts["webnovelbench:raw_lt10"] += 1
        continue
    pairs = []
    for c in chs:
        if isinstance(c, str):
            pairs.append(("", c))
        elif isinstance(c, dict):
            pairs.append((str(c.get("title") or c.get("chapter") or ""), str(c.get("content") or c.get("text") or "")))
    process_book(
        book_id=f"webnovelbench_{idx:05d}",
        source="webnovelbench",
        shard=wn_rel,
        raw_title=str(item.get("novel") or f"webnovelbench_{idx}"),
        raw_input=pairs,
        locator={"kind": "webnovelbench_json", "file": f"webnovelbench/{wn_rel}", "index": idx},
    )
del wn_list

# 6. qhchina (Protection stream: 100 literary novels)
qh_files = sorted((BASE / "qhchina_100_top_chinese_novels" / "data").glob("*.txt"))
source_files["qhchina"] = [f"data/{f.name}" for f in qh_files]
for idx, fp in enumerate(qh_files):
    txt, enc = mod.decode_bytes_clean(fp.read_bytes())
    if txt is None:
        reject_counts["qhchina:corrupt_encoding"] += 1
        continue
    process_book(
        book_id=f"qhchina_{idx:03d}",
        source="qhchina",
        shard=f"data/{fp.name}",
        raw_title=fp.stem,
        raw_input=txt,
        encoding=enc,
        is_protection=True,
        locator={"kind": "txt_file", "file": f"qhchina_100_top_chinese_novels/data/{fp.name}", "encoding": enc, "is_protection": True},
    )

# 7. shjwudp (Protection stream: modern vernacular public-domain works under books/近代/)
shu_dir = BASE / "shjwudp_shu" / "books" / "近代"
shu_files = sorted(shu_dir.glob("*.txt")) if shu_dir.is_dir() else []
source_files["shjwudp"] = [f"books/近代/{f.name}" for f in shu_files]
for idx, fp in enumerate(shu_files):
    txt, enc = mod.decode_bytes_clean(fp.read_bytes())
    if txt is None:
        reject_counts["shjwudp:corrupt_encoding"] += 1
        continue
    process_book(
        book_id=f"shjwudp_modern_{idx:04d}",
        source="shjwudp",
        shard=f"books/近代/{fp.name}",
        raw_title=fp.stem,
        raw_input=txt,
        encoding=enc,
        is_protection=True,
        locator={"kind": "txt_file", "file": f"shjwudp_shu/books/近代/{fp.name}", "encoding": enc, "is_protection": True},
    )

emit({
    "kind": "summary",
    "source_files": source_files,
    "reject_counts": dict(sorted(reject_counts.items())),
})
'''


_REMOTE_FETCH_DRIVER = r'''
import json, sys, types
from pathlib import Path

CLEANING_SRC = __CLEANING_SRC__
CFG = json.loads(__CFG_JSON__)
BASE = Path(CFG["nas_root"])
ENTRY = CFG["book_entry"]
LOC = ENTRY["locator"]
KIND = LOC["kind"]

mod = types.ModuleType("cleaning")
sys.modules["cleaning"] = mod
exec(compile(CLEANING_SRC, "cleaning.py", "exec"), mod.__dict__)

is_prot = bool(LOC.get("is_protection", False))
raw_title = ENTRY.get("norm_title", ENTRY["book_id"])

if KIND == "jetaudio_parquet":
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(BASE / LOC["file"])
    tbl = pf.read(columns=["name", "text"])
    row_idx = int(LOC["row_idx"])
    ch_list = tbl["text"][row_idx].as_py()
    pairs = [((c.get("chapter") or ""), (c.get("content") or "")) for c in ch_list if isinstance(c, dict)]
    res = mod.clean_and_extract_chapters(pairs, source=ENTRY["source"], raw_title=raw_title, is_protection=is_prot)
elif KIND == "wdndev_jsonl":
    offsets = LOC["selected_line_offsets"]
    fpath = BASE / LOC["file"]
    chapters_out = []
    with fpath.open("rb") as fh:
        for slot_i, (off, src_idx) in enumerate(zip(offsets, ENTRY["chapter_indices"])):
            fh.seek(int(off))
            obj = json.loads(fh.readline().decode("utf-8"))
            title = str(obj.get("chapter") or "").strip()
            body = str(obj.get("text") or "").strip()
            import hashlib
            chapters_out.append({
                "source_index": int(src_idx),
                "title": title,
                "chapter_num": mod._parse_chapter_num_from_title(title),
                "body": body,
                "sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
            })
    sys.stdout.write(json.dumps({"chapters": chapters_out}, ensure_ascii=False))
    sys.exit(0)
elif KIND == "zmxieli_parquet":
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(BASE / LOC["file"])
    tbl = pf.read_row_group(int(LOC["row_group"]), columns=["encoding", "text"])
    r = int(LOC["row_in_group"])
    txt = tbl["text"][r].as_py()
    enc = tbl["encoding"][r].as_py() or "utf-8"
    res = mod.clean_and_extract_chapters(txt, source=ENTRY["source"], raw_title=raw_title, encoding=enc, is_protection=is_prot)
elif KIND == "webnovelbench_json":
    wn = json.loads((BASE / LOC["file"]).read_text(encoding="utf-8"))
    item = wn[int(LOC["index"])]
    pairs = [("", c) if isinstance(c, str) else (str(c.get("title") or c.get("chapter") or ""), str(c.get("content") or c.get("text") or "")) for c in item["chapters"]]
    res = mod.clean_and_extract_chapters(pairs, source=ENTRY["source"], raw_title=raw_title, is_protection=is_prot)
elif KIND == "txt_file":
    raw_bytes = (BASE / LOC["file"]).read_bytes()
    txt, enc = mod.decode_bytes_clean(raw_bytes)
    res = mod.clean_and_extract_chapters(txt or "", source=ENTRY["source"], raw_title=raw_title, encoding=enc, is_protection=is_prot)
else:
    raise ValueError(f"unsupported locator kind: {KIND}")

chapters_out = [
    {
        "source_index": c.source_index,
        "title": c.title,
        "chapter_num": c.chapter_num,
        "body": c.body,
        "sha256": c.sha256,
    }
    for c in res.selected_chapters
]
sys.stdout.write(json.dumps({"chapters": chapters_out}, ensure_ascii=False))
'''


_REMOTE_FINGERPRINT_DRIVER = r'''
import collections, json, sys, types
from pathlib import Path
import pyarrow.parquet as pq

CLEANING_SRC = __CLEANING_SRC__
CFG = json.loads(__CFG_JSON__)
BASE = Path(CFG["nas_root"])
ENTRIES = CFG["entries"]

mod = types.ModuleType("cleaning")
sys.modules["cleaning"] = mod
exec(compile(CLEANING_SRC, "cleaning.py", "exec"), mod.__dict__)

def emit_fp(book_id, joined):
    sys.stdout.write(json.dumps({
        "book_id": book_id,
        "winnow_hashes": mod.winnow_shingle_hashes(joined),
        "proper_nouns": mod.extract_proper_nouns(joined),
    }, ensure_ascii=False, separators=(",", ":")) + "\n")

by_kind_file = collections.defaultdict(list)
for entry in ENTRIES:
    loc = entry["locator"]
    by_kind_file[(loc["kind"], loc["file"])].append(entry)

for (kind, rel_file), group in by_kind_file.items():
    fpath = BASE / rel_file
    if kind == "jetaudio_parquet":
        pf = pq.ParquetFile(fpath)
        tbl = pf.read(columns=["name", "text"])
        for entry in group:
            row_idx = int(entry["locator"]["row_idx"])
            ch_list = tbl["text"][row_idx].as_py()
            pairs = [((c.get("chapter") or ""), (c.get("content") or "")) for c in ch_list if isinstance(c, dict)]
            res = mod.clean_and_extract_chapters(pairs, source=entry["source"], raw_title=entry.get("norm_title", entry["book_id"]))
            emit_fp(entry["book_id"], "\n".join(c.body for c in res.selected_chapters))
    elif kind == "wdndev_jsonl":
        with fpath.open("rb") as fh:
            for entry in group:
                bodies = []
                for off in entry["locator"]["selected_line_offsets"]:
                    fh.seek(int(off))
                    obj = json.loads(fh.readline().decode("utf-8"))
                    bodies.append(str(obj.get("text") or "").strip())
                emit_fp(entry["book_id"], "\n".join(bodies))
    elif kind == "zmxieli_parquet":
        pf = pq.ParquetFile(fpath)
        by_rg = collections.defaultdict(list)
        for entry in group:
            by_rg[int(entry["locator"]["row_group"])].append(entry)
        for rg_idx, rg_entries in by_rg.items():
            tbl = pf.read_row_group(rg_idx, columns=["encoding", "text"])
            for entry in rg_entries:
                r = int(entry["locator"]["row_in_group"])
                txt = tbl["text"][r].as_py()
                enc = tbl["encoding"][r].as_py() or "utf-8"
                res = mod.clean_and_extract_chapters(txt, source=entry["source"], raw_title=entry.get("norm_title", entry["book_id"]), encoding=enc)
                emit_fp(entry["book_id"], "\n".join(c.body for c in res.selected_chapters))
    elif kind == "webnovelbench_json":
        wn = json.loads(fpath.read_text(encoding="utf-8"))
        for entry in group:
            item = wn[int(entry["locator"]["index"])]
            pairs = [("", c) if isinstance(c, str) else (str(c.get("title") or c.get("chapter") or ""), str(c.get("content") or c.get("text") or "")) for c in item["chapters"]]
            res = mod.clean_and_extract_chapters(pairs, source=entry["source"], raw_title=entry.get("norm_title", entry["book_id"]))
            emit_fp(entry["book_id"], "\n".join(c.body for c in res.selected_chapters))
        del wn
    elif kind == "txt_file":
        for entry in group:
            is_prot = bool(entry["locator"].get("is_protection", False))
            txt, enc = mod.decode_bytes_clean(fpath.read_bytes())
            res = mod.clean_and_extract_chapters(txt or "", source=entry["source"], raw_title=entry.get("norm_title", entry["book_id"]), encoding=enc, is_protection=is_prot)
            emit_fp(entry["book_id"], "\n".join(c.body for c in res.selected_chapters))
'''


class NasCorpusReader:
    """Streams Stage 1 scan metadata and per-book chapters from `devnas` without Mac disk prose."""

    def __init__(
        self,
        *,
        host: str = DEFAULT_NAS_HOST,
        nas_root: str = DEFAULT_NAS_CORPUS_ROOT,
        nas_cache_root: str = DEFAULT_NAS_REER_CACHE_ROOT,
    ) -> None:
        self.host = host
        self.nas_root = nas_root
        self.nas_cache_root = nas_cache_root
        self._cleaning_src = (Path(__file__).resolve().parent / "cleaning.py").read_text(encoding="utf-8")

    def _run_nas_driver(
        self,
        template: str,
        cfg: Mapping[str, Any],
        *,
        needs_pyarrow: bool,
        timeout: int,
        error_label: str,
    ) -> str:
        script = template.replace(
            "__CLEANING_SRC__", json.dumps(self._cleaning_src)
        ).replace("__CFG_JSON__", json.dumps(json.dumps(cfg, ensure_ascii=False)))
        cmd = build_nas_ssh_command(self.host, needs_pyarrow=needs_pyarrow)
        proc = subprocess.run(
            cmd,
            input=script.encode("utf-8"),
            capture_output=True,
            check=False,
            timeout=timeout,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"{error_label} (rc={proc.returncode}): "
                f"{proc.stderr.decode('utf-8', errors='replace')[-500:]}"
            )
        return proc.stdout.decode("utf-8")

    def scan_stage1(
        self,
        *,
        lainka_max_files: int = 40,
        zmxieli_shards: Sequence[str] = ("data/train-00000-of-00083.parquet",),
    ) -> dict[str, Any]:
        cfg = {
            "nas_root": self.nas_root,
            "lainka_max_files": lainka_max_files,
            "zmxieli_shards": list(zmxieli_shards),
        }
        stdout = self._run_nas_driver(
            _REMOTE_SCAN_DRIVER,
            cfg,
            needs_pyarrow=True,
            timeout=900,
            error_label="NAS Stage 1 scan failed",
        )

        web_candidates: list[BookCandidate] = []
        prot_candidates: list[BookCandidate] = []
        fingerprints_by_book: dict[str, dict[str, Any]] = {}
        summary: dict[str, Any] = {"source_files": {}, "reject_counts": {}}

        for line in stdout.splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("kind") == "summary":
                summary = obj
                continue
            if obj.get("kind") != "candidate":
                continue
            cand = BookCandidate(
                book_id=obj["book_id"],
                source=obj["source"],
                shard=obj["shard"],
                raw_title=obj["raw_title"],
                norm_title=obj["norm_title"],
                track=obj["track"],
                first_chapter_num=obj["first_chapter_num"],
                chapter_indices=list(obj["chapter_indices"]),
                chapter_char_counts=list(obj["chapter_char_counts"]),
                chapter_sha256s=list(obj["chapter_sha256s"]),
                fffd_ratio=float(obj["fffd_ratio"]),
                encoding=obj["encoding"],
                nsfw_source=bool(obj["nsfw_source"]),
                minhash=list(obj["minhash"]),
                winnow_hashes=[],  # stored separately in fingerprints_by_book for LeakGuard
                proper_nouns=[],
                locator=dict(obj["locator"]),
            )
            fingerprints_by_book[cand.book_id] = {
                "winnow_hashes": list(obj.get("winnow_hashes", [])),
                "proper_nouns": list(obj.get("proper_nouns", [])),
            }
            if obj.get("is_protection"):
                prot_candidates.append(cand)
            else:
                web_candidates.append(cand)

        return {
            "webnovel_candidates": web_candidates,
            "protection_candidates": prot_candidates,
            "fingerprints_by_book": fingerprints_by_book,
            "source_files": summary.get("source_files", {}),
            "reject_counts": summary.get("reject_counts", {}),
        }

    def extract_fingerprints_for_manifest(self, manifest: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
        """Pass 2 on NAS: compute winnow shingle hashes + proper nouns ONLY for manifest-selected books."""
        entries = [row for sp in manifest.get("splits", {}).values() for row in sp]
        stdout = self._run_nas_driver(
            _REMOTE_FINGERPRINT_DRIVER,
            {"nas_root": self.nas_root, "entries": entries},
            needs_pyarrow=True,
            timeout=600,
            error_label="NAS Pass-2 fingerprint extraction failed",
        )
        out: dict[str, dict[str, Any]] = {}
        for line in stdout.splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            out[obj["book_id"]] = {
                "winnow_hashes": list(obj["winnow_hashes"]),
                "proper_nouns": list(obj["proper_nouns"]),
            }
        return out

    def fetch_book_chapters(self, book_entry: Mapping[str, Any]) -> list[CleanedChapter]:
        """Stream one book's selected chapters directly into RAM and verify SHA-256 integrity."""
        kind = (book_entry.get("locator") or {}).get("kind", "")
        needs_pyarrow = kind in ("jetaudio_parquet", "zmxieli_parquet")
        stdout = self._run_nas_driver(
            _REMOTE_FETCH_DRIVER,
            {"nas_root": self.nas_root, "book_entry": dict(book_entry)},
            needs_pyarrow=needs_pyarrow,
            timeout=180,
            error_label=f"NAS chapter stream failed for {book_entry.get('book_id')}",
        )
        data = json.loads(stdout)
        chapters = [
            CleanedChapter(
                source_index=int(c["source_index"]),
                title=str(c["title"]),
                chapter_num=c["chapter_num"],
                body=str(c["body"]),
                sha256=str(c["sha256"]),
            )
            for c in data["chapters"]
        ]
        expected_shas = book_entry.get("chapter_sha256s") or []
        if expected_shas:
            if len(chapters) != len(expected_shas):
                raise ValueError(
                    f"{book_entry.get('book_id')}: chapter count mismatch {len(chapters)} != {len(expected_shas)}"
                )
            for idx, (ch, exp) in enumerate(zip(chapters, expected_shas)):
                actual = hashlib.sha256(ch.body.encode("utf-8")).hexdigest()
                if actual != exp:
                    raise ValueError(
                        f"{book_entry.get('book_id')}[{idx}]: SHA-256 mismatch {actual} != {exp}"
                    )
        return chapters

    def build_sync_ssh_command(self, rel_path: str) -> list[str]:
        clean_rel = Path(rel_path).as_posix().lstrip("/")
        if ".." in Path(clean_rel).parts:
            raise ValueError(f"invalid relative cache path: {rel_path}")
        dest = f"{self.nas_cache_root}/{clean_rel}"
        remote_py = (
            "import os, sys; from pathlib import Path; "
            f"p = Path({json.dumps(dest)}); "
            "p.parent.mkdir(parents=True, exist_ok=True); "
            "tmp = p.with_suffix(p.suffix + '.tmp'); "
            "tmp.write_bytes(sys.stdin.buffer.read()); "
            "os.replace(tmp, p)"
        )
        remote_cmd = f"python3 -c {shlex.quote(remote_py)}"
        return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", self.host, remote_cmd]

    def sync_cache_bytes(self, rel_path: str, payload: bytes) -> None:
        """Atomically mirror a non-prose JSON file to NAS `_reer_cache/<rel_path>` over SSH."""
        clean_rel = Path(rel_path).as_posix().lstrip("/")
        cmd = self.build_sync_ssh_command(clean_rel)
        proc = subprocess.run(cmd, input=payload, capture_output=True, check=False, timeout=60)
        if proc.returncode != 0:
            raise RuntimeError(
                f"NAS cache sync failed for {clean_rel}: {proc.stderr.decode('utf-8', errors='replace')[-300:]}"
            )
