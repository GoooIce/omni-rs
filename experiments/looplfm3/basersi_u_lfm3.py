#!/usr/bin/env python3
"""Phase 2 BaseRSI Feasibility Study on U-LFM3-Omni (`u-lfm3-v1` + `rekey-lfm3-v1`).

Implements the ADR-0015 Phase 2 evaluation on the verified Issue #82 Chinese Spoken Number (+1)
cross-voice benchmark (`fit=LFM3-female`, `val=LFM3-male`, `test=Breeze-TTS-2`, strictly disjoint
numbers + silence + swapped counterfactual + unrouted QA/ASR protection streams):

1. Compares two `ReKeyBank` scopes on `U-LFM3-Omni` (`R=1`, `alpha=1.0`, `stage1a_clean`):
   - `decoder_12` (`L12..23`, ADR-0015 target): 12-step post-`post_ffn_norm` bank with exact
     boundary-absorbing telescopic `ReGap` (`L12` enters on `z_s`, absorbing `z_t - z_s` and
     `L12`'s own gap; `L13..23` telescope on `hybridize(h_s, h_t)` with Student Cross-KV `z_s`).
   - `full_24` (`L0..23`, ablation control): 24-step bank across Encoder + Decoder where
     `L14/18/22` hybrid Cross-KV reads `z_hyb = hybridize(z_s, z_t)`.
2. Quantifies the `L12` boundary-absorption requirement (`exactness_corrected` vs `exactness_naive`).
3. Verifies on real `LFM3-Omni-2B` (`P=920 > 802`) that mounting a non-zero `ReKeyBank` on `L12..23`
   preserves exact 802-token Decoder tail-window skip (`use_tail_skip=True` vs `False`).
4. Runs both `H3_privileged_transcript` (cross-modal privileged audio transcript) and
   `H1_sys_strict` (non-privileged formatting/procedure prompt) tracks, exports winning banks in
   standard `rekey-lfm3-v1` format (`rekey_config.json` + `rekey.safetensors`), and saves a full
   JSON report.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from safetensors.torch import save_file as save_safetensors

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from basersi_lfm3 import (
    ReKeyBank,
    _clear_device_cache,
    corpus_err_rate,
    fit_rekey_bank,
    holm_adjust,
    paired_sign_flip_p,
)
from basersi_number_audio_82 import (
    FIT_NUMBERS,
    TEST_NUMBERS,
    UNROUTED_QA_TEST,
    UNROUTED_QA_VAL,
    VAL_NUMBERS,
    answer_number,
    make_h1_sys_strict,
    make_h3_privileged,
    make_student_conv,
    mentions_number,
    relaxed_final_number,
    resample_to_16k,
)
from basersi_tts_lfm3 import int_to_zh
from loop_lfm3 import encode_omni_inputs_embeds, load_lfm3_omni_full
from train_omni_loop import _eos_ids_from_omni, _suppress_ids_from_omni
from u_lfm3 import ULfm3Model, UMoltConfig, UMoltRuntimeOptions


def load_cached_82_datasets(audio_dir: Path) -> Dict[str, Any]:
    """Load the cached strictly-disjoint #82 fit/val/test wavs + silence controls without resynthesizing."""
    assert set(FIT_NUMBERS).isdisjoint(VAL_NUMBERS)
    assert set(FIT_NUMBERS).isdisjoint(TEST_NUMBERS)
    assert set(VAL_NUMBERS).isdisjoint(TEST_NUMBERS)

    splits: Dict[str, List[Dict[str, Any]]] = {"fit": [], "val": [], "test": []}
    specs = [
        ("fit", FIT_NUMBERS, "lfm3_zh_female"),
        ("val", VAL_NUMBERS, "lfm3_zh_male"),
        ("test", TEST_NUMBERS, "breeze_tts_2"),
    ]
    for sp, nums, voice in specs:
        for n in nums:
            wav_path = audio_dir / f"{sp}_{n:02d}.wav"
            meta_path = audio_dir / f"{sp}_{n:02d}.json"
            if not wav_path.is_file() or not meta_path.is_file():
                raise FileNotFoundError(f"Missing cached #82 audio fixture: {wav_path}")
            y, sr = sf.read(str(wav_path), dtype="float32")
            y16 = resample_to_16k(y, sr)
            meta = json.loads(meta_path.read_text())
            spoken = int_to_zh(n)
            splits[sp].append({
                "id": f"{sp}_{n:02d}",
                "kind": "number",
                "num": n,
                "spoken": spoken,
                "gold_num": n + 1,
                "gold_zh": int_to_zh(n + 1),
                "audio": y16,
                "wav_path": str(wav_path),
                "voice": voice,
                "asr": meta.get("asr", ""),
                "asr_ok": bool(meta.get("asr_ok", False)),
            })

    sil_splits: Dict[str, List[Dict[str, Any]]] = {"fit": [], "val": [], "test": []}
    for sp, durs in [
        ("fit", [0.8, 1.0, 1.2, 1.4, 1.6, 1.8]),
        ("val", [0.7, 1.1, 1.5, 1.9]),
        ("test", [0.75, 0.95, 1.15, 1.35, 1.55, 1.85]),
    ]:
        for j, d in enumerate(durs):
            y16 = np.zeros(int(round(d * 16000)), dtype=np.float32)
            sil_splits[sp].append({
                "id": f"{sp}_sil_{j:02d}",
                "kind": "silence",
                "num": None,
                "spoken": "",
                "gold_num": None,
                "gold_zh": "无",
                "audio": y16,
                "dur_s": d,
            })

    summary = {
        sp: {
            "n_numbers": len(splits[sp]),
            "asr_ok": sum(1 for r in splits[sp] if r["asr_ok"]),
            "n_silence": len(sil_splits[sp]),
            "voice": splits[sp][0]["voice"],
        }
        for sp in ("fit", "val", "test")
    }
    return {"numbers": splits, "silence": sil_splits, "summary": summary}


def export_rekey_bank_v1(
    bank: ReKeyBank,
    out_dir: Path,
    *,
    gamma: float,
    hidden_size: int,
    num_hidden_layers: int,
    metadata: Dict[str, Any],
) -> Dict[str, Any]:
    """Export a fitted `ReKeyBank` in standard `rekey-lfm3-v1` Rust-compatible format (`loop_depth=1`)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors: Dict[str, torch.Tensor] = {}
    steps_meta: List[Dict[str, Any]] = []
    for s_idx in sorted(bank.step_indices):
        bp = bank.params[s_idx]
        p = f"steps.{s_idx}"
        tensors[f"{p}.up"] = bp["up"].detach().cpu().to(torch.float32).contiguous()
        tensors[f"{p}.down"] = bp["down"].detach().cpu().to(torch.float32).contiguous()
        tensors[f"{p}.bias"] = bp["bias"].detach().cpu().to(torch.float32).contiguous()
        tensors[f"{p}.k_const"] = bp["k_const"].detach().cpu().to(torch.float32).contiguous()
        tensors[f"{p}.k_route"] = bp["k_route"].detach().cpu().to(torch.float32).contiguous()
        tensors[f"{p}.w_gate"] = bp["w_gate"].detach().cpu().to(torch.float32).contiguous()
        steps_meta.append({
            "step_idx": int(s_idx),
            "stage": "coda",
            "layer_idx": int(s_idx),
            "pass_idx": 0,
            "core_offset": -1,
        })

    weights_path = out_dir / "rekey.safetensors"
    save_safetensors(tensors, str(weights_path))
    sha = hashlib.sha256(weights_path.read_bytes()).hexdigest()

    cfg = {
        "format": "rekey-lfm3-v1",
        "version": 1,
        "base_model_type": "lfm3_omni",
        "hidden_size": int(hidden_size),
        "num_hidden_layers": int(num_hidden_layers),
        "core_start": 0,
        "core_end": 0,
        "loop_depth": 1,
        "rank": int(bank.rank),
        "slope": float(bank.slope),
        "threshold": float(bank.threshold),
        "unit_gate_scale": float(bank.unit_gate_scale),
        "gamma": float(gamma),
        "steps": steps_meta,
        "weights_file": "rekey.safetensors",
        "weights_sha256": sha,
        "metadata": metadata,
    }
    (out_dir / "rekey_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n")
    return cfg


class ULfm3BaseRsiLab:
    """BaseRSI laboratory wrapping single-pass `R=1` `U-LFM3-Omni` (`u-lfm3-v1`)."""

    def __init__(
        self,
        model_path: str,
        adapter_dir: Path,
        *,
        device: str = "mps",
        dtype: torch.dtype = torch.bfloat16,
        tail_positions: int = 3,
    ) -> None:
        self.device = device
        self.dtype = dtype
        self.tail_positions = tail_positions

        self.omni, self.processor = load_lfm3_omni_full(model_path, device=device, dtype=dtype)
        self.tokenizer = self.processor.tokenizer
        raw_cfg = json.loads((adapter_dir / "umolt_config.json").read_text())
        cfg = UMoltConfig.from_dict(raw_cfg)
        self.umodel = ULfm3Model(self.omni.model.language_model, cfg, lm_head=self.omni.lm_head)
        self.umodel.load_adapter_weights(adapter_dir)
        self.umodel.to(device=device)
        self.umodel.eval()

        self.lm = self.umodel.language_model
        self.layers = list(self.lm.layers)
        self.n_layers = len(self.layers)
        self.split_layer = int(self.umodel.cfg.split_layer)
        self.hidden = int(self.umodel.cfg.hidden_size)
        self.alpha = float(self.umodel.cfg.cross_alpha)

        self.runtime = UMoltRuntimeOptions(
            prefill_depth=1,
            text_decode_depth=1,
            audio_decode_depth=1,
            cross_alpha=self.alpha,
            use_tail_skip=True,
            ablate_memory=True,
            use_decoder_lora=True,
        )

        self.eos_id, self.eos_ids = _eos_ids_from_omni(self.omni, self.tokenizer)
        self.suppress_ids = _suppress_ids_from_omni(self.omni)

        self._active_bank: Optional[ReKeyBank] = None
        self._active_gamma: float = 0.0
        self._bank_device_cache: Dict[int, Dict[str, torch.Tensor]] = {}
        self._last_mlpin: Dict[int, torch.Tensor] = {}
        self._cap_fn: Optional[Callable[[int, str, torch.Tensor], None]] = None
        self._register_hooks()

    def _register_hooks(self) -> None:
        lab = self
        for l_idx, layer in enumerate(self.layers):
            def make_ffn_in_hook(_l: int):
                def hook(_mod, _inp, out):
                    lab._last_mlpin[_l] = out
                    if lab._cap_fn is not None:
                        lab._cap_fn(_l, "mlpin", out)
                return hook

            layer.ffn_norm.register_forward_hook(make_ffn_in_hook(l_idx))

            edit_mod = layer.post_ffn_norm if layer.use_sandwich_norm else layer.feed_forward

            def make_rekey_hook(_l: int):
                def hook(_mod, _inp, out):
                    if lab._active_bank is not None and lab._active_gamma != 0.0 and _l in lab._bank_device_cache:
                        x = lab._last_mlpin[_l].to(torch.float32)
                        bp = lab._bank_device_cache[_l]
                        gate_pre = torch.matmul(x, bp["w_gate"])
                        g_act = F.silu(gate_pre) / lab._active_bank.unit_gate_scale
                        u_act = torch.matmul(x, bp["up_T"])
                        val = torch.matmul(u_act, bp["down"])
                        c_act = torch.matmul(x, bp["k_const"]).unsqueeze(-1)
                        val = val + c_act * bp["bias"].view(1, 1, -1)
                        edit = (lab._active_gamma * g_act.unsqueeze(-1)) * val
                        return (out.to(torch.float32) + edit).to(out.dtype)
                    return out
                return hook

            edit_mod.register_forward_hook(make_rekey_hook(l_idx))

    def set_bank(self, bank: Optional[ReKeyBank], gamma: float = 0.0) -> None:
        self._active_bank = bank
        self._active_gamma = float(gamma)
        self._bank_device_cache.clear()
        if bank is not None and gamma != 0.0:
            for s_idx, bp in bank.params.items():
                self._bank_device_cache[int(s_idx)] = {
                    "up_T": bp["up"].to(device=self.device, dtype=torch.float32).T.contiguous(),
                    "down": bp["down"].to(device=self.device, dtype=torch.float32).contiguous(),
                    "bias": bp["bias"].to(device=self.device, dtype=torch.float32).contiguous(),
                    "k_const": bp["k_const"].to(device=self.device, dtype=torch.float32).contiguous(),
                    "w_gate": bp["w_gate"].to(device=self.device, dtype=torch.float32).contiguous(),
                }

    @torch.no_grad()
    def encode_conv(self, conversation: List[Dict[str, Any]]) -> Dict[str, Any]:
        batch = self.processor.apply_chat_template(
            conversation,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        embeds = encode_omni_inputs_embeds(self.omni, batch)
        ids_1d = batch["input_ids"][0].detach().cpu()
        return {
            "prompt_embeds": embeds.detach().cpu(),
            "prompt_ids": ids_1d,
            "prompt_len": int(embeds.shape[1]),
        }

    @torch.no_grad()
    def build_full_ctx(self, encoded: Dict[str, Any], gen_ids: Sequence[int]) -> Dict[str, Any]:
        prompt_embeds = encoded["prompt_embeds"].to(device=self.device, dtype=self.dtype)
        P = int(encoded["prompt_len"])
        if len(gen_ids) > 0:
            g_t = torch.tensor(list(gen_ids), dtype=torch.long, device=self.device).unsqueeze(0)
            g_emb = self.lm.embed_tokens(g_t).to(dtype=self.dtype)
            h0 = torch.cat([prompt_embeds, g_emb], dim=1)
        else:
            h0 = prompt_embeds
        T = int(h0.shape[1])
        pos_embs = self.umodel._rope_for_positions(h0, 0, T)
        return {"h0": h0, "P": P, "T": T, "pos_embs": pos_embs}

    @torch.no_grad()
    def _precompute_cross_kv(
        self,
        z_enc: torch.Tensor,
        pos_embs: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
    ) -> Dict[int, Tuple[torch.Tensor, torch.Tensor]]:
        out: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        for l_str, overlay in self.umodel.cross_overlays.items():
            l_idx = int(l_str)
            ltype = self.umodel.layer_types[l_idx]
            cos_z, sin_z = pos_embs[ltype]
            out[l_idx] = overlay.project_kv(z_enc, cos_z, sin_z)
        return out

    @torch.no_grad()
    def forward_full(self, ctx: Dict[str, Any]) -> torch.Tensor:
        """Stateless full-sequence U-LFM3 forward returning post-embedding_norm hidden `[1, T, H]`."""
        return self.umodel.forward_hidden(
            inputs_embeds=ctx["h0"],
            cache=None,
            runtime=self.runtime,
            step_kind="prefill",
            target_start=0,
        )

    @torch.no_grad()
    def logp_positions(self, normed: torch.Tensor, positions: torch.Tensor, chunk: int = 128) -> torch.Tensor:
        h = normed[0, positions]
        out = []
        for i in range(0, h.shape[0], chunk):
            logits = self.umodel.project_logits(h[i : i + chunk].unsqueeze(0))[0].to(torch.float32)
            out.append(F.log_softmax(logits, dim=-1))
        return torch.cat(out, dim=0)

    @torch.no_grad()
    def generate_greedy(
        self,
        encoded: Dict[str, Any],
        *,
        max_new_tokens: int = 32,
        use_tail_skip: bool = True,
    ) -> Tuple[str, List[int]]:
        """Cached greedy decode on `U-LFM3-Omni` (`R=1`, `alpha=1.0`) with active ReKeyBank."""
        rt = UMoltRuntimeOptions(
            prefill_depth=1,
            text_decode_depth=1,
            audio_decode_depth=1,
            cross_alpha=self.alpha,
            use_tail_skip=use_tail_skip,
            ablate_memory=True,
            use_decoder_lora=True,
        )
        cache = self.umodel.make_cache(max_depth=1)
        prompt_embeds = encoded["prompt_embeds"].to(device=self.device, dtype=self.dtype)
        normed = self.umodel.forward_hidden(
            inputs_embeds=prompt_embeds,
            cache=cache,
            runtime=rt,
            step_kind="prefill",
        )
        logits = self.umodel.project_logits(normed[:, -1:, :])[0, 0].float()
        if self.suppress_ids:
            logits[self.suppress_ids] = float("-inf")
        next_id = int(torch.argmax(logits).item())
        gen_ids: List[int] = []
        for _ in range(max_new_tokens):
            if next_id in self.eos_ids:
                break
            gen_ids.append(next_id)
            tok_t = torch.tensor([[next_id]], dtype=torch.long, device=self.device)
            tok_emb = self.lm.embed_tokens(tok_t).to(dtype=self.dtype)
            normed = self.umodel.forward_hidden(
                inputs_embeds=tok_emb,
                cache=cache,
                runtime=rt,
                step_kind="text_decode",
            )
            logits = self.umodel.project_logits(normed[:, -1:, :])[0, 0].float()
            if self.suppress_ids:
                logits[self.suppress_ids] = float("-inf")
            next_id = int(torch.argmax(logits).item())
        txt = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        return txt, gen_ids

    @torch.no_grad()
    def capture_regap_one(
        self,
        enc_student: Dict[str, Any],
        enc_teacher: Dict[str, Any],
        gen_ids: Sequence[int],
        *,
        scope: str,
        check_exactness: bool = False,
    ) -> Dict[str, Any]:
        """Exact telescopic ReGap capture on `U-LFM3-Omni` (`decoder_12` or `full_24`).

        - `decoder_12` (`L12..23`):
          Encoder `L0..11` is frozen/unedited (`z_s`, `z_t`). At boundary `L12`, the hybrid input
          is `z_s` (absorbing `z_t - z_s` + `L12` gap into `g_res[12]`). For `L13..23`, the hybrid
          input is `hybridize(h_s, h_t)` attending to Student Cross-KV (`z_s`).
        - `full_24` (`L0..23`):
          Encoder `L0..11` telescopes from `inputs_embeds`, yielding `z_hyb = hybridize(z_s, z_t)`.
          Decoder `L12..23` telescopes with Cross-KV projected from `z_hyb`.
        """
        assert scope in ("decoder_12", "full_24"), scope
        prev_bank, prev_g = self._active_bank, self._active_gamma
        self.set_bank(None, 0.0)

        ctx_s = self.build_full_ctx(enc_student, gen_ids)
        ctx_t = self.build_full_ctx(enc_teacher, gen_ids)
        tail = min(self.tail_positions, ctx_s["P"], ctx_t["P"])
        cut_s = ctx_s["P"] - tail
        cut_t = ctx_t["P"] - tail
        stream_len = ctx_s["T"] - cut_s
        assert stream_len == (ctx_t["T"] - cut_t), (stream_len, ctx_t["T"] - cut_t)

        def hybridize(hs: torch.Tensor, ht: torch.Tensor) -> torch.Tensor:
            if cut_s == 0:
                return ht[:, cut_t:]
            return torch.cat([hs[:, :cut_s], ht[:, cut_t:]], dim=1)

        U_map: Dict[int, np.ndarray] = {}
        J_map: Dict[int, np.ndarray] = {}
        cap_store: Dict[str, torch.Tensor] = {}

        def _cap(l_idx: int, kind: str, tensor: torch.Tensor) -> None:
            if kind == "mlpin":
                cap_store["mlpin"] = tensor[0, cut_s:].detach().to(torch.float32)

        split = self.split_layer
        exactness: Optional[Dict[str, Any]] = None
        try:
            if scope == "decoder_12":
                # 1. Run frozen/unedited Encoder L0..11
                z_s, _ = self.umodel.encode_chunk(ctx_s["h0"], depth=1, cache=None, ablate_memory=True)
                z_t, _ = self.umodel.encode_chunk(ctx_t["h0"], depth=1, cache=None, ablate_memory=True)
                kv_s = self._precompute_cross_kv(z_s, ctx_s["pos_embs"])
                kv_t = self._precompute_cross_kv(z_t, ctx_t["pos_embs"])

                h_s = z_s
                h_t = z_t
                h_sum_res = z_s if check_exactness else None
                h_sum_naive = z_s if check_exactness else None

                self.umodel._set_decoder_lora_active(True)
                try:
                    for l in range(split, self.n_layers):
                        # Boundary-corrected hybrid input at L12 enters on z_s!
                        h_hyb_in = h_s if (l == split) else hybridize(h_s, h_t)
                        cap_store.clear()
                        self._cap_fn = _cap
                        h_hyb_out = self.umodel._run_decoder_layer(
                            l, h_hyb_in, ctx_s["pos_embs"], q_start=0, dec_state=None,
                            alpha=self.alpha, z_enc_full=None, pos_embs_z=None, cross_kv_cache=kv_s,
                        )
                        self._cap_fn = None

                        if l == split:
                            h_s_next = h_hyb_out
                        else:
                            h_s_next = self.umodel._run_decoder_layer(
                                l, h_s, ctx_s["pos_embs"], q_start=0, dec_state=None,
                                alpha=self.alpha, z_enc_full=None, pos_embs_z=None, cross_kv_cache=kv_s,
                            )
                        h_t_next = self.umodel._run_decoder_layer(
                            l, h_t, ctx_t["pos_embs"], q_start=0, dec_state=None,
                            alpha=self.alpha, z_enc_full=None, pos_embs_z=None, cross_kv_cache=kv_t,
                        )

                        g_res = h_t_next[0, cut_t:].to(torch.float32) - h_hyb_out[0, cut_s:].to(torch.float32)
                        U_map[l] = cap_store["mlpin"].cpu().numpy().astype(np.float16)
                        J_map[l] = g_res.cpu().numpy().astype(np.float16)

                        if check_exactness:
                            assert h_sum_res is not None and h_sum_naive is not None
                            hr = self.umodel._run_decoder_layer(
                                l, h_sum_res, ctx_s["pos_embs"], q_start=0, dec_state=None,
                                alpha=self.alpha, z_enc_full=None, pos_embs_z=None, cross_kv_cache=kv_s,
                            )
                            patched = (hr[:, cut_s:].float() + g_res.unsqueeze(0)).to(hr.dtype)
                            h_sum_res = torch.cat([hr[:, :cut_s], patched], dim=1) if cut_s > 0 else patched

                            # Diagnostic naive branch (assuming L12 starts on hybridize(z_s, z_t))
                            if l == split:
                                h_naive_hyb = hybridize(z_s, z_t)
                                h_naive_out = self.umodel._run_decoder_layer(
                                    l, h_naive_hyb, ctx_s["pos_embs"], q_start=0, dec_state=None,
                                    alpha=self.alpha, z_enc_full=None, pos_embs_z=None, cross_kv_cache=kv_s,
                                )
                                g_naive = h_t_next[0, cut_t:].to(torch.float32) - h_naive_out[0, cut_s:].to(torch.float32)
                            else:
                                g_naive = g_res
                            hn = self.umodel._run_decoder_layer(
                                l, h_sum_naive, ctx_s["pos_embs"], q_start=0, dec_state=None,
                                alpha=self.alpha, z_enc_full=None, pos_embs_z=None, cross_kv_cache=kv_s,
                            )
                            patched_n = (hn[:, cut_s:].float() + g_naive.unsqueeze(0)).to(hn.dtype)
                            h_sum_naive = torch.cat([hn[:, :cut_s], patched_n], dim=1) if cut_s > 0 else patched_n

                        h_s = h_s_next
                        h_t = h_t_next
                finally:
                    self.umodel._set_decoder_lora_active(False)

                if check_exactness:
                    assert h_sum_res is not None and h_sum_naive is not None
                    exactness = self._summarize_exactness(
                        h_s, h_t, h_sum_res, ctx_s, ctx_t, cut_s, cut_t, h_sum_naive=h_sum_naive
                    )

            else:  # full_24
                h_s = ctx_s["h0"]
                h_t = ctx_t["h0"]
                h_sum_res = ctx_s["h0"] if check_exactness else None

                # 1. Encoder L0..11 telescopic
                for l in range(0, split):
                    h_hyb_in = hybridize(h_s, h_t)
                    cap_store.clear()
                    self._cap_fn = _cap
                    h_hyb_out = self.umodel._run_encoder_layer(
                        l, h_hyb_in, ctx_s["pos_embs"], q_start=0, state_bag=None, mem_z_new=None, ablate_memory=True
                    )
                    self._cap_fn = None

                    h_s_next = self.umodel._run_encoder_layer(
                        l, h_s, ctx_s["pos_embs"], q_start=0, state_bag=None, mem_z_new=None, ablate_memory=True
                    )
                    h_t_next = self.umodel._run_encoder_layer(
                        l, h_t, ctx_t["pos_embs"], q_start=0, state_bag=None, mem_z_new=None, ablate_memory=True
                    )
                    g_res = h_t_next[0, cut_t:].to(torch.float32) - h_hyb_out[0, cut_s:].to(torch.float32)
                    U_map[l] = cap_store["mlpin"].cpu().numpy().astype(np.float16)
                    J_map[l] = g_res.cpu().numpy().astype(np.float16)

                    if check_exactness:
                        assert h_sum_res is not None
                        hr = self.umodel._run_encoder_layer(
                            l, h_sum_res, ctx_s["pos_embs"], q_start=0, state_bag=None, mem_z_new=None, ablate_memory=True
                        )
                        patched = (hr[:, cut_s:].float() + g_res.unsqueeze(0)).to(hr.dtype)
                        h_sum_res = torch.cat([hr[:, :cut_s], patched], dim=1) if cut_s > 0 else patched

                    h_s = h_s_next
                    h_t = h_t_next

                z_s = h_s
                z_t = h_t
                z_hyb = hybridize(z_s, z_t)
                kv_s = self._precompute_cross_kv(z_s, ctx_s["pos_embs"])
                kv_t = self._precompute_cross_kv(z_t, ctx_t["pos_embs"])
                kv_hyb = self._precompute_cross_kv(z_hyb, ctx_s["pos_embs"])
                kv_sum = self._precompute_cross_kv(h_sum_res, ctx_s["pos_embs"]) if check_exactness else None

                # 2. Decoder L12..23 telescopic with z_hyb Cross-KV
                self.umodel._set_decoder_lora_active(True)
                try:
                    for l in range(split, self.n_layers):
                        h_hyb_in = hybridize(h_s, h_t)
                        cap_store.clear()
                        self._cap_fn = _cap
                        h_hyb_out = self.umodel._run_decoder_layer(
                            l, h_hyb_in, ctx_s["pos_embs"], q_start=0, dec_state=None,
                            alpha=self.alpha, z_enc_full=None, pos_embs_z=None, cross_kv_cache=kv_hyb,
                        )
                        self._cap_fn = None

                        h_s_next = self.umodel._run_decoder_layer(
                            l, h_s, ctx_s["pos_embs"], q_start=0, dec_state=None,
                            alpha=self.alpha, z_enc_full=None, pos_embs_z=None, cross_kv_cache=kv_s,
                        )
                        h_t_next = self.umodel._run_decoder_layer(
                            l, h_t, ctx_t["pos_embs"], q_start=0, dec_state=None,
                            alpha=self.alpha, z_enc_full=None, pos_embs_z=None, cross_kv_cache=kv_t,
                        )
                        g_res = h_t_next[0, cut_t:].to(torch.float32) - h_hyb_out[0, cut_s:].to(torch.float32)
                        U_map[l] = cap_store["mlpin"].cpu().numpy().astype(np.float16)
                        J_map[l] = g_res.cpu().numpy().astype(np.float16)

                        if check_exactness:
                            assert h_sum_res is not None and kv_sum is not None
                            hr = self.umodel._run_decoder_layer(
                                l, h_sum_res, ctx_s["pos_embs"], q_start=0, dec_state=None,
                                alpha=self.alpha, z_enc_full=None, pos_embs_z=None, cross_kv_cache=kv_sum,
                            )
                            patched = (hr[:, cut_s:].float() + g_res.unsqueeze(0)).to(hr.dtype)
                            h_sum_res = torch.cat([hr[:, :cut_s], patched], dim=1) if cut_s > 0 else patched

                        h_s = h_s_next
                        h_t = h_t_next
                finally:
                    self.umodel._set_decoder_lora_active(False)

                if check_exactness:
                    assert h_sum_res is not None
                    exactness = self._summarize_exactness(h_s, h_t, h_sum_res, ctx_s, ctx_t, cut_s, cut_t)
        finally:
            self._cap_fn = None
            self.set_bank(prev_bank, prev_g)

        return {
            "U": U_map,
            "J": J_map,
            "tail": tail,
            "stream_len": stream_len,
            "exactness": exactness,
        }

    def _summarize_exactness(
        self,
        h_s: torch.Tensor,
        h_t: torch.Tensor,
        h_sum_res: torch.Tensor,
        ctx_s: Dict[str, Any],
        ctx_t: Dict[str, Any],
        cut_s: int,
        cut_t: int,
        *,
        h_sum_naive: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        norm_s = self.lm.embedding_norm(h_s)
        norm_t = self.lm.embedding_norm(h_t)
        norm_r = self.lm.embedding_norm(h_sum_res)
        pred_s = torch.arange(ctx_s["P"] - 1, ctx_s["T"] - 1, device=self.device)
        pred_t = torch.arange(ctx_t["P"] - 1, ctx_t["T"] - 1, device=self.device)
        lp_s = self.logp_positions(norm_s, pred_s)
        lp_t = self.logp_positions(norm_t, pred_t)
        lp_r = self.logp_positions(norm_r, pred_s)
        kl_s = float((lp_t.exp() * (lp_t - lp_s)).sum(-1).mean().item())
        kl_r = float((lp_t.exp() * (lp_t - lp_r)).sum(-1).mean().item())
        out: Dict[str, Any] = {
            "without_gaps_max_abs": round(float((h_s[0, cut_s:].float() - h_t[0, cut_t:].float()).abs().max().item()), 5),
            "residual_exact_max_abs": round(float((h_sum_res[0, cut_s:].float() - h_t[0, cut_t:].float()).abs().max().item()), 5),
            "kl_student": round(kl_s, 5),
            "kl_residual_exact": round(kl_r, 5),
            "kl_reduction_residual_pct": round(100.0 * (1.0 - kl_r / max(kl_s, 1e-8)), 3),
        }
        if h_sum_naive is not None:
            norm_n = self.lm.embedding_norm(h_sum_naive)
            lp_n = self.logp_positions(norm_n, pred_s)
            kl_n = float((lp_t.exp() * (lp_t - lp_n)).sum(-1).mean().item())
            out["naive_no_boundary_max_abs"] = round(
                float((h_sum_naive[0, cut_s:].float() - h_t[0, cut_t:].float()).abs().max().item()), 5
            )
            out["kl_naive_no_boundary"] = round(kl_n, 5)
            out["kl_reduction_naive_pct"] = round(100.0 * (1.0 - kl_n / max(kl_s, 1e-8)), 3)
        return out

    @torch.no_grad()
    def capture_key_inputs(
        self,
        encoded: Dict[str, Any],
        gen_ids: Sequence[int],
        *,
        target_steps: Sequence[int],
        routed: bool,
        max_ctx_pos: int = 32,
        seed: int = 42,
    ) -> Dict[str, Any]:
        prev_bank, prev_g = self._active_bank, self._active_gamma
        self.set_bank(None, 0.0)
        ctx = self.build_full_ctx(encoded, gen_ids)
        P, T = ctx["P"], ctx["T"]
        tail = min(self.tail_positions, P)
        cut = P - tail
        rng = np.random.default_rng(seed)
        ctx_all = np.arange(0, cut)
        if len(ctx_all) > max_ctx_pos:
            ctx_pick = np.sort(rng.choice(ctx_all, size=max_ctx_pos, replace=False))
        else:
            ctx_pick = ctx_all
        stream_pick = np.arange(cut, T)
        chosen = np.concatenate([ctx_pick, stream_pick])
        cls = np.concatenate([
            np.zeros(len(ctx_pick), dtype=np.int32),
            np.full(len(stream_pick), 1 if routed else 2, dtype=np.int32),
        ])
        chosen_t = torch.tensor(chosen, dtype=torch.long, device=self.device)
        target_set = set(target_steps)
        X_map: Dict[int, np.ndarray] = {}

        def _cap(l_idx: int, kind: str, tensor: torch.Tensor) -> None:
            if kind == "mlpin" and l_idx in target_set:
                X_map[l_idx] = tensor[0, chosen_t].detach().to(torch.float32).cpu().numpy().astype(np.float16)

        self._cap_fn = _cap
        try:
            self.forward_full(ctx)
        finally:
            self._cap_fn = None
            self.set_bank(prev_bank, prev_g)
        return {"X": X_map, "cls": cls, "routed": int(routed)}

    @torch.no_grad()
    def eval_teacher_student_kl(
        self,
        val_triples: Sequence[Tuple[Dict[str, Any], Dict[str, Any], List[int]]],
        *,
        teacher_logps: Optional[List[torch.Tensor]] = None,
    ) -> Tuple[float, List[torch.Tensor]]:
        cached_t: List[torch.Tensor] = list(teacher_logps) if teacher_logps is not None else []
        kls: List[float] = []
        for i, (enc_s, enc_t, gen_ids) in enumerate(val_triples):
            if not gen_ids:
                continue
            ctx_s = self.build_full_ctx(enc_s, gen_ids)
            pred_s = torch.arange(ctx_s["P"] - 1, ctx_s["T"] - 1, device=self.device)
            if pred_s.numel() == 0:
                continue
            if teacher_logps is None:
                prev_bank, prev_g = self._active_bank, self._active_gamma
                self.set_bank(None, 0.0)
                ctx_t = self.build_full_ctx(enc_t, gen_ids)
                pred_t = torch.arange(ctx_t["P"] - 1, ctx_t["T"] - 1, device=self.device)
                lp_t = self.logp_positions(self.forward_full(ctx_t), pred_t).cpu()
                self.set_bank(prev_bank, prev_g)
                cached_t.append(lp_t)
            else:
                lp_t = cached_t[i]
            lp_s = self.logp_positions(self.forward_full(ctx_s), pred_s).cpu()
            kl = float((lp_t.exp() * (lp_t - lp_s)).sum(-1).mean().item())
            kls.append(kl)
        return (float(np.mean(kls)) if kls else float("inf")), cached_t

    @torch.no_grad()
    def verify_tail_skip_with_rekey(
        self,
        bank: ReKeyBank,
        gamma: float,
        *,
        prompt_len: int = 920,
        decode_steps: int = 3,
    ) -> Dict[str, Any]:
        """Verify 802-token Decoder tail-window skip remains exact with non-zero ReKeyBank active."""
        self.set_bank(bank, gamma)
        try:
            rng = torch.Generator(device="cpu").manual_seed(1234)
            prompt_ids = torch.randint(10, 4000, (1, prompt_len), generator=rng, device="cpu").to(self.device)
            dec_ids = torch.randint(10, 4000, (1, decode_steps), generator=rng, device="cpu").to(self.device)

            rt_full = UMoltRuntimeOptions(
                prefill_depth=1, text_decode_depth=1, audio_decode_depth=1,
                cross_alpha=self.alpha, use_tail_skip=False, ablate_memory=True, use_decoder_lora=True,
            )
            rt_skip = UMoltRuntimeOptions(
                prefill_depth=1, text_decode_depth=1, audio_decode_depth=1,
                cross_alpha=self.alpha, use_tail_skip=True, ablate_memory=True, use_decoder_lora=True,
            )
            c_full = self.umodel.make_cache(max_depth=1)
            c_skip = self.umodel.make_cache(max_depth=1)

            h_full_p = self.umodel.forward_hidden(input_ids=prompt_ids, cache=c_full, runtime=rt_full, step_kind="prefill")[:, -1:, :]
            h_skip_p = self.umodel.forward_hidden(input_ids=prompt_ids, cache=c_skip, runtime=rt_skip, step_kind="prefill")
            l_full_p = self.umodel.project_logits(h_full_p).float()
            l_skip_p = self.umodel.project_logits(h_skip_p).float()
            prefill_h_diff = float((h_full_p.float() - h_skip_p.float()).abs().max().item())
            prefill_l_diff = float((l_full_p - l_skip_p).abs().max().item())
            argmax_ok = [int(l_full_p[0, 0].argmax().item()) == int(l_skip_p[0, 0].argmax().item())]

            dec_h_diffs = []
            dec_l_diffs = []
            for t in range(decode_steps):
                tok = dec_ids[:, t : t + 1]
                hf = self.umodel.forward_hidden(input_ids=tok, cache=c_full, runtime=rt_full, step_kind="text_decode")
                hs = self.umodel.forward_hidden(input_ids=tok, cache=c_skip, runtime=rt_skip, step_kind="text_decode")
                lf = self.umodel.project_logits(hf).float()
                ls = self.umodel.project_logits(hs).float()
                dec_h_diffs.append(float((hf.float() - hs.float()).abs().max().item()))
                dec_l_diffs.append(float((lf - ls).abs().max().item()))
                argmax_ok.append(int(lf[0, 0].argmax().item()) == int(ls[0, 0].argmax().item()))

            return {
                "prompt_len": prompt_len,
                "skipped_tokens": int(c_skip.decoder_skipped_tokens),
                "gamma": float(gamma),
                "n_steps": len(bank.step_indices),
                "prefill_hidden_max_abs": round(prefill_h_diff, 6),
                "prefill_logits_max_abs": round(prefill_l_diff, 6),
                "decode_hidden_max_abs": round(max(dec_h_diffs), 6),
                "decode_logits_max_abs": round(max(dec_l_diffs), 6),
                "all_argmax_match": all(argmax_ok),
            }
        finally:
            self.set_bank(None, 0.0)


def eval_number_split(
    lab: ULfm3BaseRsiLab,
    num_items: Sequence[Dict[str, Any]],
    sil_items: Sequence[Dict[str, Any]],
    conv_fn,
    *,
    tag: str,
    max_new_tokens: int = 32,
    include_swap: bool = True,
) -> Dict[str, Any]:
    t0 = time.time()
    orig_rows: List[Dict[str, Any]] = []
    swap_rows: List[Dict[str, Any]] = []
    sil_rows: List[Dict[str, Any]] = []

    n = len(num_items)
    for it in num_items:
        enc = lab.encode_conv(conv_fn(it, it["audio"]))
        txt, gids = lab.generate_greedy(enc, max_new_tokens=max_new_tokens)
        strict_val = answer_number(txt)
        relax_val = relaxed_final_number(txt)
        orig_rows.append({
            "id": it["id"],
            "spoken": it["spoken"],
            "gold_num": it["gold_num"],
            "gold_zh": it["gold_zh"],
            "text": txt,
            "gen_ids": gids,
            "stopped": len(gids) < max_new_tokens,
            "strict_val": strict_val,
            "strict_ok": strict_val == it["gold_num"],
            "relaxed_val": relax_val,
            "relaxed_ok": relax_val == it["gold_num"],
            "repeated_input": strict_val == it["num"],
        })

    if include_swap and n >= 2:
        for i in range(n):
            j = (i + 1) % n
            src = num_items[j]
            enc = lab.encode_conv(conv_fn(src, src["audio"]))
            txt, gids = lab.generate_greedy(enc, max_new_tokens=max_new_tokens)
            strict_val = answer_number(txt)
            relax_val = relaxed_final_number(txt)
            swap_rows.append({
                "id": f"{num_items[i]['id']}->swap->{src['id']}",
                "orig_id": num_items[i]["id"],
                "audio_id": src["id"],
                "audio_spoken": src["spoken"],
                "gold_num": src["gold_num"],
                "text": txt,
                "stopped": len(gids) < max_new_tokens,
                "strict_val": strict_val,
                "strict_ok": strict_val == src["gold_num"],
                "relaxed_val": relax_val,
                "relaxed_ok": relax_val == src["gold_num"],
                "changed_from_orig": txt != orig_rows[i]["text"],
            })

    for s in sil_items:
        enc = lab.encode_conv(conv_fn(s, s["audio"]))
        txt, gids = lab.generate_greedy(enc, max_new_tokens=max_new_tokens)
        has_num = mentions_number(txt)
        sil_rows.append({
            "id": s["id"],
            "dur_s": s["dur_s"],
            "text": txt,
            "gen_ids": gids,
            "stopped": len(gids) < max_new_tokens,
            "mentions_number": has_num,
            "clean": not has_num,
        })

    strict_acc = 100.0 * sum(r["strict_ok"] for r in orig_rows) / max(1, len(orig_rows))
    relaxed_acc = 100.0 * sum(r["relaxed_ok"] for r in orig_rows) / max(1, len(orig_rows))
    repeat_rate = 100.0 * sum(r["repeated_input"] for r in orig_rows) / max(1, len(orig_rows))
    swap_strict = 100.0 * sum(r["strict_ok"] for r in swap_rows) / max(1, len(swap_rows)) if swap_rows else None
    swap_changed = 100.0 * sum(r["changed_from_orig"] for r in swap_rows) / max(1, len(swap_rows)) if swap_rows else None
    sil_num_rate = 100.0 * sum(r["mentions_number"] for r in sil_rows) / max(1, len(sil_rows)) if sil_rows else None

    print(
        f"  [{tag:30s}] strict={strict_acc:5.1f}% | relaxed={relaxed_acc:5.1f}% | "
        f"repeat={repeat_rate:4.1f}% | swap_strict={swap_strict if swap_strict is not None else -1:5.1f}% "
        f"(chg={swap_changed if swap_changed is not None else -1:4.1f}%) | "
        f"sil_num={sil_num_rate if sil_num_rate is not None else -1:5.1f}% | {time.time()-t0:.1f}s",
        flush=True,
    )
    return {
        "tag": tag,
        "strict_acc_pct": round(strict_acc, 2),
        "relaxed_acc_pct": round(relaxed_acc, 2),
        "repeat_input_pct": round(repeat_rate, 2),
        "swap_strict_acc_pct": round(swap_strict, 2) if swap_strict is not None else None,
        "swap_changed_pct": round(swap_changed, 2) if swap_changed is not None else None,
        "silence_numeric_pct": round(sil_num_rate, 2) if sil_num_rate is not None else None,
        "orig_rows": orig_rows,
        "swap_rows": swap_rows,
        "sil_rows": sil_rows,
    }


def eval_unrouted_retention(
    lab: ULfm3BaseRsiLab,
    qa_pairs: Sequence[Tuple[str, str, str]],
    asr_items: Sequence[Dict[str, Any]],
    *,
    tag: str,
) -> Dict[str, Any]:
    qa_hits = 0
    qa_outs = []
    for qid, q, key in qa_pairs:
        enc = lab.encode_conv([
            {"role": "system", "content": "Respond with text."},
            {"role": "user", "content": q},
        ])
        txt, _ = lab.generate_greedy(enc, max_new_tokens=32)
        ok = key.lower() in txt.lower()
        qa_hits += int(ok)
        qa_outs.append({"id": qid, "text": txt, "ok": ok})

    asr_refs, asr_hyps = [], []
    for it in asr_items:
        enc = lab.encode_conv([
            {"role": "system", "content": "Perform ASR."},
            {"role": "user", "content": [{"type": "audio", "audio": it["audio"]}]},
        ])
        txt, _ = lab.generate_greedy(enc, max_new_tokens=24)
        asr_refs.append(it["spoken"])
        asr_hyps.append(txt)
    asr_cer = round(corpus_err_rate(asr_refs, asr_hyps, "zh"), 2)
    qa_acc = round(100.0 * qa_hits / max(1, len(qa_pairs)), 2)
    print(f"  [{tag:30s}] unrouted_qa={qa_acc:5.1f}% | unrouted_asr_cer={asr_cer:5.2f}%", flush=True)
    return {"qa_acc_pct": qa_acc, "asr_cer_pct": asr_cer, "qa_outs": qa_outs}


def run_scope_track(
    lab: ULfm3BaseRsiLab,
    *,
    track_name: str,
    scope: str,
    teacher_conv_fn,
    fit_all: Sequence[Dict[str, Any]],
    val_nums: Sequence[Dict[str, Any]],
    val_sils: Sequence[Dict[str, Any]],
    test_nums: Sequence[Dict[str, Any]],
    test_sils: Sequence[Dict[str, Any]],
    student_val_res: Dict[str, Any],
    student_test_res: Dict[str, Any],
    out_dir: Path,
    rank: int = 48,
    rounds: int = 2,
) -> Dict[str, Any]:
    run_tag = f"{track_name}_{scope}"
    print(f"\n================ TRACK: {run_tag} (rank={rank}, rounds={rounds}) ================", flush=True)
    target_steps = list(range(lab.split_layer, lab.n_layers)) if scope == "decoder_12" else list(range(0, lab.n_layers))
    eos = int(lab.eos_id)

    fit_enc_s = [lab.encode_conv(make_student_conv(it["audio"])) for it in fit_all]
    fit_enc_t = [lab.encode_conv(teacher_conv_fn(it, it["audio"])) for it in fit_all]
    val_all = list(val_nums) + list(val_sils)
    val_enc_s = [lab.encode_conv(make_student_conv(it["audio"])) for it in val_all]
    val_enc_t = [lab.encode_conv(teacher_conv_fn(it, it["audio"])) for it in val_all]

    fit_t_gens: List[List[int]] = []
    fit_s_gens: List[List[int]] = []
    fit_t_ok = 0
    for i, it in enumerate(fit_all):
        t_txt, t_ids = lab.generate_greedy(fit_enc_t[i], max_new_tokens=24)
        _, s_ids = lab.generate_greedy(fit_enc_s[i], max_new_tokens=24)
        is_ok = (not mentions_number(t_txt)) if it["kind"] == "silence" else (answer_number(t_txt) == it["gold_num"])
        if is_ok and len(t_ids) > 0:
            fit_t_ok += 1
            fit_t_gens.append(list(t_ids) + [eos])
        else:
            gold_ids = lab.tokenizer.encode(it["gold_zh"], add_special_tokens=False)
            fit_t_gens.append(list(gold_ids) + [eos])
        fit_s_gens.append(list(s_ids) + [eos])

    val_triples: List[Tuple[Dict[str, Any], Dict[str, Any], List[int]]] = []
    for i, it in enumerate(val_all):
        t_txt, t_ids = lab.generate_greedy(val_enc_t[i], max_new_tokens=24)
        is_ok = (not mentions_number(t_txt)) if it["kind"] == "silence" else (answer_number(t_txt) == it["gold_num"])
        if is_ok and len(t_ids) > 0:
            val_triples.append((val_enc_s[i], val_enc_t[i], list(t_ids) + [eos]))
        else:
            gold_ids = lab.tokenizer.encode(it["gold_zh"], add_special_tokens=False)
            val_triples.append((val_enc_s[i], val_enc_t[i], list(gold_ids) + [eos]))

    print(f"  [fit] Teacher natural rule-pass on fit: {fit_t_ok}/{len(fit_all)}", flush=True)

    # Exactness verification on first number sample
    ex_rec = lab.capture_regap_one(
        fit_enc_s[0], fit_enc_t[0], fit_t_gens[0], scope=scope, check_exactness=True
    )
    print(f"  [exactness:{run_tag}] {json.dumps(ex_rec['exactness'])}", flush=True)

    # Unrouted controls for route-key fitting + val drift guard
    unrouted_fit_convs = [
        [{"role": "system", "content": "Perform ASR."}, {"role": "user", "content": [{"type": "audio", "audio": it["audio"]}]}]
        for it in fit_all[:12] if it["kind"] == "number"
    ] + [
        [{"role": "system", "content": "Respond with text."}, {"role": "user", "content": q}]
        for _, q, _ in UNROUTED_QA_VAL
    ]
    unrouted_fit_encs = [lab.encode_conv(c) for c in unrouted_fit_convs]
    unrouted_fit_gens = [list(lab.generate_greedy(e, max_new_tokens=24)[1]) + [eos] for e in unrouted_fit_encs]

    val_unrouted_convs = [
        [{"role": "system", "content": "Perform ASR."}, {"role": "user", "content": [{"type": "audio", "audio": it["audio"]}]}]
        for it in val_nums[:6]
    ] + [
        [{"role": "system", "content": "Respond with text."}, {"role": "user", "content": q}]
        for _, q, _ in UNROUTED_QA_VAL
    ]
    val_unrouted_encs = [lab.encode_conv(c) for c in val_unrouted_convs]
    val_unrouted_triples = []
    for e in val_unrouted_encs:
        _, gids = lab.generate_greedy(e, max_new_tokens=24)
        val_unrouted_triples.append((e, e, list(gids) + [eos]))

    # Key inputs
    key_records: List[Dict[str, Any]] = []
    for i in range(len(fit_all)):
        key_records.append(
            lab.capture_key_inputs(fit_enc_s[i], fit_s_gens[i], target_steps=target_steps, routed=True, seed=100 + i)
        )
    for i in range(len(unrouted_fit_encs)):
        key_records.append(
            lab.capture_key_inputs(unrouted_fit_encs[i], unrouted_fit_gens[i], target_steps=target_steps, routed=False, seed=500 + i)
        )

    # Initial gap pool (Round 1: Teacher + Student r0)
    gap_pool: List[Dict[str, Any]] = []
    for i, it in enumerate(fit_all):
        for src_tag, gids in (("teacher", fit_t_gens[i]), ("student_r0", fit_s_gens[i])):
            rec = lab.capture_regap_one(fit_enc_s[i], fit_enc_t[i], gids, scope=scope, check_exactness=False)
            rec["row_id"] = it["id"]
            rec["round"] = 1
            rec["source"] = src_tag
            gap_pool.append(rec)

    # Log gap norm distribution per layer (to see how much L12 absorbs in decoder_12 vs full_24)
    layer_gap_rms: Dict[str, float] = {}
    for l in target_steps:
        arr = np.concatenate([r["J"][l].astype(np.float32) for r in gap_pool], axis=0)
        layer_gap_rms[str(l)] = round(float(np.sqrt(np.mean(arr * arr))), 4)
    print(f"  [gap_rms:{run_tag}] {layer_gap_rms}", flush=True)

    teacher_val_logps = None
    unrouted_val_logps = None
    best_bank: Optional[ReKeyBank] = None
    best_gamma = 0.0
    best_val_obj = float("inf")
    round_logs: List[Dict[str, Any]] = []
    gammas = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5)

    for rd in range(1, rounds + 1):
        if rd > 1 and best_bank is not None and best_gamma > 0.0:
            lab.set_bank(best_bank, best_gamma)
            for i, it in enumerate(fit_all):
                _, gids = lab.generate_greedy(fit_enc_s[i], max_new_tokens=24)
                lab.set_bank(None, 0.0)
                rec = lab.capture_regap_one(
                    fit_enc_s[i], fit_enc_t[i], list(gids) + [eos], scope=scope, check_exactness=False
                )
                rec["row_id"] = it["id"]
                rec["round"] = rd
                rec["source"] = f"student_r{rd - 1}"
                gap_pool.append(rec)
                lab.set_bank(best_bank, best_gamma)
            lab.set_bank(None, 0.0)

        bank = fit_rekey_bank(gap_pool, key_records, target_steps, rank=rank, use_route_key=True)
        ls_rows = []
        rd_best = None
        for g in gammas:
            lab.set_bank(bank if g > 0.0 else None, g)
            kl_task, teacher_val_logps = lab.eval_teacher_student_kl(val_triples, teacher_logps=teacher_val_logps)
            kl_drift, unrouted_val_logps = lab.eval_teacher_student_kl(val_unrouted_triples, teacher_logps=unrouted_val_logps)
            obj = kl_task + 0.5 * kl_drift
            ls_rows.append({
                "gamma": g,
                "val_kl_task": round(kl_task, 4),
                "val_kl_unrouted_drift": round(kl_drift, 4),
                "obj": round(obj, 4),
            })
            if rd_best is None or obj < rd_best[0]:
                rd_best = (obj, g, kl_task, kl_drift)
        lab.set_bank(None, 0.0)
        assert rd_best is not None
        print(f"  [round {rd}] mean_explained_val={bank.meta['mean_explained_val']:+.4f} | best_gamma={rd_best[1]} | ls={ls_rows}", flush=True)
        round_logs.append({
            "round": rd,
            "mean_explained_val": bank.meta["mean_explained_val"],
            "blocks": bank.meta["blocks"],
            "line_search": ls_rows,
            "best_gamma": rd_best[1],
            "best_obj": round(rd_best[0], 4),
        })
        if rd_best[0] < best_val_obj:
            best_val_obj = rd_best[0]
            best_bank = bank
            best_gamma = float(rd_best[1])

    val_eval = None
    test_eval = None
    test_ret = None
    tail_skip_check = None
    exported_dir: Optional[str] = None
    try:
        if best_bank is not None and best_gamma > 0.0:
            lab.set_bank(best_bank, best_gamma)
            val_eval = eval_number_split(
                lab, val_nums, val_sils, lambda it, wav: make_student_conv(wav),
                tag=f"{run_tag}_VAL_g{best_gamma}",
            )
            test_eval = eval_number_split(
                lab, test_nums, test_sils, lambda it, wav: make_student_conv(wav),
                tag=f"{run_tag}_TEST_g{best_gamma}",
            )
            test_ret = eval_unrouted_retention(lab, UNROUTED_QA_TEST, test_nums[:6], tag=f"{run_tag}_TEST_ret")
            tail_skip_check = lab.verify_tail_skip_with_rekey(best_bank, best_gamma)
            print(f"  [tail_skip:{run_tag}] {json.dumps(tail_skip_check)}", flush=True)

            bank_dir = out_dir / f"rekey_{run_tag}"
            export_rekey_bank_v1(
                best_bank,
                bank_dir,
                gamma=best_gamma,
                hidden_size=lab.hidden,
                num_hidden_layers=lab.n_layers,
                metadata={
                    "track": track_name,
                    "scope": scope,
                    "adapter": "u_lfm3_r1_stage1a_clean",
                    "test_strict_acc_pct": test_eval["strict_acc_pct"],
                    "test_swap_strict_acc_pct": test_eval["swap_strict_acc_pct"],
                    "test_silence_numeric_pct": test_eval["silence_numeric_pct"],
                },
            )
            exported_dir = str(bank_dir)
    finally:
        lab.set_bank(None, 0.0)

    stats: Dict[str, Any] = {}
    verdict = "REJECT"
    reason = "val_kl_line_search_selected_gamma_zero"
    if test_eval is not None:
        orig_deltas = [
            float(c["strict_ok"]) - float(b["strict_ok"])
            for c, b in zip(test_eval["orig_rows"], student_test_res["orig_rows"])
        ]
        swap_deltas = [
            float(c["strict_ok"]) - float(b["strict_ok"])
            for c, b in zip(test_eval["swap_rows"], student_test_res["swap_rows"])
        ]
        sil_deltas = [
            float(c["clean"]) - float(b["clean"])
            for c, b in zip(test_eval["sil_rows"], student_test_res["sil_rows"])
        ]
        p_orig = paired_sign_flip_p(orig_deltas)
        p_swap = paired_sign_flip_p(swap_deltas)
        p_sil = paired_sign_flip_p(sil_deltas)
        stats = {
            "test_orig_delta_pp": round(100.0 * float(np.mean(orig_deltas)), 2),
            "test_orig_p": round(p_orig, 5),
            "test_swap_delta_pp": round(100.0 * float(np.mean(swap_deltas)), 2),
            "test_swap_p": round(p_swap, 5),
            "test_sil_clean_delta_pp": round(100.0 * float(np.mean(sil_deltas)), 2),
            "test_sil_p": round(p_sil, 5),
        }
        sil_no_reg = (test_eval["silence_numeric_pct"] or 0.0) <= (student_test_res["silence_numeric_pct"] or 0.0) + 1e-6
        if p_orig <= 0.05 and p_swap <= 0.05 and sil_no_reg and test_eval["strict_acc_pct"] > student_test_res["strict_acc_pct"]:
            verdict = "PASS_U_LFM3_REKEYBANK"
            reason = "significant_gain_on_heldout_orig_and_swap_without_silence_regression"
        else:
            reason = (
                f"heldout_gate_failed(orig_p={p_orig:.4f}, swap_p={p_swap:.4f}, "
                f"orig={test_eval['strict_acc_pct']}%, swap={test_eval['swap_strict_acc_pct']}%, "
                f"sil_num={test_eval['silence_numeric_pct']}%)"
            )

    print(f"  [VERDICT:{run_tag}] {verdict} ({reason}) | stats={stats}", flush=True)
    return {
        "track": track_name,
        "scope": scope,
        "n_steps": len(target_steps),
        "exactness": ex_rec["exactness"],
        "layer_gap_rms": layer_gap_rms,
        "best_gamma": best_gamma,
        "rounds": round_logs,
        "val_eval": val_eval,
        "test_eval": test_eval,
        "test_retention": test_ret,
        "tail_skip_check": tail_skip_check,
        "exported_bank_dir": exported_dir,
        "test_stats": stats,
        "verdict": verdict,
        "reason": reason,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 2 BaseRSI on U-LFM3-Omni (12-step Decoder vs 24-step Full)")
    ap.add_argument("--model", type=str, default=str(Path.home() / "models/LiquidAI/LFM3-Omni-2B"))
    ap.add_argument("--adapter", type=Path, default=REPO_ROOT / "artifacts/looplfm3/u_lfm3_r1_stage1a_clean")
    ap.add_argument("--audio-dir", type=Path, default=REPO_ROOT / "artifacts/looplfm3/basersi_number_82/audio")
    ap.add_argument("--output-dir", type=Path, default=REPO_ROOT / "artifacts/looplfm3/basersi_u_lfm3_82")
    ap.add_argument("--device", type=str, default="mps")
    ap.add_argument("--rank", type=int, default=48)
    ap.add_argument("--rounds", type=int, default=2)
    args = ap.parse_args()

    t0 = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[init] Loading LFM3-Omni-2B + U-LFM3 adapter {args.adapter} on {args.device}...", flush=True)
    lab = ULfm3BaseRsiLab(args.model, args.adapter, device=args.device, dtype=torch.bfloat16)
    ds = load_cached_82_datasets(args.audio_dir)
    fit_nums, val_nums, test_nums = ds["numbers"]["fit"], ds["numbers"]["val"], ds["numbers"]["test"]
    fit_sils, val_sils, test_sils = ds["silence"]["fit"], ds["silence"]["val"], ds["silence"]["test"]
    fit_all = list(fit_nums) + list(fit_sils)

    print("\n================ BASELINE: U-LFM3-Omni (R=1, no ReKeyBank) ================", flush=True)
    student_val = eval_number_split(lab, val_nums, val_sils, lambda it, wav: make_student_conv(wav), tag="U_R1_VAL_student")
    student_test = eval_number_split(lab, test_nums, test_sils, lambda it, wav: make_student_conv(wav), tag="U_R1_TEST_student")
    base_test_ret = eval_unrouted_retention(lab, UNROUTED_QA_TEST, test_nums[:6], tag="U_R1_TEST_ret")

    harness_specs = [
        ("H3_privileged", lambda it, wav: make_h3_privileged(it, wav)),
        ("H1_sys_strict", lambda it, wav: make_h1_sys_strict(wav)),
    ]
    gate1: Dict[str, Any] = {}
    raw_ps: List[float] = []
    names: List[str] = []
    for hname, hfn in harness_specs:
        rv = eval_number_split(lab, val_nums, val_sils, hfn, tag=f"U_R1_VAL_{hname}")
        rt = eval_number_split(lab, test_nums, test_sils, hfn, tag=f"U_R1_TEST_{hname}")
        orig_d = [float(h["strict_ok"]) - float(s["strict_ok"]) for h, s in zip(rv["orig_rows"], student_val["orig_rows"])]
        swap_d = [float(h["strict_ok"]) - float(s["strict_ok"]) for h, s in zip(rv["swap_rows"], student_val["swap_rows"])]
        p_o = paired_sign_flip_p(orig_d)
        raw_ps.append(p_o)
        names.append(hname)
        gate1[hname] = {
            "val": rv,
            "test_ceiling": rt,
            "val_orig_delta_pp": round(100.0 * float(np.mean(orig_d)), 2),
            "val_orig_p_raw": round(p_o, 5),
            "val_swap_delta_pp": round(100.0 * float(np.mean(swap_d)), 2),
        }
    for hname, ph in zip(names, holm_adjust(raw_ps)):
        gate1[hname]["val_orig_p_holm"] = round(ph, 5)
        gate1[hname]["gate1_pass"] = bool(ph <= 0.05 and gate1[hname]["val_orig_delta_pp"] > 0)

    results: Dict[str, Any] = {}
    for hname, hfn in harness_specs:
        for scope in ("decoder_12", "full_24"):
            key = f"{hname}_{scope}"
            results[key] = run_scope_track(
                lab,
                track_name=hname,
                scope=scope,
                teacher_conv_fn=hfn,
                fit_all=fit_all,
                val_nums=val_nums,
                val_sils=val_sils,
                test_nums=test_nums,
                test_sils=test_sils,
                student_val_res=student_val,
                student_test_res=student_test,
                out_dir=args.output_dir,
                rank=args.rank,
                rounds=args.rounds,
            )

    report = {
        "task": "u-lfm3-omni-phase2-basersi-rekeybank",
        "scope_note": (
            "Synthetic cross-voice Gate 1-3 feasibility study on cached #82 disjoint splits "
            "(fit=LFM3-female, val=LFM3-male, test=Breeze-TTS-2). Compares 12-step Decoder-only "
            "(L12..23) vs 24-step Full (L0..23) ReKeyBank stacked on U-LFM3-Omni (R=1, stage1a_clean)."
        ),
        "model": args.model,
        "adapter": str(args.adapter),
        "rank": args.rank,
        "rounds": args.rounds,
        "dataset": ds["summary"],
        "student_val": student_val,
        "student_test": student_test,
        "student_test_retention": base_test_ret,
        "gate1": gate1,
        "tracks": results,
        "elapsed_s": round(time.time() - t0, 1),
    }

    out_json = args.output_dir / "report.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"\n================ DONE ({report['elapsed_s']}s) -> {out_json} ================", flush=True)
    for k, r in results.items():
        te = r["test_eval"]
        ret = r["test_retention"]
        print(
            f"  SUMMARY {k:26s} | verdict={r['verdict']:21s} | ex={r['exactness']['kl_reduction_residual_pct']:.2f}% | "
            f"g={r['best_gamma']} | test_strict={te['strict_acc_pct'] if te else 'N/A'}% | "
            f"swap={te['swap_strict_acc_pct'] if te else 'N/A'}% | sil_num={te['silence_numeric_pct'] if te else 'N/A'}% | "
            f"qa={ret['qa_acc_pct'] if ret else 'N/A'}% | asr={ret['asr_cer_pct'] if ret else 'N/A'}%",
            flush=True,
        )
    gc.collect()
    _clear_device_cache(args.device)


if __name__ == "__main__":
    main()
