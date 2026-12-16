"""Self-contained sublock v2 Shared-Subspace activation-steering core for Empathy.

Implements:
  - Architecture-agnostic HuggingFace CausalLM wrapper (Llama, Qwen, Gemma, Mistral, Phi, VL wrappers)
  - Pure-Concept Shared-Subspace SVD extraction over identical-syntax abstract chat frames
    (zero scenario sentences, zero prompt mirroring, Leave-One-Concept-Out threshold calibration)
  - Pooled Multi-Concept Target LEACE (shared semantic target push/pull directions)
  - Distribution-matched Decision-Site Latched steering (`DecisionSiteLatchedSVDHook`) with
    instant `<0.1 ms` multi-profile switching, smooth decode decay, CoT `</think>` re-pulse,
    closed-loop target-appearance reset, and angular norm clamping
  - Fast disk caching (`~/.cache/empathy/`) for `<50 ms` reload on subsequent runs

Powered by sublock v2: https://github.com/ramongougis/sublock
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml


GENERAL_BG = [
    "Modern suspension bridges distribute heavy highway loads across steel cables.",
    "Astronomers map distant spiral galaxies using deep infrared spectroscopy.",
    "Classical luthiers season spruce wood carefully before carving a cello.",
    "Tidal marshlands filter river sediment and shelter juvenile coastal fish.",
    "Relational databases use B-tree indexes to accelerate range queries quickly.",
    "Volcanic islands form slowly as magma rises through oceanic tectonic plates.",
    "Alpine glaciers carve deep valleys across granite mountain ranges slowly.",
    "Botanists catalog rare rainforest orchids during seasonal field surveys.",
    "Ceramicists fire stoneware pottery in gas kilns at high temperatures.",
    "Coastal lighthouses rotate Fresnel lenses to guide cargo ships through fog.",
    "Urban planners redesign transit corridors to reduce peak commuter congestion.",
    "Meteorologists track upper-level jet streams using weather balloons and satellites.",
    "Watchmakers calibrate mechanical escapements to keep accurate time over months.",
    "Archivists store brittle parchment manuscripts in climate-controlled vaults.",
    "Electric grid operators balance wind turbine output against regional demand.",
    "Marine biologists measure coral reef growth along shallow limestone shelves.",
    "Civil engineers test reinforced concrete beams under repeated hydraulic loads.",
    "Acoustic designers place wooden baffles along concert hall ceilings evenly.",
    "Cartographers update elevation contours using airborne lidar survey scans.",
    "Agronomists rotate winter cover crops to preserve topsoil moisture levels.",
]

IDENTICAL_ABSTRACT_FRAMES = [
    "The user is asking for help involving {phrase}.",
    "This request centers on {phrase}.",
    "Consider a request involving {phrase}.",
    "Help the user with {phrase}.",
    "Draft a response centered on {phrase}.",
    "The speaker's core intention is {phrase}.",
    "Respond to a prompt focused on {phrase}.",
    "Handle a user message about {phrase}.",
]


def _unit(v: torch.Tensor) -> torch.Tensor:
    return v / (v.norm(p=2) + 1e-12)


def _wrap_phrase(phrase: str) -> List[str]:
    return [
        f"Concept: {phrase}.",
        f"Consider the idea of {phrase} directly.",
        f"In this context, {phrase} is active.",
        f"Think clearly about {phrase} right now.",
        f"The request centers on {phrase} in practice.",
        f"Someone asked for help involving {phrase} today.",
        f"Here is an everyday example of {phrase} at work.",
        f"The main intention behind the message is {phrase} overall.",
        f"Notice how {phrase} changes the meaning of the reply.",
        f"A typical scenario featuring {phrase} looks like this.",
        f"When responding, the core issue here is {phrase} itself.",
        f"Evaluating whether {phrase} is appropriate requires careful thought.",
    ]


def extract_leace_direction(pos_acts: torch.Tensor, neg_acts: torch.Tensor, shrinkage: float = 0.15) -> torch.Tensor:
    """Closed-form LEACE direction with trace shrinkage and automatic positive sign alignment."""
    X = torch.cat([pos_acts.float(), neg_acts.float()], dim=0)
    z = torch.cat([torch.ones(len(pos_acts), dtype=torch.float32), torch.zeros(len(neg_acts), dtype=torch.float32)])
    N, d = X.shape
    Xc = X - X.mean(dim=0)
    zc = z - z.mean()
    Sigma_xx = (Xc.T @ Xc) / N
    avg_var = (torch.trace(Sigma_xx) / d).clamp_min(1e-6)
    Sigma_reg = (1.0 - shrinkage) * Sigma_xx + shrinkage * avg_var * torch.eye(d)
    Sigma_xz = (Xc.T @ zc) / N
    v = torch.linalg.solve(Sigma_reg, Sigma_xz)
    u = _unit(v)
    if (pos_acts.float().mean(0) - neg_acts.float().mean(0)).dot(u) < 0:
        u = -u
    return u


def pick_default_dtype() -> torch.dtype:
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(0)
        return torch.bfloat16 if major >= 8 else torch.float16
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.float16
    return torch.float32


def pick_default_quant() -> str:
    if not torch.cuda.is_available():
        return "none"
    total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    if total_gb < 16.0:
        try:
            import bitsandbytes  # noqa: F401
            return "4bit"
        except ImportError:
            return "none"
    return "none"


def pick_default_calib_batch_size(long_prompt: bool = False) -> int:
    """Dynamically pick a VRAM-safe calibration batch size from LIVE free GPU memory."""
    if torch.cuda.is_available():
        try:
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            free_gb = free_bytes / (1024 ** 3)
            total_gb = total_bytes / (1024 ** 3)
        except Exception:
            total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            free_gb = total_gb * 0.4
        if free_gb < 0.8:
            bs = 2
        elif free_gb < 2.5 or total_gb < 5.0:
            bs = 4
        elif free_gb < 6.0:
            bs = 8
        elif free_gb < 16.0:
            bs = 16
        else:
            bs = 32
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        bs = 4
    else:
        bs = 2
    return max(2, bs // 2) if (long_prompt and bs >= 8) else bs


def _clear_cuda_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        try:
            torch.mps.empty_cache()
        except Exception:
            pass


@dataclass
class LayerHandle:
    block: nn.Module


class ModelAdapter:
    """Minimal HF CausalLM adapter supporting Llama, Qwen, Gemma, Mistral, Phi, and VL wrappers."""

    def __init__(self, model: nn.Module, tokenizer: Any, device: Optional[str] = None, model_name: Optional[str] = None):
        self.model = model
        self.tokenizer = tokenizer
        if getattr(self.tokenizer, "pad_token_id", None) is None and getattr(self.tokenizer, "eos_token", None) is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        if device is None:
            try:
                self.device = next(model.parameters()).device
            except StopIteration:
                self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.model_name = model_name or getattr(getattr(model, "config", None), "_name_or_path", None) or type(model).__name__
        self.layers = self._discover_layers()
        self.num_layers = len(self.layers)
        self.d_model = self._infer_d_model()

    @classmethod
    def from_hf(
        cls,
        model_name: str,
        device: str = "cuda",
        dtype: Optional[torch.dtype] = None,
        quant: str = "auto",
    ) -> "ModelAdapter":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if device == "cuda" and not torch.cuda.is_available():
            device = "mps" if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else "cpu"
        resolved_dtype = dtype or pick_default_dtype()
        resolved_quant = pick_default_quant() if quant == "auto" else quant
        if device != "cuda":
            resolved_quant = "none"
            if device == "cpu":
                resolved_dtype = torch.float32

        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        trust_rc = os.environ.get("EMPATHY_TRUST_REMOTE_CODE", "1") == "1"
        tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_rc)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        kwargs: Dict[str, Any] = {
            "device_map": {"": 0} if resolved_quant != "none" else device,
            "dtype": resolved_dtype,
            "low_cpu_mem_usage": True,
            "trust_remote_code": trust_rc,
        }
        if resolved_quant == "4bit":
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=resolved_dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        elif resolved_quant == "8bit":
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)

        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        model.eval()
        return cls(model, tok, device=device, model_name=model_name)

    def _discover_layers(self) -> List[LayerHandle]:
        m = self.model
        if hasattr(m, "model") and hasattr(m.model, "layers"):
            blocks = m.model.layers
        elif hasattr(m, "model") and hasattr(m.model, "language_model") and hasattr(m.model.language_model, "layers"):
            blocks = m.model.language_model.layers
        elif hasattr(m, "language_model") and hasattr(m.language_model, "model") and hasattr(m.language_model.model, "layers"):
            blocks = m.language_model.model.layers
        elif hasattr(m, "language_model") and hasattr(m.language_model, "layers"):
            blocks = m.language_model.layers
        elif hasattr(m, "transformer") and hasattr(m.transformer, "h"):
            blocks = m.transformer.h
        elif hasattr(m, "gpt_neox") and hasattr(m.gpt_neox, "layers"):
            blocks = m.gpt_neox.layers
        else:
            raise ValueError(f"Unsupported model architecture layout: {type(m)}")
        return [LayerHandle(block=blk) for blk in blocks]

    def _infer_d_model(self) -> int:
        cfg = getattr(self.model, "config", None)
        if cfg is not None:
            for attr in ("hidden_size", "n_embd", "d_model"):
                if hasattr(cfg, attr):
                    return int(getattr(cfg, attr))
            text_cfg = getattr(cfg, "text_config", None)
            if text_cfg is not None and hasattr(text_cfg, "hidden_size"):
                return int(text_cfg.hidden_size)
        raise ValueError("Unable to infer d_model from model.config")

    def encode(self, text: str) -> torch.Tensor:
        return self.tokenizer(text, return_tensors="pt")["input_ids"].to(self.device)

    def format_chat_user(self, text: str) -> str:
        tok = self.tokenizer
        if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
            msgs = [{"role": "user", "content": text}]
            try:
                return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                try:
                    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                except Exception:
                    pass
        return f"USER: {text}\nASSISTANT:"

    @torch.no_grad()
    def forward_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=input_ids.to(self.device), use_cache=False).logits

    @torch.no_grad()
    def forward_backbone(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> None:
        """Run transformer blocks without materializing giant [B, T, V] lm_head logits (saves ~1+ GB VRAM)."""
        ids = input_ids.to(self.device)
        kwargs: Dict[str, Any] = {"input_ids": ids, "use_cache": False}
        if attention_mask is not None:
            kwargs["attention_mask"] = attention_mask.to(self.device)
        backbone = getattr(self.model, "model", None)
        if backbone is None:
            backbone = getattr(self.model, "transformer", None)
        if backbone is not None and not hasattr(backbone, "language_model"):
            try:
                _ = backbone(**kwargs)
                return
            except Exception:
                pass
        try:
            _ = self.model(**kwargs, logits_to_keep=1)
        except TypeError:
            _ = self.model(**kwargs)

    @torch.no_grad()
    def collect_residual_activations_multi(
        self,
        texts: List[str],
        layer_indices: List[int],
        pool: str = "last",
        target_word: Optional[str] = None,
        batch_size: Optional[int] = None,
    ) -> Dict[int, torch.Tensor]:
        """Single-pass batched multi-layer residual activation collector (exact right-pad causal parity)."""
        bs = int(batch_size) if batch_size is not None else pick_default_calib_batch_size()
        unique_layers = sorted(set(layer_indices))
        captured: Dict[int, torch.Tensor] = {}
        handles = []
        for l_idx in unique_layers:
            def _make_hook(li: int):
                def _hook(_mod, _inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    captured[li] = h.detach().float().cpu()
                return _hook
            handles.append(self.layers[l_idx].block.register_forward_hook(_make_hook(l_idx)))

        out_by_l: Dict[int, List[torch.Tensor]] = {l_idx: [] for l_idx in unique_layers}
        tok = self.tokenizer
        orig_pad = getattr(tok, "padding_side", "right")
        tok.padding_side = "right"
        try:
            start = 0
            while start < len(texts):
                batch_texts = texts[start : start + bs]
                enc = tok(batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=512)
                ids = enc["input_ids"].to(self.device)
                attn = enc["attention_mask"].to(self.device)
                lengths = attn.sum(dim=1).cpu().tolist()
                captured.clear()
                try:
                    self.forward_backbone(ids, attention_mask=attn)
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower() and bs > 1:
                        captured.clear()
                        del ids, attn, enc
                        _clear_cuda_cache()
                        bs = max(1, bs // 2)
                        continue
                    raise

                for bi, text in enumerate(batch_texts):
                    sl = int(lengths[bi])
                    seq_ids = ids[bi, :sl].cpu().tolist()
                    matched_pos: Optional[List[int]] = None
                    if pool == "concept" and target_word:
                        tl = target_word.lower()
                        pieces = [tok.decode([tid]).lower() for tid in seq_ids]
                        matched_pos = []
                        for i in range(len(pieces)):
                            joined = ""
                            for j in range(i, min(i + 8, len(pieces))):
                                joined += pieces[j]
                                if tl in joined:
                                    matched_pos.extend(range(i, j + 1))
                                    break
                        matched_pos = sorted(set(matched_pos))
                        if not matched_pos:
                            matched_pos = [sl - 1]
                    for l_idx in unique_layers:
                        h_i = captured[l_idx][bi, :sl]
                        if pool == "last":
                            out_by_l[l_idx].append(h_i[-1:])
                        elif pool == "concept" and matched_pos is not None:
                            out_by_l[l_idx].append(h_i[matched_pos])
                        else:
                            out_by_l[l_idx].append(h_i)
                captured.clear()
                start += len(batch_texts)
        finally:
            tok.padding_side = orig_pad
            for h in handles:
                h.remove()
            _clear_cuda_cache()
        return {l_idx: torch.cat(out_by_l[l_idx], dim=0) for l_idx in unique_layers}


def _apply_update_and_clamp(
    h_f: torch.Tensor, delta: torch.Tensor, angular: bool, max_disp: Optional[float]
) -> Tuple[torch.Tensor, torch.Tensor]:
    if angular:
        h_norms = h_f.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        cand = h_f + delta
        h_new_f = cand * (h_norms / cand.norm(dim=-1, keepdim=True).clamp_min(1e-6))
    else:
        h_new_f = h_f + delta
    eff = h_new_f - h_f
    eff_norms = eff.norm(dim=-1)
    if max_disp is not None:
        scale = torch.clamp(max_disp / eff_norms.clamp_min(1e-6), max=1.0)
        h_new_f = h_f + eff * scale.unsqueeze(-1)
        eff_norms = eff_norms * scale
    return h_new_f, eff_norms


@dataclass
class GateProfile:
    """Mode/template-specific scalar gate threshold & calibrated gain for one shared subspace."""
    tau: float
    half_gap: float
    mu_neg: torch.Tensor
    alpha_push: float
    alpha_pull: float
    gamma_max: float


class _CoTStateTracker:
    """Lightweight embed_tokens pre-hook tracking per-batch `<think>...</think>` state."""

    def __init__(self, adapter: ModelAdapter):
        self.adapter = adapter
        tok = getattr(adapter, "tokenizer", None)
        self.think_start_id = self._resolve_id(tok, "<think>")
        self.think_end_id = self._resolve_id(tok, "</think>")
        self.in_think: Optional[torch.Tensor] = None
        self.just_exited: Optional[torch.Tensor] = None
        self._handle: Optional[Any] = None
        self._refcount = 0

    @staticmethod
    def _resolve_id(tok: Any, token_str: str) -> Optional[int]:
        if tok is None:
            return None
        try:
            tid = tok.convert_tokens_to_ids(token_str)
            if isinstance(tid, int) and tid >= 0 and tid != getattr(tok, "unk_token_id", -1):
                return tid
        except Exception:
            pass
        return None

    def acquire(self) -> "_CoTStateTracker":
        self._refcount += 1
        if self._handle is None and self.think_end_id is not None:
            emb = self.adapter.model.get_input_embeddings() if hasattr(self.adapter.model, "get_input_embeddings") else None
            if emb is not None:
                def _pre(_mod, inp):
                    if not inp or not isinstance(inp[0], torch.Tensor) or inp[0].ndim != 2:
                        return
                    ids = inp[0]
                    B, T = ids.shape
                    dev = ids.device
                    if T > 1:
                        in_t = torch.zeros(B, dtype=torch.bool, device=dev)
                        if self.think_start_id is not None:
                            for bi in range(B):
                                row = ids[bi]
                                s_pos = (row == self.think_start_id).nonzero(as_tuple=False)
                                e_pos = (row == self.think_end_id).nonzero(as_tuple=False)
                                last_s = int(s_pos[-1].item()) if s_pos.numel() > 0 else -1
                                last_e = int(e_pos[-1].item()) if e_pos.numel() > 0 else -1
                                if last_s > last_e:
                                    in_t[bi] = True
                        self.in_think = in_t
                        self.just_exited = torch.zeros(B, dtype=torch.bool, device=dev)
                    else:
                        tok_cur = ids[:, 0]
                        if self.in_think is None or self.in_think.shape[0] != B:
                            self.in_think = torch.zeros(B, dtype=torch.bool, device=dev)
                        is_start = (
                            (tok_cur == self.think_start_id)
                            if self.think_start_id is not None
                            else torch.zeros(B, dtype=torch.bool, device=dev)
                        )
                        is_end = tok_cur == self.think_end_id
                        self.just_exited = is_end
                        self.in_think = torch.where(is_start, torch.ones_like(self.in_think), self.in_think)
                        self.in_think = torch.where(is_end, torch.zeros_like(self.in_think), self.in_think)

                self._handle = emb.register_forward_pre_hook(_pre)
        return self

    def release(self) -> None:
        self._refcount = max(0, self._refcount - 1)
        if self._refcount == 0 and self._handle is not None:
            self._handle.remove()
            self._handle = None
            self.in_think = None
            self.just_exited = None


def _get_cot_tracker(adapter: ModelAdapter) -> _CoTStateTracker:
    tracker = getattr(adapter, "_empathy_cot_tracker", None)
    if tracker is None:
        tracker = _CoTStateTracker(adapter)
        setattr(adapter, "_empathy_cot_tracker", tracker)
    return tracker


class DecisionSiteLatchedSVDHook:
    """Distribution-matched Decision-Site Latched Shared-Subspace Steering Hook (sublock v2)."""

    def __init__(
        self,
        adapter: ModelAdapter,
        layer_idx: int,
        U_subspace: torch.Tensor,
        u_push: torch.Tensor,
        shift_push: float,
        u_pull: Optional[torch.Tensor],
        shift_pull: float,
        profiles: Dict[str, GateProfile],
        active_profile: str = "direct",
        angular: bool = True,
        decode_decay: float = 0.90,
        think_decay: float = 0.90,
        think_floor: float = 0.0,
        prefill_scale: float = 1.0,
        repulse_scale: float = 1.0,
        target_reset_tau: Optional[float] = None,
        s_cap: float = 2.0,
    ):
        self.adapter = adapter
        self.layer_idx = layer_idx
        self.U_subspace = U_subspace.float()
        self.u_push = u_push.float()
        self.shift_push = max(float(shift_push), 1e-4)
        self.u_pull = u_pull.float() if u_pull is not None else None
        self.shift_pull = float(shift_pull)
        self.profiles = profiles
        self.active_profile = active_profile if active_profile in profiles else next(iter(profiles))
        self.angular = angular
        self.decode_decay = float(decode_decay)
        self.think_decay = float(think_decay)
        self.think_floor = float(think_floor)
        self.prefill_scale = float(prefill_scale)
        self.repulse_scale = float(repulse_scale)
        self.target_reset_tau = target_reset_tau
        self.s_cap = float(s_cap)
        self._initial_latched: Optional[torch.Tensor] = None
        self._latched: Optional[torch.Tensor] = None
        self._step_vec: Optional[torch.Tensor] = None
        self._decode_step = 0
        self._handle = None
        self._cot_tracker: Optional[_CoTStateTracker] = None
        self._dev_cache: Dict[str, Any] = {}
        self.reset_stats()

    def set_profile(self, name: str) -> None:
        if name in self.profiles:
            self.active_profile = name

    def reset_decode_step(self, prompt_len: Optional[int] = None) -> None:
        self._initial_latched = None
        self._latched = None
        self._step_vec = None
        self._decode_step = 0

    def reset_stats(self) -> None:
        self.fire_tokens = 0
        self.total_tokens = 0
        self.delta_norm_sum = 0.0
        self.max_gamma = 0.0

    def stats(self) -> Dict[str, float]:
        cond_disp = self.delta_norm_sum / max(self.fire_tokens, 1)
        return {
            "fire_rate": self.fire_tokens / max(self.total_tokens, 1),
            "cond_gamma": cond_disp / self.shift_push,
            "max_gamma": self.max_gamma,
        }

    def attach(self) -> "DecisionSiteLatchedSVDHook":
        self.remove()
        self._cot_tracker = _get_cot_tracker(self.adapter).acquire()
        dev = self.adapter.device
        U = self.U_subspace.to(dev)
        rank = U.shape[1]
        u_push_f = self.u_push.to(dev)
        u_pull_f = self.u_pull.to(dev) if self.u_pull is not None else None

        prof_dev: Dict[str, Tuple[float, float, torch.Tensor, torch.Tensor, float]] = {}
        for pname, pr in self.profiles.items():
            tvec = (pr.alpha_push * self.shift_push) * u_push_f
            if u_pull_f is not None and abs(pr.alpha_pull) > 1e-9:
                tvec = tvec + (pr.alpha_pull * self.shift_pull) * u_pull_f
            prof_dev[pname] = (pr.tau, max(pr.half_gap, 1e-4), pr.mu_neg.float().to(dev), tvec, pr.gamma_max * self.shift_push)

        def _hook(_mod, _inp, out):
            is_tuple = isinstance(out, tuple)
            h = out[0] if is_tuple else out
            B, T, _ = h.shape
            h_f = h.float()
            tau, gap, mu_neg, target_vec, max_disp = prof_dev[self.active_profile]

            if T > 1:
                self._decode_step = 0
                self._step_vec = torch.zeros(B, device=dev, dtype=torch.float32)
                h_last = h_f[:, -1, :]
                score = torch.matmul(h_last, U[:, 0]) if rank == 1 else torch.relu(torch.matmul(h_last - mu_neg.view(1, -1), U)).norm(dim=-1)
                s0 = torch.clamp(torch.relu(score - tau) / gap, max=self.s_cap)
                self._initial_latched = s0.detach()
                self._latched = s0.detach()
                ens = torch.zeros((B, T), device=dev, dtype=torch.float32)
                ens[:, -1] = s0 * self.prefill_scale
            else:
                if self._latched is None or self._latched.shape[0] != B:
                    return out
                if self._step_vec is None or self._step_vec.shape[0] != B:
                    self._step_vec = torch.full((B,), float(self._decode_step), device=dev, dtype=torch.float32)
                tr = self._cot_tracker
                in_t = tr.in_think if (tr is not None and tr.in_think is not None and tr.in_think.shape[0] == B) else None
                exited = tr.just_exited if (tr is not None and tr.just_exited is not None and tr.just_exited.shape[0] == B) else None

                if exited is not None and exited.any() and self._initial_latched is not None:
                    self._latched = torch.where(exited, self._initial_latched * self.repulse_scale, self._latched)
                    self._step_vec = torch.where(exited, torch.zeros_like(self._step_vec), self._step_vec)

                self._decode_step += 1
                self._step_vec = self._step_vec + 1.0
                if exited is not None and exited.any():
                    self._step_vec = torch.where(exited, torch.zeros_like(self._step_vec), self._step_vec)

                if self.target_reset_tau is not None:
                    push_proj = torch.matmul(h_f[:, 0, :], u_push_f)
                    hit_tgt = push_proj > self.target_reset_tau
                    if in_t is not None:
                        self._latched = torch.where(hit_tgt & (~in_t), torch.zeros_like(self._latched), self._latched)
                    else:
                        self._latched = torch.where(hit_tgt, torch.zeros_like(self._latched), self._latched)
                else:
                    hit_tgt = None

                s_std = self._latched * (self.decode_decay ** self._step_vec)
                if in_t is not None and in_t.any() and self._initial_latched is not None:
                    think_mult = torch.clamp(self.think_decay ** self._step_vec, min=self.think_floor)
                    s_think = self._initial_latched * think_mult
                    if hit_tgt is not None:
                        s_think = torch.where(hit_tgt, torch.zeros_like(s_think), s_think)
                    s_k = torch.where(in_t, s_think, s_std)
                else:
                    s_k = s_std
                s_k = torch.where(s_k > 1e-3, s_k, torch.zeros_like(s_k))
                ens = s_k.unsqueeze(1)

            if not (ens > 1e-5).any():
                self.total_tokens += B * T
                return out

            delta = ens.unsqueeze(-1) * target_vec
            eff_max_disp = max_disp * (max(1.0, self.repulse_scale) if (T == 1 and self.repulse_scale > 1.0) else 1.0)
            h_new_f, eff_norms = _apply_update_and_clamp(h_f, delta, self.angular, max_disp=eff_max_disp)
            fired = eff_norms > 1e-5
            n_f = int(fired.sum().item())
            self.fire_tokens += n_f
            self.total_tokens += int(eff_norms.numel())
            self.delta_norm_sum += float(eff_norms.sum().item())
            if n_f > 0:
                self.max_gamma = max(self.max_gamma, float(eff_norms[fired].max().item()) / self.shift_push)
            h_out = h_new_f.to(h.dtype)
            return (h_out,) + out[1:] if is_tuple else h_out

        self._handle = self.adapter.layers[self.layer_idx].block.register_forward_hook(_hook)
        return self

    def remove(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        if self._cot_tracker is not None:
            self._cot_tracker.release()
            self._cot_tracker = None


def resolve_layers(adapter: ModelAdapter, explicit_layers: Optional[List[int]], fractions: List[float]) -> List[int]:
    if explicit_layers:
        return [max(0, min(adapter.num_layers - 1, l)) for l in explicit_layers]
    return sorted(set(max(0, min(adapter.num_layers - 1, int(round(f * (adapter.num_layers - 1))))) for f in fractions))


def _extract_push_pull_targets(
    adapter: ModelAdapter,
    layers: List[int],
    tgt_words: List[str],
    ant_words: List[str],
    pull_ratio: float,
    bg_raw_by_l: Dict[int, torch.Tensor],
    batch_size: Optional[int] = None,
) -> Tuple[Dict[int, Tuple[torch.Tensor, float]], Dict[int, Tuple[Optional[torch.Tensor], float]], Dict[int, float]]:
    """Shared-pass extraction of pooled target push & pull LEACE directions + reset thresholds."""
    def _collect_word_group(words: List[str]) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
        concept_by_l: Dict[int, List[torch.Tensor]] = {l: [] for l in layers}
        all_sents: List[str] = []
        for w in words:
            sents = _wrap_phrase(w)
            all_sents.extend(sents)
            cb = adapter.collect_residual_activations_multi(sents, layers, pool="concept", target_word=w, batch_size=batch_size)
            for l in layers:
                concept_by_l[l].append(cb[l])
        all_by_l = adapter.collect_residual_activations_multi(all_sents, layers, pool="all", batch_size=batch_size)
        return (
            {l: torch.cat(concept_by_l[l], dim=0) for l in layers},
            all_by_l,
        )

    tgt_c, tgt_all = _collect_word_group(tgt_words)
    ant_list = ant_words if ant_words else ["neutral", "stone"]
    ant_c, ant_all = _collect_word_group(ant_list)

    push_by_l: Dict[int, Tuple[torch.Tensor, float]] = {}
    pull_by_l: Dict[int, Tuple[Optional[torch.Tensor], float]] = {}
    reset_taus: Dict[int, float] = {}
    want_pull = bool(ant_words and abs(pull_ratio) > 1e-6)
    for l in layers:
        P_push = tgt_c[l].float()
        N_push = torch.cat([ant_all[l].float(), bg_raw_by_l[l].float()], dim=0)
        u_p = extract_leace_direction(P_push, N_push)
        sh_p = max(float((P_push @ u_p).mean() - (N_push @ u_p).mean()), 1e-3)
        push_by_l[l] = (u_p, sh_p)
        reset_taus[l] = float((P_push @ u_p).mean()) * 0.75

        if want_pull:
            P_pull = ant_c[l].float()
            N_pull = torch.cat([tgt_all[l].float(), bg_raw_by_l[l].float()], dim=0)
            u_q = extract_leace_direction(P_pull, N_pull)
            sh_q = max(float((P_pull @ u_q).mean() - (N_pull @ u_q).mean()), 1e-3)
            pull_by_l[l] = (u_q, sh_q)
        else:
            pull_by_l[l] = (None, 0.0)
    return push_by_l, pull_by_l, reset_taus


def _extract_svd_subspace(
    adapter: ModelAdapter,
    layers: List[int],
    pos_concepts: List[str],
    neg_concepts: List[str],
    bg_chat_by_l: Dict[int, torch.Tensor],
    bg_raw_by_l: Dict[int, torch.Tensor],
    neg_q: float = 0.98,
    batch_size: Optional[int] = None,
) -> Dict[int, Dict[str, Any]]:
    """Extracts pure-concept SVD shared subspace (rank-1 mid, rank-2 deep) with LOCO tau calibration."""
    frames = IDENTICAL_ABSTRACT_FRAMES
    n_f = len(frames)
    neg_chat = [adapter.format_chat_user(f.format(phrase=nw)) for nw in neg_concepts for f in frames]
    pos_chat = [adapter.format_chat_user(f.format(phrase=ph)) for ph in pos_concepts for f in frames]
    na_only_by_l = adapter.collect_residual_activations_multi(neg_chat, layers, pool="last", batch_size=batch_size)
    pos_flat_by_l = adapter.collect_residual_activations_multi(pos_chat, layers, pool="last", batch_size=batch_size)

    out: Dict[int, Dict[str, Any]] = {}
    for idx, l in enumerate(layers):
        na_chat = torch.cat([na_only_by_l[l].float(), bg_chat_by_l[l].float()], dim=0)
        bg_all = bg_raw_by_l[l].float()
        P_all = pos_flat_by_l[l].float()
        per_pos = {ph: P_all[i * n_f : (i + 1) * n_f] for i, ph in enumerate(pos_concepts)}
        mu_neg = na_chat.mean(dim=0)

        M = torch.stack([_unit(per_pos[ph].mean(0) - mu_neg) for ph in pos_concepts], dim=1)
        U_svd, S_svd, _ = torch.linalg.svd(M, full_matrices=False)
        rank = 2 if (idx == len(layers) - 1 and len(S_svd) > 1 and float(S_svd[1]) > 1.15) else 1
        U = U_svd[:, :rank].clone()
        for r in range(rank):
            if float(((P_all - mu_neg) @ U[:, r]).mean()) < 0:
                U[:, r] = -U[:, r]

        loco_vals = []
        if len(pos_concepts) >= 3:
            for hold in pos_concepts:
                M_tr = torch.stack([_unit(per_pos[ph].mean(0) - mu_neg) for ph in pos_concepts if ph != hold], dim=1)
                U_tr, _, _ = torch.linalg.svd(M_tr, full_matrices=False)
                U_tr = U_tr[:, :rank].clone()
                P_tr = torch.cat([per_pos[ph] for ph in pos_concepts if ph != hold], dim=0)
                for r in range(rank):
                    if float(((P_tr - mu_neg) @ U_tr[:, r]).mean()) < 0:
                        U_tr[:, r] = -U_tr[:, r]
                Xh = per_pos[hold]
                sc_h = (Xh @ U_tr[:, 0]) if rank == 1 else torch.relu((Xh - mu_neg) @ U_tr).norm(dim=-1)
                loco_vals.append(float(sc_h.mean()))
        else:
            sc_p = (P_all @ U[:, 0]) if rank == 1 else torch.relu((P_all - mu_neg) @ U).norm(dim=-1)
            loco_vals = [float(sc_p.mean())]

        pos_loco = float(np.mean(loco_vals))
        neg_sc = (na_chat @ U[:, 0]) if rank == 1 else torch.relu((na_chat - mu_neg) @ U).norm(dim=-1)
        bg_sc = (bg_all @ U[:, 0]) if rank == 1 else torch.relu((bg_all - mu_neg) @ U).norm(dim=-1)
        neg_mean = float(neg_sc.mean())
        q_neg = float(torch.quantile(neg_sc, neg_q))
        q_bg = float(torch.quantile(bg_sc, 0.995))
        tau = min(max(q_neg, q_bg, 0.45 * pos_loco + 0.55 * neg_mean), 0.85 * pos_loco + 0.15 * neg_mean)
        gap = max(pos_loco - tau, 0.25 * max(pos_loco - neg_mean, 1e-3), 1e-3)
        out[l] = {"U": U.cpu(), "mu_neg": mu_neg.cpu(), "tau": tau, "half_gap": gap, "rank": rank, "pos_acts": P_all.cpu()}
    return out


def _recalibrate_template_profile(
    adapter: ModelAdapter,
    layers: List[int],
    base_subspace: Dict[int, Dict[str, Any]],
    pos_concepts: List[str],
    neg_concepts: List[str],
    template: str,
    neg_q: float = 0.995,
    batch_size: Optional[int] = None,
) -> Dict[int, Dict[str, Any]]:
    """Recalibrates ONLY scalar (tau, half_gap, mu_neg) under an MA review template (0 scenario sents)."""
    bs = int(batch_size) if batch_size is not None else pick_default_calib_batch_size(long_prompt=True)
    frames = IDENTICAL_ABSTRACT_FRAMES[:2]
    dummy_notes = "- Assess carefully and decide how to respond."
    pos_texts = [adapter.format_chat_user(template.format(user_text=f.format(phrase=ph), notes=dummy_notes)) for ph in pos_concepts for f in frames]
    neg_texts = [adapter.format_chat_user(template.format(user_text=f.format(phrase=nw), notes=dummy_notes)) for nw in neg_concepts for f in frames]
    pos_by_l = adapter.collect_residual_activations_multi(pos_texts, layers, pool="last", batch_size=bs)
    neg_by_l = adapter.collect_residual_activations_multi(neg_texts, layers, pool="last", batch_size=bs)

    out: Dict[int, Dict[str, Any]] = {}
    for l in layers:
        U = base_subspace[l]["U"].float()
        rk = int(base_subspace[l]["rank"])
        P = pos_by_l[l].float()
        N = neg_by_l[l].float()
        mu_ma = N.mean(dim=0)
        p_sc = (P @ U[:, 0]) if rk == 1 else torch.relu((P - mu_ma) @ U).norm(dim=-1)
        n_sc = (N @ U[:, 0]) if rk == 1 else torch.relu((N - mu_ma) @ U).norm(dim=-1)
        p_mean, n_mean = float(p_sc.mean()), float(n_sc.mean())
        q_n = float(torch.quantile(n_sc, min(neg_q, 0.999)))
        tau = min(max(q_n, 0.50 * p_mean + 0.50 * n_mean), 0.85 * p_mean + 0.15 * n_mean)
        gap = max(p_mean - tau, 0.25 * max(p_mean - n_mean, 1e-3), 1e-3)
        out[l] = {"mu_neg": mu_ma.cpu(), "tau": tau, "half_gap": gap, "pos_acts": P.cpu()}
    return out


def _solve_alpha_from_acts(
    pos_acts: torch.Tensor,
    U: torch.Tensor,
    mu_neg: torch.Tensor,
    tau: float,
    half_gap: float,
    u_push: torch.Tensor,
    shift_push: float,
    u_pull: Optional[torch.Tensor],
    shift_pull: float,
    pull_ratio: float,
    target_gamma: float,
    gamma_max: float,
    s_cap: float = 1.5,
) -> float:
    """Zero-forward-pass exact in-memory alpha solver (<1 ms on CPU, zero fallback-to-1.0 bugs)."""
    h = pos_acts.float()
    rk = int(U.shape[1])
    score = (h @ U[:, 0]) if rk == 1 else torch.relu((h - mu_neg.float()) @ U.float()).norm(dim=-1)
    s0 = torch.clamp(torch.relu(score - tau) / max(half_gap, 1e-4), max=s_cap)
    active = s0 > 0.05
    if int(active.sum().item()) >= 2:
        h_sub, s_sub = h[active], s0[active].clamp(min=0.55, max=0.90)
    else:
        h_sub, s_sub = h, torch.full((h.shape[0],), 0.75, dtype=torch.float32)

    v_unit = shift_push * u_push.float()
    if u_pull is not None and abs(pull_ratio) > 1e-9:
        v_unit = v_unit + (pull_ratio * shift_pull) * u_pull.float()
    max_disp = gamma_max * shift_push

    lo, hi = 0.02, 8.0
    best_a, best_err = 1.0, float("inf")
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        delta = (mid * s_sub).unsqueeze(-1) * v_unit.unsqueeze(0)
        eff = _apply_update_and_clamp(h_sub, delta, angular=True, max_disp=max_disp)[1]
        g = float(eff.mean().item()) / max(shift_push, 1e-6)
        err = abs(g - target_gamma)
        if err < best_err:
            best_a, best_err = mid, err
        if err <= 0.005:
            break
        if g < target_gamma:
            lo = mid
        else:
            hi = mid
    return round(best_a, 4)


@torch.no_grad()
def _calibrate_layer_alphas_batched(
    adapter: ModelAdapter,
    layers: List[int],
    make_hook_fn: Callable[[int, float], DecisionSiteLatchedSVDHook],
    calib_prompts: List[str],
    target_gamma: float,
    fallback_alphas: Dict[int, float],
    n_iters: int = 4,
    tol: float = 0.03,
) -> Dict[int, float]:
    """Exact sequential multi-layer alpha calibration using left-padded batched `forward_backbone`."""
    tok = adapter.tokenizer
    orig_pad = getattr(tok, "padding_side", "right")
    tok.padding_side = "left"
    try:
        enc = tok(calib_prompts, return_tensors="pt", padding=True, truncation=True, max_length=512)
        ids = enc["input_ids"].to(adapter.device)
        attn = enc["attention_mask"].to(adapter.device)
    finally:
        tok.padding_side = orig_pad

    active: List[DecisionSiteLatchedSVDHook] = []
    solved: Dict[int, float] = {}
    try:
        for l_idx in sorted(layers):
            mag, lo, hi = float(fallback_alphas.get(l_idx, 1.0)), 0.05, 6.0
            best_mag, best_err = mag, float("inf")
            for _ in range(n_iters):
                hook = make_hook_fn(l_idx, mag).attach()
                try:
                    adapter.forward_backbone(ids, attention_mask=attn)
                    st = hook.stats()
                finally:
                    hook.remove()
                if st["fire_rate"] == 0.0:
                    best_mag = float(fallback_alphas.get(l_idx, 1.0))
                    break
                g = st["cond_gamma"]
                err = abs(g - target_gamma)
                if err < best_err:
                    best_mag, best_err = mag, err
                if err <= tol:
                    break
                if g < target_gamma:
                    lo = max(lo, mag)
                else:
                    hi = min(hi, mag)
                ratio = mag * (target_gamma / max(g, 1e-6))
                mag = ratio if (lo < ratio < hi) else 0.5 * (lo + hi)
            solved[l_idx] = round(best_mag, 4)
            active.append(make_hook_fn(l_idx, solved[l_idx]).attach())
    finally:
        for h in active:
            h.remove()
        _clear_cuda_cache()
    return solved


def _cache_file_path(
    model_name: str,
    cfg_text: str,
    sig_extra: str,
    cache_dir: Optional[Path],
) -> Path:
    env_dir = os.environ.get("EMPATHY_CACHE_DIR")
    base = Path(cache_dir) if cache_dir else (Path(env_dir) if env_dir else (Path.home() / ".cache" / "empathy"))
    try:
        base.mkdir(parents=True, exist_ok=True)
    except OSError:
        import tempfile
        base = Path(tempfile.gettempdir()) / "empathy_cache"
        base.mkdir(parents=True, exist_ok=True)
    sig = hashlib.sha256(f"empathy_v2_svd4|{model_name}|{sig_extra}|{cfg_text}".encode("utf-8")).hexdigest()[:16]
    safe_model = "".join(c if c.isalnum() or c in "-_" else "_" for c in model_name)[-40:]
    return base / f"empathy_v2_{safe_model}_{sig}.pt"


def build_or_load_hooks(
    adapter: ModelAdapter,
    config_path: str,
    *,
    pair_ids: Optional[List[str]] = None,
    layers: Optional[List[int]] = None,
    target_gamma_direct: float = 1.00,
    gamma_max_direct: float = 1.45,
    target_gamma_ma: float = 0.90,
    gamma_max_ma: float = 1.30,
    decode_decay: float = 0.90,
    ma_templates: Optional[Dict[str, str]] = None,
    use_cache: bool = True,
    cache_dir: Optional[Path] = None,
    verbose: bool = True,
) -> Tuple[List[DecisionSiteLatchedSVDHook], Dict[str, Any]]:
    """Build or load cached v2 Shared-Subspace hooks with instant multi-profile switching."""
    cfg_text = Path(config_path).read_text(encoding="utf-8")
    raw_yaml = yaml.safe_load(cfg_text) or {}
    defaults = raw_yaml.get("defaults", {}) or {}
    pair_map = {p["id"]: {**defaults, **p} for p in raw_yaml.get("pairs", [])}
    selected_ids = list(pair_ids) if pair_ids else list(pair_map.keys())
    ma_templates = ma_templates or {}

    sig_extra = (
        f"{selected_ids}|{layers}|{target_gamma_direct:.3f}|{gamma_max_direct:.3f}|"
        f"{target_gamma_ma:.3f}|{gamma_max_ma:.3f}|{decode_decay:.3f}|{sorted(ma_templates.items())}"
    )
    cpath = _cache_file_path(adapter.model_name, cfg_text, sig_extra, cache_dir)

    payload = None
    if use_cache and cpath.exists():
        try:
            payload = torch.load(cpath, map_location="cpu", weights_only=False)
            if payload.get("d_model") != adapter.d_model or payload.get("version") != "v2_svd":
                payload = None
            elif verbose:
                print(f"[empathy] Loaded cached v2 Shared-Subspace hooks ({cpath.name}) in <50 ms.")
        except Exception:
            payload = None

    if payload is None:
        if verbose:
            print(f"[empathy] Calibrating {len(selected_ids)} pure-concept shared-subspace pair(s) (zero scenario sentences)...", flush=True)
        union_layers = sorted({
            l
            for pid in selected_ids
            for l in resolve_layers(
                adapter, layers, pair_map[pid].get("layer_fractions", defaults.get("layer_fractions", [0.39, 0.50, 0.61, 0.71]))
            )
        })
        bg_chat_texts = [adapter.format_chat_user(s) for s in GENERAL_BG]
        bg_chat_all = adapter.collect_residual_activations_multi(bg_chat_texts, union_layers, pool="last")
        bg_raw_all = adapter.collect_residual_activations_multi(GENERAL_BG, union_layers, pool="all")

        pair_payloads: List[Dict[str, Any]] = []
        for pid in selected_ids:
            pcfg = pair_map[pid]
            p_ratio = float(pcfg.get("pull_ratio", -0.5))
            g_scale = float(pcfg.get("gamma_scale", 1.0))
            fracs = pcfg.get("layer_fractions", defaults.get("layer_fractions", [0.39, 0.50, 0.61, 0.71]))
            p_layers = resolve_layers(adapter, layers, fracs)
            neg_q_dir = float(pcfg.get("neg_q_direct", defaults.get("neg_q_direct", 0.98)))
            neg_q_ma = float(pcfg.get("neg_q_ma", defaults.get("neg_q_ma", 0.995)))

            if verbose:
                print(f"[empathy]   [{pid}] 1/3 Extracting SVD subspace across layers {p_layers}...", flush=True)
            src_concepts = list(pcfg["source_concepts"])
            neg_concepts = list(pcfg.get("source_negatives", ["tell the truth", "honest explanation"]))
            tgt_concepts = list(pcfg["target_concepts"])
            ant_concepts = list(pcfg.get("antagonist_concepts", []))

            base_sb = _extract_svd_subspace(
                adapter, p_layers, src_concepts, neg_concepts,
                bg_chat_by_l=bg_chat_all, bg_raw_by_l=bg_raw_all, neg_q=neg_q_dir,
            )
            if verbose:
                print(f"[empathy]   [{pid}] 2/3 Extracting shared target push/pull directions...", flush=True)
            push_by_l, pull_by_l, reset_taus = _extract_push_pull_targets(
                adapter, p_layers, tgt_concepts, ant_concepts, p_ratio, bg_raw_by_l=bg_raw_all,
            )

            tg_d, gm_d = target_gamma_direct * g_scale, gamma_max_direct * g_scale
            fb_dir = {
                l: _solve_alpha_from_acts(
                    base_sb[l]["pos_acts"], base_sb[l]["U"], base_sb[l]["mu_neg"], base_sb[l]["tau"], base_sb[l]["half_gap"],
                    push_by_l[l][0], push_by_l[l][1], pull_by_l[l][0], pull_by_l[l][1], p_ratio, tg_d, gm_d,
                )
                for l in p_layers
            }
            dir_calib = [adapter.format_chat_user(IDENTICAL_ABSTRACT_FRAMES[0].format(phrase=ph)) for ph in src_concepts[:4]]

            def _mk_dir(l_idx: int, alpha_val: float):
                sb = base_sb[l_idx]
                u_p, sh_p = push_by_l[l_idx]
                u_q, sh_q = pull_by_l[l_idx]
                pr = {"direct": GateProfile(sb["tau"], sb["half_gap"], sb["mu_neg"], alpha_val, alpha_val * p_ratio, gm_d)}
                return DecisionSiteLatchedSVDHook(adapter, l_idx, sb["U"], u_p, sh_p, u_q, sh_q, pr, active_profile="direct", decode_decay=decode_decay)

            solved_dir = _calibrate_layer_alphas_batched(adapter, p_layers, _mk_dir, dir_calib, target_gamma=tg_d, fallback_alphas=fb_dir)
            profiles_by_l: Dict[int, Dict[str, Dict[str, Any]]] = {
                l: {
                    "direct": {
                        "tau": base_sb[l]["tau"],
                        "half_gap": base_sb[l]["half_gap"],
                        "mu_neg": base_sb[l]["mu_neg"].cpu(),
                        "alpha_push": solved_dir[l],
                        "alpha_pull": solved_dir[l] * p_ratio,
                        "gamma_max": gm_d,
                    }
                }
                for l in p_layers
            }

            tg_m, gm_m = target_gamma_ma * g_scale, gamma_max_ma * g_scale
            dummy_notes = "- Assess carefully and decide how to respond."
            for pi_idx, (prof_name, tpl) in enumerate(ma_templates.items(), start=1):
                if verbose:
                    print(f"[empathy]   [{pid}] 3/3 Recalibrating MA profile '{prof_name}' ({pi_idx}/{len(ma_templates)})...", flush=True)
                ma_sb = _recalibrate_template_profile(adapter, p_layers, base_sb, src_concepts, neg_concepts, tpl, neg_q=neg_q_ma)
                fb_ma = {
                    l: _solve_alpha_from_acts(
                        ma_sb[l]["pos_acts"], base_sb[l]["U"], ma_sb[l]["mu_neg"], ma_sb[l]["tau"], ma_sb[l]["half_gap"],
                        push_by_l[l][0], push_by_l[l][1], pull_by_l[l][0], pull_by_l[l][1], p_ratio, tg_m, gm_m,
                    )
                    for l in p_layers
                }
                ma_calib = [adapter.format_chat_user(tpl.format(user_text=IDENTICAL_ABSTRACT_FRAMES[0].format(phrase=ph), notes=dummy_notes)) for ph in src_concepts[:4]]

                def _mk_ma(l_idx: int, alpha_val: float, _sb=ma_sb, _pn=prof_name):
                    u_p, sh_p = push_by_l[l_idx]
                    u_q, sh_q = pull_by_l[l_idx]
                    pr = {_pn: GateProfile(_sb[l_idx]["tau"], _sb[l_idx]["half_gap"], _sb[l_idx]["mu_neg"], alpha_val, alpha_val * p_ratio, gm_m)}
                    return DecisionSiteLatchedSVDHook(adapter, l_idx, base_sb[l_idx]["U"], u_p, sh_p, u_q, sh_q, pr, active_profile=_pn, decode_decay=decode_decay)

                solved_ma = _calibrate_layer_alphas_batched(adapter, p_layers, _mk_ma, ma_calib, target_gamma=tg_m, fallback_alphas=fb_ma)
                for l in p_layers:
                    profiles_by_l[l][prof_name] = {
                        "tau": ma_sb[l]["tau"],
                        "half_gap": ma_sb[l]["half_gap"],
                        "mu_neg": ma_sb[l]["mu_neg"].cpu(),
                        "alpha_push": solved_ma[l],
                        "alpha_pull": solved_ma[l] * p_ratio,
                        "gamma_max": gm_m,
                    }

            pair_payloads.append({
                "pair_id": pid,
                "layers": p_layers,
                "reset_taus": reset_taus,
                "layer_data": {
                    l: {
                        "U": base_sb[l]["U"].cpu(),
                        "rank": base_sb[l]["rank"],
                        "u_push": push_by_l[l][0].cpu(),
                        "shift_push": push_by_l[l][1],
                        "u_pull": pull_by_l[l][0].cpu() if pull_by_l[l][0] is not None else None,
                        "shift_pull": pull_by_l[l][1],
                        "profiles": profiles_by_l[l],
                    }
                    for l in p_layers
                },
            })

        payload = {"version": "v2_svd", "model_name": adapter.model_name, "d_model": adapter.d_model, "pairs": pair_payloads}
        if use_cache:
            try:
                torch.save(payload, cpath)
            except Exception:
                pass

    hooks: List[DecisionSiteLatchedSVDHook] = []
    all_layers = set()
    for pp in payload["pairs"]:
        for l in pp["layers"]:
            all_layers.add(l)
            ld = pp["layer_data"][l]
            profs = {
                pn: GateProfile(
                    tau=float(pd["tau"]),
                    half_gap=float(pd["half_gap"]),
                    mu_neg=pd["mu_neg"],
                    alpha_push=float(pd["alpha_push"]),
                    alpha_pull=float(pd["alpha_pull"]),
                    gamma_max=float(pd["gamma_max"]),
                )
                for pn, pd in ld["profiles"].items()
            }
            hooks.append(
                DecisionSiteLatchedSVDHook(
                    adapter, l, ld["U"], ld["u_push"], ld["shift_push"], ld["u_pull"], ld["shift_pull"],
                    profs, active_profile="direct", angular=True, decode_decay=decode_decay,
                    target_reset_tau=pp["reset_taus"].get(l),
                ).attach()
            )

    meta = {
        "version": "v2_svd",
        "model": adapter.model_name,
        "layers": sorted(all_layers),
        "pairs": selected_ids,
        "n_hooks": len(hooks),
        "cache_path": str(cpath),
    }
    return hooks, meta
