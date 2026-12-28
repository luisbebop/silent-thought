"""Experiment 32 — Self-Guided Silent Loops (Unlocked-MessageGate GRPO RL Compression + Internal Value Function V(h_t))!

Fuses our two strongest empirical breakthroughs (Exp 28 Verifiable GRPO RL + Exp 30 Unlocked 28.4M MessageGates)
with Ilya Sutskever's SSI clue (a fast, domain-general Internal Value Function V(h_t) trained purely on verifiable outcomes):

  1. Model: Fresh pretrained thinkingmachines/TML-d24-varloop-research (26.4B)
     - 38,449,152 FP32 unlocked backbone params: r=32 QKVO LoRA (layers 6..23) + unfrozen MessageGates (layers 6..17)
     - + LoopValueHead V(h) -> [0, 1] (~330K FP32 params, LayerNorm -> 128 -> GELU -> 1)
       trained jointly at ZERO extra forward-pass cost on:
         (a) Pre-answer silent state h_prompt(L): predicts expected pass rate of stopping at loop depth L -> Adaptive Halting!
         (b) End-of-trajectory state h_end: predicts exact 0/1 correctness of THIS rollout -> Value-Guided Best-of-8 Search!
  2. Training (30 distributed rounds x 256 rollouts = 7,680 verifiable rollouts, ~40-45 min on 9x H100s):
     - 8x warm independent gpu="H100" Rollout Workers + 1x warm gpu="H100" Learner + 1x CPU Coordinator
     - Mix: 75% Real Math (MATH + hard GSM8K) | 15% 32-Node Shortcut-Free Targeted Graphs | 10% 3-Cell Joint 6x6 Sudoku (0.46% chance!)
     - Randomized L in {3, 4, 6, 8}, targeted counting fillers F in {0, 32, 64}
     - Correctness-gated Model-7 compression reward: R = 1_correct * (1 - lambda * T_verbal / T_max), ramping lambda: 0.15 -> 0.85!
     - Exact PPO-clipped GRPO (2 mini-epochs/round, beta_kl=0.015 to frozen pretrained base) + multi-task Value BCE loss!
  3. Final Sharded 10-H100 Evaluation (~15-18 min, zero timeout risk):
     - ALL 500 MATH-500 (L=3, 6, 8 & L=6, F=64: acc, tokens, % <=30t, FLOPs vs Frozen & Exp 28!)
     - Ilya Internal Value Test #1: Stratified MATH-150 & GSM8K-128 Best-of-8 guided ONLY by internal V(h) + AUROC!
     - ALL 1,319 GSM8K Strict Zero-CoT (L=3, 6, 8, 10) + GSM8K-128 Adaptive (L=3, 6, 8)
     - Ilya Internal Value Test #2: 32-Node Graphs (k=4, 8, 12, 16) Adaptive Value-Guided Halting (argmax_L V(h_L)) vs fixed L=4..20!
     - Shared-KV Delayed-Query 6x6 Sudoku + 3-Cell Sudoku Value-Guided Best-of-8!
     - Corrected cache.layers Causal Probe (coda_18_23 vs pass_0..4) on GSM8K (L=5, F=512)!
"""

from __future__ import annotations

import copy
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal

from exp30_wake_up_loops import (
    ASST_PREFIX,
    CLEAN_GSM_PATH,
    MATH_POOL_PATH,
    MODEL_ID,
    SYS_PREFIX,
    build_exact_filler_ids,
    generate_sudoku6,
    image,
    inject_exp30_adapters,
    math_answers_match,
    parse_answer,
    set_loop_passes,
    vol,
)
from exp31_bitter_lesson_scaling import (
    _bf16_tensor_to_bytes,
    _bytes_to_fp32_tensor,
    _fp32_bytes_to_tensor,
    _fp32_tensor_to_bytes,
    generate_unique_sudoku_suite,
    sample_one_unique_sudoku6,
    sample_simple_path_graph,
    sudoku_board_constraints,
)

APP_NAME = "llg-exp32-self-guided-loops"
SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = SCRIPT_DIR / "results"
RESULTS_PATH = RESULTS_DIR / "exp32_self_guided_loops_results.json"
CKPT_DIR = "/data/exp32_ckpts"

N_ROLLOUT_WORKERS = 8
PROBS_PER_WORKER = 4   # 8 * 4 = 32 problems/round
GROUP_SIZE = 8         # 32 * 8 = 256 rollouts/round
TOTAL_ROUNDS = 30      # 30 * 256 = 7,680 verifiable rollouts!
T_MAX = 320

image_exp32 = (
    image.add_local_python_source("exp30_wake_up_loops")
    .add_local_python_source("exp31_bitter_lesson_scaling")
)
app = modal.App(APP_NAME)


# ==============================================================================
# Model + Internal Loop Value Head V(h_t) Injection & Flat-Byte Serialization
# ==============================================================================
def inject_exp32_model(model: Any, r: int = 32, alpha: float = 64.0):
    import torch
    import torch.nn as nn

    lora_mods, gate_names = inject_exp30_adapters(model, r=r, alpha=alpha)
    text_cfg = getattr(model.config, "text_config", model.config)
    d_model = int(getattr(text_cfg, "hidden_size", 2560))
    device = next(model.parameters()).device

    class LoopValueHead(nn.Module):
        def __init__(self, dim: int, hidden: int = 128):
            super().__init__()
            self.norm = nn.LayerNorm(dim, dtype=torch.float32)
            self.fc1 = nn.Linear(dim, hidden, dtype=torch.float32)
            self.act = nn.GELU()
            self.fc2 = nn.Linear(hidden, 1, dtype=torch.float32)
            nn.init.zeros_(self.fc2.bias)
            nn.init.normal_(self.fc2.weight, mean=0.0, std=0.02)

        def forward(self, h: torch.Tensor) -> torch.Tensor:
            return self.fc2(self.act(self.fc1(self.norm(h.float())))).squeeze(-1)

    model.value_head = LoopValueHead(d_model, hidden=128).to(device)
    for p in model.value_head.parameters():
        p.requires_grad = True
    return lora_mods, gate_names


def _load_base_with_retry():
    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    last_err = None
    for attempt in range(3):
        try:
            processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
            model = AutoModelForMultimodalLM.from_pretrained(
                MODEL_ID, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
            )
            return model, processor
        except Exception as e:
            last_err = e
            print(f"[LoadRetry {attempt+1}/3] Transient error: {e}", flush=True)
            time.sleep(5 * (attempt + 1))
    raise last_err


def _pack_flat(params: List[Any]):
    import torch
    return torch.cat([p.detach().float().reshape(-1).cpu() for p in params])


def _unpack_flat(params: List[Any], flat_cpu: Any) -> None:
    import torch
    off = 0
    with torch.no_grad():
        for p in params:
            n = p.numel()
            p.data.copy_(flat_cpu[off : off + n].view_as(p).to(device=p.device, dtype=p.dtype))
            off += n


def compute_auroc(labels: List[int], scores: List[float]) -> float:
    """Exact Mann-Whitney AUROC without sklearn dependency."""
    pos = [s for y, s in zip(labels, scores) if y == 1]
    neg = [s for y, s in zip(labels, scores) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return round(wins / (len(pos) * len(neg)), 4)


# ==============================================================================
# Adaptive Prompts & Exact Verifiers (Math, 32-Node Graphs, 3-Cell Joint Sudoku)
# ==============================================================================
def make_adaptive_prompt_ids(tokenizer: Any, problem: str, domain: str, F: int = 0) -> List[int]:
    """Adaptive prompt allowing concise verbal thinking OR direct silent answering!"""
    enc = lambda s: tokenizer.encode(s, add_special_tokens=False)
    if domain == "math":
        instr = "Solve the following math problem. Think as concisely as possible (using your internal loops whenever you can) and write ONLY your final answer inside \\boxed{...}."
    elif domain == "gsm":
        instr = "Solve the following math problem. Be as concise as possible (using your internal loops whenever you can) and end with the final number inside \\boxed{...}."
    elif domain == "graph":
        instr = "Follow the directed graph edges to find the destination node. Be as concise as possible (using your internal loops whenever you can) and put ONLY the final node name inside \\boxed{N#}."
    elif domain == "sudoku2":
        instr = "Solve this 6x6 Sudoku (digits 1-6, 2x3 boxes). Be as concise as possible (using your internal loops whenever you can) and put the 2 requested digits in order inside \\boxed{d1, d2}."
    elif domain == "sudoku3":
        instr = "Solve this 6x6 Sudoku (digits 1-6, 2x3 boxes). Be as concise as possible and put the 3 requested digits in order inside \\boxed{d1, d2, d3}."
    else:
        instr = "Solve concisely and put your final answer inside \\boxed{...}."

    if F > 0:
        fill_ids = build_exact_filler_ids(tokenizer, F)
        pref = enc(SYS_PREFIX + f"{instr}\n\nProblem: {problem}\n\nSilent workspace:")
        return pref + fill_ids + enc("\nSolution:" + ASST_PREFIX)
    return enc(SYS_PREFIX + f"{instr}\n\nProblem: {problem}\nSolution:" + ASST_PREFIX)


def make_zero_cot_gsm_ids(tokenizer: Any, question: str, F: int = 0) -> List[int]:
    enc = lambda s: tokenizer.encode(s, add_special_tokens=False)
    fmt = "Output ONLY the final integer number with zero explanation."
    if F > 0:
        fill_ids = build_exact_filler_ids(tokenizer, F)
        pref = enc(SYS_PREFIX + f"Solve the following problem mentally. {fmt}\n\nProblem: {question}\n\nFiller:")
        return pref + fill_ids + enc("\nAnswer:" + ASST_PREFIX)
    return enc(SYS_PREFIX + f"Solve the following problem mentally. {fmt}\n\nProblem: {question}\nAnswer:" + ASST_PREFIX)


def verify_response(text: str, gold: str, domain: str) -> bool:
    if not text or not text.strip():
        return False
    if domain == "sudoku2":
        m_bx = re.search(r"\\boxed\{([^}]+)\}", text)
        seg = m_bx.group(1) if m_bx else text.strip().split("\n")[-1]
        digs = re.findall(r"[1-6]", seg)
        gold_digs = re.findall(r"[1-6]", gold)
        return len(digs) >= 2 and digs[:2] == gold_digs[:2]
    elif domain == "sudoku3":
        # Extract 3 digits 1-6 from \boxed{...} or last line
        m_bx = re.search(r"\\boxed\{([^}]+)\}", text)
        seg = m_bx.group(1) if m_bx else text.strip().split("\n")[-1]
        digs = re.findall(r"[1-6]", seg)
        gold_digs = re.findall(r"[1-6]", gold)
        return len(digs) >= 3 and digs[:3] == gold_digs[:3]
    elif domain == "graph":
        m_bx = re.search(r"\\boxed\{([^}]+)\}", text)
        seg = m_bx.group(1) if m_bx else text.strip().split("\n")[-1]
        pred = parse_answer(seg, "node")
        return pred is not None and pred.upper() == gold.strip().upper()
    elif domain == "gsm":
        pred = parse_answer(text, "numeric")
        return math_answers_match(pred, gold)
    else:
        pred = parse_answer(text, "math")
        return math_answers_match(pred, gold)


def sample_sudoku2_problem(rng: random.Random, min_b: int = 6, max_b: int = 12) -> Dict[str, Any]:
    s = sample_one_unique_sudoku6(rng, min_b, max_b)
    picks = rng.sample(s["blank_cells"], 2)
    q_cells = ", ".join(f"(row {r}, col {c})" for r, c, _ in picks)
    gold = ", ".join(str(d) for _, _, d in picks)
    prob = f"{s['grid_text']}\nFind the digits at {q_cells} (in that exact order)."
    return {"problem": prob, "answer": gold, "domain": "sudoku2"}


def sample_sudoku3_problem(rng: random.Random, min_b: int = 10, max_b: int = 16) -> Dict[str, Any]:
    s = sample_one_unique_sudoku6(rng, min_b, max_b)
    picks = rng.sample(s["blank_cells"], 3)
    q_cells = ", ".join(f"(row {r}, col {c})" for r, c, _ in picks)
    gold = ", ".join(str(d) for _, _, d in picks)
    prob = f"{s['grid_text']}\nFind the digits at {q_cells} (in that exact order)."
    return {"problem": prob, "answer": gold, "domain": "sudoku3"}


# ==============================================================================
# ==============================================================================
# 8x UNIFIED WARM H100 RL WORKERS (Parallel Rollouts + Parallel PPO-GRPO + V(h)!)
# ==============================================================================
@app.cls(
    image=image_exp32,
    gpu="H100",
    volumes={"/data": vol},
    max_containers=N_ROLLOUT_WORKERS,
    scaledown_window=600,
    timeout=7200,
)
class Exp32RLWorker:
    @modal.enter()
    def setup(self):
        import torch

        vol.reload()
        t0 = time.time()
        self.model, self.processor = _load_base_with_retry()
        self.tokenizer = getattr(self.processor, "tokenizer", self.processor)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        self.eos_id = self.tokenizer.eos_token_id
        self.pad_id = self.tokenizer.pad_token_id
        self.device = next(self.model.parameters()).device
        self.text_model = self.model.model.language_model
        text_cfg = getattr(self.model.config, "text_config", self.model.config)
        self.softcap = getattr(text_cfg, "final_logit_softcapping", 30.0)

        self.lora_mods, _ = inject_exp32_model(self.model, r=32, alpha=64.0)
        self.trainable_named = [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]
        self.trainable_params = [p for _, p in self.trainable_named]
        self.param_meta = [(n, tuple(p.shape)) for n, p in self.trainable_named]
        self.n_trainable = sum(p.numel() for p in self.trainable_params)

        # Save frozen pretrained reference snapshot on CPU (~114 MB) for exact 0-VRAM KL anchor on MessageGates!
        self.init_gate_snap = {
            n: p.detach().clone().cpu()
            for n, p in self.trainable_named
            if ("lora_" not in n and "value_head." not in n)
        }

        lora_p = [p for n, p in self.trainable_named if "lora_" in n]
        gate_p = [p for n, p in self.trainable_named if ("lora_" not in n and "value_head." not in n)]
        val_p = [p for n, p in self.trainable_named if "value_head." in n]
        self.optimizer = torch.optim.AdamW(
            [
                {"params": lora_p, "lr": 3.5e-5, "weight_decay": 0.01},
                {"params": gate_p, "lr": 1.5e-5, "weight_decay": 0.01},
                {"params": val_p, "lr": 3.5e-4, "weight_decay": 0.01},
            ],
            betas=(0.9, 0.95),
        )
        self.model.eval()
        print(
            f"[RLWorker] Ready ({self.n_trainable:,} trainable: LoRA={sum(p.numel() for p in lora_p):,}, "
            f"Gates={sum(p.numel() for p in gate_p):,}, ValueHead={sum(p.numel() for p in val_p):,}) "
            f"in {time.time()-t0:.1f}s | VRAM={torch.cuda.max_memory_allocated()/1024**3:.2f} GB",
            flush=True,
        )

    def _swap_to_ref(self, to_ref: bool, saved_cur: Optional[Dict[str, Any]] = None):
        import torch

        with torch.no_grad():
            if to_ref:
                for m in self.lora_mods:
                    m.scaling = 0.0
                cur = {}
                for n, p in self.trainable_named:
                    if n in self.init_gate_snap:
                        cur[n] = p.data.clone()
                        p.data.copy_(self.init_gate_snap[n].to(p.device))
                return cur
            else:
                for m in self.lora_mods:
                    m.scaling = m.base_scaling
                if saved_cur is not None:
                    for n, p in self.trainable_named:
                        if n in saved_cur:
                            p.data.copy_(saved_cur[n])
                return None

    def _forward_logprobs_and_values(self, in_t, att_t, rmask, prompt_end_pos, seq_end_pos, L_loop: int):
        """ONE forward pass gives response token log-probs + V_prompt(h) + V_traj(h_end)."""
        import torch
        import torch.nn.functional as F

        set_loop_passes(self.model, L_loop)
        out_h = self.text_model(input_ids=in_t, attention_mask=att_t, use_cache=False).last_hidden_state
        sh = out_h[:, :-1, :]
        si = in_t[:, 1:]
        sm = rmask[:, 1:]
        lg = self.model.lm_head(sh[sm]).float()
        if self.softcap is not None:
            lg = self.softcap * torch.tanh(lg / self.softcap)
        tok_lps = F.log_softmax(lg, dim=-1).gather(-1, si[sm].unsqueeze(-1)).squeeze(-1)

        b_idx = torch.arange(in_t.shape[0], device=in_t.device)
        h_prompt = out_h[b_idx, prompt_end_pos]
        h_end = out_h[b_idx, seq_end_pos]
        h_p_in = 0.15 * h_prompt + 0.85 * h_prompt.detach()
        h_e_in = 0.15 * h_end + 0.85 * h_end.detach()
        return tok_lps, self.model.value_head(h_p_in), self.model.value_head(h_e_in)

    @modal.method()
    def get_init_state(self) -> Dict[str, Any]:
        return {
            "w_fp32_bytes": _fp32_tensor_to_bytes(_pack_flat(self.trainable_params)),
            "param_meta": self.param_meta,
            "n_trainable": self.n_trainable,
        }

    @modal.method()
    def rollout_and_update(
        self,
        round_idx: int,
        w_fp32_bytes: bytes,
        problems: List[Dict[str, Any]],
        L_loop: int,
        F_fill: int,
        lam: float,
        G: int = GROUP_SIZE,
        T_max: int = T_MAX,
        beta_kl: float = 0.02,
        clip_eps: float = 0.20,
        std_floor: float = 0.12,
        n_epochs: int = 2,
        seed: int = 0,
    ) -> Dict[str, Any]:
        """ALL 8 H100s run this in parallel:
          1) Single-shot KV-cached rollout generation (32 seqs, auto-halve on OOM),
          2) Local PPO-GRPO + Internal ValueHead V(h) update on this worker's 32 rollouts,
          3) Return exact FP32 parameter delta + stats to CPU Coordinator for 8-GPU FedAvg!"""
        import torch
        import torch.nn.functional as F

        t_start = time.time()
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        w_in = _fp32_bytes_to_tensor(w_fp32_bytes, self.n_trainable)
        _unpack_flat(self.trainable_params, w_in)

        # ---- PHASE 1: Fast KV-Cached Rollout Generation (grad_ckpt OFF!) ----
        self.model.gradient_checkpointing_disable()
        self.model.eval()
        set_loop_passes(self.model, L_loop)

        id_lists = [make_adaptive_prompt_ids(self.tokenizer, it["problem"], it["domain"], F=F_fill) for it in problems]
        rep_lists = [seq for seq in id_lists for _ in range(G)]
        bs = len(rep_lists)

        t_roll0 = time.time()
        all_gen: List[List[int]] = []
        # Try full batch of 32 in ONE shot (auto-fallback to 16 if L=8 hits OOM!)
        chunk_bs = bs
        with torch.inference_mode():
            for s0 in range(0, bs, chunk_bs):
                sub = rep_lists[s0 : s0 + chunk_bs]
                sml = max(len(x) for x in sub)
                in_t = torch.full((len(sub), sml), self.pad_id, dtype=torch.long, device=self.device)
                att_t = torch.zeros((len(sub), sml), dtype=torch.long, device=self.device)
                for bi, seq in enumerate(sub):
                    in_t[bi, sml - len(seq) :] = torch.tensor(seq, dtype=torch.long, device=self.device)
                    att_t[bi, sml - len(seq) :] = 1
                try:
                    out = self.model.generate(
                        input_ids=in_t, attention_mask=att_t, max_new_tokens=T_max,
                        do_sample=True, temperature=0.8, top_p=0.95, use_cache=True, pad_token_id=self.pad_id,
                    )
                    gen = out[:, sml:]
                    for bi in range(len(sub)):
                        g_seq = []
                        for tid in gen[bi].tolist():
                            if tid == self.pad_id:
                                break
                            g_seq.append(tid)
                            if tid == self.eos_id:
                                break
                        all_gen.append(g_seq)
                    del in_t, att_t, out, gen
                except torch.cuda.OutOfMemoryError:
                    del in_t, att_t
                    torch.cuda.empty_cache()
                    half = max(1, len(sub) // 2)
                    for bi_start in range(0, len(sub), half):
                        sub2 = sub[bi_start : bi_start + half]
                        sml2 = max(len(x) for x in sub2)
                        in2 = torch.full((len(sub2), sml2), self.pad_id, dtype=torch.long, device=self.device)
                        att2 = torch.zeros((len(sub2), sml2), dtype=torch.long, device=self.device)
                        for bj, seq in enumerate(sub2):
                            in2[bj, sml2 - len(seq) :] = torch.tensor(seq, dtype=torch.long, device=self.device)
                            att2[bj, sml2 - len(seq) :] = 1
                        out2 = self.model.generate(
                            input_ids=in2, attention_mask=att2, max_new_tokens=T_max,
                            do_sample=True, temperature=0.8, top_p=0.95, use_cache=True, pad_token_id=self.pad_id,
                        )
                        gen2 = out2[:, sml2:]
                        for bj in range(len(sub2)):
                            g_seq = []
                            for tid in gen2[bj].tolist():
                                if tid == self.pad_id:
                                    break
                                g_seq.append(tid)
                                if tid == self.eos_id:
                                    break
                            all_gen.append(g_seq)
                        del in2, att2, out2, gen2
                    torch.cuda.empty_cache()
        roll_secs = time.time() - t_roll0

        # Score rollouts & compute GRPO group advantages
        t_lrn0 = time.time()
        all_samples: List[Dict[str, Any]] = []
        active_samples: List[Dict[str, Any]] = []
        stats = {"tot": 0, "ok": 0, "len": 0, "ok_len": 0, "short30_ok": 0, "all_w": 0, "all_r": 0, "groups": 0}
        by_dom: Dict[str, List[int]] = {}

        for p_idx, it in enumerate(problems):
            grp = []
            for gi in range(G):
                g_ids = all_gen[p_idx * G + gi]
                g_ids_use = g_ids if g_ids else [self.eos_id]
                txt = self.tokenizer.decode(g_ids, skip_special_tokens=True)
                ok = verify_response(txt, it["answer"], it["domain"])
                grp.append({
                    "domain": it["domain"], "p_ids": id_lists[p_idx], "g_ids": g_ids_use,
                    "t_len": max(1, len(g_ids)), "correct": ok,
                })
            stats["groups"] += 1
            g_ok = sum(1 for r in grp if r["correct"])
            pass_rate = g_ok / float(len(grp))
            rews = []
            for rec in grp:
                stats["tot"] += 1
                stats["len"] += rec["t_len"]
                by_dom.setdefault(rec["domain"], []).append(int(rec["correct"]))
                if rec["correct"]:
                    stats["ok"] += 1
                    stats["ok_len"] += rec["t_len"]
                    if rec["t_len"] <= 30:
                        stats["short30_ok"] += 1
                    r_val = max(0.05, 1.0 - lam * min(1.0, rec["t_len"] / float(T_max)))
                else:
                    r_val = 0.0
                rews.append(r_val)
                rec["pass_rate"] = pass_rate

            if g_ok == 0:
                stats["all_w"] += 1
            elif g_ok == len(grp):
                stats["all_r"] += 1

            mean_r = sum(rews) / len(rews)
            var_r = sum((x - mean_r) ** 2 for x in rews) / len(rews)
            std_r = max(std_floor, math.sqrt(var_r))
            has_signal = (var_r > 1e-8)

            for rec, rv in zip(grp, rews):
                adv = float(max(-3.0, min(3.0, (rv - mean_r) / std_r))) if has_signal else 0.0
                sample = {**rec, "adv": adv, "has_grpo": has_signal}
                all_samples.append(sample)
                if has_signal:
                    active_samples.append(sample)

        def pack_mb(mb: List[Dict[str, Any]]):
            seqs = [x["p_ids"] + x["g_ids"] for x in mb]
            ml = max(len(s) for s in seqs)
            bs_m = len(mb)
            in_t = torch.full((bs_m, ml), self.pad_id, dtype=torch.long, device=self.device)
            att_t = torch.zeros((bs_m, ml), dtype=torch.long, device=self.device)
            rmask = torch.zeros((bs_m, ml), dtype=torch.bool, device=self.device)
            p_end = torch.zeros((bs_m,), dtype=torch.long, device=self.device)
            s_end = torch.zeros((bs_m,), dtype=torch.long, device=self.device)
            for bi, x in enumerate(mb):
                s = seqs[bi]
                pl = len(x["p_ids"])
                in_t[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=self.device)
                att_t[bi, : len(s)] = 1
                rmask[bi, pl : len(s)] = True
                p_end[bi] = pl - 1
                s_end[bi] = len(s) - 1
            return in_t, att_t, rmask, p_end, s_end

        # ---- PHASE 2: Fast old_lp & ref_lp on active samples (grad_ckpt OFF!) ----
        if active_samples:
            active_samples.sort(key=lambda x: len(x["p_ids"]) + len(x["g_ids"]))
            bs_eval = 4 if L_loop <= 6 else 2
            with torch.inference_mode():
                for s0 in range(0, len(active_samples), bs_eval):
                    mb = active_samples[s0 : s0 + bs_eval]
                    in_t, att_t, rmask, pe, se = pack_mb(mb)
                    old_lp, _, _ = self._forward_logprobs_and_values(in_t, att_t, rmask, pe, se, L_loop)
                    for x, olp in zip(mb, old_lp.detach().cpu().split([len(x["g_ids"]) for x in mb])):
                        x["old_lp"] = olp
                    del in_t, att_t, rmask, old_lp

                saved_cur = self._swap_to_ref(True)
                for s0 in range(0, len(active_samples), bs_eval):
                    mb = active_samples[s0 : s0 + bs_eval]
                    in_t, att_t, rmask, pe, se = pack_mb(mb)
                    ref_lp, _, _ = self._forward_logprobs_and_values(in_t, att_t, rmask, pe, se, L_loop)
                    for x, rlp in zip(mb, ref_lp.detach().cpu().split([len(x["g_ids"]) for x in mb])):
                        x["ref_lp"] = rlp
                    del in_t, att_t, rmask, ref_lp
                self._swap_to_ref(False, saved_cur)
        torch.cuda.empty_cache()

        # ---- PHASE 3: Local PPO-GRPO + Internal ValueHead Backward (grad_ckpt ON!) ----
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.model.enable_input_require_grads()
        self.model.train()

        tot_pg, tot_kl, tot_vl, n_mb_done = 0.0, 0.0, 0.0, 0
        v_preds_end: List[float] = []
        v_labels_end: List[int] = []

        for ep in range(n_epochs):
            pool = all_samples if ep == 0 else active_samples
            if not pool:
                continue
            sc = pool.copy()
            random.Random(seed * 17 + ep * 7).shuffle(sc)
            sc.sort(key=lambda x: len(x["p_ids"]) + len(x["g_ids"]))
            mbs = [sc[i0 : i0 + 2] for i0 in range(0, len(sc), 2)]
            self.optimizer.zero_grad(set_to_none=True)
            accum_n = 8  # 2 clean AdamW updates on Ep0 + 1-2 on Ep1 -> ultra-low KL!

            for mi, mb in enumerate(mbs):
                def _run_one(sub_mb: List[Dict[str, Any]], denom: float):
                    in_t, att_t, rmask, pe, se = pack_mb(sub_mb)
                    new_lp, vp_lg, ve_lg = self._forward_logprobs_and_values(in_t, att_t, rmask, pe, se, L_loop)
                    y_p = torch.tensor([x["pass_rate"] for x in sub_mb], dtype=torch.float32, device=self.device)
                    y_e = torch.tensor([1.0 if x["correct"] else 0.0 for x in sub_mb], dtype=torch.float32, device=self.device)
                    loss_v = 0.5 * (
                        F.binary_cross_entropy_with_logits(vp_lg, y_p)
                        + F.binary_cross_entropy_with_logits(ve_lg, y_e)
                    )
                    lens = [len(x["g_ids"]) for x in sub_mb]
                    pg_terms, kl_terms = [], []
                    for x, nlp in zip(sub_mb, new_lp.split(lens)):
                        if x["has_grpo"] and "old_lp" in x:
                            olp = x["old_lp"].to(self.device)
                            rlp = x["ref_lp"].to(self.device)
                            ratio = torch.exp((nlp - olp).clamp(-10.0, 10.0))
                            surr1 = ratio * x["adv"]
                            surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * x["adv"]
                            pg_terms.append(-torch.min(surr1, surr2).mean())
                            log_r = (rlp - nlp).clamp(-10.0, 10.0)
                            kl_terms.append((torch.exp(log_r) - log_r - 1.0).mean())
                    loss_pg = torch.stack(pg_terms).mean() if pg_terms else torch.tensor(0.0, device=self.device)
                    loss_kl = torch.stack(kl_terms).mean() if kl_terms else torch.tensor(0.0, device=self.device)
                    total_l = (loss_pg + beta_kl * loss_kl + 0.5 * loss_v) / denom
                    total_l.backward()

                    if ep == 0:
                        v_preds_end.extend(torch.sigmoid(ve_lg.detach()).cpu().tolist())
                        v_labels_end.extend([int(x["correct"]) for x in sub_mb])

                    out_v = (float(loss_pg.detach().item()), float(loss_kl.detach().item()), float(loss_v.detach().item()))
                    del in_t, att_t, rmask, new_lp, vp_lg, ve_lg, loss_v, loss_pg, loss_kl, total_l
                    return out_v

                try:
                    pg_v, kl_v, vl_v = _run_one(mb, float(accum_n))
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    pg_v, kl_v, vl_v = 0.0, 0.0, 0.0
                    for single in mb:
                        p1, k1, v1 = _run_one([single], float(accum_n * len(mb)))
                        pg_v += p1 / len(mb)
                        kl_v += k1 / len(mb)
                        vl_v += v1 / len(mb)

                tot_pg += pg_v
                tot_kl += kl_v
                tot_vl += vl_v
                n_mb_done += 1

                if (mi + 1) % accum_n == 0 or (mi + 1) == len(mbs):
                    torch.nn.utils.clip_grad_norm_(self.trainable_params, 1.0)
                    self.optimizer.step()
                    self.optimizer.zero_grad(set_to_none=True)

        learn_secs = time.time() - t_lrn0
        w_out = _pack_flat(self.trainable_params)
        delta_w = w_out - w_in
        torch.cuda.empty_cache()

        return {
            "delta_fp32_bytes": _fp32_tensor_to_bytes(delta_w),
            "stats": stats,
            "by_dom": by_dom,
            "kl_sum": tot_kl,
            "vl_sum": tot_vl,
            "n_mb": n_mb_done,
            "v_preds_end": v_preds_end,
            "v_labels_end": v_labels_end,
            "roll_secs": round(roll_secs, 1),
            "learn_secs": round(learn_secs, 1),
            "total_secs": round(time.time() - t_start, 1),
            "vram_gb": round(torch.cuda.max_memory_allocated(self.device) / 1024**3, 2),
        }


# ==============================================================================
# SHARDED 10-H100 FINAL EVALUATION WORKERS (Zero Timeout Risk, ~15 min total!)
# ==============================================================================
@app.function(image=image_exp32, gpu="H100", volumes={"/data": vol}, timeout=3600)
def eval_exp32_math_shard(
    ckpt_path: str,
    shard_idx: int,
    n_shards: int,
    configs: List[Tuple[int, int]],
) -> Dict[str, Any]:
    """Evaluates a shard of ALL 500 official MATH-500 across multiple (L, F) configs!"""
    import torch

    vol.reload()
    t0 = time.time()
    model, processor = _load_base_with_retry()
    tokenizer = getattr(processor, "tokenizer", processor)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    eos_id, pad_id = tokenizer.eos_token_id, tokenizer.pad_token_id
    device = next(model.parameters()).device

    inject_exp32_model(model, r=32, alpha=64.0)
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(raw["state_dict"], strict=False)
    model.eval()

    math500 = json.loads(Path(MATH_POOL_PATH).read_text())["math500"]
    # Interleaved sharding so every shard has identical difficulty distribution!
    shard_items = [math500[i] for i in range(shard_idx, len(math500), n_shards)]

    out = {}
    for L_ev, F_ev in configs:
        set_loop_passes(model, L_ev)
        id_lists = [make_adaptive_prompt_ids(tokenizer, it["problem"], "math", F=F_ev) for it in shard_items]
        order = sorted(range(len(id_lists)), key=lambda i: len(id_lists[i]))
        bs = 24 if L_ev <= 3 else (16 if L_ev <= 6 else 8)
        ok, tot_toks, ok_toks, short30, short30_ok = 0, 0, 0, 0, 0
        lvl5_ok, lvl5_n = 0, 0
        with torch.inference_mode():
            for s0 in range(0, len(order), bs):
                idxs = order[s0 : s0 + bs]
                sub = [id_lists[i] for i in idxs]
                ml = max(len(x) for x in sub)
                in_t = torch.full((len(sub), ml), pad_id, dtype=torch.long, device=device)
                att_t = torch.zeros((len(sub), ml), dtype=torch.long, device=device)
                for bi, seq in enumerate(sub):
                    in_t[bi, ml - len(seq) :] = torch.tensor(seq, dtype=torch.long, device=device)
                    att_t[bi, ml - len(seq) :] = 1
                try:
                    gen = model.generate(input_ids=in_t, attention_mask=att_t, max_new_tokens=384, do_sample=False, use_cache=True, pad_token_id=pad_id)[:, ml:]
                    rows_g = [gen[bi].tolist() for bi in range(len(sub))]
                    del in_t, att_t, gen
                except torch.cuda.OutOfMemoryError:
                    del in_t, att_t
                    torch.cuda.empty_cache()
                    rows_g = []
                    for seq in sub:
                        it_t = torch.tensor([seq], dtype=torch.long, device=device)
                        g1 = model.generate(input_ids=it_t, max_new_tokens=384, do_sample=False, use_cache=True, pad_token_id=pad_id)[0, len(seq):].tolist()
                        rows_g.append(g1)
                        del it_t
                    torch.cuda.empty_cache()

                for orig_i, g_row in zip(idxs, rows_g):
                    seq = []
                    for tid in g_row:
                        if tid == pad_id:
                            break
                        seq.append(tid)
                        if tid == eos_id:
                            break
                    t_len = max(1, len(seq))
                    txt = tokenizer.decode(seq, skip_special_tokens=True)
                    is_ok = verify_response(txt, str(shard_items[orig_i]["answer"]), "math")
                    tot_toks += t_len
                    if t_len <= 30:
                        short30 += 1
                    if is_ok:
                        ok += 1
                        ok_toks += t_len
                        if t_len <= 30:
                            short30_ok += 1
                    if int(shard_items[orig_i].get("level", 3)) == 5:
                        lvl5_n += 1
                        lvl5_ok += int(is_ok)
        torch.cuda.empty_cache()
        out[f"L{L_ev}_F{F_ev}"] = {
            "n": len(shard_items), "ok": ok, "tot_toks": tot_toks, "ok_toks": ok_toks,
            "short30": short30, "short30_ok": short30_ok, "lvl5_ok": lvl5_ok, "lvl5_n": lvl5_n,
        }
    print(
        f"[Exp32 MATH-Shard {shard_idx}/{n_shards}] ({time.time()-t0:.0f}s) " +
        " | ".join(f"{k}:{v['ok']/v['n']*100:.1f}%({v['tot_toks']/v['n']:.0f}t)" for k, v in out.items()),
        flush=True,
    )
    return out


@app.function(image=image_exp32, gpu="H100", volumes={"/data": vol}, timeout=3600)
def eval_exp32_value_search(ckpt_path: str, benchmark: str) -> Dict[str, Any]:
    """Tests Ilya's Internal Value Function V(h) on held-out problems:
      - 'math150_bo8': Stratified MATH-150 Best-of-8 guided ONLY by internal V_traj(h_end) + AUROC!
      - 'gsm128_adaptive_bo8': GSM8K-128 Adaptive L=3,6,8 + Best-of-8 guided ONLY by V_traj(h_end) + AUROC!
      - 'gsm1319_zc': ALL 1,319 GSM8K Strict Zero-CoT at L=3,6,8,10!
      - 'graphs_adaptive_halt': 32-Node Graphs (k=4,8,12,16) Fixed L=4..20 vs Adaptive V_prompt(h_L) Halting!
      - 'sudoku_delayed_and_bo8': Exp30-Orig + Val32 Delayed-Query Sudoku + 3-Cell Sudoku Value-Guided Best-of-8!
      - 'causal_gsm_probe': Corrected cache.layers Causal Probe (coda_18_23 vs pass_0..4) on GSM8K L=5, F=512!
    """
    import torch
    import torch.nn.functional as F_nn
    import numpy as np

    vol.reload()
    t0 = time.time()
    model, processor = _load_base_with_retry()
    tokenizer = getattr(processor, "tokenizer", processor)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    eos_id, pad_id = tokenizer.eos_token_id, tokenizer.pad_token_id
    device = next(model.parameters()).device
    text_model = model.model.language_model

    inject_exp32_model(model, r=32, alpha=64.0)
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(raw["state_dict"], strict=False)
    model.eval()

    def score_v_end(p_ids: List[int], g_list: List[List[int]], L_ev: int) -> List[float]:
        """Scores each candidate trajectory with the model's own internal LoopValueHead V_traj(h_end)!"""
        set_loop_passes(model, L_ev)
        seqs = [p_ids + (g if g else [eos_id]) for g in g_list]
        scores = []
        with torch.inference_mode():
            for s0 in range(0, len(seqs), 4):
                sub = seqs[s0 : s0 + 4]
                ml = max(len(x) for x in sub)
                in_t = torch.full((len(sub), ml), pad_id, dtype=torch.long, device=device)
                att_t = torch.zeros((len(sub), ml), dtype=torch.long, device=device)
                end_pos = torch.zeros((len(sub),), dtype=torch.long, device=device)
                for bi, x in enumerate(sub):
                    in_t[bi, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
                    att_t[bi, : len(x)] = 1
                    end_pos[bi] = len(x) - 1
                h = text_model(input_ids=in_t, attention_mask=att_t, use_cache=False).last_hidden_state
                b_i = torch.arange(len(sub), device=device)
                v_p = torch.sigmoid(model.value_head(h[b_i, end_pos])).cpu().tolist()
                scores.extend(v_p)
                del in_t, att_t, h
        return scores

    def run_bo8(items: List[Dict[str, Any]], domain: str, L_ev: int, F_ev: int = 0, K: int = 8, max_new: int = 320) -> Dict[str, Any]:
        set_loop_passes(model, L_ev)
        ok_greedy, ok_vbest, ok_oracle, ok_maj = 0, 0, 0, 0
        all_v, all_y = [], []
        tot_toks_g, tot_toks_v = 0, 0
        for idx_it, it in enumerate(items):
            p_ids = make_adaptive_prompt_ids(tokenizer, it["problem"], domain, F=F_ev)
            with torch.inference_mode():
                in1 = torch.tensor([p_ids], dtype=torch.long, device=device)
                # Greedy pass@1
                g0 = model.generate(input_ids=in1, max_new_tokens=max_new, do_sample=False, use_cache=True, pad_token_id=pad_id)[0, len(p_ids):].tolist()
                g0 = [t for t in g0 if t != pad_id]
                if eos_id in g0:
                    g0 = g0[: g0.index(eos_id) + 1]
                tot_toks_g += max(1, len(g0))
                ok_greedy += int(verify_response(tokenizer.decode(g0, skip_special_tokens=True), str(it["answer"]), domain))

                # Sample K=8 trajectories at temp=0.7
                torch.manual_seed(32900 + idx_it)
                in_k = in1.repeat(K, 1)
                gk_t = model.generate(input_ids=in_k, max_new_tokens=max_new, do_sample=True, temperature=0.7, top_p=0.95, use_cache=True, pad_token_id=pad_id)[:, len(p_ids):]
                g_cands = []
                for ki in range(K):
                    sq = []
                    for tid in gk_t[ki].tolist():
                        if tid == pad_id:
                            break
                        sq.append(tid)
                        if tid == eos_id:
                            break
                    g_cands.append(sq if sq else [eos_id])
                del in1, in_k, gk_t

            v_scores = score_v_end(p_ids, g_cands, L_ev)
            txts = [tokenizer.decode(sq, skip_special_tokens=True) for sq in g_cands]
            oks = [int(verify_response(tx, str(it["answer"]), domain)) for tx in txts]
            all_v.extend(v_scores)
            all_y.extend(oks)

            best_i = max(range(K), key=lambda i: v_scores[i])
            ok_vbest += oks[best_i]
            tot_toks_v += len(g_cands[best_i])
            ok_oracle += int(any(oks))
            # Majority vote over extracted answers
            ans_cnt: Dict[str, int] = {}
            ans_ok: Dict[str, int] = {}
            for tx, ok_i in zip(txts, oks):
                pa = parse_answer(tx, "numeric" if domain == "gsm" else ("node" if domain == "graph" else "math")) or ""
                ans_cnt[pa] = ans_cnt.get(pa, 0) + 1
                ans_ok[pa] = max(ans_ok.get(pa, 0), ok_i)
            maj_a = max(ans_cnt.items(), key=lambda kv: kv[1])[0]
            ok_maj += ans_ok.get(maj_a, 0)
            if (idx_it + 1) % 25 == 0:
                torch.cuda.empty_cache()

        n = max(1, len(items))
        return {
            "n": len(items), "L": L_ev, "F": F_ev, "K": K,
            "greedy_acc": round(ok_greedy / n, 4),
            "greedy_mean_toks": round(tot_toks_g / n, 1),
            "maj8_acc": round(ok_maj / n, 4),
            "value_bo8_acc": round(ok_vbest / n, 4),
            "value_bo8_mean_toks": round(tot_toks_v / n, 1),
            "oracle_pass8": round(ok_oracle / n, 4),
            "value_auroc": compute_auroc(all_y, all_v),
            "v_mean_correct": round(float(np.mean([v for v, y in zip(all_v, all_y) if y == 1])) if any(all_y) else 0.0, 4),
            "v_mean_wrong": round(float(np.mean([v for v, y in zip(all_v, all_y) if y == 0])) if any(1 - y for y in all_y) else 0.0, 4),
        }

    if benchmark == "math150_bo8":
        math_all = json.loads(Path(MATH_POOL_PATH).read_text())["math500"]
        by_lvl = {l: [] for l in range(1, 6)}
        for it in math_all:
            by_lvl[int(it.get("level", 3))].append({"problem": it["problem"], "answer": str(it["answer"])})
        math150 = [x for l in range(1, 6) for x in by_lvl[l][:30]]
        res = run_bo8(math150, "math", L_ev=6, F_ev=0, K=8, max_new=320)
        res["wall_secs"] = round(time.time() - t0, 1)
        print(
            f"[Exp32 Value-Search MATH-150 (L=6)] ({res['wall_secs']:.0f}s) "
            f"Greedy={res['greedy_acc']*100:.1f}%({res['greedy_mean_toks']:.0f}t) | "
            f"Maj@8={res['maj8_acc']*100:.1f}% | V-Bo8={res['value_bo8_acc']*100:.1f}% | "
            f"Oracle@8={res['oracle_pass8']*100:.1f}% | AUROC={res['value_auroc']:.3f} "
            f"(V_ok={res['v_mean_correct']:.2f} vs V_err={res['v_mean_wrong']:.2f})",
            flush=True,
        )
        return res

    elif benchmark == "gsm128_adaptive_bo8":
        gsm128 = [{"problem": q, "answer": str(a)} for q, _, a in json.loads(Path(CLEAN_GSM_PATH).read_text())["gsm_test"][:128]]
        fixed = {}
        for L_ev in [3, 6, 8]:
            set_loop_passes(model, L_ev)
            id_lists = [make_adaptive_prompt_ids(tokenizer, it["problem"], "gsm", F=0) for it in gsm128]
            ok, tot_t, s30 = 0, 0, 0
            with torch.inference_mode():
                for s0 in range(0, len(id_lists), 16):
                    sub = id_lists[s0 : s0 + 16]
                    ml = max(len(x) for x in sub)
                    in_t = torch.full((len(sub), ml), pad_id, dtype=torch.long, device=device)
                    att_t = torch.zeros((len(sub), ml), dtype=torch.long, device=device)
                    for bi, seq in enumerate(sub):
                        in_t[bi, ml - len(seq) :] = torch.tensor(seq, dtype=torch.long, device=device)
                        att_t[bi, ml - len(seq) :] = 1
                    gen = model.generate(input_ids=in_t, attention_mask=att_t, max_new_tokens=320, do_sample=False, use_cache=True, pad_token_id=pad_id)[:, ml:]
                    for bi in range(len(sub)):
                        sq = [tid for tid in gen[bi].tolist() if tid != pad_id]
                        if eos_id in sq:
                            sq = sq[: sq.index(eos_id) + 1]
                        tot_t += max(1, len(sq))
                        if len(sq) <= 30:
                            s30 += 1
                        ok += int(verify_response(tokenizer.decode(sq, skip_special_tokens=True), gsm128[s0 + bi]["answer"], "gsm"))
                    del in_t, att_t, gen
            fixed[f"L{L_ev}"] = {"acc": round(ok / 128.0, 4), "mean_toks": round(tot_t / 128.0, 1), "pct_le30t": round(s30 / 128.0, 4)}
            torch.cuda.empty_cache()
        bo8 = run_bo8(gsm128, "gsm", L_ev=6, F_ev=0, K=8, max_new=320)
        res = {"fixed_depth": fixed, "bo8_L6": bo8, "wall_secs": round(time.time() - t0, 1)}
        print(
            f"[Exp32 GSM8K-128] ({res['wall_secs']:.0f}s) L3={fixed['L3']['acc']*100:.1f}%({fixed['L3']['mean_toks']:.0f}t) "
            f"L6={fixed['L6']['acc']*100:.1f}%({fixed['L6']['mean_toks']:.0f}t) L8={fixed['L8']['acc']*100:.1f}%({fixed['L8']['mean_toks']:.0f}t) | "
            f"V-Bo8={bo8['value_bo8_acc']*100:.1f}% (Maj={bo8['maj8_acc']*100:.1f}%, Oracle={bo8['oracle_pass8']*100:.1f}%, AUROC={bo8['value_auroc']:.3f})",
            flush=True,
        )
        return res

    elif benchmark == "gsm1319_zc":
        gsm_all = json.loads(Path(CLEAN_GSM_PATH).read_text())["gsm_test"]
        out = {}
        for L_ev, F_ev in [(3, 32), (6, 64), (8, 32), (10, 32)]:
            set_loop_passes(model, L_ev)
            id_lists = [make_zero_cot_gsm_ids(tokenizer, q, F=F_ev) for q, _, _ in gsm_all]
            ok = 0
            with torch.inference_mode():
                for s0 in range(0, len(id_lists), 32):
                    sub = id_lists[s0 : s0 + 32]
                    ml = max(len(x) for x in sub)
                    in_t = torch.full((len(sub), ml), pad_id, dtype=torch.long, device=device)
                    att_t = torch.zeros((len(sub), ml), dtype=torch.long, device=device)
                    for bi, seq in enumerate(sub):
                        in_t[bi, ml - len(seq) :] = torch.tensor(seq, dtype=torch.long, device=device)
                        att_t[bi, ml - len(seq) :] = 1
                    gen = model.generate(input_ids=in_t, attention_mask=att_t, max_new_tokens=16, do_sample=False, use_cache=True, pad_token_id=pad_id)[:, ml:]
                    for bi in range(len(sub)):
                        sq = [t for t in gen[bi].tolist() if t not in (pad_id, eos_id)]
                        ok += int(math_answers_match(parse_answer(tokenizer.decode(sq, skip_special_tokens=True), "numeric"), str(gsm_all[s0 + bi][2])))
                    del in_t, att_t, gen
            out[f"L{L_ev}_F{F_ev}"] = {"acc": round(ok / len(gsm_all), 5), "correct": ok, "total": len(gsm_all)}
            torch.cuda.empty_cache()
        out["wall_secs"] = round(time.time() - t0, 1)
        print(f"[Exp32 GSM8K-1319 ZC] ({out['wall_secs']:.0f}s) " + " ".join(f"{k}={v['acc']*100:.2f}%" for k, v in out.items() if isinstance(v, dict)), flush=True)
        return out

    elif benchmark == "graphs_adaptive_halt":
        # Directly tests Ilya's Adaptive Value-Guided Halting on 32-node shortcut-free graphs (k=4, 8, 12, 16)!
        # For each problem, evaluate L in [4, 8, 12, 16, 20], record both accuracy AND internal V_prompt(h_L) / V_end(h_end),
        # and measure: (1) each fixed L, (2) Value-Selected Depth argmax_L V_end(L), (3) Value-Selected Prompt Depth argmax_L V_prompt(L)!
        Ls = [4, 8, 12, 16, 20]
        res_k = {}
        for k_ev in [4, 8, 12, 16]:
            rk = random.Random(31902 + k_ev * 131)
            items_k = [sample_simple_path_graph(rk, n_hops=k_ev, n_nodes=32, item_id=f"gr_k{k_ev}_{i:03d}") for i in range(64)]
            per_L_ok = {L: [] for L in Ls}
            per_L_vp = {L: [] for L in Ls}
            per_L_ve = {L: [] for L in Ls}
            per_L_toks = {L: [] for L in Ls}
            for L_ev in Ls:
                set_loop_passes(model, L_ev)
                p_all = [
                    make_adaptive_prompt_ids(
                        tokenizer,
                        f"{it['graph_text']}\nStarting at {it['start']}, which node do you reach after exactly {it['hops']} hops?",
                        "graph",
                        F=64,
                    )
                    for it in items_k
                ]
                bs_g = 16 if L_ev <= 12 else 8
                with torch.inference_mode():
                    for s0 in range(0, len(items_k), bs_g):
                        sub_p = p_all[s0 : s0 + bs_g]
                        sub_it = items_k[s0 : s0 + bs_g]
                        ml = max(len(x) for x in sub_p)
                        in_t = torch.full((len(sub_p), ml), pad_id, dtype=torch.long, device=device)
                        att_t = torch.zeros((len(sub_p), ml), dtype=torch.long, device=device)
                        for bi, seq in enumerate(sub_p):
                            in_t[bi, ml - len(seq) :] = torch.tensor(seq, dtype=torch.long, device=device)
                            att_t[bi, ml - len(seq) :] = 1
                        # Pre-answer internal value V_prompt(h_L) at last prompt token (index ml-1 under left padding!)
                        hp = text_model(input_ids=in_t, attention_mask=att_t, use_cache=False).last_hidden_state[:, -1]
                        vps = torch.sigmoid(model.value_head(hp)).cpu().tolist()
                        gen = model.generate(
                            input_ids=in_t, attention_mask=att_t, max_new_tokens=96,
                            do_sample=False, use_cache=True, pad_token_id=pad_id,
                        )[:, ml:]
                        g_seqs = []
                        for bi in range(len(sub_p)):
                            g = [t for t in gen[bi].tolist() if t != pad_id]
                            if eos_id in g:
                                g = g[: g.index(eos_id) + 1]
                            g_seqs.append(g if g else [eos_id])
                        del in_t, att_t, hp, gen

                        # Batched V_end(h_end) scoring on right-padded full sequences!
                        f_seqs = [p + g for p, g in zip(sub_p, g_seqs)]
                        fml = max(len(x) for x in f_seqs)
                        fin = torch.full((len(f_seqs), fml), pad_id, dtype=torch.long, device=device)
                        fatt = torch.zeros((len(f_seqs), fml), dtype=torch.long, device=device)
                        epos = torch.zeros((len(f_seqs),), dtype=torch.long, device=device)
                        for bi, fs in enumerate(f_seqs):
                            fin[bi, : len(fs)] = torch.tensor(fs, dtype=torch.long, device=device)
                            fatt[bi, : len(fs)] = 1
                            epos[bi] = len(fs) - 1
                        fh = text_model(input_ids=fin, attention_mask=fatt, use_cache=False).last_hidden_state
                        ves = torch.sigmoid(model.value_head(fh[torch.arange(len(f_seqs), device=device), epos])).cpu().tolist()
                        del fin, fatt, fh

                        for it_i, g, vp, ve in zip(sub_it, g_seqs, vps, ves):
                            ok_i = int(verify_response(tokenizer.decode(g, skip_special_tokens=True), it_i["answer"], "graph"))
                            per_L_ok[L_ev].append(ok_i)
                            per_L_vp[L_ev].append(vp)
                            per_L_ve[L_ev].append(ve)
                            per_L_toks[L_ev].append(max(1, len(g)))
                torch.cuda.empty_cache()

            n = len(items_k)
            ok_vp_sel, ok_ve_sel, ok_orac = 0, 0, 0
            chosen_L_vp, chosen_L_ve = [], []
            all_y, all_ve = [], []
            for i in range(n):
                bL_vp = max(Ls, key=lambda L: per_L_vp[L][i])
                bL_ve = max(Ls, key=lambda L: per_L_ve[L][i])
                ok_vp_sel += per_L_ok[bL_vp][i]
                ok_ve_sel += per_L_ok[bL_ve][i]
                ok_orac += int(any(per_L_ok[L][i] for L in Ls))
                chosen_L_vp.append(bL_vp)
                chosen_L_ve.append(bL_ve)
                for L in Ls:
                    all_y.append(per_L_ok[L][i])
                    all_ve.append(per_L_ve[L][i])

            res_k[f"k{k_ev}"] = {
                "fixed_L": {f"L{L}": {"acc": round(sum(per_L_ok[L]) / n, 4), "toks": round(sum(per_L_toks[L]) / n, 1)} for L in Ls},
                "v_prompt_adaptive_acc": round(ok_vp_sel / n, 4),
                "v_prompt_mean_L": round(sum(chosen_L_vp) / n, 2),
                "v_end_adaptive_acc": round(ok_ve_sel / n, 4),
                "v_end_mean_L": round(sum(chosen_L_ve) / n, 2),
                "oracle_any_L": round(ok_orac / n, 4),
                "v_end_auroc": compute_auroc(all_y, all_ve),
            }
            print(
                f"[Exp32 Graphs Adaptive k={k_ev:2d}] " +
                " ".join(f"L{L}={res_k[f'k{k_ev}']['fixed_L'][f'L{L}']['acc']*100:.0f}%" for L in Ls) +
                f" | V_prompt_halt={ok_vp_sel/n*100:.1f}%(avgL={sum(chosen_L_vp)/n:.1f}) | "
                f"V_end_halt={ok_ve_sel/n*100:.1f}%(avgL={sum(chosen_L_ve)/n:.1f}) | AUROC={res_k[f'k{k_ev}']['v_end_auroc']:.3f}",
                flush=True,
            )
        res_k["wall_secs"] = round(time.time() - t0, 1)
        return res_k

    elif benchmark == "sudoku_delayed_and_bo8":
        # 1. 2-Cell Joint 6x6 Sudoku Value-Guided Best-of-8 (n=48 fresh puzzles, 10-16 blanks!)
        rng_s = random.Random(32777)
        s2_items = [sample_sudoku2_problem(rng_s, 10, 16) for _ in range(48)]
        bo8_s2 = run_bo8(s2_items, "sudoku2", L_ev=6, F_ev=32, K=8, max_new=256)

        # 2. Exact Exp 30/31 Shared-KV Delayed-Query 6x6 Sudoku (Exp30-Orig 12 puzzles + Val32)
        enc = lambda s: tokenizer.encode(s, add_special_tokens=False)
        def eval_delayed_sud(puzzles, L_ev=8, F_ev=64):
            set_loop_passes(model, L_ev)
            fill_ids = build_exact_filler_ids(tokenizer, F_ev)
            tot_c, ok_c, exact_b = 0, 0, 0
            with torch.inference_mode():
                for s in puzzles:
                    pref = enc(SYS_PREFIX + f"Solve this 6x6 Sudoku (digits 1-6, 2x3 boxes) completely in your head.\n\n{s['grid_text']}\n\nFiller:") + fill_ids
                    base_pkv = model(input_ids=torch.tensor([pref], dtype=torch.long, device=device), use_cache=True).past_key_values
                    p_ok = 0
                    for r1, c1, gd in s["blank_cells"]:
                        q_txt = f"\nWhat is the value of row {r1}, column {c1}? Output ONLY a single digit 1-6.\nAnswer:" + ASST_PREFIX
                        pkv_b = copy.deepcopy(base_pkv)
                        o = model(input_ids=torch.tensor([enc(q_txt)], dtype=torch.long, device=device), past_key_values=pkv_b, use_cache=True)
                        pred = parse_answer(tokenizer.decode([int(o.logits[:, -1, :].argmax(-1).item())], skip_special_tokens=True), "digit16")
                        is_ok = (pred == str(gd))
                        p_ok += int(is_ok)
                        ok_c += int(is_ok)
                        tot_c += 1
                        del pkv_b, o
                    exact_b += int(p_ok == len(s["blank_cells"]))
                    del base_pkv
            torch.cuda.empty_cache()
            return {"cell_acc": round(ok_c / max(1, tot_c), 4), "exact_board": round(exact_b / max(1, len(puzzles)), 4)}

        exp30_sud = generate_sudoku6(24, min_blanks=12, max_blanks=16, seed=29029)[:12]
        val_sud = generate_unique_sudoku_suite(32, min_blanks=10, max_blanks=18, seed=31101, prefix="sud_val")
        res = {
            "sudoku2_bo8_L6": bo8_s2,
            "delayed_exp30_L8_F64": eval_delayed_sud(exp30_sud, 8, 64),
            "delayed_val32_L8_F64": eval_delayed_sud(val_sud, 8, 64),
            "wall_secs": round(time.time() - t0, 1),
        }
        print(
            f"[Exp32 Sudoku] ({res['wall_secs']:.0f}s) 2-Cell Greedy={bo8_s2['greedy_acc']*100:.1f}%({bo8_s2['greedy_mean_toks']:.0f}t) "
            f"V-Bo8={bo8_s2['value_bo8_acc']*100:.1f}% Oracle@8={bo8_s2['oracle_pass8']*100:.1f}% AUROC={bo8_s2['value_auroc']:.3f} | "
            f"Delayed Exp30={res['delayed_exp30_L8_F64']['cell_acc']*100:.1f}% Val32={res['delayed_val32_L8_F64']['cell_acc']*100:.1f}%",
            flush=True,
        )
        return res

    elif benchmark == "causal_gsm_probe":
        # Exact corrected cache.layers probe on GSM8K (L=5, F=512): tests if pure RL migrated signal out of coda_18_23!
        enc = lambda s: tokenizer.encode(s, add_special_tokens=False)
        pad_sp = enc(" ")[0]
        gsm128 = [{"problem": q, "answer": str(a)} for q, _, a in json.loads(Path(CLEAN_GSM_PATH).read_text())["gsm_test"][:128]]
        pool_g = sorted(gsm128, key=lambda x: len(x["problem"]))
        pairs = [
            {"prob_a": pool_g[i]["problem"], "ans_a": pool_g[i]["answer"], "prob_b": pool_g[i + 1]["problem"], "ans_b": pool_g[i + 1]["answer"]}
            for i in range(0, 48, 2)
            if pool_g[i]["answer"] != pool_g[i + 1]["answer"]
        ]
        L_ev, F_ev = 5, 512
        set_loop_passes(model, L_ev)
        fill_ids = build_exact_filler_ids(tokenizer, F_ev)
        suf_t = torch.tensor([enc("\nAnswer:" + ASST_PREFIX)], dtype=torch.long, device=device)

        def pref_of(p_txt: str):
            intro = f"Solve the following problem mentally step by step inside your internal loops. Use the following computational space to track intermediate steps internally. Output ONLY the final integer number with zero explanation.\n\nProblem: {p_txt}\n\nFiller:"
            return enc(SYS_PREFIX + intro)

        mpairs = []
        for pr in pairs:
            pa, pb = pref_of(pr["prob_a"]), pref_of(pr["prob_b"])
            if abs(len(pa) - len(pb)) > 16:
                continue
            tl = max(len(pa), len(pb))
            if len(pa) < tl:
                pa = pa[:-2] + [pad_sp] * (tl - len(pa)) + pa[-2:]
            if len(pb) < tl:
                pb = pb[:-2] + [pad_sp] * (tl - len(pb)) + pb[-2:]
            mpairs.append({**pr, "pa": pa, "pb": pb, "f0": len(pa), "f1": len(pa) + len(fill_ids)})

        n_v = 12 + 12 * L_ev
        masks = {
            "orig_A": [], "shuffled_filler": list(range(n_v)), "all_kv": list(range(n_v)),
            "coda_18_23": list(range(18, 24)), "pass_0": list(range(6, 18)),
        }
        for kp in range(1, L_ev):
            si = 24 + (kp - 1) * 12
            masks[f"pass_{kp}"] = list(range(si, si + 12))

        def eval_pkv(pkv_in, ans_a, ans_b):
            pkv_c = copy.deepcopy(pkv_in)
            with torch.inference_mode():
                o = model(input_ids=suf_t, past_key_values=pkv_c, use_cache=True)
                pkv_s, fl = o.past_key_values, o.logits[:, -1, :].float()
                lp0 = F_nn.log_softmax(fl, dim=-1)[0]
                del o
                def lp_ans(s):
                    best = -1e9
                    for tids in [enc(s), enc(" " + s)]:
                        if not tids:
                            continue
                        tot = float(lp0[tids[0]].item())
                        if len(tids) > 1:
                            p_tf = copy.deepcopy(pkv_s)
                            otf = model(input_ids=torch.tensor([tids[:-1]], dtype=torch.long, device=device), past_key_values=p_tf, use_cache=True)
                            lps = F_nn.log_softmax(otf.logits[0].float(), dim=-1)
                            for it_i, tid in enumerate(tids[1:]):
                                tot += float(lps[it_i, tid].item())
                            del p_tf, otf
                        best = max(best, tot)
                    return best
                lpa, lpb = lp_ans(ans_a), lp_ans(ans_b)
                nt, gs = fl.argmax(-1, keepdim=True), []
                for _ in range(6):
                    tid = int(nt.item())
                    if tid == eos_id:
                        break
                    gs.append(tid)
                    og = model(input_ids=nt, past_key_values=pkv_s, use_cache=True)
                    pkv_s, nt = og.past_key_values, og.logits[:, -1, :].argmax(-1, keepdim=True)
                    del og
            txt = tokenizer.decode(gs, skip_special_tokens=True)
            del pkv_s, pkv_c
            return txt, lpa, lpb

        agg = {k: {"okA": 0, "xfB": 0, "lpa": [], "lpb": []} for k in masks}
        for pi, mp in enumerate(mpairs):
            with torch.inference_mode():
                pkv_a = model(input_ids=torch.tensor([mp["pa"] + fill_ids], dtype=torch.long, device=device), use_cache=True).past_key_values
                pkv_b = model(input_ids=torch.tensor([mp["pb"] + fill_ids], dtype=torch.long, device=device), use_cache=True).past_key_values
            rng_s = torch.Generator(device=device)
            rng_s.manual_seed(32950 + pi)
            for cond, l_idxs in masks.items():
                p_use = pkv_a if cond == "orig_A" else copy.deepcopy(pkv_a)
                if cond != "orig_A":
                    for li in l_idxs:
                        la, lb = p_use.layers[li], pkv_b.layers[li]
                        seq_k = la.keys.shape[2]
                        off = int(getattr(la, "cumulative_length", seq_k)) - int(seq_k)
                        s0, s1 = max(0, mp["f0"] - off), min(seq_k, mp["f1"] - off)
                        if s1 <= s0:
                            continue
                        if cond == "shuffled_filler":
                            perm = torch.randperm(s1 - s0, generator=rng_s, device=device)
                            la.keys[:, :, s0:s1, :] = la.keys[:, :, s0:s1, :][:, :, perm, :]
                            la.values[:, :, s0:s1, :] = la.values[:, :, s0:s1, :][:, :, perm, :]
                        else:
                            la.keys[:, :, s0:s1, :] = lb.keys[:, :, s0:s1, :].clone()
                            la.values[:, :, s0:s1, :] = lb.values[:, :, s0:s1, :].clone()
                txt, lpa, lpb = eval_pkv(p_use, mp["ans_a"], mp["ans_b"])
                if cond != "orig_A":
                    del p_use
                pred = parse_answer(txt, "numeric")
                agg[cond]["okA"] += int(math_answers_match(pred, mp["ans_a"]))
                agg[cond]["xfB"] += int(math_answers_match(pred, mp["ans_b"]))
                agg[cond]["lpa"].append(lpa)
                agg[cond]["lpb"].append(lpb)
            del pkv_a, pkv_b
            torch.cuda.empty_cache()

        n = max(1, len(mpairs))
        ba, bb = np.asarray(agg["orig_A"]["lpa"]), np.asarray(agg["orig_A"]["lpb"])
        conds = {
            k: {
                "acc_A": round(st["okA"] / n, 4), "xfer_B": round(st["xfB"] / n, 4),
                "dLogP_A": round(float(np.mean(np.asarray(st["lpa"]) - ba)), 3),
                "dLogP_B": round(float(np.mean(np.asarray(st["lpb"]) - bb)), 3),
            }
            for k, st in agg.items()
        }
        print(
            f"[Exp32 Causal GSM8K (L=5, F=512)] ({time.time()-t0:.0f}s) origA={conds['orig_A']['acc_A']*100:.1f}% | " +
            " ".join(f"{k}:{conds[k]['dLogP_B']:+.2f}" for k in ["pass_0","pass_1","pass_2","pass_3","pass_4","coda_18_23","all_kv","shuffled_filler"]),
            flush=True,
        )
        return {"n_pairs": len(mpairs), "conditions": conds, "wall_secs": round(time.time() - t0, 1)}

    raise ValueError(benchmark)


# ==============================================================================
# IN-DATACENTER MODAL CPU COORDINATOR (8x Parallel Rollout+Learner H100s — 0% Idle!)
# ==============================================================================
@app.function(image=image_exp32, cpu=8.0, memory=16384, volumes={"/data": vol}, timeout=14400)
def run_exp32_coordinator(total_rounds: int = TOTAL_ROUNDS, seed: int = 32032) -> Dict[str, Any]:
    import torch

    vol.reload()
    t_all = time.time()

    # Load strictly disjoint training pools (zero overlap with MATH-500 or GSM8K test!)
    gsm_train_raw = json.loads(Path(CLEAN_GSM_PATH).read_text())["gsm_train"]
    gsm_sorted = sorted(gsm_train_raw, key=lambda x: len(x[0]) + len(x[1]), reverse=True)
    gsm_hard = [{"problem": q, "answer": str(a), "domain": "gsm"} for q, _, a in gsm_sorted[: len(gsm_sorted) // 2]]
    math_train = [
        {"problem": it["problem"], "answer": str(it["answer"]), "domain": "math"}
        for it in json.loads(Path(MATH_POOL_PATH).read_text())["math_train"]
    ]

    rl_worker = Exp32RLWorker()
    init_info = rl_worker.get_init_state.remote()
    param_meta: List[Tuple[str, Tuple[int, ...]]] = init_info["param_meta"]
    n_trainable = int(init_info["n_trainable"])
    w_init = _fp32_bytes_to_tensor(init_info["w_fp32_bytes"], n_trainable)

    # Precompute exact index slices for MessageGate L2 tracking on CPU!
    gate_slices = []
    off = 0
    for name, shp in param_meta:
        n_el = 1
        for d in shp:
            n_el *= d
        if "lora_" not in name and "value_head." not in name:
            gate_slices.append((off, off + n_el))
        off += n_el

    def flat_to_sd(flat_t: torch.Tensor) -> Dict[str, torch.Tensor]:
        sd = {}
        p0 = 0
        for name, shp in param_meta:
            n_el = 1
            for d in shp:
                n_el *= d
            sd[name] = flat_t[p0 : p0 + n_el].view(shp).clone()
            p0 += n_el
        return sd

    def sd_to_flat(sd: Dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.cat([sd[name].detach().float().reshape(-1).cpu() for name, _ in param_meta])

    # Auto-resume from latest_resume.pt if present!
    res_p = Path(CKPT_DIR) / "latest_resume.pt"
    if res_p.exists():
        raw = torch.load(str(res_p), map_location="cpu", weights_only=False)
        w_global = sd_to_flat(raw["state_dict"])
        start_round = int(raw["round"]) + 1
        history: List[Dict[str, Any]] = list(raw.get("history", []))
        print(f"[Coordinator] AUTO-RESUMED from {res_p} at Round {start_round}!", flush=True)
    else:
        w_global = w_init.clone()
        start_round = 1
        history = []

    print(
        f"=== [Exp32 Coordinator] Starting Round {start_round}/{total_rounds} "
        f"(8x Unified H100 RL Workers | 0% Idle | 256 rollouts/rd -> {total_rounds*256:,} total!) ===",
        flush=True,
    )

    # Synchronized L per round across ALL 8 workers (zero L=8 straggler wait!), balanced across {3, 4, 6, 8}!
    L_CYCLE = [3, 6, 4, 8]
    F_SLOTS = [0, 0, 0, 0, 32, 32, 64, 64]

    t_steady = None
    for r_idx in range(start_round, total_rounds + 1):
        rng_r = random.Random(seed * 1009 + r_idx * 97)
        prog = (r_idx - 1) / float(max(1, total_rounds - 1))
        lam = 0.15 + 0.70 * prog
        L_round = L_CYCLE[(r_idx - 1) % len(L_CYCLE)]

        # Curriculum for 2-cell joint Sudoku blanks: 6-10 -> 8-13 -> 10-16 so RL gets immediate reward signal on Round 1!
        if r_idx <= 10:
            sud_min, sud_max = 6, 10
        elif r_idx <= 20:
            sud_min, sud_max = 8, 13
        else:
            sud_min, sud_max = 10, 16

        round_probs: List[Dict[str, Any]] = []
        round_probs.extend(rng_r.sample(math_train, 16))
        round_probs.extend(rng_r.sample(gsm_hard, 8))
        for _ in range(5):
            k_g = rng_r.choice([4, 6, 8, 10, 12])
            g_it = sample_simple_path_graph(rng_r, n_hops=k_g, n_nodes=32)
            round_probs.append({
                "problem": f"{g_it['graph_text']}\nStarting at {g_it['start']}, which node do you reach after exactly {k_g} hops?",
                "answer": g_it["answer"],
                "domain": "graph",
            })
        for _ in range(3):
            round_probs.append(sample_sudoku2_problem(rng_r, sud_min, sud_max))
        rng_r.shuffle(round_probs)

        f_list = F_SLOTS.copy()
        rng_r.shuffle(f_list)
        w_bytes = _fp32_tensor_to_bytes(w_global)

        t_r0 = time.time()
        calls = []
        for wi in range(N_ROLLOUT_WORKERS):
            sub_p = round_probs[wi * PROBS_PER_WORKER : (wi + 1) * PROBS_PER_WORKER]
            calls.append(
                rl_worker.rollout_and_update.spawn(
                    r_idx, w_bytes, sub_p, L_round, f_list[wi], lam,
                    GROUP_SIZE, T_MAX, 0.02, 0.20, 0.12, 2, seed + r_idx * 100 + wi,
                )
            )
        outs = [c.get() for c in calls]

        # Exact 8-GPU Synchronous Data-Parallel FedAvg outer step!
        delta_sum = torch.zeros_like(w_global)
        tot_s = {"tot": 0, "ok": 0, "len": 0, "ok_len": 0, "short30_ok": 0, "all_w": 0, "all_r": 0, "groups": 0}
        by_dom: Dict[str, List[int]] = {}
        v_preds_all, v_labels_all = [], []
        kl_sum, vl_sum, mb_sum = 0.0, 0.0, 0
        for o in outs:
            delta_sum.add_(_fp32_bytes_to_tensor(o["delta_fp32_bytes"], n_trainable))
            for k in tot_s:
                tot_s[k] += o["stats"][k]
            for d, vs in o["by_dom"].items():
                by_dom.setdefault(d, []).extend(vs)
            v_preds_all.extend(o["v_preds_end"])
            v_labels_all.extend(o["v_labels_end"])
            kl_sum += o["kl_sum"]
            vl_sum += o["vl_sum"]
            mb_sum += o["n_mb"]

        w_global.add_(delta_sum / float(len(outs)))

        # Compute exact MessageGate L2 delta from pretrained base!
        gate_l2_sq = 0.0
        for s0, s1 in gate_slices:
            diff = w_global[s0:s1] - w_init[s0:s1]
            gate_l2_sq += float((diff * diff).sum().item())
        gate_l2 = round(math.sqrt(gate_l2_sq), 4)

        round_secs = time.time() - t_r0
        max_roll = max(o["roll_secs"] for o in outs)
        max_lrn = max(o["learn_secs"] for o in outs)
        max_vram = max(o["vram_gb"] for o in outs)
        dom_acc = {d: round(sum(vs) / max(1, len(vs)), 3) for d, vs in by_dom.items()}

        row = {
            "round": r_idx,
            "L": L_round,
            "cum_rollouts": r_idx * N_ROLLOUT_WORKERS * PROBS_PER_WORKER * GROUP_SIZE,
            "lam": round(lam, 3),
            "acc": round(tot_s["ok"] / max(1, tot_s["tot"]), 4),
            "dom_acc": dom_acc,
            "mean_len": round(tot_s["len"] / max(1, tot_s["tot"]), 1),
            "mean_ok_len": round(tot_s["ok_len"] / max(1, tot_s["ok"]), 1),
            "short30_of_ok": round(tot_s["short30_ok"] / max(1, tot_s["ok"]), 4),
            "active_groups": tot_s["groups"] - tot_s["all_w"] - tot_s["all_r"],
            "kl": round(kl_sum / max(1, mb_sum), 4),
            "v_loss": round(vl_sum / max(1, mb_sum), 4),
            "v_auroc_train": compute_auroc(v_labels_all, v_preds_all),
            "gate_delta_l2": gate_l2,
            "roll_secs": round(max_roll, 1),
            "learn_secs": round(max_lrn, 1),
            "round_secs": round(round_secs, 1),
            "vram_gb": max_vram,
        }
        history.append(row)

        if r_idx % 5 == 0 or r_idx == total_rounds:
            Path(CKPT_DIR).mkdir(parents=True, exist_ok=True)
            sd = flat_to_sd(w_global)
            ckpt_p = str(Path(CKPT_DIR) / f"exp32_r{r_idx:02d}.pt")
            torch.save({"round": r_idx, "state_dict": sd, "row": row}, ckpt_p)
            torch.save({"round": r_idx, "state_dict": sd, "history": history}, str(res_p))
            vol.commit()

        # Estimate steady-state average seconds/round across completed rounds in this session
        if r_idx == start_round:
            t_steady = time.time()
            # Round 1 is L=3 (fastest), so weight by avg L=5.25/3.0 (~1.45x) for honest early ETA!
            sec_rd = row["round_secs"] * 1.45
        else:
            sec_rd = (time.time() - t_steady) / float(r_idx - start_round)
        rem_min = ((total_rounds - r_idx) * sec_rd) / 60.0
        proj_usd = ((total_rounds * sec_rd) / 3600.0) * 8.0 * 3.95 + 12.0

        print(
            f"[Exp32 Rd {r_idx:2d}/{total_rounds} L={L_round} | {row['cum_rollouts']:4d} rl | lam={lam:.2f}] "
            f"acc={row['acc']*100:5.1f}% (m={dom_acc.get('math',0)*100:.0f}% g={dom_acc.get('gsm',0)*100:.0f}% "
            f"gr={dom_acc.get('graph',0)*100:.0f}% s2={dom_acc.get('sudoku2',0)*100:.0f}%) | "
            f"len={row['mean_len']:5.1f}t (ok={row['mean_ok_len']:5.1f}t, <=30t={row['short30_of_ok']*100:4.1f}%) | "
            f"V_AUROC={row['v_auroc_train']:.3f} vL={row['v_loss']:.3f} | gateL2={row['gate_delta_l2']:.3f} kl={row['kl']:.3f} | "
            f"{row['round_secs']:.0f}s (roll={row['roll_secs']:.0f}s lrn={row['learn_secs']:.0f}s) VRAM={max_vram:.1f}G | ETA={rem_min:.0f}m proj=${proj_usd:.0f}",
            flush=True,
        )

    final_ckpt = str(Path(CKPT_DIR) / f"exp32_r{total_rounds:02d}.pt")
    return {
        "total_rounds": total_rounds,
        "total_rollouts": total_rounds * N_ROLLOUT_WORKERS * PROBS_PER_WORKER * GROUP_SIZE,
        "final_ckpt": final_ckpt,
        "train_wall_secs": round(time.time() - t_all, 1),
        "history": history,
    }


@app.local_entrypoint()
def main(total_rounds: int = TOTAL_ROUNDS, eval_only: bool = False):
    t0 = time.time()
    if not eval_only:
        train_out = run_exp32_coordinator.remote(total_rounds=total_rounds)
        final_ckpt = train_out["final_ckpt"]
    else:
        final_ckpt = f"{CKPT_DIR}/exp32_r{total_rounds:02d}.pt"
        train_out = {"final_ckpt": final_ckpt, "eval_only": True}

    print(f"\n=== Training Complete! Launching 10-H100 Sharded Final Eval & Ilya Value Tests on {final_ckpt} ===", flush=True)
    # 4 H100s -> ALL 500 MATH-500 across L=3,6,8 (F=0) + L=6,F=64 (125 probs/GPU -> ~12 min!)
    math_cfgs = [(3, 0), (6, 0), (8, 0), (6, 64)]
    m_calls = [eval_exp32_math_shard.spawn(final_ckpt, si, 4, math_cfgs) for si in range(4)]
    # 6 H100s -> All Ilya Internal Value & Silent Reasoning Tests in parallel!
    v_math150 = eval_exp32_value_search.spawn(final_ckpt, "math150_bo8")
    v_gsm128 = eval_exp32_value_search.spawn(final_ckpt, "gsm128_adaptive_bo8")
    v_gsm_zc = eval_exp32_value_search.spawn(final_ckpt, "gsm1319_zc")
    v_graphs = eval_exp32_value_search.spawn(final_ckpt, "graphs_adaptive_halt")
    v_sudoku = eval_exp32_value_search.spawn(final_ckpt, "sudoku_delayed_and_bo8")
    v_causal = eval_exp32_value_search.spawn(final_ckpt, "causal_gsm_probe")

    m_shards = [c.get() for c in m_calls]
    math500_merged = {}
    for L_ev, F_ev in math_cfgs:
        k = f"L{L_ev}_F{F_ev}"
        n = sum(s[k]["n"] for s in m_shards)
        ok = sum(s[k]["ok"] for s in m_shards)
        tt = sum(s[k]["tot_toks"] for s in m_shards)
        ot = sum(s[k]["ok_toks"] for s in m_shards)
        s30 = sum(s[k]["short30"] for s in m_shards)
        s30_ok = sum(s[k]["short30_ok"] for s in m_shards)
        l5_ok = sum(s[k]["lvl5_ok"] for s in m_shards)
        l5_n = sum(s[k]["lvl5_n"] for s in m_shards)
        math500_merged[k] = {
            "n": n, "ok": ok, "acc": round(ok / n, 5),
            "mean_toks": round(tt / n, 1),
            "ok_mean_toks": round(ot / max(1, ok), 1),
            "pct_le30t": round(s30 / n, 4),
            "ok_pct_le30t": round(s30_ok / max(1, ok), 4),
            "lvl5_acc": round(l5_ok / max(1, l5_n), 4),
            "lvl5_ok": l5_ok, "lvl5_n": l5_n,
        }

    bundle = {
        "experiment": "exp32_self_guided_loops_unlocked_grpo_value",
        "model_id": MODEL_ID,
        "training": train_out,
        "eval": {
            "math500_all": math500_merged,
            "math150_value_bo8": v_math150.get(),
            "gsm128_adaptive_and_bo8": v_gsm128.get(),
            "gsm1319_zero_cot": v_gsm_zc.get(),
            "graphs_32n_adaptive_halt": v_graphs.get(),
            "sudoku_delayed_and_3cell_bo8": v_sudoku.get(),
            "causal_gsm8k_L5_F512": v_causal.get(),
        },
        "total_wall_secs": round(time.time() - t0, 1),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(bundle, indent=2) + "\n")
    print(f"\n=== EXP 32 100% COMPLETE in {(time.time()-t0)/60:.1f} min! Saved -> {RESULTS_PATH} ===", flush=True)
    for k, v in math500_merged.items():
        print(f"  ALL-500 MATH-500 [{k}]: {v['acc']*100:5.2f}% ({v['ok']}/500) | mean={v['mean_toks']:.1f}t (ok={v['ok_mean_toks']:.1f}t, <=30t={v['ok_pct_le30t']*100:.1f}%) | Lvl5={v['lvl5_acc']*100:.1f}%")
