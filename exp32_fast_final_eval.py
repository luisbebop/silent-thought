"""Exp 32 Fast, Timeout-Proof 10-H100 Sharded Final Evaluation & Bundle Collector.

Runs strictly on the saved 30-round (7,680-rollout) checkpoint `/data/exp32_ckpts/exp32_r30.pt`.
Every single GPU runs in ~12-26 min (with timeout=5400s = 90 min safety margin) and saves its own
JSON incrementally to `/data/exp32_eval/<key>.json` so zero work can ever be lost!
"""

from __future__ import annotations

import copy
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
    math_answers_match,
    parse_answer,
    set_loop_passes,
    vol,
)
from exp31_bitter_lesson_scaling import (
    generate_unique_sudoku_suite,
    sample_simple_path_graph,
)
from exp32_self_guided_loops import (
    CKPT_DIR,
    RESULTS_DIR,
    RESULTS_PATH,
    _load_base_with_retry,
    compute_auroc,
    inject_exp32_model,
    make_adaptive_prompt_ids,
    make_zero_cot_gsm_ids,
    sample_sudoku2_problem,
    verify_response,
)

EVAL_DIR = "/data/exp32_eval"
FINAL_CKPT = f"{CKPT_DIR}/exp32_r30.pt"

image_eval = (
    image.add_local_python_source("exp30_wake_up_loops")
    .add_local_python_source("exp31_bitter_lesson_scaling")
    .add_local_python_source("exp32_self_guided_loops")
)
app = modal.App("llg-exp32-fast-final-eval")


def _load_exp32_model(ckpt_path: str):
    import torch

    model, processor = _load_base_with_retry()
    tokenizer = getattr(processor, "tokenizer", processor)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    inject_exp32_model(model, r=32, alpha=64.0)
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(raw["state_dict"], strict=False)
    model.eval()
    return model, tokenizer


def _save_shard(name: str, data: Dict[str, Any]) -> None:
    Path(EVAL_DIR).mkdir(parents=True, exist_ok=True)
    (Path(EVAL_DIR) / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n")
    vol.commit()


def _load_cached(name: str) -> Dict[str, Any] | None:
    p = Path(EVAL_DIR) / f"{name}.json"
    if p.exists():
        return json.loads(p.read_text())
    return None


@app.function(image=image_eval, gpu="H100", volumes={"/data": vol}, timeout=5400)
def eval_math500_config(
    name: str,
    L_ev: int,
    F_ev: int,
    shard_idx: int = 0,
    n_shards: int = 1,
    also_run_gsm1319_zc: bool = False,
) -> Dict[str, Any]:
    import torch

    vol.reload()
    cached = _load_cached(name)
    if cached is not None:
        print(f"[CACHED] {name}", flush=True)
        return cached

    t0 = time.time()
    model, tokenizer = _load_exp32_model(FINAL_CKPT)
    eos_id, pad_id = tokenizer.eos_token_id, tokenizer.pad_token_id
    device = next(model.parameters()).device

    math500 = json.loads(Path(MATH_POOL_PATH).read_text())["math500"]
    items = [math500[i] for i in range(shard_idx, len(math500), n_shards)]

    set_loop_passes(model, L_ev)
    id_lists = [make_adaptive_prompt_ids(tokenizer, it["problem"], "math", F=F_ev) for it in items]
    order = sorted(range(len(id_lists)), key=lambda i: len(id_lists[i]))
    bs = 32 if L_ev <= 3 else (24 if L_ev <= 6 else 16)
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
                gen = model.generate(
                    input_ids=in_t, attention_mask=att_t, max_new_tokens=384,
                    do_sample=False, use_cache=True, pad_token_id=pad_id,
                )[:, ml:]
                rows_g = [gen[bi].tolist() for bi in range(len(sub))]
                del in_t, att_t, gen
            except torch.cuda.OutOfMemoryError:
                del in_t, att_t
                torch.cuda.empty_cache()
                rows_g = []
                half = max(1, len(sub) // 2)
                for h0 in range(0, len(sub), half):
                    sub2 = sub[h0 : h0 + half]
                    ml2 = max(len(x) for x in sub2)
                    in2 = torch.full((len(sub2), ml2), pad_id, dtype=torch.long, device=device)
                    att2 = torch.zeros((len(sub2), ml2), dtype=torch.long, device=device)
                    for bj, seq in enumerate(sub2):
                        in2[bj, ml2 - len(seq) :] = torch.tensor(seq, dtype=torch.long, device=device)
                        att2[bj, ml2 - len(seq) :] = 1
                    g2 = model.generate(
                        input_ids=in2, attention_mask=att2, max_new_tokens=384,
                        do_sample=False, use_cache=True, pad_token_id=pad_id,
                    )[:, ml2:]
                    rows_g.extend([g2[bj].tolist() for bj in range(len(sub2))])
                    del in2, att2, g2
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
                is_ok = verify_response(txt, str(items[orig_i]["answer"]), "math")
                tot_toks += t_len
                if t_len <= 30:
                    short30 += 1
                if is_ok:
                    ok += 1
                    ok_toks += t_len
                    if t_len <= 30:
                        short30_ok += 1
                if int(items[orig_i].get("level", 3)) == 5:
                    lvl5_n += 1
                    lvl5_ok += int(is_ok)

    res: Dict[str, Any] = {
        "n": len(items), "ok": ok, "tot_toks": tot_toks, "ok_toks": ok_toks,
        "short30": short30, "short30_ok": short30_ok, "lvl5_ok": lvl5_ok, "lvl5_n": lvl5_n,
        "wall_secs": round(time.time() - t0, 1),
    }
    print(
        f"[FastEval {name}] ({res['wall_secs']:.0f}s) {ok}/{len(items)}={ok/len(items)*100:.2f}% | "
        f"mean={tot_toks/len(items):.1f}t (ok={ok_toks/max(1,ok):.1f}t, <=30t_ok={short30_ok/max(1,ok)*100:.1f}%) | "
        f"Lvl5={lvl5_ok}/{lvl5_n}={lvl5_ok/max(1,lvl5_n)*100:.1f}%",
        flush=True,
    )

    if also_run_gsm1319_zc:
        gsm_all = json.loads(Path(CLEAN_GSM_PATH).read_text())["gsm_test"]
        zc_out = {}
        t_z = time.time()
        for Lz, Fz in [(3, 32), (6, 64), (8, 32), (10, 32)]:
            set_loop_passes(model, Lz)
            id_z = [make_zero_cot_gsm_ids(tokenizer, q, F=Fz) for q, _, _ in gsm_all]
            ok_z = 0
            with torch.inference_mode():
                for s0 in range(0, len(id_z), 32):
                    sub = id_z[s0 : s0 + 32]
                    ml = max(len(x) for x in sub)
                    in_t = torch.full((len(sub), ml), pad_id, dtype=torch.long, device=device)
                    att_t = torch.zeros((len(sub), ml), dtype=torch.long, device=device)
                    for bi, seq in enumerate(sub):
                        in_t[bi, ml - len(seq) :] = torch.tensor(seq, dtype=torch.long, device=device)
                        att_t[bi, ml - len(seq) :] = 1
                    gen = model.generate(input_ids=in_t, attention_mask=att_t, max_new_tokens=16, do_sample=False, use_cache=True, pad_token_id=pad_id)[:, ml:]
                    for bi in range(len(sub)):
                        sq = [t for t in gen[bi].tolist() if t not in (pad_id, eos_id)]
                        ok_z += int(math_answers_match(parse_answer(tokenizer.decode(sq, skip_special_tokens=True), "numeric"), str(gsm_all[s0 + bi][2])))
                    del in_t, att_t, gen
            zc_out[f"L{Lz}_F{Fz}"] = {"acc": round(ok_z / len(gsm_all), 5), "correct": ok_z, "total": len(gsm_all)}
            torch.cuda.empty_cache()
        zc_out["wall_secs"] = round(time.time() - t_z, 1)
        res["gsm1319_zc"] = zc_out
        print(f"[FastEval GSM1319-ZC] ({zc_out['wall_secs']:.0f}s) " + " ".join(f"{k}={v['acc']*100:.2f}%" for k, v in zc_out.items() if isinstance(v, dict)), flush=True)

    _save_shard(name, res)
    return res


@app.function(image=image_eval, gpu="H100", volumes={"/data": vol}, timeout=5400)
def eval_value_bo8_shard(name: str, domain: str, shard_idx: int = 0, n_shards: int = 1, L_ev: int = 6) -> Dict[str, Any]:
    import torch

    vol.reload()
    cached = _load_cached(name)
    if cached is not None:
        print(f"[CACHED] {name}", flush=True)
        return cached

    t0 = time.time()
    model, tokenizer = _load_exp32_model(FINAL_CKPT)
    eos_id, pad_id = tokenizer.eos_token_id, tokenizer.pad_token_id
    device = next(model.parameters()).device
    text_model = model.model.language_model

    if domain == "math150":
        math500 = json.loads(Path(MATH_POOL_PATH).read_text())["math500"]
        by_lv: Dict[int, List[Dict[str, Any]]] = {}
        for it in math500:
            by_lv.setdefault(int(it.get("level", 3)), []).append(it)
        full_items = []
        for lv in sorted(by_lv):
            full_items.extend(by_lv[lv][:30])
        ver_dom = "math"
    elif domain == "gsm128":
        full_items = [{"problem": q, "answer": str(a)} for q, _, a in json.loads(Path(CLEAN_GSM_PATH).read_text())["gsm_test"][:128]]
        ver_dom = "gsm"
    else:
        raise ValueError(domain)

    items = [full_items[i] for i in range(shard_idx, len(full_items), n_shards)]
    orig_indices = [i for i in range(shard_idx, len(full_items), n_shards)]

    # Optional fixed-depth GSM8K-128 adaptive curve (L=3, 6, 8)
    fixed_out = None
    if domain == "gsm128":
        fixed_out = {}
        for Lf in [3, 6, 8]:
            set_loop_passes(model, Lf)
            id_lists = [make_adaptive_prompt_ids(tokenizer, it["problem"], "gsm", F=0) for it in items]
            ok_f, tot_t, s30 = 0, 0, 0
            bs_f = 32 if Lf <= 3 else (24 if Lf <= 6 else 16)
            with torch.inference_mode():
                for s0 in range(0, len(id_lists), bs_f):
                    sub = id_lists[s0 : s0 + bs_f]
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
                        ok_f += int(verify_response(tokenizer.decode(sq, skip_special_tokens=True), items[s0 + bi]["answer"], "gsm"))
                    del in_t, att_t, gen
            fixed_out[f"L{Lf}"] = {"n": len(items), "ok": ok_f, "tot_toks": tot_t, "s30": s30}
            torch.cuda.empty_cache()

    # Batched Greedy pass@1 at L_ev (8x faster than bs=1!)
    set_loop_passes(model, L_ev)
    p_lists = [make_adaptive_prompt_ids(tokenizer, it["problem"], ver_dom, F=0) for it in items]
    ok_greedy, tot_toks_g = 0, 0
    with torch.inference_mode():
        for s0 in range(0, len(p_lists), 16):
            sub = p_lists[s0 : s0 + 16]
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
                tot_toks_g += max(1, len(sq))
                ok_greedy += int(verify_response(tokenizer.decode(sq, skip_special_tokens=True), str(items[s0 + bi]["answer"]), ver_dom))
            del in_t, att_t, gen
    torch.cuda.empty_cache()

    # Batched K=8 sampling: 2 problems x 8 = 16 seqs per batch (2x faster than 1x8!)
    K = 8
    ok_vbest, ok_oracle, ok_maj, tot_toks_v = 0, 0, 0, 0
    all_v: List[float] = []
    all_y: List[int] = []

    for s0 in range(0, len(items), 2):
        sub_it = items[s0 : s0 + 2]
        sub_p = p_lists[s0 : s0 + 2]
        sub_oi = orig_indices[s0 : s0 + 2]
        rep_p = [seq for seq in sub_p for _ in range(K)]
        ml = max(len(x) for x in rep_p)
        torch.manual_seed(32900 + sub_oi[0])
        with torch.inference_mode():
            in_t = torch.full((len(rep_p), ml), pad_id, dtype=torch.long, device=device)
            att_t = torch.zeros((len(rep_p), ml), dtype=torch.long, device=device)
            for bi, seq in enumerate(rep_p):
                in_t[bi, ml - len(seq) :] = torch.tensor(seq, dtype=torch.long, device=device)
                att_t[bi, ml - len(seq) :] = 1
            gk_t = model.generate(
                input_ids=in_t, attention_mask=att_t, max_new_tokens=320,
                do_sample=True, temperature=0.7, top_p=0.95, use_cache=True, pad_token_id=pad_id,
            )[:, ml:]
            cands_all = []
            for bi in range(len(rep_p)):
                sq = []
                for tid in gk_t[bi].tolist():
                    if tid == pad_id:
                        break
                    sq.append(tid)
                    if tid == eos_id:
                        break
                cands_all.append(sq if sq else [eos_id])
            del in_t, att_t, gk_t

            # Batched V_traj(h_end) scoring for all candidates!
            full_seqs = [rep_p[bi] + cands_all[bi] for bi in range(len(rep_p))]
            v_scores: List[float] = []
            for c0 in range(0, len(full_seqs), 8):
                sub_f = full_seqs[c0 : c0 + 8]
                fml = max(len(x) for x in sub_f)
                fin = torch.full((len(sub_f), fml), pad_id, dtype=torch.long, device=device)
                fatt = torch.zeros((len(sub_f), fml), dtype=torch.long, device=device)
                epos = torch.zeros((len(sub_f),), dtype=torch.long, device=device)
                for bj, fs in enumerate(sub_f):
                    fin[bj, : len(fs)] = torch.tensor(fs, dtype=torch.long, device=device)
                    fatt[bj, : len(fs)] = 1
                    epos[bj] = len(fs) - 1
                fh = text_model(input_ids=fin, attention_mask=fatt, use_cache=False).last_hidden_state
                vp = torch.sigmoid(model.value_head(fh[torch.arange(len(sub_f), device=device), epos])).cpu().tolist()
                v_scores.extend(vp)
                del fin, fatt, fh

        for pi, it in enumerate(sub_it):
            g_cands = cands_all[pi * K : (pi + 1) * K]
            vs = v_scores[pi * K : (pi + 1) * K]
            txts = [tokenizer.decode(g, skip_special_tokens=True) for g in g_cands]
            ys = [int(verify_response(t, str(it["answer"]), ver_dom)) for t in txts]
            all_v.extend(vs)
            all_y.extend(ys)

            best_i = max(range(K), key=lambda k: vs[k])
            ok_vbest += ys[best_i]
            tot_toks_v += len(g_cands[best_i])
            ok_oracle += int(any(ys))

            parsed = [parse_answer(t, "numeric" if ver_dom == "gsm" else "math") for t in txts]
            counts: Dict[str, int] = {}
            for pa in parsed:
                if pa is not None:
                    counts[pa] = counts.get(pa, 0) + 1
            if counts:
                top_a = max(counts.items(), key=lambda kv: kv[1])[0]
                ok_maj += int(math_answers_match(top_a, str(it["answer"])))

    res = {
        "n": len(items), "L": L_ev, "K": K,
        "ok_greedy": ok_greedy, "ok_vbest": ok_vbest, "ok_maj": ok_maj, "ok_oracle": ok_oracle,
        "tot_toks_g": tot_toks_g, "tot_toks_v": tot_toks_v,
        "all_v": [round(x, 5) for x in all_v], "all_y": all_y,
        "fixed": fixed_out,
        "wall_secs": round(time.time() - t0, 1),
    }
    n = len(items)
    print(
        f"[FastEval {name}] ({res['wall_secs']:.0f}s) Greedy={ok_greedy/n*100:.1f}%({tot_toks_g/n:.0f}t) | "
        f"V-Bo8={ok_vbest/n*100:.1f}% | Maj@8={ok_maj/n*100:.1f}% | Oracle@8={ok_oracle/n*100:.1f}% | "
        f"AUROC={compute_auroc(all_y, all_v):.3f}",
        flush=True,
    )
    _save_shard(name, res)
    return res


@app.function(image=image_eval, gpu="H100", volumes={"/data": vol}, timeout=5400)
def eval_graphs_adaptive_fast(name: str = "graphs_adaptive") -> Dict[str, Any]:
    import torch

    vol.reload()
    cached = _load_cached(name)
    if cached is not None:
        print(f"[CACHED] {name}", flush=True)
        return cached

    t0 = time.time()
    model, tokenizer = _load_exp32_model(FINAL_CKPT)
    eos_id, pad_id = tokenizer.eos_token_id, tokenizer.pad_token_id
    device = next(model.parameters()).device
    text_model = model.model.language_model

    Ls = [4, 8, 12, 16, 20]
    res_k: Dict[str, Any] = {}
    for k_ev in [4, 8, 12, 16]:
        rk = random.Random(31902 + k_ev * 131)
        items_k = [sample_simple_path_graph(rk, n_hops=k_ev, n_nodes=32, item_id=f"gr_k{k_ev}_{i:03d}") for i in range(64)]
        per_L_ok = {L: [] for L in Ls}
        per_L_vp = {L: [] for L in Ls}
        per_L_ve = {L: [] for L in Ls}
        per_L_toks = {L: [] for L in Ls}

        p_all = [
            make_adaptive_prompt_ids(
                tokenizer,
                f"{it['graph_text']}\nStarting at {it['start']}, which node do you reach after exactly {it['hops']} hops?",
                "graph",
                F=64,
            )
            for it in items_k
        ]
        for L_ev in Ls:
            set_loop_passes(model, L_ev)
            bs_g = 32 if L_ev <= 12 else 16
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
                    hp = text_model(input_ids=in_t, attention_mask=att_t, use_cache=False).last_hidden_state[:, -1]
                    vps = torch.sigmoid(model.value_head(hp)).cpu().tolist()
                    gen = model.generate(
                        input_ids=in_t, attention_mask=att_t, max_new_tokens=64,
                        do_sample=False, use_cache=True, pad_token_id=pad_id,
                    )[:, ml:]
                    g_seqs = []
                    for bi in range(len(sub_p)):
                        g = [t for t in gen[bi].tolist() if t != pad_id]
                        if eos_id in g:
                            g = g[: g.index(eos_id) + 1]
                        g_seqs.append(g if g else [eos_id])
                    del in_t, att_t, hp, gen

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
        chosen_L_vp, chosen_L_ve, all_y, all_ve = [], [], [], []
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
            f"[FastEval Graphs k={k_ev:2d}] " +
            " ".join(f"L{L}={res_k[f'k{k_ev}']['fixed_L'][f'L{L}']['acc']*100:.0f}%({res_k[f'k{k_ev}']['fixed_L'][f'L{L}']['toks']:.0f}t)" for L in Ls) +
            f" | V_prompt={ok_vp_sel/n*100:.1f}%(avgL={sum(chosen_L_vp)/n:.1f}) | "
            f"V_end={ok_ve_sel/n*100:.1f}%(avgL={sum(chosen_L_ve)/n:.1f}) | AUROC={res_k[f'k{k_ev}']['v_end_auroc']:.3f}",
            flush=True,
        )
    res_k["wall_secs"] = round(time.time() - t0, 1)
    _save_shard(name, res_k)
    return res_k


@app.function(image=image_eval, gpu="H100", volumes={"/data": vol}, timeout=5400)
def eval_sudoku_and_causal(name: str = "sudoku_and_causal") -> Dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn.functional as F_nn

    vol.reload()
    cached = _load_cached(name)
    if cached is not None:
        print(f"[CACHED] {name}", flush=True)
        return cached

    t0 = time.time()
    model, tokenizer = _load_exp32_model(FINAL_CKPT)
    eos_id, pad_id = tokenizer.eos_token_id, tokenizer.pad_token_id
    device = next(model.parameters()).device
    text_model = model.model.language_model
    enc = lambda s: tokenizer.encode(s, add_special_tokens=False)

    # 1. 2-Cell Joint 6x6 Sudoku Value-Guided Best-of-8 (n=48 fresh puzzles, 10-16 blanks)
    rng_s = random.Random(32777)
    s2_items = [sample_sudoku2_problem(rng_s, 10, 16) for _ in range(48)]
    set_loop_passes(model, 6)
    p_lists = [make_adaptive_prompt_ids(tokenizer, it["problem"], "sudoku2", F=32) for it in s2_items]
    ok_g, tot_tg = 0, 0
    with torch.inference_mode():
        for s0 in range(0, len(p_lists), 16):
            sub = p_lists[s0 : s0 + 16]
            ml = max(len(x) for x in sub)
            in_t = torch.full((len(sub), ml), pad_id, dtype=torch.long, device=device)
            att_t = torch.zeros((len(sub), ml), dtype=torch.long, device=device)
            for bi, seq in enumerate(sub):
                in_t[bi, ml - len(seq) :] = torch.tensor(seq, dtype=torch.long, device=device)
                att_t[bi, ml - len(seq) :] = 1
            gen = model.generate(input_ids=in_t, attention_mask=att_t, max_new_tokens=256, do_sample=False, use_cache=True, pad_token_id=pad_id)[:, ml:]
            for bi in range(len(sub)):
                sq = [t for t in gen[bi].tolist() if t != pad_id]
                if eos_id in sq:
                    sq = sq[: sq.index(eos_id) + 1]
                tot_tg += max(1, len(sq))
                ok_g += int(verify_response(tokenizer.decode(sq, skip_special_tokens=True), s2_items[s0 + bi]["answer"], "sudoku2"))
            del in_t, att_t, gen

    ok_vb, ok_or, all_v, all_y = 0, 0, [], []
    K = 8
    for s0 in range(0, len(s2_items), 2):
        sub_it = s2_items[s0 : s0 + 2]
        sub_p = p_lists[s0 : s0 + 2]
        rep_p = [seq for seq in sub_p for _ in range(K)]
        ml = max(len(x) for x in rep_p)
        torch.manual_seed(32777 + s0)
        with torch.inference_mode():
            in_t = torch.full((len(rep_p), ml), pad_id, dtype=torch.long, device=device)
            att_t = torch.zeros((len(rep_p), ml), dtype=torch.long, device=device)
            for bi, seq in enumerate(rep_p):
                in_t[bi, ml - len(seq) :] = torch.tensor(seq, dtype=torch.long, device=device)
                att_t[bi, ml - len(seq) :] = 1
            gk_t = model.generate(input_ids=in_t, attention_mask=att_t, max_new_tokens=256, do_sample=True, temperature=0.7, top_p=0.95, use_cache=True, pad_token_id=pad_id)[:, ml:]
            cands = []
            for bi in range(len(rep_p)):
                sq = []
                for tid in gk_t[bi].tolist():
                    if tid == pad_id:
                        break
                    sq.append(tid)
                    if tid == eos_id:
                        break
                cands.append(sq if sq else [eos_id])
            del in_t, att_t, gk_t

            full_seqs = [rep_p[bi] + cands[bi] for bi in range(len(rep_p))]
            vs_all: List[float] = []
            for c0 in range(0, len(full_seqs), 8):
                sub_f = full_seqs[c0 : c0 + 8]
                fml = max(len(x) for x in sub_f)
                fin = torch.full((len(sub_f), fml), pad_id, dtype=torch.long, device=device)
                fatt = torch.zeros((len(sub_f), fml), dtype=torch.long, device=device)
                epos = torch.zeros((len(sub_f),), dtype=torch.long, device=device)
                for bj, fs in enumerate(sub_f):
                    fin[bj, : len(fs)] = torch.tensor(fs, dtype=torch.long, device=device)
                    fatt[bj, : len(fs)] = 1
                    epos[bj] = len(fs) - 1
                fh = text_model(input_ids=fin, attention_mask=fatt, use_cache=False).last_hidden_state
                vs_all.extend(torch.sigmoid(model.value_head(fh[torch.arange(len(sub_f), device=device), epos])).cpu().tolist())
                del fin, fatt, fh

        for pi, it in enumerate(sub_it):
            vs = vs_all[pi * K : (pi + 1) * K]
            ys = [int(verify_response(tokenizer.decode(cands[pi * K + k], skip_special_tokens=True), it["answer"], "sudoku2")) for k in range(K)]
            all_v.extend(vs)
            all_y.extend(ys)
            ok_vb += ys[max(range(K), key=lambda k: vs[k])]
            ok_or += int(any(ys))

    bo8_s2 = {
        "n": len(s2_items), "greedy_acc": round(ok_g / len(s2_items), 4), "greedy_mean_toks": round(tot_tg / len(s2_items), 1),
        "value_bo8_acc": round(ok_vb / len(s2_items), 4), "oracle_pass8": round(ok_or / len(s2_items), 4),
        "value_auroc": compute_auroc(all_y, all_v),
    }

    # 2. Exact Exp30/31 Shared-KV Delayed-Query Sudoku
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
    sud_res = {
        "sudoku2_bo8_L6": bo8_s2,
        "delayed_exp30_L8_F64": eval_delayed_sud(exp30_sud, 8, 64),
        "delayed_val32_L8_F64": eval_delayed_sud(val_sud, 8, 64),
    }
    print(
        f"[FastEval Sudoku] 2-Cell Greedy={bo8_s2['greedy_acc']*100:.1f}%({bo8_s2['greedy_mean_toks']:.0f}t) "
        f"V-Bo8={bo8_s2['value_bo8_acc']*100:.1f}% Oracle={bo8_s2['oracle_pass8']*100:.1f}% AUROC={bo8_s2['value_auroc']:.3f} | "
        f"Delayed Exp30={sud_res['delayed_exp30_L8_F64']['cell_acc']*100:.1f}% Val32={sud_res['delayed_val32_L8_F64']['cell_acc']*100:.1f}%",
        flush=True,
    )

    # 3. Exact Corrected cache.layers Causal Probe on GSM8K (L=5, F=512)
    pad_sp = enc(" ")[0]
    gsm128 = [{"problem": q, "answer": str(a)} for q, _, a in json.loads(Path(CLEAN_GSM_PATH).read_text())["gsm_test"][:128]]
    pool_g = sorted(gsm128, key=lambda x: len(x["problem"]))
    pairs = [
        {"prob_a": pool_g[i]["problem"], "ans_a": pool_g[i]["answer"], "prob_b": pool_g[i + 1]["problem"], "ans_b": pool_g[i + 1]["answer"]}
        for i in range(0, 48, 2) if pool_g[i]["answer"] != pool_g[i + 1]["answer"]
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
    masks = {"orig_A": [], "shuffled_filler": list(range(n_v)), "all_kv": list(range(n_v)), "coda_18_23": list(range(18, 24)), "pass_0": list(range(6, 18))}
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
        rng_sh = torch.Generator(device=device)
        rng_sh.manual_seed(32950 + pi)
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
                        perm = torch.randperm(s1 - s0, generator=rng_sh, device=device)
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
    print(f"[FastEval Causal] origA={conds['orig_A']['acc_A']*100:.1f}% | all_kv={conds['all_kv']['dLogP_B']:+.2f} pass_4={conds['pass_4']['dLogP_B']:+.2f} coda={conds['coda_18_23']['dLogP_B']:+.2f}", flush=True)

    out = {"sudoku": sud_res, "causal": {"n_pairs": len(mpairs), "conditions": conds}, "wall_secs": round(time.time() - t0, 1)}
    _save_shard(name, out)
    return out


@app.function(image=image_eval, cpu=2.0, volumes={"/data": vol}, timeout=600)
def fetch_training_history() -> Dict[str, Any]:
    import torch

    vol.reload()
    res_p = Path(CKPT_DIR) / "latest_resume.pt"
    raw = torch.load(str(res_p), map_location="cpu", weights_only=False)
    return {"round": int(raw["round"]), "history": list(raw.get("history", []))}


def _merge_math(shards: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = sum(s["n"] for s in shards)
    ok = sum(s["ok"] for s in shards)
    tt = sum(s["tot_toks"] for s in shards)
    ot = sum(s["ok_toks"] for s in shards)
    s30 = sum(s["short30"] for s in shards)
    s30_ok = sum(s["short30_ok"] for s in shards)
    l5_ok = sum(s["lvl5_ok"] for s in shards)
    l5_n = sum(s["lvl5_n"] for s in shards)
    return {
        "n": n, "ok": ok, "acc": round(ok / n, 5),
        "mean_toks": round(tt / n, 1),
        "ok_mean_toks": round(ot / max(1, ok), 1),
        "pct_le30t": round(s30 / n, 4),
        "ok_pct_le30t": round(s30_ok / max(1, ok), 4),
        "lvl5_acc": round(l5_ok / max(1, l5_n), 4),
        "lvl5_ok": l5_ok, "lvl5_n": l5_n,
    }


def _merge_bo8(shards: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = sum(s["n"] for s in shards)
    ok_g = sum(s["ok_greedy"] for s in shards)
    ok_v = sum(s["ok_vbest"] for s in shards)
    ok_m = sum(s["ok_maj"] for s in shards)
    ok_o = sum(s["ok_oracle"] for s in shards)
    tg = sum(s["tot_toks_g"] for s in shards)
    tv = sum(s["tot_toks_v"] for s in shards)
    all_v = [x for s in shards for x in s["all_v"]]
    all_y = [x for s in shards for x in s["all_y"]]
    return {
        "n": n, "L": shards[0]["L"], "K": shards[0]["K"],
        "greedy_acc": round(ok_g / n, 4),
        "value_bo8_acc": round(ok_v / n, 4),
        "maj8_acc": round(ok_m / n, 4),
        "oracle_pass8": round(ok_o / n, 4),
        "value_auroc": compute_auroc(all_y, all_v),
        "greedy_mean_toks": round(tg / n, 1),
        "value_best_mean_toks": round(tv / n, 1),
    }


@app.local_entrypoint()
def main():
    t0 = time.time()
    print("=== Launching 10-H100 Timeout-Proof Fast Final Eval on /data/exp32_ckpts/exp32_r30.pt ===", flush=True)

    # 10 parallel H100s — max ~22-26 min/GPU, incremental JSON caching on /data/exp32_eval/!
    c_m_L3 = eval_math500_config.spawn("math500_L3_F0", 3, 0, 0, 1, True)     # GPU 1: MATH-500 L3 + GSM1319 ZC
    c_m_L6 = eval_math500_config.spawn("math500_L6_F0", 6, 0, 0, 1, False)    # GPU 2: MATH-500 L6 F0
    c_m_L6F = eval_math500_config.spawn("math500_L6_F64", 6, 64, 0, 1, False) # GPU 3: MATH-500 L6 F64
    c_m_L8a = eval_math500_config.spawn("math500_L8_F0_s0", 8, 0, 0, 2, False)# GPU 4: MATH-500 L8 half 0
    c_m_L8b = eval_math500_config.spawn("math500_L8_F0_s1", 8, 0, 1, 2, False)# GPU 5: MATH-500 L8 half 1
    c_b_m0 = eval_value_bo8_shard.spawn("math150_bo8_s0", "math150", 0, 2, 6) # GPU 6: MATH-150 V-Bo8 half 0
    c_b_m1 = eval_value_bo8_shard.spawn("math150_bo8_s1", "math150", 1, 2, 6) # GPU 7: MATH-150 V-Bo8 half 1
    c_b_g = eval_value_bo8_shard.spawn("gsm128_bo8", "gsm128", 0, 1, 6)       # GPU 8: GSM8K-128 Fixed + V-Bo8
    c_gr = eval_graphs_adaptive_fast.spawn("graphs_adaptive")                 # GPU 9: Graphs Adaptive k=4..16
    c_sc = eval_sudoku_and_causal.spawn("sudoku_and_causal")                  # GPU 10: Sudoku + Causal Probe
    c_hist = fetch_training_history.spawn()

    r_L3 = c_m_L3.get()
    r_L6 = c_m_L6.get()
    r_L6F = c_m_L6F.get()
    r_L8 = [c_m_L8a.get(), c_m_L8b.get()]
    r_bm = [c_b_m0.get(), c_b_m1.get()]
    r_bg = c_b_g.get()
    r_gr = c_gr.get()
    r_sc = c_sc.get()
    hist_info = c_hist.get()

    math500_merged = {
        "L3_F0": _merge_math([r_L3]),
        "L6_F0": _merge_math([r_L6]),
        "L8_F0": _merge_math(r_L8),
        "L6_F64": _merge_math([r_L6F]),
    }

    gsm_fixed = {}
    for k, v in r_bg["fixed"].items():
        gsm_fixed[k] = {"acc": round(v["ok"] / v["n"], 4), "mean_toks": round(v["tot_toks"] / v["n"], 1), "pct_le30t": round(v["s30"] / v["n"], 4)}

    bundle = {
        "experiment": "exp32_self_guided_loops_unlocked_grpo_value",
        "model_id": MODEL_ID,
        "training": {
            "total_rounds": hist_info["round"],
            "total_rollouts": hist_info["round"] * 256,
            "final_ckpt": FINAL_CKPT,
            "history": hist_info["history"],
        },
        "eval": {
            "math500_all": math500_merged,
            "math150_value_bo8": _merge_bo8(r_bm),
            "gsm128_adaptive_and_bo8": {"fixed_depth": gsm_fixed, "bo8_L6": _merge_bo8([r_bg])},
            "gsm1319_zero_cot": r_L3["gsm1319_zc"],
            "graphs_32n_adaptive_halt": r_gr,
            "sudoku_delayed_and_2cell_bo8": r_sc["sudoku"],
            "causal_gsm8k_L5_F512": r_sc["causal"],
        },
        "eval_wall_secs": round(time.time() - t0, 1),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(bundle, indent=2) + "\n")
    print(f"\n=== EXP 32 FAST FINAL EVAL 100% COMPLETE in {(time.time()-t0)/60:.1f} min! Saved -> {RESULTS_PATH} ===", flush=True)
    for k, v in math500_merged.items():
        print(f"  ALL-500 MATH-500 [{k}]: {v['acc']*100:5.2f}% ({v['ok']}/500) | mean={v['mean_toks']:.1f}t (ok={v['ok_mean_toks']:.1f}t, <=30t_ok={v['ok_pct_le30t']*100:.1f}%) | Lvl5={v['lvl5_acc']*100:.1f}%")
