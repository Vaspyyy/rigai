#!/usr/bin/env python3
"""Milestone 0 (§8.7 Rig-Pointer Falsification Probe, exp300b — Family-Disjoint & OOD Slot-Extrapolation).

Freezes `Rai2-1.5B-v5.2` hidden states on ~500 non-eval Rig-Wire (+ Wave 2 Core)
training functions (strictly `eval_guard`-checked), extracts exact CFG dominator +
typed SSA def-use tables (with strict causal boundary assertion `offs[prev_idx][1] <= q_start`),
and evaluates linear `(W_q, W_k)` (`r=128`) Pointer-Net vs matched linear `W_static` (`d -> 64`)
and zero-shot frozen `lm_head` across TWO rigorous generalization tests:
  1. Family-Disjoint Held-Out Training Split (entire unseen template kinds held out)
  2. Length/Slot Extrapolation Split (trained ONLY on functions with `max_slot <= 14`,
     evaluated on longer held-out unseen-family functions with `v15+` slots!).

Outputs an honest GO / NO-GO verdict and saves `results/phase4/exp300b_rig_pointer_probe.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rigai.eval_guard import FORBIDDEN_EVAL_NAMES_V4, assert_no_eval_leakage  # noqa: E402
from rigai.rig_wire import (  # noqa: E402
    _CMP_OPS,
    _VEC_TYPES,
    _infer_op_result_type,
    _split_wire_tokens,
    parse_fn_header_sig,
    rig_to_wire,
)
from rigai.wave2_isa import sugar_wave2_ops  # noqa: E402

WAVE2_CORE = frozenset({"elem_ptr", "min_max", "clamp", "abs"})
_SLOT_RE = re.compile(r"^v(\d+)$")
_TGT_RE = re.compile(r"^@(\d+)(?:\(([^)]*)\))?$")


def expected_operand_type(op: str, arg_idx: int) -> str | None:
    if op == "br" or op.startswith("br.prob("):
        return "bool" if arg_idx == 0 else None
    if op in ("global_id", "local_id", "group_id", "alloca", "syscall"):
        return "i64"
    if op == "check":
        return "bool"
    if op in ("barrier", "fence", "mxcsr_set"):
        return "i64" if op == "mxcsr_set" else None
    if op.startswith("call.") or op == "call":
        return None
    base_op = op.split(":", 1)[0]
    if "." not in base_op:
        return None
    base, suf = base_op.split(".", 1)
    if base in ("load", "load8", "load16", "load32", "loadu", "load3"):
        return "ptr" if arg_idx == 0 else None
    if base in ("store", "store8", "store16", "store32", "storeu", "store3"):
        if arg_idx == 0:
            return "ptr"
        if arg_idx == 1:
            return "i64" if base in ("store8", "store16", "store32") else suf
        return None
    if base in ("ptradd", "elem_ptr"):
        return "ptr" if arg_idx == 0 else ("i64" if arg_idx == 1 else None)
    if base == "select":
        if arg_idx == 0:
            return "bool" if suf not in _VEC_TYPES else None
        return suf
    if base == "splat":
        if suf in ("f32x4", "f32x8"):
            return "f32"
        if suf == "i32x4":
            return "i32"
        if suf in ("i32x8", "u8x32"):
            return "i64"
        return None
    if base == "vec4":
        return "f32" if suf == "f32x4" else ("i32" if suf == "i32x4" else None)
    if base == "extract":
        if arg_idx == 0:
            return "f32x4" if suf == "f32" else ("i32x4" if suf == "i32" else None)
        return "i64" if arg_idx == 1 else None
    if base == "insert":
        if arg_idx == 0:
            return suf
        if arg_idx == 1:
            return "f32" if suf == "f32x4" else ("i32" if suf == "i32x4" else None)
        return "i64" if arg_idx == 2 else None
    if base in ("dot3", "dot4", "cross3", "length3", "normalize3"):
        return "f32x4"
    if base in ("sext", "zext", "trunc", "sitofp", "fptosi", "fpext", "fptrunc", "bitcast", "inttoptr", "ptrtoint"):
        if base == "ptrtoint":
            return "ptr"
        if base == "inttoptr":
            return "i64"
        if base == "fpext":
            return "f32"
        if base == "fptrunc":
            return "f64"
        return None
    if base in ("shl", "shr", "sar") and suf in ("i32x4", "i32x8"):
        return suf if arg_idx == 0 else "i64"
    if base in _CMP_OPS or suf in ("i64", "i32", "f32", "f64", "bool", "f32x4", "f32x8", "i32x4", "i32x8", "u8x32"):
        return suf
    return None


@dataclass
class DefSite:
    slot: int
    ty: str
    block_id: int
    line_idx: int
    char_end: int


@dataclass
class OperandQuery:
    target_slot: int
    query_char_start: int
    query_char_end: int
    expected_ty: str | None
    dom_all_slots: list[int]
    dom_typed_slots: list[int]
    cur_slot_count: int


def compute_dominators(blocks: list[int], succs: dict[int, list[int]]) -> dict[int, set[int]]:
    preds: dict[int, list[int]] = {b: [] for b in blocks}
    for u, vs in succs.items():
        for v in vs:
            if v in preds:
                preds[v].append(u)
    all_b = set(blocks)
    dom: dict[int, set[int]] = {b: ({0} if b == 0 else set(all_b)) for b in blocks}
    changed = True
    while changed:
        changed = False
        for b in blocks:
            if b == 0:
                continue
            ps = [p for p in preds[b] if dom[p]]
            if not ps:
                new_d = {b}
            else:
                inter = set(dom[ps[0]])
                for p in ps[1:]:
                    inter &= dom[p]
                new_d = inter | {b}
            if new_d != dom[b]:
                dom[b] = new_d
                changed = True
    return dom


def analyze_wire_function(fn_header: str, wire_text: str) -> tuple[str, list[DefSite], list[OperandQuery]]:
    sig = parse_fn_header_sig(fn_header)
    prefix = f"{fn_header.strip()}\n---\n"
    full_text = prefix + wire_text

    defs: list[DefSite] = []
    next_slot = 0
    search_pos = 0
    for pname, pty in sig.params:
        idx = prefix.find(pname, search_pos)
        if idx < 0:
            idx = len(prefix) - 1
        end_pos = idx + len(pname)
        search_pos = end_pos
        defs.append(DefSite(slot=next_slot, ty=pty, block_id=0, line_idx=-1, char_end=end_pos))
        next_slot += 1

    raw_lines = wire_text.splitlines()
    line_spans: list[tuple[int, int, str]] = []
    cursor = len(prefix)
    for ln in raw_lines:
        line_spans.append((cursor, cursor + len(ln), ln))
        cursor += len(ln) + 1

    blocks: list[int] = [0]
    block_param_types: dict[int, list[str]] = {0: []}
    succs: dict[int, list[int]] = {0: []}
    cur_blk = 0
    for _, _, ln in line_spans:
        s = ln.strip()
        if not s:
            continue
        toks = _split_wire_tokens(s)
        head = toks[0]
        if head.startswith("@"):
            bid = int(head[1:])
            cur_blk = bid
            if bid not in blocks:
                blocks.append(bid)
            succs.setdefault(bid, [])
            ptys: list[str] = []
            for t in toks[1:]:
                if t.startswith("[") and t.endswith("]"):
                    continue
                ptys.append(t.split("/", 1)[0])
            block_param_types[bid] = ptys
        elif head == "br" or head.startswith("br.prob("):
            for t in toks[1:]:
                m = _TGT_RE.match(t)
                if m:
                    succs.setdefault(cur_blk, []).append(int(m.group(1)))

    dom = compute_dominators(blocks, succs)
    queries: list[OperandQuery] = []
    cur_blk = 0

    def _add_query(tok: str, tok_char_start: int, tok_char_end: int, exp_ty: str | None, cur_line_idx: int) -> None:
        m = _SLOT_RE.match(tok)
        if not m:
            return
        tgt = int(m.group(1))
        dom_blocks = dom.get(cur_blk, {0, cur_blk})
        dom_all: list[int] = []
        dom_typed: list[int] = []
        for d in defs:
            if d.block_id in dom_blocks:
                if d.block_id == cur_blk and d.line_idx >= cur_line_idx:
                    continue
                dom_all.append(d.slot)
                if exp_ty is None or d.ty == exp_ty:
                    dom_typed.append(d.slot)
        if tgt not in dom_all:
            return
        if tgt not in dom_typed:
            dom_typed = list(dom_all)
        queries.append(
            OperandQuery(
                target_slot=tgt,
                query_char_start=tok_char_start,
                query_char_end=tok_char_end,
                expected_ty=exp_ty,
                dom_all_slots=dom_all,
                dom_typed_slots=dom_typed,
                cur_slot_count=len(defs),
            )
        )

    def _find_token_spans(line_str: str, base_off: int, toks: list[str]) -> list[tuple[str, int, int]]:
        out: list[tuple[str, int, int]] = []
        pos = 0
        for tok in toks:
            idx = line_str.find(tok, pos)
            assert idx >= 0
            out.append((tok, base_off + idx, base_off + idx + len(tok)))
            pos = idx + len(tok)
        return out

    for lidx, (lstart, lend, ln) in enumerate(line_spans):
        s = ln.strip()
        if not s:
            continue
        toks = _split_wire_tokens(s)
        tspans = _find_token_spans(ln, lstart, toks)
        head = toks[0]

        if head.startswith("@"):
            cur_blk = int(head[1:])
            for tok, ts, te in tspans[1:]:
                if tok.startswith("[") and tok.endswith("]"):
                    continue
                pty = tok.split("/", 1)[0]
                defs.append(DefSite(slot=next_slot, ty=pty, block_id=cur_blk, line_idx=lidx, char_end=te))
                next_slot += 1
            continue

        if head == "br" or head.startswith("br.prob("):
            if len(tspans) == 2:
                tgt_tok, ts, _ = tspans[1]
                m = _TGT_RE.match(tgt_tok)
                if m and m.group(2):
                    bid = int(m.group(1))
                    ptys = block_param_types.get(bid, [])
                    inner = m.group(2)
                    in_off = ts + tgt_tok.index("(") + 1
                    for ai, (at, ats, ate) in enumerate(_find_token_spans(inner, in_off, _split_wire_tokens(inner))):
                        _add_query(at, ats, ate, ptys[ai] if ai < len(ptys) else None, lidx)
            elif len(tspans) == 4:
                ct, cs, ce = tspans[1]
                _add_query(ct, cs, ce, "bool", lidx)
                for tgt_tok, ts, _ in tspans[2:]:
                    m = _TGT_RE.match(tgt_tok)
                    if m and m.group(2):
                        bid = int(m.group(1))
                        ptys = block_param_types.get(bid, [])
                        inner = m.group(2)
                        in_off = ts + tgt_tok.index("(") + 1
                        for ai, (at, ats, ate) in enumerate(_find_token_spans(inner, in_off, _split_wire_tokens(inner))):
                            _add_query(at, ats, ate, ptys[ai] if ai < len(ptys) else None, lidx)
            continue

        if head == "ret":
            if len(tspans) >= 2:
                rt, rs, re_ = tspans[1]
                _add_query(rt, rs, re_, sig.ret_type, lidx)
            continue

        if head == "call":
            for at, ats, ate in tspans[2:]:
                _add_query(at, ats, ate, None, lidx)
            continue

        if head.startswith("call."):
            rty = head.split(".", 1)[1]
            for at, ats, ate in tspans[2:]:
                _add_query(at, ats, ate, None, lidx)
            defs.append(DefSite(slot=next_slot, ty=rty, block_id=cur_blk, line_idx=lidx, char_end=lend))
            next_slot += 1
            continue

        if head in ("barrier", "fence", "check", "mxcsr_set") or head.startswith(
            ("store.", "store8.", "store16.", "store32.", "storeu.", "store3.", "lds_store.", "imgstore")
        ):
            for ai, (at, ats, ate) in enumerate(tspans[1:]):
                _add_query(at, ats, ate, expected_operand_type(head, ai), lidx)
            continue

        for ai, (at, ats, ate) in enumerate(tspans[1:]):
            _add_query(at, ats, ate, expected_operand_type(head, ai), lidx)
        rty = head.split(":", 1)[1] if ":" in head else _infer_op_result_type(head)
        defs.append(DefSite(slot=next_slot, ty=rty, block_id=cur_blk, line_idx=lidx, char_end=lend))
        next_slot += 1

    return full_text, defs, queries


def _template_group(fn_name: str) -> str:
    """Strip trailing numeric index (`_123`) so all instances of one generator template group together."""
    return re.sub(r"_\d+$", "", fn_name)


def load_diverse_non_eval_wire_functions(max_per_group: int, seed: int) -> list[dict[str, Any]]:
    """Sample non-eval verified Rig-Wire functions grouped by algorithm template (zero leakage)."""
    rng = random.Random(seed)
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_fns: set[str] = set()

    sources = [
        ROOT / "data" / "rig_sft_v5_hard.jsonl",
        ROOT / "data" / "rig_sft_v5_proc.jsonl",
        ROOT / "data" / "rig_sft_v5_comp.jsonl",
    ]
    for path in sources:
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("subkind") != "implement":
                    continue
                fn = rec.get("fn_name", "")
                if not fn or fn in seen_fns or fn in FORBIDDEN_EVAL_NAMES_V4:
                    continue
                try:
                    assert_no_eval_leakage(fn)
                except ValueError:
                    continue
                grp = _template_group(fn)
                if len(by_group[grp]) >= max_per_group * 2:
                    continue
                msgs = rec.get("messages", [])
                if len(msgs) < 3:
                    continue
                user_txt, asst_txt = msgs[1]["content"], msgs[2]["content"]
                m_body = re.search(r"```rig\s*\n(.*?)\n```", asst_txt, re.DOTALL)
                if not m_body:
                    continue
                m_hdr = re.search(
                    rf"^((?:kernel\s+)?fn\s+{re.escape(fn)}\s*\([^)]*\)\s*->\s*[A-Za-z0-9_]+)",
                    user_txt,
                    re.MULTILINE,
                )
                if not m_hdr:
                    continue
                hdr = m_hdr.group(1)
                try:
                    sug_body, _ = sugar_wave2_ops(m_body.group(1), WAVE2_CORE)
                    wire = rig_to_wire(sug_body, hdr)
                    full_txt, defs, queries = analyze_wire_function(hdr, wire)
                except Exception:
                    continue
                if len(defs) > 64 or len(queries) < 4:
                    continue
                seen_fns.add(fn)
                by_group[grp].append({
                    "fn_name": fn,
                    "group": grp,
                    "family": rec.get("family", "?"),
                    "fn_header": hdr,
                    "wire": wire,
                    "full_text": full_txt,
                    "defs": defs,
                    "queries": queries,
                    "max_slot": len(defs) - 1,
                })

    out: list[dict[str, Any]] = []
    for grp, items in sorted(by_group.items()):
        rng.shuffle(items)
        out.extend(items[:max_per_group])
    return out


class StaticSlotHead(nn.Module):
    def __init__(self, d: int, max_slots: int = 64) -> None:
        super().__init__()
        self.proj = nn.Linear(d, max_slots)

    def forward(self, q_vec: torch.Tensor) -> torch.Tensor:
        return self.proj(q_vec)


class BilinearPointerHead(nn.Module):
    def __init__(self, d: int, r: int = 128, use_dist_bias: bool = False) -> None:
        super().__init__()
        self.wq = nn.Linear(d, r, bias=False)
        self.wk = nn.Linear(d, r, bias=False)
        self.scale = 1.0 / math.sqrt(r)
        self.use_dist_bias = use_dist_bias
        if use_dist_bias:
            self.dist_bias = nn.Parameter(torch.zeros(64))

    def score(self, q_vec: torch.Tensor, def_mat: torch.Tensor, cand_slots: list[int], cur_slot_count: int) -> torch.Tensor:
        idx = torch.tensor(cand_slots, dtype=torch.long, device=q_vec.device)
        k_cands = def_mat.index_select(0, idx)
        q_p = self.wq(q_vec)
        k_p = self.wk(k_cands)
        logits = (k_p @ q_p) * self.scale
        if self.use_dist_bias:
            ages = torch.clamp(cur_slot_count - idx, 0, 63)
            logits = logits + self.dist_bias.index_select(0, ages)
        return logits


def run_split_experiment(
    split_name: str,
    train_fns: list[dict[str, Any]],
    eval_fns: list[dict[str, Any]],
    d_model: int,
    rank: int,
    epochs: int,
    lr: float,
    device: torch.device,
) -> dict[str, Any]:
    def _to_dev(fns: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "def_mat": f["def_mat"].to(device),
                "queries": [
                    {
                        "q_vec": q["q_vec"].to(device),
                        "target": q["target"],
                        "dom_all": q["dom_all"],
                        "dom_typed": q["dom_typed"],
                        "cur_slot_count": q["cur_slot_count"],
                        "zs_pred": q["zs_pred"],
                    }
                    for q in f["queries"]
                ],
            }
            for f in fns
        ]

    tr_dev = _to_dev(train_fns)
    ev_dev = _to_dev(eval_fns)

    def train_static(mask_train: bool) -> StaticSlotHead:
        head = StaticSlotHead(d_model, 64).to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=2e-2)
        all_q = [q for f in tr_dev for q in f["queries"]]
        q_mat = torch.stack([q["q_vec"] for q in all_q], dim=0)
        y_vec = torch.tensor([q["target"] for q in all_q], dtype=torch.long, device=device)
        mask_mat = torch.full((len(all_q), 64), -1e9, device=device)
        for i, q in enumerate(all_q):
            mask_mat[i, q["dom_typed"]] = 0.0
        for _ in range(epochs * 6):
            opt.zero_grad()
            logits = head(q_mat)
            if mask_train:
                logits = logits + mask_mat
            loss = F.cross_entropy(logits, y_vec)
            loss.backward()
            opt.step()
        return head

    def train_pointer(use_dist_bias: bool, mask_key: str = "dom_typed") -> BilinearPointerHead:
        head = BilinearPointerHead(d_model, rank, use_dist_bias=use_dist_bias).to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        order = list(range(len(tr_dev)))
        for _ in range(epochs):
            random.shuffle(order)
            for bi in range(0, len(order), 16):
                batch = order[bi : bi + 16]
                opt.zero_grad()
                losses = []
                for fi in batch:
                    f = tr_dev[fi]
                    k_all = head.wk(f["def_mat"])
                    for q in f["queries"]:
                        cands = q[mask_key]
                        if len(cands) <= 1:
                            continue
                        t_pos = cands.index(q["target"])
                        idx = torch.tensor(cands, dtype=torch.long, device=device)
                        q_p = head.wq(q["q_vec"])
                        logits = (k_all.index_select(0, idx) @ q_p) * head.scale
                        if use_dist_bias:
                            ages = torch.clamp(q["cur_slot_count"] - idx, 0, 63)
                            logits = logits + head.dist_bias.index_select(0, ages)
                        losses.append(F.cross_entropy(logits.unsqueeze(0), torch.tensor([t_pos], device=device)))
                if losses:
                    torch.stack(losses).mean().backward()
                    opt.step()
            sched.step()
        return head

    st_unm = train_static(False)
    st_msk = train_static(True)
    pt_all = train_pointer(False, "dom_all")
    pt_typ = train_pointer(False, "dom_typed")
    pt_dst = train_pointer(True, "dom_typed")

    def eval_head(name: str, fn: Any) -> dict[str, Any]:
        b = {"all": [0, 0], "nt": [0, 0], "nt_v0_7": [0, 0], "nt_v8_14": [0, 0], "nt_v15_plus": [0, 0]}
        with torch.no_grad():
            for f in ev_dev:
                dm = f["def_mat"]
                for q in f["queries"]:
                    hit = int(fn(q, dm) == q["target"])
                    b["all"][0] += hit
                    b["all"][1] += 1
                    if len(q["dom_typed"]) >= 2:
                        b["nt"][0] += hit
                        b["nt"][1] += 1
                        if q["target"] <= 7:
                            b["nt_v0_7"][0] += hit
                            b["nt_v0_7"][1] += 1
                        elif q["target"] <= 14:
                            b["nt_v8_14"][0] += hit
                            b["nt_v8_14"][1] += 1
                        else:
                            b["nt_v15_plus"][0] += hit
                            b["nt_v15_plus"][1] += 1
        out: dict[str, Any] = {"name": name}
        for k, (h, tot) in b.items():
            out[k] = {"hits": h, "total": tot, "acc": round(h / tot, 4) if tot else None}
        return out

    def _ps(head: StaticSlotHead, mk: str | None):
        def _f(q: dict[str, Any], _dm: torch.Tensor) -> int:
            lg = head(q["q_vec"])
            if mk is not None:
                cs = q[mk]
                return cs[int(torch.argmax(lg[cs]).item())]
            return int(torch.argmax(lg).item())
        return _f

    def _pp(head: BilinearPointerHead, mk: str):
        def _f(q: dict[str, Any], dm: torch.Tensor) -> int:
            cs = q[mk]
            return cs[int(torch.argmax(head.score(q["q_vec"], dm, cs, q["cur_slot_count"])).item())]
        return _f

    n_ev_q = sum(len(f["queries"]) for f in ev_dev)
    nt_qs = [q for f in ev_dev for q in f["queries"] if len(q["dom_typed"]) >= 2]
    rand_nt = sum(1.0 / len(q["dom_typed"]) for q in nt_qs) / max(1, len(nt_qs))
    zs_nt = sum(1 for q in nt_qs if q["zs_pred"] == q["target"]) / max(1, len(nt_qs))

    probes = {
        "static_unmasked": eval_head("Static W_static (unmasked)", _ps(st_unm, None)),
        "static_eval_masked": eval_head("Static W_static (eval dom+type masked)", _ps(st_unm, "dom_typed")),
        "static_train_eval_masked": eval_head("Static W_static (train+eval dom+type masked)", _ps(st_msk, "dom_typed")),
        "pointer_dom_all": eval_head("Rig-Pointer (W_q, W_k) r=128 (dom-only)", _pp(pt_all, "dom_all")),
        "pointer_dom_typed": eval_head("Rig-Pointer (W_q, W_k) r=128 (dom+type)", _pp(pt_typ, "dom_typed")),
        "pointer_dom_typed_dist": eval_head("Rig-Pointer (W_q, W_k) r=128 + rel-age (dom+type)", _pp(pt_dst, "dom_typed")),
    }
    print(f"\n=== {split_name} (train={len(train_fns)} fns, eval={len(eval_fns)} fns, {n_ev_q} q, {len(nt_qs)} nt) ===", flush=True)
    print(f"  Random legal nt={rand_nt*100:5.1f}% | Zero-shot lm_head (masked) nt={zs_nt*100:5.1f}%", flush=True)
    for r in probes.values():
        f_a = lambda x: f"{x['acc']*100:5.1f}%({x['total']})" if x["acc"] is not None else "  n/a"
        print(
            f"  {r['name']:52s} all={f_a(r['all'])}  nt={f_a(r['nt'])}  "
            f"v0-7={f_a(r['nt_v0_7'])}  v8-14={f_a(r['nt_v8_14'])}  v15+={f_a(r['nt_v15_plus'])}",
            flush=True,
        )
    return {
        "n_train_fns": len(train_fns),
        "n_eval_fns": len(eval_fns),
        "n_eval_queries": n_ev_q,
        "n_eval_nt": len(nt_qs),
        "random_legal_nt": round(rand_nt, 4),
        "zeroshot_lm_head_nt": round(zs_nt, 4),
        "probes": probes,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="§8.7 Rig-Pointer falsification probe (family-disjoint & OOD slot extrapolation)")
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--adapters", nargs="*", default=[
        "checkpoints/rai2_1.5b_v5/adapter",
        "checkpoints/rai2_1.5b_v52/adapter",
    ])
    ap.add_argument("--max-per-group", type=int, default=8)
    ap.add_argument("--rank", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--out", default="results/phase4/exp300b_rig_pointer_probe.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    funcs = load_diverse_non_eval_wire_functions(args.max_per_group, args.seed)
    groups = sorted({f["group"] for f in funcs})
    print(f"[probe] Loaded {len(funcs)} non-eval Rig-Wire functions across {len(groups)} distinct template groups.", flush=True)

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=torch.bfloat16, device_map="cpu")
    for ad in args.adapters:
        ad_p = ROOT / ad
        if ad_p.is_dir():
            model = PeftModel.from_pretrained(model, str(ad_p)).merge_and_unload()
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    d_model = int(model.config.hidden_size)

    slot_tok_cache: dict[tuple[str, int], list[int]] = {}
    for pfx in (" ", "(", ""):
        for k in range(64):
            slot_tok_cache[(pfx, k)] = tok.encode(f"{pfx}v{k}", add_special_tokens=False)

    # Extract frozen hidden states with STRICT causal boundary verification!
    extracted: list[dict[str, Any]] = []
    with torch.no_grad():
        for fn_item in funcs:
            text = fn_item["full_text"]
            enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
            ids = enc["input_ids"]
            offs = enc["offset_mapping"]
            if len(ids) > 1024:
                continue
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            out = model(inp, output_hidden_states=True, use_cache=False)
            h_last = out.hidden_states[-1][0].float().cpu()
            logits_gpu = out.logits[0]

            def_vecs = []
            def_ok = True
            for d in fn_item["defs"]:
                t_idx = None
                target_ch = max(0, d.char_end - 1)
                for ti, (s, e) in enumerate(offs):
                    if s <= target_ch < e:
                        t_idx = ti
                        break
                if t_idx is None:
                    def_ok = False
                    break
                def_vecs.append(h_last[t_idx])
            if not def_ok:
                continue
            def_mat = torch.stack(def_vecs, dim=0)

            q_records = []
            for q in fn_item["queries"]:
                q_tok_idx = None
                for ti, (s, e) in enumerate(offs):
                    if s <= q.query_char_start < e:
                        q_tok_idx = ti
                        break
                if q_tok_idx is None or q_tok_idx == 0:
                    continue
                prev_idx = q_tok_idx - 1
                # STRICT CAUSAL GUARD: prev_idx MUST end strictly at or before query_char_start!
                assert offs[prev_idx][1] <= q.query_char_start, (
                    f"Causal leak: prev_tok={offs[prev_idx]} vs q_start={q.query_char_start}"
                )
                q_vec = h_last[prev_idx]

                # Zero-shot lm_head over dom_typed
                lead_ch = text[q.query_char_start - 1] if q.query_char_start > 0 else ""
                pfx = lead_ch if (offs[q_tok_idx][0] < q.query_char_start and lead_ch in (" ", "(")) else ""
                first_toks = {slot_tok_cache[(pfx, s)][0] for s in q.dom_typed_slots}
                if len(first_toks) == 1 and q_tok_idx + 1 < len(ids) and ids[q_tok_idx] == next(iter(first_toks)):
                    digit_lp = F.log_softmax(logits_gpu[q_tok_idx].float(), dim=-1)
                    best_s = max(
                        q.dom_typed_slots,
                        key=lambda cs: float(digit_lp[slot_tok_cache[(pfx, cs)][1]].item())
                        if len(slot_tok_cache[(pfx, cs)]) >= 2
                        else -1e9,
                    )
                else:
                    base_lp = F.log_softmax(logits_gpu[prev_idx].float(), dim=-1)
                    best_s = max(q.dom_typed_slots, key=lambda cs: float(base_lp[slot_tok_cache[(pfx, cs)][0]].item()))

                q_records.append({
                    "q_vec": q_vec,
                    "target": q.target_slot,
                    "dom_all": q.dom_all_slots,
                    "dom_typed": q.dom_typed_slots,
                    "cur_slot_count": q.cur_slot_count,
                    "zs_pred": best_s,
                })

            if q_records:
                extracted.append({
                    "fn_name": fn_item["fn_name"],
                    "group": fn_item["group"],
                    "max_slot": fn_item["max_slot"],
                    "def_mat": def_mat,
                    "queries": q_records,
                })

    del model
    torch.cuda.empty_cache()

    # Split 1: STRICT FAMILY-DISJOINT (hold out 25% of ENTIRE template groups!)
    rng = random.Random(args.seed)
    all_grps = sorted({x["group"] for x in extracted})
    rng.shuffle(all_grps)
    n_ev_grps = max(4, len(all_grps) // 4)
    ev_grps = set(all_grps[:n_ev_grps])
    tr_fam = [x for x in extracted if x["group"] not in ev_grps]
    ev_fam = [x for x in extracted if x["group"] in ev_grps]

    res_fam = run_split_experiment(
        "SPLIT 1: STRICT FAMILY-DISJOINT UNSEEN TEMPLATES",
        tr_fam, ev_fam, d_model, args.rank, args.epochs, args.lr, device,
    )

    # Split 2: STRICT LENGTH / SLOT EXTRAPOLATION (train ONLY on max_slot <= 14; eval on unseen groups with max_slot >= 15!)
    tr_short = [x for x in extracted if x["max_slot"] <= 14]
    ev_long = [x for x in extracted if x["max_slot"] >= 15]
    # Also ensure zero group overlap if possible, otherwise keep strict length split
    ev_long_disjoint = [x for x in ev_long if x["group"] in ev_grps] or ev_long
    tr_short_disjoint = [x for x in tr_short if x["group"] not in {y["group"] for y in ev_long_disjoint}] or tr_short

    res_len = run_split_experiment(
        "SPLIT 2: OOD SLOT EXTRAPOLATION (train max_slot<=14 -> eval v15+)",
        tr_short_disjoint, ev_long_disjoint, d_model, args.rank, args.epochs, args.lr, device,
    )

    fam_st = res_fam["probes"]["static_train_eval_masked"]["nt"]["acc"] or 0.0
    fam_pt = res_fam["probes"]["pointer_dom_typed"]["nt"]["acc"] or 0.0
    fam_pt_d = res_fam["probes"]["pointer_dom_typed_dist"]["nt"]["acc"] or 0.0
    len_st_hi = res_len["probes"]["static_train_eval_masked"]["nt_v15_plus"]["acc"] or 0.0
    len_pt_hi = res_len["probes"]["pointer_dom_typed"]["nt_v15_plus"]["acc"] or 0.0
    len_pt_d_hi = res_len["probes"]["pointer_dom_typed_dist"]["nt_v15_plus"]["acc"] or 0.0

    if fam_pt > fam_st + 0.02 or fam_pt_d > fam_st + 0.03:
        verdict = "GO (for Nano 3.2+)"
    elif len_pt_hi > len_st_hi + 0.10 or len_pt_d_hi > len_st_hi + 0.10:
        verdict = "CONDITIONAL_GO (strong OOD slot v15+ extrapolation; plan for Nano 3.2+, do not block Nano 3.0)"
    else:
        verdict = "NO-GO (static + dom/type mask matches or beats linear pointer even OOD)"

    payload = {
        "exp_id": "exp300b_rig_pointer_probe",
        "model": args.base_model,
        "adapters": args.adapters,
        "rank": args.rank,
        "pointer_params": 2 * d_model * args.rank,
        "static_params": d_model * 64 + 64,
        "total_funcs": len(extracted),
        "total_template_groups": len(all_grps),
        "causal_boundary_asserted": True,
        "split1_family_disjoint": res_fam,
        "split2_ood_slot_extrapolation": res_len,
        "verdict": verdict,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_p = ROOT / args.out
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nFINAL HONEST VERDICT: {verdict} ({payload['elapsed_s']}s) -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
