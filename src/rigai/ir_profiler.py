"""Deterministic Rig SSA IR Static/Dynamic Profiler & Differential Profiler.

Runs in <0.5 ms on CPU with zero neural overhead:
- Parses basic blocks, block parameters, SSA def-use chains, and CFG back-edges.
- Identifies natural loops, inner-loop instruction counts, memory loads/stores,
  SIMD vectorization ratio (`f32x4`, `f32x8`, `i32x4`, `i32x8`, `u8x32`),
  expensive ops (`div`, `udiv`, `rem`, `urem`, `sqrt`, `rsqrt`, `exp`, `log`, `call`),
  loop-invariant computations hoistable out of loops, and live-SSA register pressure.
- Produces progressive performance reports:
  * Concise profile (Level 1): 2–4 lines with measured speedup & top bottlenecks.
  * Differential profile (Level 3): parent-vs-candidate delta across loop ops,
    vectorization, hoisting, and register pressure.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Sequence

_LABEL_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)(?:\(([^)]*)\))?\s*:\s*$")
_ASSIGN_RE = re.compile(r"^\s*(%[A-Za-z_][A-Za-z0-9_]*)\s*:\s*([A-Za-z0-9_]+)\s*=\s*(.+?)\s*$")
_PARAM_RE = re.compile(r"(%[A-Za-z_][A-Za-z0-9_]*)\s*:\s*([A-Za-z0-9_]+)")
_VAR_RE = re.compile(r"%[A-Za-z_][A-Za-z0-9_]*")
_BR_TARGET_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*(?:\([^)]*\))?")

_VECTOR_TYPES: frozenset[str] = frozenset({"f32x4", "i32x4", "f32x8", "i32x8", "u8x32"})
_MEM_LOAD_PREFIXES = ("load.", "loadu.", "load_f16.", "gather.")
_MEM_STORE_PREFIXES = ("store.", "storeu.", "store_f16.", "scatter.")
_EXPENSIVE_OPS: frozenset[str] = frozenset(
    {"div", "udiv", "rem", "urem", "sqrt", "rsqrt", "exp", "log", "sin", "cos", "pow"}
)
_SIDE_EFFECT_OPS: frozenset[str] = frozenset(
    {
        "store",
        "storeu",
        "store_f16",
        "scatter",
        "call",
        "barrier",
        "atomic_add",
        "atomic_max",
        "atomic_min",
        "atomic_cas",
    }
)


@dataclass(frozen=True)
class IRInstr:
    line_no: int  # 1-based line inside body
    block: str
    lhs: str | None
    lhs_type: str | None
    opcode: str  # full op token e.g. "loadu.f32x8", "add.f32", "br", "ret", "store.f32"
    base_op: str  # e.g. "loadu", "add", "br", "ret", "store"
    op_type: str | None  # e.g. "f32x8", "f32", None
    uses: tuple[str, ...]
    raw: str
    is_simd: bool
    is_load: bool
    is_store: bool
    is_expensive: bool
    is_branch: bool
    is_call: bool


@dataclass(frozen=True)
class IRBlock:
    name: str
    line_no: int
    params: tuple[tuple[str, str], ...]
    instrs: tuple[IRInstr, ...]
    succs: tuple[str, ...]


@dataclass(frozen=True)
class LoopInfo:
    header: str
    latches: tuple[str, ...]
    blocks: tuple[str, ...]
    depth: int
    instr_count: int
    load_count: int
    store_count: int
    simd_count: int
    scalar_alu_count: int
    expensive_count: int
    invariant_lines: tuple[int, ...]
    live_ssa_pressure: int


@dataclass(frozen=True)
class IRProfile:
    total_lines: int
    total_instrs: int
    block_count: int
    loop_count: int
    inner_loop_instrs: int
    total_loads: int
    total_stores: int
    total_simd_ops: int
    total_expensive_ops: int
    total_calls: int
    loop_loads: int
    loop_stores: int
    loop_simd_ops: int
    loop_scalar_alu_ops: int
    loop_expensive_ops: int
    loop_invariant_lines: tuple[int, ...]
    max_live_ssa_in_loop: int
    simd_ratio_in_loops: float
    loops: tuple[LoopInfo, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _extract_succs(stmt: str) -> list[str]:
    s = stmt.strip()
    if not s.startswith("br "):
        return []
    rest = s[3:].strip()
    # Strip leading condition `%cond, ` if conditional branch
    if rest.startswith("%"):
        comma = rest.find(",")
        if comma == -1:
            return []
        rest = rest[comma + 1 :].strip()
    # Split top-level targets separated by commas outside parentheses
    parts: list[str] = []
    depth = 0
    cur: list[str] = []
    for ch in rest:
        if ch == "(":
            depth += 1
            cur.append(ch)
        elif ch == ")":
            depth = max(0, depth - 1)
            cur.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())
    succs: list[str] = []
    for p in parts:
        m = _BR_TARGET_RE.match(p)
        if m:
            succs.append(m.group(1))
    return succs


def _classify_instr(line_no: int, block: str, raw: str) -> IRInstr:
    s = raw.strip()
    m = _ASSIGN_RE.match(s)
    if m:
        lhs, lhs_type, rhs = m.group(1), m.group(2), m.group(3).strip()
        toks = rhs.split()
        opcode = toks[0] if toks else ""
        uses = tuple(_VAR_RE.findall(rhs))
    else:
        lhs, lhs_type = None, None
        toks = s.split()
        opcode = toks[0] if toks else ""
        uses = tuple(_VAR_RE.findall(s))

    if "." in opcode:
        base_op, op_type = opcode.split(".", 1)
    else:
        base_op, op_type = opcode, None

    is_simd = (lhs_type in _VECTOR_TYPES) or (op_type in _VECTOR_TYPES) or any(
        vt in s for vt in _VECTOR_TYPES
    )
    is_load = base_op.startswith("load") or base_op in ("gather",)
    is_store = base_op.startswith("store") or base_op in ("scatter",)
    is_expensive = base_op in _EXPENSIVE_OPS
    is_branch = base_op in ("br", "ret")
    is_call = base_op == "call"

    return IRInstr(
        line_no=line_no,
        block=block,
        lhs=lhs,
        lhs_type=lhs_type,
        opcode=opcode,
        base_op=base_op,
        op_type=op_type,
        uses=uses,
        raw=s,
        is_simd=is_simd,
        is_load=is_load,
        is_store=is_store,
        is_expensive=is_expensive,
        is_branch=is_branch,
        is_call=is_call,
    )


def parse_ir_blocks(body: str) -> list[IRBlock]:
    """Parse Rig function body text into basic blocks with CFG edges."""
    raw_lines = body.strip("\n").splitlines()
    blocks: list[IRBlock] = []
    cur_name: str | None = None
    cur_line = 0
    cur_params: list[tuple[str, str]] = []
    cur_instrs: list[IRInstr] = []
    cur_succs: list[str] = []

    def flush() -> None:
        if cur_name is not None:
            blocks.append(
                IRBlock(
                    name=cur_name,
                    line_no=cur_line,
                    params=tuple(cur_params),
                    instrs=tuple(cur_instrs),
                    succs=tuple(dict.fromkeys(cur_succs)),
                )
            )

    for idx, line in enumerate(raw_lines, 1):
        # Strip inline comments if any
        s = line.split(";", 1)[0].split("//", 1)[0].strip()
        if not s:
            continue
        lm = _LABEL_RE.match(s)
        if lm:
            flush()
            cur_name = lm.group(1)
            cur_line = idx
            cur_params = [(pm.group(1), pm.group(2)) for pm in _PARAM_RE.finditer(lm.group(2) or "")]
            cur_instrs = []
            cur_succs = []
            continue
        if cur_name is None:
            cur_name = "entry"
            cur_line = idx
            cur_params = []
            cur_instrs = []
            cur_succs = []
        ins = _classify_instr(idx, cur_name, s)
        cur_instrs.append(ins)
        if ins.base_op == "br":
            cur_succs.extend(_extract_succs(s))
    flush()
    return blocks


def _compute_dominators(blocks: Sequence[IRBlock]) -> dict[str, set[str]]:
    if not blocks:
        return {}
    names = [b.name for b in blocks]
    name_set = set(names)
    preds: dict[str, list[str]] = {n: [] for n in names}
    for b in blocks:
        for s in b.succs:
            if s in name_set:
                preds[s].append(b.name)
    entry = blocks[0].name
    dom: dict[str, set[str]] = {n: set(names) for n in names}
    dom[entry] = {entry}
    changed = True
    while changed:
        changed = False
        for n in names:
            if n == entry:
                continue
            ps = [p for p in preds[n] if dom[p]]
            if not ps:
                new_d = {n}
            else:
                inter = set.intersection(*(dom[p] for p in ps))
                new_d = inter | {n}
            if new_d != dom[n]:
                dom[n] = new_d
                changed = True
    return dom


def detect_loops(blocks: Sequence[IRBlock]) -> list[LoopInfo]:
    """Detect natural loops via dominator back-edges (fallback: lexical order back-edges)."""
    if not blocks:
        return []
    by_name = {b.name: b for b in blocks}
    order = {b.name: i for i, b in enumerate(blocks)}
    preds: dict[str, list[str]] = {b.name: [] for b in blocks}
    for b in blocks:
        for s in b.succs:
            if s in preds:
                preds[s].append(b.name)

    dom = _compute_dominators(blocks)
    # Group latches by header
    header_latches: dict[str, list[str]] = {}
    for b in blocks:
        for s in b.succs:
            if s not in by_name:
                continue
            is_back = (s in dom.get(b.name, set())) or (order[s] <= order[b.name])
            if is_back:
                header_latches.setdefault(s, []).append(b.name)

    # Collect natural loop block sets
    raw_loops: list[tuple[str, tuple[str, ...], set[str]]] = []
    for hdr, latches in header_latches.items():
        lset: set[str] = {hdr}
        stack = list(latches)
        while stack:
            cur = stack.pop()
            if cur not in lset:
                lset.add(cur)
                for p in preds.get(cur, ()):
                    if p not in lset:
                        stack.append(p)
        raw_loops.append((hdr, tuple(sorted(set(latches))), lset))

    # Determine nesting depth (number of strictly enclosing loops + 1)
    def_block: dict[str, str] = {}
    for b in blocks:
        for pn, _ in b.params:
            def_block[pn] = b.name
        for ins in b.instrs:
            if ins.lhs:
                def_block[ins.lhs] = b.name

    loops: list[LoopInfo] = []
    for hdr, latches, lset in raw_loops:
        depth = 1 + sum(1 for _h2, _l2, s2 in raw_loops if s2 != lset and lset.issubset(s2))
        ordered_blks = tuple(b.name for b in blocks if b.name in lset)

        # Compute loop-defined SSA values & uses
        loop_defs: set[str] = set()
        for bn in ordered_blks:
            blk = by_name[bn]
            for pn, _ in blk.params:
                loop_defs.add(pn)
            for ins in blk.instrs:
                if ins.lhs:
                    loop_defs.add(ins.lhs)

        has_loop_store = any(
            ins.is_store or ins.is_call for bn in ordered_blks for ins in by_name[bn].instrs
        )

        # Iterative fixed-point for pure loop-invariant SSA definitions inside the loop
        invariant_vars: set[str] = set()
        invariant_lines: list[int] = []
        changed = True
        while changed:
            changed = False
            for bn in ordered_blks:
                for ins in by_name[bn].instrs:
                    if ins.lhs is None or ins.lhs in invariant_vars:
                        continue
                    if ins.is_branch or ins.base_op in _SIDE_EFFECT_OPS:
                        continue
                    # Loads are only invariant if loop has no stores/calls and address is invariant
                    if ins.is_load and has_loop_store:
                        continue
                    if all((u not in loop_defs) or (u in invariant_vars) for u in ins.uses):
                        invariant_vars.add(ins.lhs)
                        invariant_lines.append(ins.line_no)
                        changed = True

        instr_count = 0
        load_count = 0
        store_count = 0
        simd_count = 0
        scalar_alu_count = 0
        expensive_count = 0
        external_live_in: set[str] = set()

        for bn in ordered_blks:
            blk = by_name[bn]
            for ins in blk.instrs:
                instr_count += 1
                if ins.is_load:
                    load_count += 1
                elif ins.is_store:
                    store_count += 1
                if ins.is_simd:
                    simd_count += 1
                elif not ins.is_branch and not ins.is_load and not ins.is_store and not ins.is_call:
                    scalar_alu_count += 1
                if ins.is_expensive:
                    expensive_count += 1
                for u in ins.uses:
                    if u not in loop_defs:
                        external_live_in.add(u)

        # Register pressure proxy: loop-header block params + live-in external values
        live_ssa_pressure = len(by_name[hdr].params) + len(external_live_in)

        loops.append(
            LoopInfo(
                header=hdr,
                latches=latches,
                blocks=ordered_blks,
                depth=depth,
                instr_count=instr_count,
                load_count=load_count,
                store_count=store_count,
                simd_count=simd_count,
                scalar_alu_count=scalar_alu_count,
                expensive_count=expensive_count,
                invariant_lines=tuple(sorted(set(invariant_lines))),
                live_ssa_pressure=live_ssa_pressure,
            )
        )

    # Sort innermost loops first (highest depth, then smallest block set)
    loops.sort(key=lambda lp: (-lp.depth, len(lp.blocks), lp.header))
    return loops


def profile_rig_body(body: str, fn_params: Sequence[tuple[str, str]] = ()) -> IRProfile:
    """Compute a complete static Rig IR performance profile in <0.5 ms."""
    _ = fn_params
    blocks = parse_ir_blocks(body)
    loops = detect_loops(blocks)

    all_instrs = [ins for b in blocks for ins in b.instrs]
    total_lines = len(body.strip("\n").splitlines()) if body.strip() else 0
    total_instrs = len(all_instrs)
    total_loads = sum(1 for i in all_instrs if i.is_load)
    total_stores = sum(1 for i in all_instrs if i.is_store)
    total_simd_ops = sum(1 for i in all_instrs if i.is_simd)
    total_expensive_ops = sum(1 for i in all_instrs if i.is_expensive)
    total_calls = sum(1 for i in all_instrs if i.is_call)

    # Aggregate over unique blocks belonging to any loop
    loop_block_names: set[str] = set()
    for lp in loops:
        loop_block_names.update(lp.blocks)
    loop_instrs = [ins for b in blocks if b.name in loop_block_names for ins in b.instrs]
    loop_loads = sum(1 for i in loop_instrs if i.is_load)
    loop_stores = sum(1 for i in loop_instrs if i.is_store)
    loop_simd_ops = sum(1 for i in loop_instrs if i.is_simd)
    loop_scalar_alu_ops = sum(
        1
        for i in loop_instrs
        if not i.is_simd and not i.is_branch and not i.is_load and not i.is_store and not i.is_call
    )
    loop_expensive_ops = sum(1 for i in loop_instrs if i.is_expensive)

    inner_loop_instrs = loops[0].instr_count if loops else 0
    all_inv_lines = tuple(sorted({ln for lp in loops for ln in lp.invariant_lines}))
    max_live = max((lp.live_ssa_pressure for lp in loops), default=0)
    denom = max(1, loop_simd_ops + loop_scalar_alu_ops + loop_loads + loop_stores)
    simd_ratio = round(loop_simd_ops / denom, 3) if loop_instrs else 0.0

    return IRProfile(
        total_lines=total_lines,
        total_instrs=total_instrs,
        block_count=len(blocks),
        loop_count=len(loops),
        inner_loop_instrs=inner_loop_instrs,
        total_loads=total_loads,
        total_stores=total_stores,
        total_simd_ops=total_simd_ops,
        total_expensive_ops=total_expensive_ops,
        total_calls=total_calls,
        loop_loads=loop_loads,
        loop_stores=loop_stores,
        loop_simd_ops=loop_simd_ops,
        loop_scalar_alu_ops=loop_scalar_alu_ops,
        loop_expensive_ops=loop_expensive_ops,
        loop_invariant_lines=all_inv_lines,
        max_live_ssa_in_loop=max_live,
        simd_ratio_in_loops=simd_ratio,
        loops=tuple(loops),
    )


def format_concise_profile(
    profile: IRProfile,
    *,
    speedup_x: float,
    min_speedup_x: float,
    base_ms: float | None = None,
    cand_ms: float | None = None,
    speedup_ci_low: float | None = None,
    is_gpu: bool = False,
) -> str:
    """Level-1 concise performance diagnostic for parity-passing candidates."""
    timing = f"speedup={speedup_x:.3f}x (target >= {min_speedup_x:.2f}x"
    if speedup_ci_low is not None:
        timing += f", ci_low={speedup_ci_low:.3f}x"
    if base_ms is not None and cand_ms is not None:
        timing += f", cand={cand_ms:.3f}ms vs base={base_ms:.3f}ms"
    timing += ")"

    bottlenecks: list[str] = []
    if profile.loop_count > 0:
        inner = profile.loops[0]
        bottlenecks.append(
            f"inner loop `{inner.header}` (depth={inner.depth}): {inner.instr_count} ops "
            f"(loads={inner.load_count}, stores={inner.store_count}, simd={inner.simd_count}, "
            f"scalar_alu={inner.scalar_alu_count})"
        )
    else:
        bottlenecks.append(
            f"straight-line body: {profile.total_instrs} ops "
            f"(loads={profile.total_loads}, stores={profile.total_stores}, simd={profile.total_simd_ops})"
        )
    if profile.loop_invariant_lines:
        lns = ",".join(f"L{n}" for n in profile.loop_invariant_lines[:6])
        bottlenecks.append(f"loop-invariant ops hoistable at {lns}")
    if profile.loop_expensive_ops > 0:
        bottlenecks.append(f"{profile.loop_expensive_ops} expensive op(s) (div/rem/sqrt) inside loops")
    if profile.loop_simd_ops == 0 and (profile.loop_count > 0 or is_gpu):
        vec_hint = "f32x4" if is_gpu else "f32x8/i32x8"
        bottlenecks.append(f"0 SIMD ops in loop (consider {vec_hint} vectorization or unrolling)")
    elif profile.max_live_ssa_in_loop >= 12:
        bottlenecks.append(f"high loop live-SSA pressure ({profile.max_live_ssa_in_loop} values; risk of spills)")

    return (
        f"Parity PASSED (100% exact), but performance below threshold: {timing}.\n"
        f"IR Profile: " + " | ".join(bottlenecks)
    )


def format_differential_profile(
    parent_profile: IRProfile,
    cand_profile: IRProfile,
    *,
    parent_speedup_x: float | None = None,
    cand_speedup_x: float | None = None,
    min_speedup_x: float = 1.05,
    cand_body: str = "",
) -> str:
    """Level-3 escalated differential IR profile comparing parent vs candidate."""
    lines: list[str] = ["Differential IR Profile (parent -> candidate):"]
    if parent_speedup_x is not None and cand_speedup_x is not None:
        delta_x = cand_speedup_x - parent_speedup_x
        lines.append(
            f"  speedup: {parent_speedup_x:.3f}x -> {cand_speedup_x:.3f}x "
            f"(delta={delta_x:+.3f}x, target >= {min_speedup_x:.2f}x)"
        )

    def _d(label: str, a: int, b: int) -> str:
        return f"{label}: {a}->{b} ({b - a:+d})"

    lines.append(
        "  "
        + " | ".join(
            [
                _d("total_ops", parent_profile.total_instrs, cand_profile.total_instrs),
                _d("inner_loop_ops", parent_profile.inner_loop_instrs, cand_profile.inner_loop_instrs),
                _d("loop_loads", parent_profile.loop_loads, cand_profile.loop_loads),
                _d("loop_simd", parent_profile.loop_simd_ops, cand_profile.loop_simd_ops),
                _d("loop_expensive", parent_profile.loop_expensive_ops, cand_profile.loop_expensive_ops),
                _d("live_ssa", parent_profile.max_live_ssa_in_loop, cand_profile.max_live_ssa_in_loop),
            ]
        )
    )
    if cand_profile.loop_invariant_lines and cand_body:
        body_lines = cand_body.strip("\n").splitlines()
        inv_snips = []
        for ln in cand_profile.loop_invariant_lines[:4]:
            if 1 <= ln <= len(body_lines):
                inv_snips.append(f"L{ln}: {body_lines[ln - 1].strip()}")
        if inv_snips:
            lines.append("  Hoistable loop-invariant lines:\n    " + "\n    ".join(inv_snips))
    if cand_profile.loops:
        for lp in cand_profile.loops[:2]:
            lines.append(
                f"  Loop `{lp.header}` (blocks={list(lp.blocks)}, depth={lp.depth}): "
                f"ops={lp.instr_count}, loads={lp.load_count}, stores={lp.store_count}, "
                f"simd={lp.simd_count}, scalar_alu={lp.scalar_alu_count}, "
                f"expensive={lp.expensive_count}, live_ssa={lp.live_ssa_pressure}"
            )
    return "\n".join(lines)
