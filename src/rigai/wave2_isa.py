"""rigc Co-Evolution Wave 2: Candidate ISA primitives, bidirectional sugar/desugarer, and Pareto scorer.

Evaluates candidate Wave 2 primitives strictly under an ISA simplicity/Pareto budget:
- `elem_ptr.{i64,i32,f32,f64,f32x4,f32x8}` (`mul %i, stride` + `ptradd.ptr %base, %off`)
- `min.{i64,i32}` / `max.{i64,i32}` (`lt`/`gt` + `select`)
- `umin.{i64,i32}` / `umax.{i64,i32}` (`ult`/`ugt` + `select`)
- `abs.{i64,i32}` (`sub 0, x` + `lt x, 0` + `select`)
- `neg.{i64,i32,f32,f64}` (`sub 0, x`)
- `not.bool` (`xor.bool %b, 1:bool`)
- `clamp.{i64,i32,f32,f64}` / `uclamp.{i64,i32}` (double-select or `max`+`min`)
- `global_id.i64` (consistent `.i64` type suffix on `global_id`)
- `inc.{i64,i32}` (control candidate to test Pareto rejection against ISA bloat)

Every transformation is 100% deterministic and reversible via `desugar_wave2_ops` back to
pinned `rigc @ f51bb95` SSA so equivalence can be verified directly against native oracles.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rigai.rig_source import validate_candidate_body

_ASSIGN_RE = re.compile(
    r"^(?P<indent>\s+)(?P<lhs>%[A-Za-z_][A-Za-z0-9_]*)\s*:\s*(?P<ty>[A-Za-z0-9_]+)\s*=\s*(?P<rhs>.+?)\s*$"
)
_VAL_RE = re.compile(r"%[A-Za-z_][A-Za-z0-9_]*")

STRIDE_TO_ELEM_TYPE: dict[int, str] = {
    4: "i32",   # or f32 when used by load.f32/store.f32
    8: "i64",   # or f64 when used by load.f64/store.f64
    16: "f32x4",
    32: "f32x8",
}

ELEM_TYPE_TO_STRIDE: dict[str, int] = {
    "i32": 4,
    "f32": 4,
    "i64": 8,
    "f64": 8,
    "ptr": 8,
    "f32x4": 16,
    "i32x4": 16,
    "f32x8": 32,
    "i32x8": 32,
}


@dataclass(frozen=True)
class Wave2PrimitiveMeta:
    name: str
    family: str
    lowering_desc: str
    x86_and_spirv_loc_est: int  # Estimated rigc.c + SPIR-V + test complexity cost
    complexity_weight: float    # Normalized ISA simplicity cost (1.0 = trivial, 3.0 = multi-op)


WAVE2_CANDIDATES: tuple[Wave2PrimitiveMeta, ...] = (
    Wave2PrimitiveMeta(
        name="elem_ptr",
        family="elem_ptr.{i32,f32,i64,f64,f32x4,f32x8}",
        lowering_desc="lea [base + idx*scale] / OpPtrAccessChain; eliminates mul+ptradd & 4<->8 stride bugs",
        x86_and_spirv_loc_est=55,
        complexity_weight=1.4,
    ),
    Wave2PrimitiveMeta(
        name="min_max",
        family="min/max/umin/umax.{i64,i32}",
        lowering_desc="cmp + cmov* on x86-64, GLSL SMin/SMax/UMin/UMax in SPIR-V",
        x86_and_spirv_loc_est=65,
        complexity_weight=1.5,
    ),
    Wave2PrimitiveMeta(
        name="abs",
        family="abs.{i64,i32}",
        lowering_desc="neg + cmovl (or cdq/cqo+xor+sub) on x86-64, GLSL SAbs in SPIR-V",
        x86_and_spirv_loc_est=35,
        complexity_weight=1.0,
    ),
    Wave2PrimitiveMeta(
        name="neg",
        family="neg.{i64,i32,f32,f64}",
        lowering_desc="neg r64/r32 (int), vxorps/d signbit (float); OpSNegate/OpFNegate in SPIR-V",
        x86_and_spirv_loc_est=40,
        complexity_weight=1.0,
    ),
    Wave2PrimitiveMeta(
        name="not_bool",
        family="not.bool",
        lowering_desc="xor r8, 1 on x86-64, OpLogicalNot in SPIR-V",
        x86_and_spirv_loc_est=20,
        complexity_weight=0.7,
    ),
    Wave2PrimitiveMeta(
        name="clamp",
        family="clamp/uclamp.{i64,i32,f32,f64}",
        lowering_desc="2x cmp+cmov (int), vmax+vmin (float); GLSL SClamp/UClamp/FClamp in SPIR-V",
        x86_and_spirv_loc_est=75,
        complexity_weight=1.8,
    ),
    Wave2PrimitiveMeta(
        name="global_id_typed",
        family="global_id.i64",
        lowering_desc="Uniform `.i64` op suffix alias for `global_id` eliminating special-case untyped syntax",
        x86_and_spirv_loc_est=12,
        complexity_weight=0.5,
    ),
    Wave2PrimitiveMeta(
        name="inc_dec",
        family="inc/dec.{i64,i32} [CONTROL]",
        lowering_desc="add/sub 1:T shorthand (control candidate to test Pareto rejection of ISA bloat)",
        x86_and_spirv_loc_est=35,
        complexity_weight=1.5,
    ),
)


def _count_val_uses(lines: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for ln in lines:
        am = _ASSIGN_RE.match(ln)
        rhs = am.group("rhs") if am else ln
        for v in _VAL_RE.findall(rhs):
            counts[v] = counts.get(v, 0) + 1
    return counts


def _infer_ptr_elem_type(lines: list[str], ptr_val: str, stride: int) -> str:
    """Infer element type (`f32` vs `i32`, `f64` vs `i64`) from uses of `ptr_val`."""
    for ln in lines:
        if ptr_val in ln:
            m = re.search(r"\b(?:load|store|loadu|storeu)\.(i32|f32|i64|f64|f32x4|i32x4|f32x8|i32x8)\b", ln)
            if m and ELEM_TYPE_TO_STRIDE.get(m.group(1)) == stride:
                return m.group(1)
    return STRIDE_TO_ELEM_TYPE.get(stride, "i64")


def sugar_wave2_ops(
    body: str,
    enabled: frozenset[str],
) -> tuple[str, dict[str, int]]:
    """Rewrite `f51bb95` Rig idioms into Wave-2 candidate ops, returning `(new_body, counts_by_op)`.

    Only rewrites idioms where intermediate SSA values are single-use (guaranteed semantics-preserving).
    """
    lines = body.strip("\n").splitlines()
    hits: dict[str, int] = {c.name: 0 for c in WAVE2_CANDIDATES}

    # --- Pass 1: Multi-instruction idioms (`clamp`, `abs`, `min_max`, `elem_ptr`) ---

    # 1a. `clamp` (float: max.T %x, %lo + min.T %t, %hi; int: 4-line lt+select+gt+select)
    if "clamp" in enabled:
        uses = _count_val_uses(lines)
        out: list[str] = []
        i = 0
        while i < len(lines):
            # 4-line int clamp:
            #   %c1: bool = (lt|ult).T %x, %lo
            #   %m1: T = select.T %c1, %lo, %x
            #   %c2: bool = (gt|ugt).T %m1, %hi
            #   %r: T = select.T %c2, %hi, %m1
            if i + 3 < len(lines):
                a0 = _ASSIGN_RE.match(lines[i])
                a1 = _ASSIGN_RE.match(lines[i + 1])
                a2 = _ASSIGN_RE.match(lines[i + 2])
                a3 = _ASSIGN_RE.match(lines[i + 3])
                if a0 and a1 and a2 and a3:
                    m0 = re.match(r"^(lt|ult)\.(i64|i32)\s+([^,]+),\s*(.+)$", a0.group("rhs"))
                    m1 = re.match(r"^select\.(i64|i32)\s+([^,]+),\s*([^,]+),\s*(.+)$", a1.group("rhs"))
                    m2 = re.match(r"^(gt|ugt)\.(i64|i32)\s+([^,]+),\s*(.+)$", a2.group("rhs"))
                    m3 = re.match(r"^select\.(i64|i32)\s+([^,]+),\s*([^,]+),\s*(.+)$", a3.group("rhs"))
                    if (
                        m0 and m1 and m2 and m3
                        and m0.group(2) == m1.group(1) == m2.group(2) == m3.group(1)
                        and ((m0.group(1) == "lt" and m2.group(1) == "gt") or (m0.group(1) == "ult" and m2.group(1) == "ugt"))
                        and m1.group(2).strip() == a0.group("lhs")
                        and m1.group(3).strip() == m0.group(4).strip()
                        and m1.group(4).strip() == m0.group(3).strip()
                        and m2.group(3).strip() == a1.group("lhs")
                        and m3.group(2).strip() == a2.group("lhs")
                        and m3.group(3).strip() == m2.group(4).strip()
                        and m3.group(4).strip() == a1.group("lhs")
                        and uses.get(a0.group("lhs"), 0) == 1
                        and uses.get(a1.group("lhs"), 0) == 2
                        and uses.get(a2.group("lhs"), 0) == 1
                    ):
                        cop = "uclamp" if m0.group(1) == "ult" else "clamp"
                        ty = m0.group(2)
                        out.append(f"  {a3.group('lhs')}: {ty} = {cop}.{ty} {m0.group(3).strip()}, {m0.group(4).strip()}, {m2.group(4).strip()}")
                        hits["clamp"] += 1
                        i += 4
                        continue
            # 2-line float clamp: max.T %x, %lo then min.T %t, %hi
            if i + 1 < len(lines):
                a0 = _ASSIGN_RE.match(lines[i])
                a1 = _ASSIGN_RE.match(lines[i + 1])
                if a0 and a1:
                    m0 = re.match(r"^max\.(f32|f64)\s+([^,]+),\s*(.+)$", a0.group("rhs"))
                    m1 = re.match(r"^min\.(f32|f64)\s+([^,]+),\s*(.+)$", a1.group("rhs"))
                    if m0 and m1 and m0.group(1) == m1.group(1) and m1.group(2).strip() == a0.group("lhs") and uses.get(a0.group("lhs"), 0) == 1:
                        ty = m0.group(1)
                        out.append(f"  {a1.group('lhs')}: {ty} = clamp.{ty} {m0.group(2).strip()}, {m0.group(3).strip()}, {m1.group(3).strip()}")
                        hits["clamp"] += 1
                        i += 2
                        continue
            out.append(lines[i])
            i += 1
        lines = out

    # 1b. `abs.{i64,i32}` (3-line: sub 0, x + lt x, 0 + select in either order of sub/lt)
    if "abs" in enabled:
        uses = _count_val_uses(lines)
        out = []
        i = 0
        while i < len(lines):
            if i + 2 < len(lines):
                a0 = _ASSIGN_RE.match(lines[i])
                a1 = _ASSIGN_RE.match(lines[i + 1])
                a2 = _ASSIGN_RE.match(lines[i + 2])
                if a0 and a1 and a2:
                    matched_abs = False
                    for (sub_a, lt_a) in ((a0, a1), (a1, a0)):
                        ms = re.match(r"^sub\.(i64|i32)\s+0:(i64|i32),\s*(%[A-Za-z_][A-Za-z0-9_]*)$", sub_a.group("rhs"))
                        ml = re.match(r"^lt\.(i64|i32)\s+(%[A-Za-z_][A-Za-z0-9_]*),\s*0:(i64|i32)$", lt_a.group("rhs"))
                        me = re.match(r"^select\.(i64|i32)\s+([^,]+),\s*([^,]+),\s*(.+)$", a2.group("rhs"))
                        if (
                            ms and ml and me
                            and ms.group(1) == ml.group(1) == me.group(1)
                            and ms.group(3) == ml.group(2)
                            and me.group(2).strip() == lt_a.group("lhs")
                            and me.group(3).strip() == sub_a.group("lhs")
                            and me.group(4).strip() == ms.group(3)
                            and uses.get(sub_a.group("lhs"), 0) == 1
                            and uses.get(lt_a.group("lhs"), 0) == 1
                        ):
                            ty = ms.group(1)
                            out.append(f"  {a2.group('lhs')}: {ty} = abs.{ty} {ms.group(3)}")
                            hits["abs"] += 1
                            matched_abs = True
                            break
                    if matched_abs:
                        i += 3
                        continue
            out.append(lines[i])
            i += 1
        lines = out

    # 1c. `min/max/umin/umax.{i64,i32}` (2-line: lt/le/gt/ge/ult/ule/ugt/uge + select)
    if "min_max" in enabled:
        uses = _count_val_uses(lines)
        out = []
        i = 0
        while i < len(lines):
            if i + 1 < len(lines):
                a0 = _ASSIGN_RE.match(lines[i])
                a1 = _ASSIGN_RE.match(lines[i + 1])
                if a0 and a1:
                    mc = re.match(r"^(lt|le|gt|ge|ult|ule|ugt|uge)\.(i64|i32)\s+([^,]+),\s*(.+)$", a0.group("rhs"))
                    ms = re.match(r"^select\.(i64|i32)\s+([^,]+),\s*([^,]+),\s*(.+)$", a1.group("rhs"))
                    if mc and ms and mc.group(2) == ms.group(1) and ms.group(2).strip() == a0.group("lhs") and uses.get(a0.group("lhs"), 0) == 1:
                        pred, ty = mc.group(1), mc.group(2)
                        ca, cb = mc.group(3).strip(), mc.group(4).strip()
                        sa, sb = ms.group(3).strip(), ms.group(4).strip()
                        op_out: str | None = None
                        if (sa, sb) == (ca, cb):
                            op_out = {"lt": "min", "le": "min", "gt": "max", "ge": "max", "ult": "umin", "ule": "umin", "ugt": "umax", "uge": "umax"}[pred]
                        elif (sa, sb) == (cb, ca):
                            op_out = {"lt": "max", "le": "max", "gt": "min", "ge": "min", "ult": "umax", "ule": "umax", "ugt": "umin", "uge": "umin"}[pred]
                        if op_out:
                            out.append(f"  {a1.group('lhs')}: {ty} = {op_out}.{ty} {ca}, {cb}")
                            hits["min_max"] += 1
                            i += 2
                            continue
            out.append(lines[i])
            i += 1
        lines = out

    # 1d. `elem_ptr.{i32,f32,i64,f64,f32x4,f32x8}` (`mul.i64 %i, {4,8,16,32}:i64` + 1+ `ptradd.ptr %base, %off`)
    if "elem_ptr" in enabled:
        uses = _count_val_uses(lines)
        # Find mul defs `%off: i64 = mul.i64 %idx, S:i64` used ONLY by `ptradd.ptr`!
        mul_defs: dict[str, tuple[int, str, int]] = {}
        for idx_l, ln in enumerate(lines):
            am = _ASSIGN_RE.match(ln)
            if am and am.group("ty") == "i64":
                mm = re.match(r"^mul\.i64\s+(%[A-Za-z_][A-Za-z0-9_]*),\s*(4|8|16|32):i64$", am.group("rhs"))
                if mm:
                    mul_defs[am.group("lhs")] = (idx_l, mm.group(1), int(mm.group(2)))
        # Check which mul_defs are used EXCLUSIVELY as the offset arg of `ptradd.ptr`
        ptradd_uses: dict[str, list[int]] = {k: [] for k in mul_defs}
        for idx_l, ln in enumerate(lines):
            am = _ASSIGN_RE.match(ln)
            if am:
                mp = re.match(r"^ptradd\.ptr\s+([^,]+),\s*(%[A-Za-z_][A-Za-z0-9_]*)$", am.group("rhs"))
                if mp and mp.group(2) in ptradd_uses:
                    ptradd_uses[mp.group(2)].append(idx_l)
        drop_mul_lines: set[int] = set()
        replace_ptradd: dict[int, str] = {}
        for off_v, (mul_idx, idx_v, stride) in mul_defs.items():
            p_lines = ptradd_uses[off_v]
            # Only fuse if ALL uses of `%off` are `ptradd.ptr` (so removing `mul` is dead-code clean!)
            if p_lines and len(p_lines) == uses.get(off_v, 0):
                # Only count as a net win when 1 mul feeds 1 ptradd (or 2+ ptradds if replacing all saves ops;
                # note: 1 mul + 1 ptradd -> 1 elem_ptr saves 1 op; 1 mul + k ptradds -> k elem_ptrs still saves 1 op!)
                drop_mul_lines.add(mul_idx)
                for pl in p_lines:
                    am = _ASSIGN_RE.match(lines[pl])
                    assert am is not None
                    mp = re.match(r"^ptradd\.ptr\s+([^,]+),\s*(%[A-Za-z_][A-Za-z0-9_]*)$", am.group("rhs"))
                    assert mp is not None
                    ety = _infer_ptr_elem_type(lines, am.group("lhs"), stride)
                    replace_ptradd[pl] = f"  {am.group('lhs')}: ptr = elem_ptr.{ety} {mp.group(1).strip()}, {idx_v}"
                    hits["elem_ptr"] += 1
        lines = [
            replace_ptradd.get(idx_l, ln)
            for idx_l, ln in enumerate(lines)
            if idx_l not in drop_mul_lines
        ]

    # --- Pass 2: Single-instruction idioms (`neg`, `not_bool`, `global_id_typed`, `inc_dec`) ---
    out2: list[str] = []
    for ln in lines:
        am = _ASSIGN_RE.match(ln)
        if not am:
            out2.append(ln)
            continue
        lhs, ty, rhs = am.group("lhs"), am.group("ty"), am.group("rhs")

        if "neg" in enabled:
            mn = re.match(r"^sub\.(i64|i32|f32|f64)\s+0(?:\.0)?:(i64|i32|f32|f64),\s*(%[A-Za-z_][A-Za-z0-9_]*)$", rhs)
            if mn and mn.group(1) == mn.group(2):
                out2.append(f"  {lhs}: {ty} = neg.{mn.group(1)} {mn.group(3)}")
                hits["neg"] += 1
                continue

        if "not_bool" in enabled:
            mb = re.match(r"^xor\.bool\s+(%[A-Za-z_][A-Za-z0-9_]*),\s*1:bool$", rhs)
            if mb:
                out2.append(f"  {lhs}: bool = not.bool {mb.group(1)}")
                hits["not_bool"] += 1
                continue

        if "global_id_typed" in enabled:
            mg = re.match(r"^global_id\s+(0|1|2):i64$", rhs)
            if mg:
                out2.append(f"  {lhs}: i64 = global_id.i64 {mg.group(1)}:i64")
                hits["global_id_typed"] += 1
                continue

        if "inc_dec" in enabled:
            mi = re.match(r"^(add|sub)\.(i64|i32)\s+(%[A-Za-z_][A-Za-z0-9_]*),\s*1:(i64|i32)$", rhs)
            if mi and mi.group(2) == mi.group(4):
                iop = "inc" if mi.group(1) == "add" else "dec"
                out2.append(f"  {lhs}: {ty} = {iop}.{mi.group(2)} {mi.group(3)}")
                hits["inc_dec"] += 1
                continue

        out2.append(ln)

    return "\n" + "\n".join(out2) + "\n", hits


def desugar_wave2_ops(body: str) -> str:
    """Losslessly lower ALL Wave-2 candidate ops back into pinned `rigc @ f51bb95` SSA."""
    lines = body.strip("\n").splitlines()
    used = set(_VAL_RE.findall(body))

    def _fresh() -> str:
        k = 1
        while f"%__w2_{k}" in used:
            k += 1
        n = f"%__w2_{k}"
        used.add(n)
        return n

    out: list[str] = []
    for ln in lines:
        am = _ASSIGN_RE.match(ln)
        if not am:
            out.append(ln)
            continue
        lhs, ty, rhs = am.group("lhs"), am.group("ty"), am.group("rhs")

        m_ep = re.match(r"^elem_ptr\.([A-Za-z0-9_]+)\s+([^,]+),\s*(.+)$", rhs)
        if m_ep and m_ep.group(1) in ELEM_TYPE_TO_STRIDE:
            stride = ELEM_TYPE_TO_STRIDE[m_ep.group(1)]
            vo = _fresh()
            out.append(f"  {vo}: i64 = mul.i64 {m_ep.group(3).strip()}, {stride}:i64")
            out.append(f"  {lhs}: ptr = ptradd.ptr {m_ep.group(2).strip()}, {vo}")
            continue

        m_cl = re.match(r"^(clamp|uclamp)\.(i64|i32|f32|f64)\s+([^,]+),\s*([^,]+),\s*(.+)$", rhs)
        if m_cl:
            cop, cty, x, lo, hi = m_cl.group(1), m_cl.group(2), m_cl.group(3).strip(), m_cl.group(4).strip(), m_cl.group(5).strip()
            if cty in ("f32", "f64"):
                vt = _fresh()
                out.append(f"  {vt}: {cty} = max.{cty} {x}, {lo}")
                out.append(f"  {lhs}: {cty} = min.{cty} {vt}, {hi}")
            else:
                lt_op = "ult" if cop == "uclamp" else "lt"
                gt_op = "ugt" if cop == "uclamp" else "gt"
                vc1, vm1, vc2 = _fresh(), _fresh(), _fresh()
                out.append(f"  {vc1}: bool = {lt_op}.{cty} {x}, {lo}")
                out.append(f"  {vm1}: {cty} = select.{cty} {vc1}, {lo}, {x}")
                out.append(f"  {vc2}: bool = {gt_op}.{cty} {vm1}, {hi}")
                out.append(f"  {lhs}: {cty} = select.{cty} {vc2}, {hi}, {vm1}")
            continue

        m_ab = re.match(r"^abs\.(i64|i32)\s+(.+)$", rhs)
        if m_ab:
            aty, x = m_ab.group(1), m_ab.group(2).strip()
            vn, vc = _fresh(), _fresh()
            out.append(f"  {vn}: {aty} = sub.{aty} 0:{aty}, {x}")
            out.append(f"  {vc}: bool = lt.{aty} {x}, 0:{aty}")
            out.append(f"  {lhs}: {aty} = select.{aty} {vc}, {vn}, {x}")
            continue

        m_mm = re.match(r"^(min|max|umin|umax)\.(i64|i32)\s+([^,]+),\s*(.+)$", rhs)
        if m_mm:
            mop, mty, a, b = m_mm.group(1), m_mm.group(2), m_mm.group(3).strip(), m_mm.group(4).strip()
            cmp_op = {"min": "lt", "max": "gt", "umin": "ult", "umax": "ugt"}[mop]
            vc = _fresh()
            out.append(f"  {vc}: bool = {cmp_op}.{mty} {a}, {b}")
            out.append(f"  {lhs}: {mty} = select.{mty} {vc}, {a}, {b}")
            continue

        m_ng = re.match(r"^neg\.(i64|i32|f32|f64)\s+(.+)$", rhs)
        if m_ng:
            nty, x = m_ng.group(1), m_ng.group(2).strip()
            z = f"0.0:{nty}" if nty in ("f32", "f64") else f"0:{nty}"
            out.append(f"  {lhs}: {ty} = sub.{nty} {z}, {x}")
            continue

        m_nb = re.match(r"^not\.bool\s+(.+)$", rhs)
        if m_nb:
            out.append(f"  {lhs}: bool = xor.bool {m_nb.group(1).strip()}, 1:bool")
            continue

        m_gi = re.match(r"^global_id\.i64\s+(.+)$", rhs)
        if m_gi:
            out.append(f"  {lhs}: i64 = global_id {m_gi.group(1).strip()}")
            continue

        m_id = re.match(r"^(inc|dec)\.(i64|i32)\s+(.+)$", rhs)
        if m_id:
            aop = "add" if m_id.group(1) == "inc" else "sub"
            ity = m_id.group(2)
            out.append(f"  {lhs}: {ty} = {aop}.{ity} {m_id.group(3).strip()}, 1:{ity}")
            continue

        out.append(ln)

    return validate_candidate_body("\n".join(out))
