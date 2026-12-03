"""Diverse family-disjoint `v7.1-Kernel` curriculum and RLVR task bank (CPU-only).

`v7-Kernel` had 12 rigid templates: the 7B worker memorised them in 80 steps (`val_loss`
0.20 -> 0.005), scalar packed Q4/Q8 unpacking and `meta: ptr` pointer chasing were thin, and
validation drew from the same templates as training. `v7.1-Kernel` changes three things:

1. 25 algorithmically distinct families in 6 weakness categories (`CATEGORIES`), each with
   several structural variants (15 to 80+ line bodies) and independent domain names
   (`quant_`, `pack_`, `vec_`, `mat_`, `meta_`, `norm_`, `scan_`, `cache_`, `tree_`, `gpu_`).
2. Every problem's contract is rendered in one of four phrasing styles (`PHRASING_STYLES`), and
   parameter names are drawn from alias pools, so no family has a single template wording.
3. The train/val split is by whole family (`VAL_FAMILIES`): validation measures whether a model
   can write an algorithm it never saw, not whether it remembers a template.

Zero leakage: every function name passes `guard_curriculum_fn_name`
(`FORBIDDEN_EVAL_NAMES_V4`, `riginfer_*`, engine kernel names), and every reference body is
compared structurally with the 18 RigInfer Stage-1/Stage-2 references and the Split-KV
attention kernel (`eval_structure_similarity`): an identical or near-identical opcode sequence
is rejected.

Every problem is verified with `rigc --stack-guard`, a multi-case native or `cpu_dispatch`
oracle (reference passes, stub fails), `spirv-val --target-env vulkan1.2` for kernels, and a
lossless `v4_wire` and `v4_wire_v2` round trip that is compiled and run again.
"""

from __future__ import annotations

import difflib
import hashlib
import math
import random
import re
import struct
import tempfile
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

from rigai.compiler import compile_rig, default_rigc_bin, run_sandboxed_binary
from rigai.kernel_curriculum import guard_curriculum_fn_name
from rigai.kernel_v71_cache import FAMILIES as _CACHE_FAMILIES
from rigai.kernel_v71_core import (
    CATEGORIES,
    CURRICULUM_TAG,
    PHRASING_STYLES,
    FamilyDef,
    KernelProblemSpecV71,
    body_line_count,
)
from rigai.kernel_v71_gpu import FAMILIES as _GPU_FAMILIES
from rigai.kernel_v71_quant import FAMILIES as _QUANT_FAMILIES
from rigai.kernel_v71_reduce import FAMILIES as _REDUCE_FAMILIES
from rigai.protocol import (
    AcceptanceSpec,
    BudgetSpec,
    RepairFeedback,
    ScopeSpec,
    SourceIdentity,
    WorkOrder,
    WorkerContext,
)
from rigai.repair_slice import extract_ssa_backward_slice, file_line_to_body_line, format_compact_repair_tail
from rigai.rig_source import RigSourceError, parse_functions
from rigai.rig_wire import rig_to_wire, wire_to_rig
from rigai.rig_wire_v2 import (
    SYSTEM_PROMPT_V4_WIRE_V2,
    WIRE_V2_FENCE,
    RigWireV2Error,
    rig_to_wire_v2,
    wire_v2_to_rig,
)
from rigai.riginfer_stage2 import validate_rig_spirv
from rigai.workers import build_worker_messages

WAVE2_RIGC = Path("/home/ransom/.t3/worktrees/rigc/coevolution-wave2-paret-97a4708a2e617d74/build/rigc")

ALL_FAMILIES: tuple[FamilyDef, ...] = (
    *_QUANT_FAMILIES,
    *_REDUCE_FAMILIES,
    *_CACHE_FAMILIES,
    *_GPU_FAMILIES,
)
FAMILY_MAP: dict[str, FamilyDef] = {f.family: f for f in ALL_FAMILIES}
TRAIN_FAMILIES: frozenset[str] = frozenset(f.family for f in ALL_FAMILIES if f.split == "train")
VAL_FAMILIES: frozenset[str] = frozenset(f.family for f in ALL_FAMILIES if f.split == "val")

# A reference whose opcode sequence is this close to an eval reference is treated as a leak.
EVAL_SIMILARITY_LIMIT = 0.80

PROMPT_VERSIONS: tuple[str, ...] = ("v3_compact", "v4_wire", "v4_wire_v2")


def resolve_rigc_bin(rigc_bin: Path | None = None) -> Path:
    """The Wave-2 `rigc` when it is built on this machine, else the repo default."""
    if rigc_bin is not None:
        return rigc_bin
    import os

    if os.environ.get("RIGC_BIN"):
        return Path(os.environ["RIGC_BIN"])
    return WAVE2_RIGC if WAVE2_RIGC.is_file() else default_rigc_bin()


# ---------------------------------------------------------------------------
# Generation and the family-disjoint split
# ---------------------------------------------------------------------------

# Style index for problem `idx` of a family (period 16). Every four consecutive problems use all
# four styles, and for families with 3, 4 or 5 variants (variant = idx % count) the first two
# problems of a variant never share a style; with 4 variants each variant sees all four.
_STYLE_ROTATION: tuple[int, ...] = (0, 1, 2, 3, 2, 3, 0, 1, 1, 0, 3, 2, 3, 2, 1, 0)


def phrasing_for(idx: int) -> str:
    """Contract style of problem `idx`: decoupled from the variant, which also cycles with `idx`."""
    return PHRASING_STYLES[_STYLE_ROTATION[idx % len(_STYLE_ROTATION)]]


def generate_v71_specs(
    *,
    seed: int = 20261203,
    per_family: int = 16,
    families: tuple[str, ...] | None = None,
) -> list[KernelProblemSpecV71]:
    """Generate `per_family` problems for each family (all families by default)."""
    specs: list[KernelProblemSpecV71] = []
    seen: set[str] = set()
    for fam in ALL_FAMILIES:
        if families is not None and fam.family not in families:
            continue
        # Each family has its own stream: adding a family never changes the others' problems.
        fam_seed = int.from_bytes(hashlib.sha256(f"{seed}:{fam.family}".encode()).digest()[:8], "little")
        rng = random.Random(fam_seed)
        for idx in range(per_family):
            spec = fam.gen(fam, rng, idx, phrasing_for(idx))
            guard_curriculum_fn_name(spec.fn_name)
            if spec.prob_id in seen:
                raise ValueError(f"Duplicate v7.1 problem id: {spec.prob_id}")
            seen.add(spec.prob_id)
            if spec.family != fam.family or spec.split != fam.split:
                raise ValueError(f"{spec.prob_id}: family/split does not match its FamilyDef")
            specs.append(spec)
    return specs


def split_specs(specs: list[KernelProblemSpecV71]) -> tuple[list[KernelProblemSpecV71], list[KernelProblemSpecV71]]:
    """Split by whole family. Raises if any family would land on both sides."""
    train = [s for s in specs if s.split == "train"]
    val = [s for s in specs if s.split == "val"]
    overlap = {s.family for s in train} & {s.family for s in val}
    if overlap:
        raise ValueError(f"Train/val family overlap: {sorted(overlap)}")
    bad = [s.prob_id for s in specs if s.split not in ("train", "val")]
    if bad:
        raise ValueError(f"Problems without a split: {bad[:5]}")
    return train, val


def family_summary(specs: list[KernelProblemSpecV71]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for fam in ALL_FAMILIES:
        mine = [s for s in specs if s.family == fam.family]
        if not mine:
            continue
        lines = [body_line_count(s.reference_body) for s in mine]
        out[fam.family] = {
            "category": fam.category,
            "split": fam.split,
            "problems": len(mine),
            "variants": sorted({s.variant for s in mine}),
            "phrasing_styles": dict(Counter(s.phrasing for s in mine)),
            "is_kernel": all(s.is_kernel for s in mine),
            "body_lines_min": min(lines),
            "body_lines_max": max(lines),
            "targets": list(fam.targets),
        }
    return out


# ---------------------------------------------------------------------------
# Structural anti-leak check against the RigInfer eval references
# ---------------------------------------------------------------------------

def _opcode_sequence(body: str, header: str) -> tuple[str, ...]:
    """Name-independent shape of a body: the opcode of every Rig-Wire line, block markers as `@`."""
    seq: list[str] = []
    for ln in rig_to_wire(body, header).splitlines():
        head = ln.split(None, 1)[0]
        seq.append("@" if head.startswith("@") else head)
    return tuple(seq)


@lru_cache(maxsize=1)
def _eval_reference_shapes() -> tuple[tuple[str, str, tuple[str, ...]], ...]:
    """(name, wire text, opcode sequence) of the 18 Stage-1/2 references and the Split-KV kernel."""
    from rigai.riginfer_backend import RIGINFER_K_GQA_ATTN_SPLITKV_DEF
    from rigai.riginfer_stage2 import RIGINFER_STAGE2_FIXTURE, RIGINFER_STAGE2_REFERENCE_BODIES
    from rigai.riginfer_suite import RIGINFER_FIXTURE, RIGINFER_REFERENCE_BODIES

    out: list[tuple[str, str, tuple[str, ...]]] = []
    for fixture, bodies in (
        (RIGINFER_FIXTURE, RIGINFER_REFERENCE_BODIES),
        (RIGINFER_STAGE2_FIXTURE, RIGINFER_STAGE2_REFERENCE_BODIES),
    ):
        fns = parse_functions(fixture.read_text(encoding="utf-8"))
        for name, body in bodies.items():
            hdr = fns[name].header
            out.append((name, rig_to_wire(body, hdr), _opcode_sequence(body, hdr)))
    hdr, rest = RIGINFER_K_GQA_ATTN_SPLITKV_DEF.split("{\n", 1)
    body = rest.rsplit("}", 1)[0]
    out.append(("k_gqa_attn_splitkv", rig_to_wire(body, hdr.strip()), _opcode_sequence(body, hdr.strip())))
    return tuple(out)


def eval_structure_similarity(body: str, header: str) -> tuple[float, str]:
    """Highest opcode-sequence similarity (0..1) to any eval reference, and that reference's name.

    1.0 means the body is the eval reference up to value and label names.
    """
    wire = rig_to_wire(body, header)
    seq = _opcode_sequence(body, header)
    best, best_name = 0.0, ""
    for name, ref_wire, ref_seq in _eval_reference_shapes():
        if wire == ref_wire:
            return 1.0, name
        ratio = difflib.SequenceMatcher(None, seq, ref_seq, autojunk=False).ratio()
        if ratio > best:
            best, best_name = ratio, name
    return round(best, 4), best_name


# ---------------------------------------------------------------------------
# Execution and verification
# ---------------------------------------------------------------------------

def run_v71_candidate(
    spec: KernelProblemSpecV71,
    body_text: str,
    *,
    rigc_bin: Path | None = None,
    compile_timeout_s: float = 15.0,
    run_timeout_s: float = 8.0,
) -> tuple[bool, str]:
    """Compile `body_text` into the problem's module and run its oracle driver.

    This is the executable reward of the RLVR bank: `(True, "ok")` only when every emitted
    record matches the expected values.
    """
    rb = resolve_rigc_bin(rigc_bin)
    with tempfile.TemporaryDirectory(prefix="v71_") as td:
        tdir = Path(td)
        (tdir / f"{spec.prob_id}.rig").write_text(spec.render_module(body_text), encoding="utf-8")
        drv_p = tdir / "_driver.rig"
        drv_p.write_text(spec.oracle_driver, encoding="utf-8")
        bp = tdir / "bin"
        comp = compile_rig(rb, drv_p, bp, stack_guard=True, timeout_s=compile_timeout_s)
        if not comp.ok:
            return False, f"compile_failed: {comp.stderr_raw.strip()[:400]}"
        rr = run_sandboxed_binary(bp, tdir, timeout_s=run_timeout_s)
        if not rr.ok:
            return False, f"run_failed rc={rr.returncode} timed_out={rr.timed_out} err={rr.stderr[:160]!r}"
        n = len(spec.expected_values)
        if len(rr.stdout) != n * 8:
            return False, f"byte_len_mismatch {len(rr.stdout)}!={n * 8}"
        raw = struct.unpack(f"<{n}q", rr.stdout)
        for i, (got_q, exp_v) in enumerate(zip(raw, spec.expected_values)):
            if spec.oracle_mode == "f32_vec":
                gf = struct.unpack("<f", struct.pack("<I", got_q & 0xFFFFFFFF))[0]
                ef = float(exp_v)
                if not math.isfinite(gf) or abs(gf - ef) > spec.tol:
                    return False, f"f32_mismatch[{i}] got={gf} exp={ef}"
            elif int(got_q) != int(exp_v):
                return False, f"i64_mismatch[{i}] got={got_q} exp={exp_v}"
        return True, "ok"


def verify_v71_problem_spec(
    spec: KernelProblemSpecV71,
    *,
    rigc_bin: Path | None = None,
    verify_stub_fails: bool = True,
) -> dict[str, Any]:
    """Verify one problem end to end. Returns `{"ok": bool, ...}` with the reason on failure."""
    rb = resolve_rigc_bin(rigc_bin)
    base = {"prob_id": spec.prob_id, "family": spec.family, "variant": spec.variant}

    def _fail(why: str) -> dict[str, Any]:
        return {"ok": False, **base, "error": why}

    try:
        guard_curriculum_fn_name(spec.fn_name)
    except ValueError as exc:
        return _fail(f"eval_guard: {exc}")
    if spec.family not in FAMILY_MAP or FAMILY_MAP[spec.family].split != spec.split:
        return _fail("family/split mismatch")
    if spec.phrasing not in PHRASING_STYLES:
        return _fail(f"unknown phrasing style {spec.phrasing!r}")
    if not spec.expected_values:
        return _fail("oracle emits no records")

    header = spec.header_text()
    sim, sim_name = eval_structure_similarity(spec.reference_body, header)
    if sim >= EVAL_SIMILARITY_LIMIT:
        return _fail(f"eval_structure_leak: {sim} vs {sim_name}")

    spv_ok: bool | None = None
    if spec.is_kernel:
        spv = validate_rig_spirv(spec.render_module(spec.reference_body), rigc_bin=rb, stem=spec.prob_id)
        if not spv.compile_ok:
            return _fail(f"spirv_compile_failed: {spv.error}")
        if not spv.spirv_val_available:
            return _fail("spirv-val is not on PATH")
        if not spv.spirv_val_ok:
            return _fail(f"spirv_val_failed: {spv.error}")
        spv_ok = True

    try:
        wire_v1 = rig_to_wire(spec.reference_body, header)
        rt_v1 = wire_to_rig(wire_v1, header)
        wire_v2 = rig_to_wire_v2(spec.reference_body, header)
        rt_v2 = wire_v2_to_rig(wire_v2, header)
        if rig_to_wire_v2(rt_v2, header) != wire_v2:
            return _fail("wire_v2 round trip is not idempotent")
    except RigSourceError as exc:
        return _fail(f"wire_codec_failed: {exc}")

    ok, msg = run_v71_candidate(spec, spec.reference_body, rigc_bin=rb)
    if not ok:
        return _fail(f"ref_failed: {msg}")
    ok, msg = run_v71_candidate(spec, rt_v2, rigc_bin=rb)
    if not ok:
        return _fail(f"wire_v2_roundtrip_failed: {msg}")
    if rt_v1 != rt_v2:
        ok, msg = run_v71_candidate(spec, rt_v1, rigc_bin=rb)
        if not ok:
            return _fail(f"wire_v1_roundtrip_failed: {msg}")

    if verify_stub_fails:
        ok, msg = run_v71_candidate(spec, spec.stub_body, rigc_bin=rb)
        if ok:
            return _fail("stub_unexpectedly_passed_oracle")

    return {
        "ok": True,
        **base,
        "category": spec.category,
        "split": spec.split,
        "phrasing": spec.phrasing,
        "spirv_val_ok": spv_ok,
        "roundtrip_v1_ok": True,
        "roundtrip_v2_ok": True,
        "eval_similarity": sim,
        "eval_similarity_ref": sim_name,
        "body_lines": body_line_count(spec.reference_body),
        "records": len(spec.expected_values),
    }


# ---------------------------------------------------------------------------
# Oracle strength: single-operator mutants of the reference must fail
# ---------------------------------------------------------------------------

_MUTATIONS: tuple[tuple[str, str], ...] = (
    ("add.f32", "sub.f32"), ("sub.f32", "add.f32"), ("mul.f32", "add.f32"),
    ("max.f32", "min.f32"), ("min.f32", "max.f32"),
    ("lt.i64", "le.i64"), ("le.i64", "lt.i64"), ("ge.i64", "gt.i64"),
    ("gt.", "ge."), ("ge.f32", "gt.f32"), ("lt.f32", "le.f32"),
    ("sub.i64", "add.i64"), ("shl.i64", "shr.i64"), ("15:i64", "7:i64"), ("1:i64\n", "2:i64\n"),
    ("and.bool", "or.bool"), ("or.bool", "and.bool"),
    ("sg_add.f32", "sg_max.f32"), ("sg_max.f32", "sg_min.f32"),
)


def mutation_audit_spec(spec: KernelProblemSpecV71, *, rigc_bin: Path | None = None) -> dict[str, Any]:
    """Mutate every occurrence of every operator in `_MUTATIONS`, one at a time, and run the oracle.

    A mutant that still passes is either equivalent to the reference (flipping the sign of a sum
    whose square is the only thing used) or a hole in the oracle. The kill rate is the share of
    mutants the oracle rejects: it bounds how often the RLVR reward can be earned by a wrong body.
    """
    rb = resolve_rigc_bin(rigc_bin)
    body = spec.reference_body
    mutants = killed = 0
    survivors: list[str] = []
    for old, new in _MUTATIONS:
        start = 0
        while True:
            i = body.find(old, start)
            if i < 0:
                break
            start = i + len(old)
            mutants += 1
            ok, _why = run_v71_candidate(spec, body[:i] + new + body[i + len(old):], rigc_bin=rb)
            if ok:
                line = body[:i].count("\n")
                survivors.append(f"{old.strip()} -> {new.strip()} @ {body.splitlines()[line].strip()}")
            else:
                killed += 1
    return {"prob_id": spec.prob_id, "family": spec.family, "mutants": mutants, "killed": killed, "survivors": survivors}


def summarize_mutation_audit(results: list[dict[str, Any]]) -> dict[str, Any]:
    by_family: dict[str, list[int]] = {}
    for r in results:
        row = by_family.setdefault(r["family"], [0, 0])
        row[0] += r["killed"]
        row[1] += r["mutants"]
    mutants = sum(r["mutants"] for r in results)
    killed = sum(r["killed"] for r in results)
    return {
        "problems": len(results),
        "mutants": mutants,
        "killed": killed,
        "kill_rate": round(killed / mutants, 4) if mutants else None,
        "by_family": {f: {"killed": k, "mutants": m, "kill_rate": round(k / m, 4) if m else None} for f, (k, m) in by_family.items()},
    }


# ---------------------------------------------------------------------------
# SFT records: `v3_compact`, `v4_wire`, `v4_wire_v2` (+ real-diagnostic repair pairs)
# ---------------------------------------------------------------------------

def _work_order(spec: KernelProblemSpecV71, *, repair: bool) -> WorkOrder:
    return WorkOrder(
        order_id=f"{spec.prob_id}_repair" if repair else spec.prob_id,
        source=SourceIdentity("dev", "7af3215", f"{spec.prob_id}.rig", spec.fn_name, "0" * 64),
        scope=ScopeSpec(
            spec.fn_name,
            tuple(t for _, t in spec.params),
            spec.ret,
            spec.effects,
            is_kernel=spec.is_kernel,
        ),
        contract=spec.contract,
        acceptance=AcceptanceSpec(spec.prob_id, spec.acceptance_desc),
        budget=BudgetSpec(2 if repair else 1, 30.0),
    )


def _answer(spec: KernelProblemSpecV71, prompt_version: str) -> str:
    header = spec.header_text()
    if prompt_version == "v4_wire_v2":
        return f"```{WIRE_V2_FENCE}\n{rig_to_wire_v2(spec.reference_body, header)}\n```"
    if prompt_version == "v4_wire":
        return f"```rigwire\n{rig_to_wire(spec.reference_body, header)}\n```"
    return f"```rig\n{spec.reference_body.strip()}\n```"


def build_v71_messages(
    spec: KernelProblemSpecV71,
    *,
    prompt_version: str,
    feedback: RepairFeedback | None = None,
    failed_wire_v2: str | None = None,
) -> list[dict[str, str]]:
    """Worker prompt for `spec` in one of `PROMPT_VERSIONS` (without the assistant answer)."""
    if prompt_version not in PROMPT_VERSIONS:
        raise ValueError(f"Unknown prompt version: {prompt_version}")
    ctx = WorkerContext(
        work_order=_work_order(spec, repair=feedback is not None),
        target_header=spec.header_text(),
        current_function_source=spec.render_module(spec.stub_body).strip(),
        helper_signatures=(),
        neighbor_sources=(),
        attempt=2 if feedback is not None else 1,
        feedback=feedback if prompt_version != "v4_wire_v2" else None,
    )
    if prompt_version != "v4_wire_v2":
        return build_worker_messages(ctx, prompt_version=prompt_version)  # type: ignore[arg-type]

    msgs = build_worker_messages(ctx, prompt_version="v4_wire")
    msgs[0] = {"role": "system", "content": SYSTEM_PROMPT_V4_WIRE_V2}
    if feedback is not None:
        # Same compact tail as the other formats, with the failed attempt shown as Rig-Wire v2.
        import dataclasses

        tail = format_compact_repair_tail(
            dataclasses.replace(feedback, failed_body=None),
            wire_mode=False,
            target_header=spec.header_text(),
        ).rstrip("\n")
        tail_lines = tail.split("\n")[:-1]  # drop the "return ... ```rig block" line
        attempt = failed_wire_v2
        if attempt is None and feedback.failed_body:
            try:
                attempt = rig_to_wire_v2(feedback.failed_body, spec.header_text())
            except RigSourceError:
                attempt = None
        if attempt:
            tail_lines.append(f"Previous attempt body:\n```{WIRE_V2_FENCE}\n{attempt.strip()}\n```")
        tail_lines.append(
            f"Fix the error above and return ONLY the corrected replacement body in a ```{WIRE_V2_FENCE} block."
        )
        msgs[1] = {"role": "user", "content": msgs[1]["content"] + "\n".join(tail_lines)}
    return msgs


_ASSIGN_LINE_RE = re.compile(r"^  (%[A-Za-z_][A-Za-z0-9_]*): ([a-z0-9]+) = (.+)$")


def _rig_bug_options(body: str) -> list[tuple[str, str]]:
    """Every `(bug_kind, buggy_body)` that applies to `body`.

    Each kind is one the Stage-2 failure taxonomy actually recorded.
    """
    lines = body.split("\n")
    options: list[tuple[str, str]] = []

    # 1. `unknown_type f16`: there is no scalar f16, halves are read with load16.f32.
    if ": f32 = load16.f32 " in body:
        options.append(("f16_scalar_type", body.replace(": f32 = load16.f32 ", ": f16 = load.f16 ", 1)))
    if ": f32x4 = load16.f32x4 " in body:
        options.append(("f16_vector_type", body.replace(": f32x4 = load16.f32x4 ", ": f16x4 = load16.f16x4 ", 1)))

    # 2. `type_mismatch` ... `hint: convert with zext.i64 / sitofp`: a dropped cast.
    for cast, kind in (("zext.i64", "dropped_zext"), ("sitofp.f32", "dropped_sitofp"), ("sext.i64", "dropped_sext")):
        for i, ln in enumerate(lines):
            m = _ASSIGN_LINE_RE.match(ln)
            if m and m.group(3).startswith(cast + " %"):
                dst, src = m.group(1), m.group(3).split()[1]
                rest = "\n".join(lines[i + 1:])
                rest = re.sub(re.escape(dst) + r"(?![A-Za-z0-9_])", src, rest)
                options.append((kind, "\n".join(lines[:i] + [rest])))
                break

    # 3. `redefined_value`: the second of two definitions reuses the first name.
    defs = [(i, _ASSIGN_LINE_RE.match(ln)) for i, ln in enumerate(lines)]
    defs = [(i, m) for i, m in defs if m]
    for k in range(len(defs) - 1):
        (i0, m0), (i1, m1) = defs[k], defs[k + 1]
        if i1 == i0 + 1 and m0.group(2) == m1.group(2):
            old, new = m1.group(1), m0.group(1)
            rest = "\n".join(lines[i1:])
            rest = re.sub(re.escape(old) + r"(?![A-Za-z0-9_])", new, rest)
            options.append(("redefined_value", "\n".join(lines[:i1] + [rest])))
            break

    # 4. `syntax: no trailing comma after the last operand`.
    for i, ln in enumerate(lines):
        if ln.startswith("  ") and ", " in ln and not ln.rstrip().endswith(")") and " = " in ln:
            options.append(("trailing_comma", "\n".join(lines[:i] + [ln.rstrip() + ","] + lines[i + 1:])))
            break

    # 5. `missing_terminator`: a block falls through into the next label.
    for i in range(1, len(lines) - 1):
        if re.match(r"^  br [A-Za-z_]", lines[i]) and "," not in lines[i] and not lines[i + 1].startswith(" "):
            options.append(("missing_terminator", "\n".join(lines[:i] + lines[i + 1:])))
            break

    # 6. Two-operand load: `load.i64 %meta, 8:i64` instead of ptradd + load.
    for i in range(len(lines) - 1):
        m0 = re.match(r"^  (%\w+): ptr = ptradd\.ptr (%\w+), (\d+:i64)$", lines[i])
        m1 = _ASSIGN_LINE_RE.match(lines[i + 1])
        if m0 and m1 and m1.group(3) == f"load.{m1.group(2)} {m0.group(1)}":
            merged = f"  {m1.group(1)}: {m1.group(2)} = load.{m1.group(2)} {m0.group(2)}, {m0.group(3)}"
            options.append(("two_operand_load", "\n".join(lines[:i] + [merged] + lines[i + 2:])))
            break

    # 7. Subgroup / LDS hallucinations.
    if re.search(r"= sg_id$", body, re.MULTILINE):
        options.append(("sg_id_operand", re.sub(r"= sg_id$", "= sg_id 0:i32", body, count=1, flags=re.MULTILINE)))
    if re.search(r": i32 = sg_lane$", body, re.MULTILINE):
        options.append(("sg_lane_i64", re.sub(r": i32 = sg_lane$", ": i64 = sg_lane", body, count=1, flags=re.MULTILINE)))
    if "= lds_load.f32 " in body:
        options.append(("group_shared_op", body.replace("= lds_load.f32 ", "= group_shared.f32 ", 1)))

    return [(k, b) for k, b in options if b != body]


def _inject_wire_v2_bug(wire: str, pick: int) -> tuple[str, str] | None:
    """Inject one Rig-Wire v2 format mistake (the habits of the implicit-slot format)."""
    lines = wire.split("\n")
    val_idx = [i for i, ln in enumerate(lines) if re.match(r"^v\d+ = ", ln)]
    options: list[tuple[str, str]] = []
    if len(val_idx) >= 3:
        i = val_idx[len(val_idx) // 2]
        prev = lines[val_idx[len(val_idx) // 2 - 1]].split(" = ", 1)[0]
        options.append(("duplicate_lhs", "\n".join(lines[:i] + [prev + " = " + lines[i].split(" = ", 1)[1]] + lines[i + 1:])))
        j = val_idx[len(val_idx) // 3]
        options.append(("missing_lhs", "\n".join(lines[:j] + [lines[j].split(" = ", 1)[1]] + lines[j + 1:])))
    for i, ln in enumerate(lines):
        if re.match(r"^@\d+ v\d+:", ln):
            options.append(("unbound_block_param", "\n".join(lines[:i] + [re.sub(r"v\d+:", "", ln)] + lines[i + 1:])))
            break
    for i, ln in enumerate(lines):
        if ln.startswith(("store.", "store16.", "lds_store.")):
            options.append(("void_with_lhs", "\n".join(lines[:i] + [f"v{900 + i} = {ln}"] + lines[i + 1:])))
            break
    if not options:
        return None
    return options[pick % len(options)]


def _compile_feedback(spec: KernelProblemSpecV71, buggy: str, rigc_bin: Path) -> RepairFeedback | None:
    """Compile `buggy` in the problem's module and turn the real `rigc` diagnostic into feedback."""
    with tempfile.TemporaryDirectory(prefix="v71_rep_") as td:
        p = Path(td) / f"{spec.prob_id}.rig"
        mod_txt = spec.render_module(buggy)
        if spec.is_kernel and "std/math.rig" not in spec.imports:
            # The CPU copy of a kernel lowers exp/log/sin to std/math.rig calls.
            mod_txt = 'import "std/math.rig"\n\n' + mod_txt
        mod_txt += "\nfn main() -> i64 {\nentry:\n  ret 0:i64\n}\n"
        p.write_text(mod_txt, encoding="utf-8")
        comp = compile_rig(rigc_bin, p, Path(td) / "b", stack_guard=True, timeout_s=10.0)
        if comp.ok or not comp.diagnostic:
            return None
        diag = comp.diagnostic
        if diag.get("err") == "no_main":
            return None
        body_line = file_line_to_body_line(mod_txt, spec.fn_name, diag.get("line"))
        if body_line is None:
            return None
        return RepairFeedback(
            kind="compile_error",
            summary=str(diag.get("err", "compile_error")),
            diagnostic={k: v for k, v in diag.items() if k not in ("file", "span")},
            failed_body=buggy.strip("\n"),
            error_slice=extract_ssa_backward_slice(buggy, body_line),
        )


def _stable_pick(prob_id: str, salt: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{salt}:{prob_id}".encode()).digest()[:4], "little")


def build_v71_sft_records(
    spec: KernelProblemSpecV71,
    *,
    prompt_version: str,
    rigc_bin: Path | None = None,
    include_repair: bool = True,
) -> list[dict[str, Any]]:
    """Primary SFT record plus, when a real diagnostic can be produced, one repair record."""
    rb = resolve_rigc_bin(rigc_bin)
    meta = {
        "curriculum": CURRICULUM_TAG,
        "family": spec.family,
        "category": spec.category,
        "split": spec.split,
        "archetype": spec.archetype,
        "phrasing": spec.phrasing,
        "fn_name": spec.fn_name,
        "prompt_version": prompt_version,
    }
    answer = {"role": "assistant", "content": _answer(spec, prompt_version)}
    out = [{**meta, "subkind": "kernel_fresh", "messages": build_v71_messages(spec, prompt_version=prompt_version) + [answer]}]
    if not include_repair:
        return out

    found = _repair_feedback(spec, prompt_version, rb)
    if found is None:
        return out
    bug_kind, fb, failed_wire = found
    msgs = build_v71_messages(spec, prompt_version=prompt_version, feedback=fb, failed_wire_v2=failed_wire)
    out.append({**meta, "subkind": "kernel_compile_repair", "bug_kind": bug_kind, "messages": msgs + [answer]})
    return out


def _repair_feedback(
    spec: KernelProblemSpecV71,
    prompt_version: str,
    rb: Path,
) -> tuple[str, RepairFeedback, str | None] | None:
    """A failed attempt as the worker would have produced it in `prompt_version`, with its real feedback.

    The attempt goes through the same path a live attempt takes: for the wire formats it is
    encoded, decoded again and only then compiled, so the diagnostic and the SSA slice use the
    names the worker would see. A bug that cannot be expressed in the format (a trailing comma in
    Rig-Wire, a redefinition in Rig-Wire v1) is skipped.
    """
    pick = _stable_pick(spec.prob_id, "repair")
    header = spec.header_text()
    if prompt_version == "v4_wire_v2" and pick % 2 == 0:
        # A format-level mistake, caught by the codec before `rigc` runs.
        inj = _inject_wire_v2_bug(rig_to_wire_v2(spec.reference_body, header), pick // 2)
        if inj is not None:
            try:
                wire_v2_to_rig(inj[1], header)
            except RigWireV2Error as exc:
                return inj[0], RepairFeedback(kind="scope_error", summary=str(exc)), inj[1]

    options = _rig_bug_options(spec.reference_body)
    for k in range(len(options)):
        kind, buggy = options[(pick // 2 + k) % len(options)]
        if prompt_version == "v3_compact":
            fb = _compile_feedback(spec, buggy, rb)
            if fb is not None:
                return kind, fb, None
        elif prompt_version == "v4_wire":
            try:
                decoded = wire_to_rig(rig_to_wire(buggy, header), header)
            except RigSourceError:
                continue
            fb = _compile_feedback(spec, decoded, rb)
            if fb is not None:
                return kind, fb, None
        else:
            try:
                wire = rig_to_wire_v2(buggy, header)
            except RigSourceError:
                continue
            try:
                decoded = wire_v2_to_rig(wire, header)
            except RigWireV2Error as exc:
                return kind, RepairFeedback(kind="scope_error", summary=str(exc)), wire
            fb = _compile_feedback(spec, decoded, rb)
            if fb is not None:
                return kind, fb, wire
    return None


__all__ = [
    "ALL_FAMILIES",
    "CATEGORIES",
    "EVAL_SIMILARITY_LIMIT",
    "FAMILY_MAP",
    "KernelProblemSpecV71",
    "PHRASING_STYLES",
    "PROMPT_VERSIONS",
    "SYSTEM_PROMPT_V4_WIRE_V2",
    "TRAIN_FAMILIES",
    "VAL_FAMILIES",
    "WIRE_V2_FENCE",
    "build_v71_messages",
    "build_v71_sft_records",
    "eval_structure_similarity",
    "family_summary",
    "generate_v71_specs",
    "mutation_audit_spec",
    "phrasing_for",
    "resolve_rigc_bin",
    "run_v71_candidate",
    "split_specs",
    "summarize_mutation_audit",
    "verify_v71_problem_spec",
]
