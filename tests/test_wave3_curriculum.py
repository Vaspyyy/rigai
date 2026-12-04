"""Wave-3 ISA curriculum & rich-crash-repair SFT builder, verified on the real Wave-3 `rigc` (CPU only)."""

from __future__ import annotations

import json
import re
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from rigai.constrained_decode import RigConstrainedDecoder, VocabConstraintIndex
from rigai.eval_guard import FORBIDDEN_EVAL_NAMES_V3, FORBIDDEN_EVAL_NAMES_V4
from rigai.rig_source import parse_functions
from rigai.rig_wire import parse_fn_header_sig, rig_to_wire, wire_to_rig
from rigai.riginfer_backend import Qwen2BPETokenizer
from rigai.riginfer_suite import RIGINFER_FIXTURE, RIGINFER_REFERENCE_BODIES
from rigai.ssa_patch import apply_localized_patch
from rigai.v73_trajectory_dataset import _all_val_families, make_rigc_evaluator
from rigai.wave3_curriculum import (
    SYSTEM_PROMPT_V3_WAVE3,
    WAVE3_FAMILIES,
    WAVE3_OPS,
    assert_wave3_leak_free,
    build_rich_crash_repair_rows,
    build_wave3_sft_dataset,
    generate_wave3_specs,
    lower_wave3_to_wave2,
    resolve_wave3_rigc,
    similarity_header,
)
from rigai.workers import _SYSTEM_PROMPT_V3_COMPACT

RIGC = resolve_wave3_rigc()
SPIRV_VAL = shutil.which("spirv-val")
TOKENIZER = Path("/home/ransom/.t3/projects/rigai/checkpoints/rai3_1.5b_v6_rlvr/merged_hf/tokenizer.json")
WORKERS = 2

needs_rigc = pytest.mark.skipif(not (RIGC.is_file() and SPIRV_VAL), reason="Wave-3 rigc or spirv-val missing")
needs_tok = pytest.mark.skipif(not TOKENIZER.is_file(), reason="32k tokenizer missing")


@pytest.fixture(scope="module")
def recs() -> list[dict]:
    return generate_wave3_specs()


@pytest.fixture(scope="module")
def ev():
    return make_rigc_evaluator(RIGC, spirv_val_bin=SPIRV_VAL, measure_perf=False)


@pytest.fixture(scope="module")
def tok() -> Qwen2BPETokenizer:
    return Qwen2BPETokenizer(TOKENIZER)


def _one_per_family(recs: list[dict], k: int = 1) -> list[dict]:
    seen: Counter = Counter()
    out = []
    for r in recs:
        if seen[r["family"]] < k:
            seen[r["family"]] += 1
            out.append(r)
    return out


# ---------------------------------------------------------------------------
# Prompt, generator, lowering, wire codec
# ---------------------------------------------------------------------------


def test_system_prompt_is_compact_superset_with_all_wave3_ops() -> None:
    base, rest = _SYSTEM_PROMPT_V3_COMPACT.split("\n\nOUTPUT:", 1)
    assert SYSTEM_PROMPT_V3_WAVE3.startswith(base + "\n")
    assert SYSTEM_PROMPT_V3_WAVE3.endswith("\n\nOUTPUT:" + rest)
    added = SYSTEM_PROMPT_V3_WAVE3[len(base) : -len("\n\nOUTPUT:" + rest)]
    assert added.count("\n- ") == 2  # one Wave-2 bullet, one Wave-3 bullet
    for frag in ("elem_ptr.T", "min/max/abs/clamp", "hsum.f32x8/f32x4` (f32)", "hsum.i32x8/i32x4` (i32)",
                 "unpack_u4.i32x8", "unpack_u4_lo/hi.i32x4` (i32 arg)", "load_u8x8.i32x8", "load16/store16.f32x8"):
        assert frag in added, frag


@needs_tok
def test_system_prompt_extra_tokens_within_budget(tok: Qwen2BPETokenizer) -> None:
    extra = len(tok.encode(SYSTEM_PROMPT_V3_WAVE3)) - len(tok.encode(_SYSTEM_PROMPT_V3_COMPACT))
    assert 0 < extra <= 120, extra


def test_generate_specs_shape_determinism_and_line_reduction(recs: list[dict]) -> None:
    assert len(recs) == 8 * 12
    assert Counter(r["family"] for r in recs) == {f: 12 for f in WAVE3_FAMILIES}
    assert len({r["prob_id"] for r in recs}) == len(recs)
    keys = ("prob_id", "fn_name", "params", "ret", "effects", "contract", "stub_body", "baseline_body",
            "reference_body", "is_optimization_pair", "is_kernel", "split", "family", "oracle_driver_rig", "oracle_payload")
    used_ops: set[str] = set()
    for r in recs:
        assert all(k in r for k in keys)
        assert r["split"] == "train" and r["is_optimization_pair"] is True
        assert r["is_kernel"] == (r["family"] == "w3_gpu_u4_hsum_kernel")
        assert r["oracle_payload"]["driver"] == r["oracle_driver_rig"]
        assert f'import "{r["prob_id"]}.rig"' in r["oracle_driver_rig"]
        assert r["eval_similarity_max"] < 0.80
        assert r["body_lines"] < r["baseline_lines"], r["prob_id"]  # Wave-3 strictly shorter
        assert r["wave3_ops"], r["prob_id"]
        assert not any(op in r["baseline_body"] for op in WAVE3_OPS), r["prob_id"]
        used_ops.update(r["wave3_ops"])
    assert used_ops == set(WAVE3_OPS)
    again = generate_wave3_specs(per_family=2)
    assert [r["reference_body"] for r in again] == [r["reference_body"] for r in recs if int(r["prob_id"].rsplit("_", 1)[1]) < 2]
    assert [r["oracle_driver_rig"] for r in again] == [r["oracle_driver_rig"] for r in recs if int(r["prob_id"].rsplit("_", 1)[1]) < 2]


def test_lowering_keeps_non_wave3_lines_and_names_unique() -> None:
    body = "entry:\n  %v: f32x8 = load16.f32x8 %p\n  %s: f32 = hsum.f32x8 %v\n  store16.f32x8 %p, %v\n  ret %s"
    low = lower_wave3_to_wave2(body)
    assert low.splitlines()[0] == "entry:" and low.splitlines()[-1] == "  ret %s"
    assert not any(op in low for op in WAVE3_OPS)
    defs = re.findall(r"^\s+(%\w+):", low, re.M)
    assert len(defs) == len(set(defs)) and "%s" in defs and "%v" in defs


def test_wire_codec_is_lossless_and_compact_on_wave3_refs(recs: list[dict]) -> None:
    for r in _one_per_family(recs, 3):
        hdr = similarity_header(r)
        for body in (r["reference_body"], r["baseline_body"]):
            wire = rig_to_wire(body, hdr)
            assert not re.search(r"^hsum\.\S+:", wire, re.M)  # result type inferred, no explicit tag
            back = wire_to_rig(wire, hdr)
            assert rig_to_wire(back, hdr) == wire
    assert rig_to_wire("entry:\n  %s: i32 = hsum.i32x4 %v\n  ret %s", "fn f(%v: i32x4) -> i32") == "hsum.i32x4 v0\nret v1"


# ---------------------------------------------------------------------------
# Hard zero-leakage refusals
# ---------------------------------------------------------------------------


def _blocked(rec: dict) -> None:
    with pytest.raises(ValueError, match="EVAL LEAKAGE BLOCKED"):
        assert_wave3_leak_free(rec)


def test_leak_guard_refuses_split_and_names(recs: list[dict]) -> None:
    good = dict(recs[0])
    assert assert_wave3_leak_free(good) < 0.80
    _blocked({**good, "split": "val"})
    _blocked({**good, "split": ""})
    _blocked({**good, "fn_name": "riginfer_w3_dot"})
    _blocked({**good, "fn_name": "RigInfer_W3_Dot"})
    _blocked({**good, "eval_contaminated_do_not_train": True})
    v3 = sorted(n for n in FORBIDDEN_EVAL_NAMES_V3 if "riginfer" not in n)
    v4 = sorted(n for n in FORBIDDEN_EVAL_NAMES_V4 - FORBIDDEN_EVAL_NAMES_V3 if "riginfer" not in n)
    assert v3 and v4
    _blocked({**good, "fn_name": v3[0]})
    _blocked({**good, "fn_name": v4[0].upper()})
    for fam in ("opt_avx2_dot_vec8", "opt_avx2_axpby_vec8"):
        _blocked({**good, "family": fam})
    _blocked({**good, "fn_name": "opt_vec8_axpby_3"})
    _blocked({**good, "baseline_body": ""})


def test_leak_guard_refuses_all_seven_val_families(recs: list[dict]) -> None:
    vals = sorted(_all_val_families())
    assert len(vals) == 7
    for vf in vals:
        _blocked({**recs[0], "family": vf})
        _blocked({**recs[0], "fn_name": f"{vf}_w3_0"})


def test_leak_guard_refuses_eval_structure_on_baseline_and_reference(recs: list[dict]) -> None:
    name, body = next(iter(RIGINFER_REFERENCE_BODIES.items()))
    sig = parse_fn_header_sig(parse_functions(RIGINFER_FIXTURE.read_text(encoding="utf-8"))[name].header)
    stub = {"f32": "entry:\n  ret 0.0:f32", "i64": "entry:\n  ret 0:i64", "void": "entry:\n  ret"}[sig.ret_type]
    rec = {**recs[0], "fn_name": "w3_fresh_copy_0", "prob_id": "w3_fresh_copy_0", "family": "w3_hsum_weighted_dot",
           "params": [list(p) for p in sig.params], "ret": sig.ret_type, "is_kernel": False}
    assert assert_wave3_leak_free({**rec, "baseline_body": stub, "reference_body": stub}) < 0.80
    _blocked({**rec, "baseline_body": stub, "reference_body": body})  # leak in the reference
    _blocked({**rec, "baseline_body": body, "reference_body": stub})  # leak in the baseline only


def test_builder_refuses_leaky_specs_and_bad_mode(recs: list[dict], tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="EVAL LEAKAGE BLOCKED"):
        build_wave3_sft_dataset(tmp_path / "x.jsonl", specs=[{**recs[0], "split": "val"}])
    with pytest.raises(ValueError, match="system_prompt_mode"):
        build_wave3_sft_dataset(tmp_path / "x.jsonl", specs=recs[:1], system_prompt_mode="wire")


# ---------------------------------------------------------------------------
# Real Wave-3 rigc verification
# ---------------------------------------------------------------------------


@needs_rigc
def test_all_families_pass_on_wave3_rigc_baseline_and_reference(recs: list[dict], ev) -> None:
    jobs = [(r, tag) for r in recs for tag in ("baseline_body", "reference_body")]
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        res = list(pool.map(lambda j: ev(j[0], j[0][j[1]])[0], jobs))
    bad = [f"{r['prob_id']}:{tag}:{o.reason}" for (r, tag), o in zip(jobs, res) if not o.oracle_ok
           or o.cases_passed != o.cases_total or o.cases_total == 0]
    assert not bad, bad[:5]
    gpu = [o for (r, _), o in zip(jobs, res) if r["is_kernel"]]
    assert len(gpu) == 24 and all(o.spirv_ok is True for o in gpu)
    # the stub really fails, so the oracle is not vacuous
    for r in _one_per_family(recs):
        assert not ev(r, r["stub_body"])[0].oracle_ok, r["prob_id"]


@needs_tok
def test_reference_bodies_zero_false_rejections_real_tokenizer(recs: list[dict], tok: Qwen2BPETokenizer) -> None:
    vidx = VocabConstraintIndex.from_tokenizer(tok)
    for r in _one_per_family(recs, 3):
        dec = RigConstrainedDecoder(vidx, similarity_header(r), mode="opcode_type_ssa")
        ids = tok.encode("```rig\n" + r["reference_body"].strip() + "\n```")
        text, constrained = "", 0
        for tid in ids:
            allowed = dec.allowed_tokens(text)
            if allowed is not None:
                constrained += 1
                assert tid in allowed, (r["prob_id"], text[-80:], vidx.id_to_text.get(tid))
            text += vidx.id_to_text.get(tid, "")
        assert constrained > len(ids) // 2, r["prob_id"]


@needs_rigc
def test_rich_crash_repair_captures_real_stack_smash_and_segfault(recs: list[dict], ev) -> None:
    sub = _one_per_family(recs)
    rows = build_rich_crash_repair_rows(sub, evaluate_fn=ev, max_workers=WORKERS)
    kinds = Counter(r["crash_kind"] for r in rows)
    assert kinds["stack_smash"] > 0 and kinds["segfault"] > 0
    by_task = {r["prob_id"]: r for r in sub}
    for row in rows:
        d = row["crash_diag"]
        user = row["messages"][1]["content"]
        if row["crash_kind"] == "stack_smash":
            assert row["oracle_reason"] == "run_fail_rc134"
            assert isinstance(d["buf_size"], int) and isinstance(d["smash_offset"], int)
            assert d["smash_offset"] >= d["buf_size"] and re.fullmatch(r"0x[0-9a-f]+", d["wrote_u32"])
            assert f"buf_size={d['buf_size']} smash_offset={d['smash_offset']}" in user and "wrote_u32=" in user
        else:
            assert row["oracle_reason"] == "run_fail_rc139"
            assert re.fullmatch(r"0x[0-9a-f]+", d["fault_addr"]) and re.fullmatch(r"0x[0-9a-f]+", d["rip"])
            assert f"[segfault fault_addr={d['fault_addr']} rip={d['rip']}]" in user
        rec = by_task[row["task_id"]]
        ref = rec["reference_body"].strip("\n")
        reply = row["messages"][2]["content"]
        if row["edit_style"] == "localized_patch":
            fn_params = tuple((p[0], p[1]) for p in rec["params"])
            res = apply_localized_patch(row["buggy_body"], reply, fn_params=fn_params)
            assert res.ok and res.patched_body == ref  # lossless rigpatch round trip
        else:
            assert reply == f"```rig\n{ref}\n```"
    assert {r["edit_style"] for r in rows} == {"localized_patch", "full_repair"}
    # the repaired body really passes, the buggy one really crashes
    for row in rows[:6]:
        rec = by_task[row["task_id"]]
        assert ev(rec, rec["reference_body"])[0].oracle_ok
        assert ev(rec, row["buggy_body"])[0].reason == row["oracle_reason"]


@needs_rigc
def test_build_wave3_sft_dataset_end_to_end(tmp_path: Path) -> None:
    specs = generate_wave3_specs(per_family=2)
    out = tmp_path / "w3.jsonl"
    st = build_wave3_sft_dataset(out, specs=specs, max_workers=WORKERS)
    assert st.tasks_verified == st.tasks_seen == 16 and not st.failed_tasks
    assert st.spirv_validated == 2 and st.avg_line_reduction_pct > 20
    assert st.fresh_rows == 16 and st.opt_rows > 0 and st.semantic_repair_rows > 0
    assert st.rich_stack_smash_rows > 0 and st.rich_segfault_rows > 0
    assert st.rigpatch_rows > 0 and st.full_repair_rows > 0
    rows = [json.loads(ln) for ln in out.read_text().splitlines()]
    assert len(rows) == st.records_written
    assert all(r["split"] == "train" and r["messages"][0]["content"] == SYSTEM_PROMPT_V3_WAVE3 for r in rows)
    cur = Counter(r["curriculum"] for r in rows)
    assert set(cur) == {"wave3-fresh", "wave3-profile-opt", "wave3-semantic-repair", "wave3-rich-crash-repair"}
    opt = [r for r in rows if r["curriculum"] == "wave3-profile-opt"]
    assert all("profile_counters" in r for r in opt) and any(r["profile_counters"]["loop_count"] > 0 for r in opt)
    fresh = next(r for r in rows if r["curriculum"] == "wave3-fresh")
    assert "Current function definition:" in fresh["messages"][1]["content"] and "hsum" in fresh["messages"][2]["content"]

    st2 = build_wave3_sft_dataset(out, specs=specs[:2], max_workers=WORKERS, system_prompt_mode="compact")
    rows2 = [json.loads(ln) for ln in out.read_text().splitlines()]
    assert st2.system_prompt_mode == "compact"
    assert all(r["messages"][0]["content"] == _SYSTEM_PROMPT_V3_COMPACT for r in rows2)


def test_workers_v3_wave3_prompt_wiring() -> None:
    from rigai.protocol import (
        AcceptanceSpec,
        BudgetSpec,
        RepairFeedback,
        ScopeSpec,
        SourceIdentity,
        WorkOrder,
        WorkerContext,
    )
    from rigai.workers import build_worker_messages, system_prompt_for_version

    assert system_prompt_for_version("v3_compact") == _SYSTEM_PROMPT_V3_COMPACT
    assert system_prompt_for_version("v3_wave3") == SYSTEM_PROMPT_V3_WAVE3
    assert "hsum.f32x8/f32x4" in system_prompt_for_version("v3_wave3")
    with pytest.raises(ValueError, match="Unknown prompt_version"):
        system_prompt_for_version("v99_nope")

    wo = WorkOrder(
        order_id="t_w3",
        source=SourceIdentity("dev", "HEAD", "m.rig", "f", "0" * 64),
        scope=ScopeSpec("f", (("%x", "i64"),), "i64", ("pure",)),
        contract="Return x.",
        acceptance=AcceptanceSpec("unit", "return x"),
        budget=BudgetSpec(1, 10.0),
    )
    fb = RepairFeedback(
        kind="compile_error",
        summary="bad op",
        failed_body="entry:\n  ret 0:i64",
    )
    ctx = WorkerContext(
        work_order=wo,
        target_header="fn f(%x: i64) -> i64 pure",
        current_function_source="fn f(%x: i64) -> i64 pure {\nentry:\n  ret 0:i64\n}",
        neighbor_sources=(),
        helper_signatures=(),
        attempt=2,
        feedback=fb,
    )
    msgs_c = build_worker_messages(ctx, prompt_version="v3_compact")
    msgs_w = build_worker_messages(ctx, prompt_version="v3_wave3")
    assert msgs_c[0]["content"] == _SYSTEM_PROMPT_V3_COMPACT
    assert msgs_w[0]["content"] == SYSTEM_PROMPT_V3_WAVE3
    assert msgs_w[1]["content"] == msgs_c[1]["content"]

