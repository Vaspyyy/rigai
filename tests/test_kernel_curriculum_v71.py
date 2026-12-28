"""Tests for the diverse family-disjoint v7.1-Kernel curriculum and RLVR bank. CPU only.

Everything is checked with `rigc`, `spirv-val` and `std/kcpu.rig` `cpu_dispatch`: no GPU.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from rigai.eval_guard import FORBIDDEN_EVAL_NAMES_V4, assert_no_eval_leakage
from rigai.kernel_curriculum import FORBIDDEN_ENGINE_KERNEL_NAMES, guard_curriculum_fn_name
from rigai.kernel_curriculum_v71 import (
    ALL_FAMILIES,
    CATEGORIES,
    EVAL_SIMILARITY_LIMIT,
    FAMILY_MAP,
    PHRASING_STYLES,
    PROMPT_VERSIONS,
    TRAIN_FAMILIES,
    VAL_FAMILIES,
    WIRE_V2_FENCE,
    build_v71_sft_records,
    eval_structure_similarity,
    generate_v71_specs,
    mutation_audit_spec,
    resolve_rigc_bin,
    run_v71_candidate,
    split_specs,
    summarize_mutation_audit,
    verify_v71_problem_spec,
)
from rigai.kernel_v71_core import GUARD_BYTE, Brief, Driver, guard_value, render_contract
from rigai.rig_source import parse_functions
from rigai.rig_wire import rig_to_wire, wire_to_rig
from rigai.rig_wire_v2 import rig_to_wire_v2, wire_v2_to_rig
from rigai.riginfer_backend import RIGINFER_K_GQA_ATTN_SPLITKV_DEF
from rigai.riginfer_stage2 import RIGINFER_STAGE2_FIXTURE, RIGINFER_STAGE2_REFERENCE_BODIES
from rigai.riginfer_suite import RIGINFER_FIXTURE, RIGINFER_REFERENCE_BODIES

MANIFEST = Path(__file__).resolve().parents[1] / "results" / "rsi" / "v71_kernel_curriculum_manifest.json"


@pytest.fixture(scope="module")
def specs():
    """8 problems per family: every variant and every phrasing style of every family."""
    return generate_v71_specs(seed=20261203, per_family=8)


@pytest.fixture(scope="module")
def rigc() -> Path:
    return resolve_rigc_bin()


# --- family inventory ------------------------------------------------------------------------

def test_at_least_20_distinct_families_cover_every_required_category() -> None:
    assert len(ALL_FAMILIES) == len(FAMILY_MAP) == 25
    by_cat = Counter(f.category for f in ALL_FAMILIES)
    assert set(by_cat) == set(CATEGORIES)
    minimum = {
        "quant_subbyte": 4,
        "meta_descriptor": 2,
        "stable_reduction": 4,
        "fp16_strided": 3,
        "tree_scan": 2,
        "gpu_vulkan": 5,
    }
    for cat, need in minimum.items():
        assert by_cat[cat] >= need, f"{cat}: {by_cat[cat]} families, need {need}"
    for fam in ALL_FAMILIES:
        assert fam.targets, f"{fam.family} names no Stage-2 weakness"


def test_every_family_has_several_structural_variants_and_long_and_short_bodies(specs) -> None:
    variants = defaultdict(set)
    lines = defaultdict(list)
    for s in specs:
        variants[s.family].add(s.variant)
        lines[s.family].append(sum(1 for ln in s.reference_body.splitlines() if ln.strip()))
    for fam in FAMILY_MAP:
        assert len(variants[fam]) >= 3, f"{fam} has only {sorted(variants[fam])}"
    all_lines = [n for v in lines.values() for n in v]
    assert min(all_lines) <= 15 and max(all_lines) >= 80
    # Bodies inside one family differ in length too, not only in constants.
    assert sum(1 for v in lines.values() if max(v) - min(v) >= 5) >= 15


def test_gpu_families_are_kernels_and_cpu_families_are_not(specs) -> None:
    for s in specs:
        assert s.is_kernel == (s.category == "gpu_vulkan"), s.prob_id
        if s.is_kernel:
            assert s.workgroup is not None and s.ret == "void"
            assert all(t in ("ptr", "i64") for _, t in s.params), s.prob_id
    kernel_text = "\n".join(s.reference_body for s in specs if s.is_kernel)
    for op in (
        "load.f32x4", "store.f32x4", "fma.f32x4", "exp.f32",
        "sg_add.f32", "sg_max.f32", "sg_min.f32", "sg_lane", "sg_id",
        "lds_store.f32", "lds_load.f32", "barrier",
        "dot4.f32", "shr.i32x4", "sar.i32x4", "splat.i32x4",
        "load16.f32x4", "store16.f32x4",
        "group_id 0:i64", "group_id 1:i64", "local_id 0:i64", "global_id 1:i64",
    ):
        assert op in kernel_text, f"no GPU family uses {op}"
    assert any(s.shared_bytes for s in specs if s.family == "gpu_sg_lds_norm")
    cpu_text = "\n".join(s.reference_body for s in specs if not s.is_kernel)
    for op in ("load16.f32 ", "store16.f32 ", "splat.i32x8", "shr.i32x8", "fma.f32x8", "load.ptr", "load8.i64", "elem_ptr.f32"):
        assert op in cpu_text, f"no CPU family uses {op}"


# --- zero leakage ----------------------------------------------------------------------------

def test_eval_guard_has_zero_violations(specs) -> None:
    names = set()
    for s in specs:
        guard_curriculum_fn_name(s.fn_name)
        assert_no_eval_leakage(s.fn_name)
        low = s.fn_name.lower()
        assert low not in FORBIDDEN_EVAL_NAMES_V4 and low not in FORBIDDEN_ENGINE_KERNEL_NAMES
        assert not low.startswith(("riginfer_", "d3_", "h3_", "h4_", "dev_", "holdout_", "kc_"))
        assert s.prob_id == s.fn_name and s.fn_name not in names
        names.add(s.fn_name)
        text = s.contract + s.reference_body + s.oracle_driver + s.acceptance_desc
        assert "riginfer" not in text.lower(), s.prob_id
        # Bodies are leaf code: no call can reach an eval helper.
        assert not re.search(r"\b(call|icall)\b", s.reference_body), s.prob_id
    prefixes = {n.split("_", 1)[0] for n in names}
    assert {"quant", "pack", "vec", "mat", "meta", "norm", "scan", "cache", "tree", "gpu"} <= prefixes


def test_eval_guard_still_rejects_forbidden_names() -> None:
    for name in list(FORBIDDEN_EVAL_NAMES_V4)[:8] + ["riginfer_softmax_inplace_f32", "k_gqa_attn"]:
        with pytest.raises(ValueError):
            guard_curriculum_fn_name(name)


def test_no_reference_is_structurally_an_eval_reference(specs) -> None:
    worst = 0.0
    for s in specs:
        sim, ref = eval_structure_similarity(s.reference_body, s.header_text())
        assert sim < EVAL_SIMILARITY_LIMIT, f"{s.prob_id} is {sim} similar to {ref}"
        worst = max(worst, sim)
    assert worst < 0.78


def test_structure_guard_detects_a_renamed_eval_reference() -> None:
    """Renaming every value of an eval reference must not hide it."""
    fns = parse_functions(RIGINFER_STAGE2_FIXTURE.read_text(encoding="utf-8"))
    body = RIGINFER_STAGE2_REFERENCE_BODIES["riginfer_argmax_f32"]
    hdr = fns["riginfer_argmax_f32"].header
    renamed = wire_to_rig(rig_to_wire(body, hdr), hdr)
    assert renamed != body
    assert eval_structure_similarity(renamed, hdr.replace("riginfer_argmax_f32", "scan_pick_x")) == (1.0, "riginfer_argmax_f32")

    s1 = parse_functions(RIGINFER_FIXTURE.read_text(encoding="utf-8"))
    for name, ref_body in RIGINFER_REFERENCE_BODIES.items():
        assert eval_structure_similarity(ref_body, s1[name].header)[0] == 1.0
    k_hdr, k_rest = RIGINFER_K_GQA_ATTN_SPLITKV_DEF.split("{\n", 1)
    assert eval_structure_similarity(k_rest.rsplit("}", 1)[0], k_hdr.strip())[0] == 1.0


# --- family-disjoint split -------------------------------------------------------------------

def test_train_val_split_is_family_disjoint(specs) -> None:
    assert len(VAL_FAMILIES) >= 4 and len(TRAIN_FAMILIES) >= 16
    assert not (VAL_FAMILIES & TRAIN_FAMILIES)
    assert VAL_FAMILIES | TRAIN_FAMILIES == set(FAMILY_MAP)
    # Validation spans several weakness categories, not one corner of the curriculum.
    assert len({FAMILY_MAP[f].category for f in VAL_FAMILIES}) >= 4

    train, val = split_specs(specs)
    assert {s.family for s in train} == TRAIN_FAMILIES
    assert {s.family for s in val} == VAL_FAMILIES
    assert len(train) + len(val) == len(specs)
    for s in specs:
        assert s.split == FAMILY_MAP[s.family].split == s.to_rlvr_record()["split"]

    # The split is enforced, not assumed: a family on both sides is an error.
    import dataclasses

    leaked = dataclasses.replace(val[0], split="train")
    with pytest.raises(ValueError, match="overlap"):
        split_specs(train + val[1:] + [leaked])


def test_generation_is_deterministic_and_seed_dependent() -> None:
    a = generate_v71_specs(seed=7, per_family=2)
    b = generate_v71_specs(seed=7, per_family=2)
    c = generate_v71_specs(seed=8, per_family=2)
    assert [(s.prob_id, s.contract, s.reference_body, s.oracle_driver) for s in a] == [
        (s.prob_id, s.contract, s.reference_body, s.oracle_driver) for s in b
    ]
    assert [s.oracle_driver for s in a] != [s.oracle_driver for s in c]
    only = generate_v71_specs(seed=7, per_family=2, families=("scan_top2",))
    assert [s.prob_id for s in only] == [s.prob_id for s in a if s.family == "scan_top2"]


# --- contract paraphrasing -------------------------------------------------------------------

def test_every_family_is_phrased_in_all_four_styles(specs) -> None:
    styles = defaultdict(set)
    openings = defaultdict(set)
    for s in specs:
        assert s.phrasing in PHRASING_STYLES
        styles[s.family].add(s.phrasing)
        openings[s.family].add(s.contract.split("\n")[0][:40])
    for fam in FAMILY_MAP:
        assert styles[fam] == set(PHRASING_STYLES), f"{fam}: {sorted(styles[fam])}"
        assert len(openings[fam]) >= 4, f"{fam} contracts open the same way"
    # Variant and style are not locked together: a variant generated twice is phrased two ways.
    combos = defaultdict(list)
    for s in specs:
        combos[(s.family, s.variant)].append(s.phrasing)
    repeated = [v for v in combos.values() if len(v) >= 2]
    assert len(repeated) >= 80
    assert all(len(set(v)) >= 2 for v in repeated)


def test_the_four_styles_state_the_same_facts_in_different_shapes() -> None:
    import random

    brief = Brief(
        summary="Return the sum of `%x`",
        formula="result = sum over i < `%n` of `%x`[i]",
        layout=("`%x` is an `f32` array of `%n` elements",),
        steps=("start at zero", "add every element"),
        edges=("`%n` <= 0 returns `0.0:f32`",),
        result="Return the sum as `f32`",
        isa=("one loop",),
    )
    out = {st: render_contract(brief, st, random.Random(1)) for st in PHRASING_STYLES}
    assert len(set(out.values())) == 4
    for st, text in out.items():
        for fact in ("sum over i < `%n`", "`f32` array of `%n` elements", "`%n` <= 0 returns `0.0:f32`", "Return the sum as `f32`", "one loop"):
            assert fact in text, f"{st} drops {fact!r}"
    assert "\n" not in out["terse"]
    assert out["bulleted_layout"].count("\n- ") >= 4
    assert re.search(r"\b(Step|Stage|Phase) 2\. add every element", out["stepwise_math"])
    assert out["edge_first"].index("`%n` <= 0") < out["edge_first"].index("Return the sum of")
    with pytest.raises(ValueError):
        render_contract(brief, "haiku", random.Random(1))


def test_parameter_names_vary_inside_a_family(specs) -> None:
    by_family = defaultdict(set)
    for s in specs:
        by_family[s.family].add(tuple(n for n, _ in s.params))
        for name, _ in s.params:
            assert re.search(re.escape(name) + r"(?![A-Za-z0-9_])", s.contract), f"{s.prob_id}: {name} missing from contract"
    assert sum(1 for v in by_family.values() if len(v) >= 3) >= 20


# --- verification ----------------------------------------------------------------------------

def test_every_family_verifies_with_rigc_oracle_spirv_val_and_both_wire_roundtrips(specs, rigc) -> None:
    """Four problems per family (every style, at least three variants): 100 problems end to end."""
    seen = Counter()
    sample = []
    for s in specs:
        if seen[s.family] < 4:
            seen[s.family] += 1
            sample.append(s)
    assert len(sample) == 100 and set(seen) == set(FAMILY_MAP)
    kernels = 0
    for s in sample:
        res = verify_v71_problem_spec(s, rigc_bin=rigc, verify_stub_fails=True)
        assert res["ok"], f"{s.prob_id} ({s.variant}): {res.get('error')}"
        assert res["roundtrip_v1_ok"] and res["roundtrip_v2_ok"]
        assert res["eval_similarity"] < EVAL_SIMILARITY_LIMIT
        assert res["records"] >= 2
        if s.is_kernel:
            assert res["spirv_val_ok"] is True
            kernels += 1
        else:
            assert res["spirv_val_ok"] is None
    assert kernels == 20


def test_wire_v2_answer_decodes_to_a_body_that_passes_the_oracle(specs, rigc) -> None:
    for s in specs[::7]:
        header = s.header_text()
        wire = rig_to_wire_v2(s.reference_body, header)
        assert all("%" not in ln for ln in wire.splitlines())
        decoded = wire_v2_to_rig(wire, header)
        assert rig_to_wire_v2(decoded, header) == wire
        ok, why = run_v71_candidate(s, decoded, rigc_bin=rigc)
        assert ok, f"{s.prob_id}: {why}"


def test_oracles_reject_wrong_bodies(specs, rigc) -> None:
    """Stubs, an off-by-one loop bound and a dropped statement must all fail."""
    checked = 0
    for s in specs[::5]:
        ok, _ = run_v71_candidate(s, s.stub_body, rigc_bin=rigc)
        assert not ok, f"{s.prob_id}: the stub passes the oracle"
        lines = s.reference_body.split("\n")
        stores = [i for i, ln in enumerate(lines) if ln.strip().startswith(("store.", "store16.", "store.f32x4", "storeu."))]
        if stores:
            broken = "\n".join(lines[: stores[0]] + lines[stores[0] + 1:])
            ok, _ = run_v71_candidate(s, broken, rigc_bin=rigc)
            assert not ok, f"{s.prob_id}: dropping a store goes unnoticed"
            checked += 1
    assert checked >= 20


def test_oracle_mutation_kill_rate(specs, rigc) -> None:
    """Single-operator mutants of the references: the oracles must reject at least 95% of them."""
    seen = Counter()
    results = []
    for s in specs:
        if seen[s.family] < 2:
            seen[s.family] += 1
            results.append(mutation_audit_spec(s, rigc_bin=rigc))
    summary = summarize_mutation_audit(results)
    assert summary["mutants"] > 400
    assert summary["kill_rate"] >= 0.95, summary
    for fam, row in summary["by_family"].items():
        assert row["kill_rate"] >= 0.75, f"{fam}: {row}"


def test_driver_guards_catch_off_by_one_reads_and_writes() -> None:
    drv = Driver("p", "f")
    ro = drv.ro(b"\x01\x02\x03\x04")
    buf = drv.buf(b"", extra=8)
    drv.dump(buf, "f32", [0.0, 0.0])
    text = drv.render()
    # The table is followed by 16 poison bytes, the buffer by a guard that the dump reads back.
    assert f"data V71_D0: i64 [ {int.from_bytes(bytes([1, 2, 3, 4]) + bytes([GUARD_BYTE] * 4), 'little')}," in text
    assert f"call _v71_fill({buf}, 24:i64, {GUARD_BYTE}:i64)" in text
    assert "call _v71_df32(%buf2, 4:i64)" in text and ro == "%ro1"
    assert drv.expected == [0.0, 0.0, guard_value("f32"), guard_value("f32")]
    assert guard_value("f32") > 1e30 and guard_value("i64") > 2**60 and guard_value("u8") == GUARD_BYTE


# --- RLVR bank and SFT records ---------------------------------------------------------------

def test_rlvr_records_are_executable_and_hide_the_reference(specs, rigc) -> None:
    for s in specs[::9]:
        rec = s.to_rlvr_record()
        assert "reference_body" not in rec and s.reference_body not in json.dumps(rec)
        assert rec["curriculum"] == "v7.1-kernel" and rec["family"] == s.family and rec["category"] == s.category
        assert rec["phrasing"] == s.phrasing and rec["oracle_kind"] == "custom_driver"
        payload = rec["oracle_payload"]
        assert payload["mode"] in ("f32", "i64") and len(payload["cases"]) == len(s.expected_values)
        assert f'import "{s.prob_id}.rig"' in payload["driver"]
        json.loads(json.dumps(rec))
        ok, why = run_v71_candidate(s, s.reference_body, rigc_bin=rigc)
        assert ok, why


def test_sft_records_in_three_formats_with_real_repair_feedback(specs, rigc) -> None:
    fences = {"v3_compact": "```rig\n", "v4_wire": "```rigwire\n", "v4_wire_v2": f"```{WIRE_V2_FENCE}\n"}
    repairs = Counter()
    bug_kinds = defaultdict(set)
    for s in specs[::4]:
        for pv in PROMPT_VERSIONS:
            recs = build_v71_sft_records(s, prompt_version=pv, rigc_bin=rigc)
            assert 1 <= len(recs) <= 2
            first = recs[0]
            assert first["subkind"] == "kernel_fresh" and first["split"] == s.split and first["family"] == s.family
            assert [m["role"] for m in first["messages"]] == ["system", "user", "assistant"]
            answer = first["messages"][-1]["content"]
            assert answer.startswith(fences[pv]) and answer.endswith("\n```")
            assert s.contract in first["messages"][1]["content"]
            if pv == "v4_wire_v2":
                assert "Rig-Wire v2" in first["messages"][0]["content"]
                body = answer[len(fences[pv]):-4]
                assert rig_to_wire_v2(wire_v2_to_rig(body, s.header_text()), s.header_text()) == body
            for rep in recs[1:]:
                assert rep["subkind"] == "kernel_compile_repair" and rep["bug_kind"]
                user = rep["messages"][1]["content"]
                assert "Previous attempt failed" in user and "no_main" not in user
                assert rep["messages"][-1]["content"] == answer
                if pv == "v4_wire_v2":
                    assert f"```{WIRE_V2_FENCE}" in user and "```rig\n" not in user
                repairs[pv] += 1
                bug_kinds[pv].add(rep["bug_kind"])
    for pv in PROMPT_VERSIONS:
        assert repairs[pv] >= 30, f"{pv}: only {repairs[pv]} repair records"
    # v2 repairs include the format mistakes that only explicit bindings can report.
    assert {"duplicate_lhs", "missing_lhs", "unbound_block_param"} <= bug_kinds["v4_wire_v2"]
    assert {"f16_scalar_type", "redefined_value", "trailing_comma", "missing_terminator"} <= bug_kinds["v3_compact"]
    assert "trailing_comma" not in bug_kinds["v4_wire_v2"], "Rig-Wire has no commas"


# --- the committed manifest ------------------------------------------------------------------

def test_committed_manifest_matches_the_code() -> None:
    assert MANIFEST.is_file(), "run scripts/build_corpus_v71_kernel.py --verify"
    m = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert m["verified"] is True and m["pass_rate"] == 1.0
    assert m["verified_problems"] == m["total_candidates"] == m["rlvr_bank_records"] == m["per_family"] * len(ALL_FAMILIES)
    assert m["families"] == 25 and set(m["family_table"]) == set(FAMILY_MAP)
    assert set(m["train_families"]) == TRAIN_FAMILIES and set(m["val_families"]) == VAL_FAMILIES
    assert m["train_val_family_overlap"] == []
    assert m["spirv_val_verified_kernels"] == m["kernel_problems"] > 0
    assert m["wire_v2_roundtrip_verified"] == m["wire_v1_roundtrip_verified"] == m["total_candidates"]
    assert m["eval_guard"]["max_eval_similarity"] < EVAL_SIMILARITY_LIMIT
    assert m["oracle_mutation_audit"]["kill_rate"] >= 0.95
    assert m["body_lines"]["min"] <= 15 and m["body_lines"]["max"] >= 80
    for fam, row in m["family_table"].items():
        assert row["split"] == FAMILY_MAP[fam].split and row["problems"] == m["per_family"]
        assert set(row["phrasing_styles"]) == set(PHRASING_STYLES)
    for pv in PROMPT_VERSIONS:
        assert m["sft_records"][pv]["train"] > m["sft_records"][pv]["val"] > 0
    # Curriculum bodies use short value names, so v3_compact is already tighter here than on the
    # RigInfer references (where v2 saves 39% of the non-whitespace characters).
    comp = m["wire_v2_compression"]["bpe_proxy"]
    assert comp["nonws_char_reduction_vs_v3_compact"]["v4_wire_v2"] >= 0.30
    assert comp["token_reduction_vs_v3_compact"]["v4_wire"] > comp["token_reduction_vs_v3_compact"]["v4_wire_v2"] >= 0.18
    assert comp["explicit_bindings"]["bound_block_params"] == comp["explicit_bindings"]["block_params"]


def test_pair_logsumexp_rejects_unstable_sum_pivot(specs, rigc):
    pairs = [s for s in specs if s.family == "norm_logsumexp" and s.variant == "pair_out"]
    assert pairs
    for spec in pairs:
        assert run_v71_candidate(spec, spec.reference_body, rigc_bin=rigc)[0]
        unstable = spec.reference_body.replace("max.f32", "add.f32")
        assert unstable != spec.reference_body
        ok, reason = run_v71_candidate(spec, unstable, rigc_bin=rigc)
        assert not ok and "mismatch" in reason, reason


def test_masked_logsumexp_rejects_bad_pivot_and_zero_log_shortcuts(specs, rigc):
    masked = [s for s in specs if s.family == "norm_logsumexp" and s.variant == "masked_bytes"]
    assert masked
    for spec in masked:
        assert run_v71_candidate(spec, spec.reference_body, rigc_bin=rigc)[0]
        for old, new in (("max.f32 %m, %ve", "sub.f32 %ve, %m"), ("add.f32 %m, %lg", "sub.f32 %m, %lg")):
            damaged = spec.reference_body.replace(old, new)
            assert damaged != spec.reference_body
            ok, reason = run_v71_candidate(spec, damaged, rigc_bin=rigc)
            assert not ok and "mismatch" in reason, reason
