"""Tests for the explicit-LHS Rig-Wire v2 codec (`rigai.rig_wire_v2`). CPU only.

The 18 RigInfer Stage-1/Stage-2 references and the Split-KV attention kernel are used here as
round-trip fixtures only. They are evaluation tasks and are never written to a training file.
"""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path

import pytest

from rigai.compiler import compile_rig, default_rigc_bin, ensure_entry_wrapper
from rigai.oracles import run_oracle
from rigai.rig_source import parse_functions, replace_function_body
from rigai.rig_wire import rig_to_wire, wire_to_rig
from rigai.rig_wire_v2 import (
    SYSTEM_PROMPT_V4_WIRE_V2,
    WIRE_V2_FENCE,
    RigWireV2Error,
    bpe_proxy_token_count,
    count_explicit_lhs_bindings,
    extract_wire_v2_body,
    measure_wire_v2_compression,
    rig_to_wire_v2,
    wire_v2_to_rig,
)
from rigai.riginfer_backend import RIGINFER_K_GQA_ATTN_SPLITKV_DEF, Qwen2BPETokenizer
from rigai.riginfer_stage2 import (
    RIGINFER_STAGE2_FIXTURE,
    RIGINFER_STAGE2_NODE_SPECS,
    RIGINFER_STAGE2_REFERENCE_BODIES,
    assemble_stage2_reference_source,
    run_riginfer_stage2_outer_oracle,
    validate_rig_spirv,
)
from rigai.riginfer_suite import (
    RIGINFER_FIXTURE,
    RIGINFER_NODE_SPECS,
    RIGINFER_REFERENCE_BODIES,
    run_riginfer_outer_oracle,
)

WAVE2_RIGC = Path("/home/ransom/.t3/worktrees/rigc/coevolution-wave2-paret-97a4708a2e617d74/build/rigc")
TOKENIZER_JSON = Path("/home/ransom/.t3/projects/rigai/checkpoints/rai3_1.5b_v6_rlvr/merged_hf/tokenizer.json")


def _rigc() -> Path:
    if os.environ.get("RIGC_BIN"):
        return Path(os.environ["RIGC_BIN"])
    return WAVE2_RIGC if WAVE2_RIGC.is_file() else default_rigc_bin()


def _splitkv_header_and_body() -> tuple[str, str]:
    header, rest = RIGINFER_K_GQA_ATTN_SPLITKV_DEF.split("{\n", 1)
    return header.strip(), rest.rsplit("}", 1)[0]


def _all_reference_pairs() -> dict[str, tuple[str, str]]:
    """name -> (reference body, fn header) for all 18 references plus the Split-KV kernel."""
    pairs: dict[str, tuple[str, str]] = {}
    for fixture, bodies in (
        (RIGINFER_FIXTURE, RIGINFER_REFERENCE_BODIES),
        (RIGINFER_STAGE2_FIXTURE, RIGINFER_STAGE2_REFERENCE_BODIES),
    ):
        fns = parse_functions(fixture.read_text(encoding="utf-8"))
        for name, body in bodies.items():
            pairs[name] = (body, fns[name].header)
    hdr, body = _splitkv_header_and_body()
    pairs["k_gqa_attn_splitkv"] = (body, hdr)
    return pairs


def _compile_ok(source: str, name: str) -> None:
    with tempfile.TemporaryDirectory(prefix="wire_v2_") as td:
        p = Path(td) / name
        p.write_text(source, encoding="utf-8")
        entry = ensure_entry_wrapper(Path(td), p)
        comp = compile_rig(_rigc(), entry, Path(td) / "bin", stack_guard=True, timeout_s=20.0)
        assert comp.ok, f"rigc --stack-guard rejected {name}: {comp.stderr_raw[:400]}"


def test_reference_inventory_is_18_plus_splitkv() -> None:
    pairs = _all_reference_pairs()
    assert len(RIGINFER_REFERENCE_BODIES) == 9 and len(RIGINFER_STAGE2_REFERENCE_BODIES) == 9
    assert len(pairs) == 19


def test_roundtrip_is_lossless_and_idempotent_on_all_references() -> None:
    """encode -> decode -> encode is a fixed point, and v2 decodes to the same Rig as v1."""
    for name, (body, header) in _all_reference_pairs().items():
        wire = rig_to_wire_v2(body, header)
        decoded = wire_v2_to_rig(wire, header)
        assert rig_to_wire_v2(decoded, header) == wire, name
        # Same canonical program as the implicit-slot codec: only the surface syntax differs.
        assert decoded == wire_to_rig(rig_to_wire(body, header), header), name
        assert rig_to_wire(decoded, header) == rig_to_wire(body, header), name


def test_every_value_line_and_block_param_has_an_explicit_binding() -> None:
    for name, (body, header) in _all_reference_pairs().items():
        wire = rig_to_wire_v2(body, header)
        rig_assignments = sum(1 for ln in body.splitlines() if re.match(r"^\s+%[\w]+\s*:\s*\w+\s*=", ln))
        rig_block_params = sum(
            ln.count("%") for ln in body.splitlines() if ln and not ln[0].isspace() and "(" in ln
        )
        b = count_explicit_lhs_bindings(wire)
        assert b["value_lines"] == rig_assignments, name
        assert b["block_params"] == rig_block_params == b["bound_block_params"], name
        for ln in wire.splitlines():
            head = ln.split()[0]
            if re.fullmatch(r"v\d+", head):
                assert ln.split()[1] == "=", f"{name}: value line without '=': {ln}"
            else:
                # Void statements, terminators and block markers never carry an LHS.
                assert "=" not in ln.split(), f"{name}: non-value line has an LHS: {ln}"


def test_stage1_references_roundtrip_compile_and_pass_all_oracles() -> None:
    rb = _rigc()
    src = RIGINFER_FIXTURE.read_text(encoding="utf-8")
    fns = parse_functions(src)
    for spec in RIGINFER_NODE_SPECS:
        hdr = fns[spec.fn_name].header
        decoded = wire_v2_to_rig(rig_to_wire_v2(RIGINFER_REFERENCE_BODIES[spec.fn_name], hdr), hdr)
        src, _ = replace_function_body(src, spec.fn_name, decoded)
    _compile_ok(src, RIGINFER_FIXTURE.name)
    with tempfile.TemporaryDirectory(prefix="wire_v2_s1_") as td:
        p = Path(td) / RIGINFER_FIXTURE.name
        p.write_text(src, encoding="utf-8")
        for spec in RIGINFER_NODE_SPECS:
            res = run_oracle(spec.check_name, rb, p, p.name, timeout_s=5.0)
            assert res.passed, f"{spec.fn_name} failed its oracle after the v2 round trip: {res.summary}"
        outer = run_riginfer_outer_oracle(rb, p)
        assert outer["passed"], outer


def test_stage2_references_roundtrip_compile_and_pass_all_oracles() -> None:
    rb = _rigc()
    src = assemble_stage2_reference_source()
    fns = parse_functions(src)
    for spec in RIGINFER_STAGE2_NODE_SPECS:
        hdr = fns[spec.fn_name].header
        decoded = wire_v2_to_rig(rig_to_wire_v2(RIGINFER_STAGE2_REFERENCE_BODIES[spec.fn_name], hdr), hdr)
        src, _ = replace_function_body(src, spec.fn_name, decoded)
    _compile_ok(src, RIGINFER_STAGE2_FIXTURE.name)
    with tempfile.TemporaryDirectory(prefix="wire_v2_s2_") as td:
        p = Path(td) / RIGINFER_STAGE2_FIXTURE.name
        p.write_text(src, encoding="utf-8")
        for spec in RIGINFER_STAGE2_NODE_SPECS:
            res = run_oracle(spec.check_name, rb, p, p.name, timeout_s=5.0)
            assert res.passed, f"{spec.fn_name} failed its oracle after the v2 round trip: {res.summary}"
        outer = run_riginfer_stage2_outer_oracle(rb, p, timeout_s=10.0)
        assert outer["passed"], outer


def test_splitkv_attention_kernel_roundtrip_compiles_and_validates_spirv() -> None:
    header, body = _splitkv_header_and_body()
    wire = rig_to_wire_v2(body, header)
    assert len(wire.splitlines()) > 100, "the Split-KV kernel is the long-body case this codec exists for"
    decoded = wire_v2_to_rig(wire, header)
    module = f"{header}\n{{{decoded}}}\n"
    spv = validate_rig_spirv(module, rigc_bin=_rigc(), stem="wire_v2_splitkv")
    assert spv.compile_ok and spv.spirv_val_available and spv.spirv_val_ok, spv.error
    _compile_ok('import "std/math.rig"\n\n' + module, "wire_v2_splitkv.rig")


def test_exotic_syntax_roundtrips_and_compiles() -> None:
    """Calls, icall, str, atomics, check, prefetch hints, Wave-2 ops, AVX2, block and param attrs."""
    src = """fn helper(%a: i64, %b: f32) -> f32 {
entry:
  %f: f32 = sitofp.f32 %a
  %r: f32 = add.f32 %f, %b
  ret %r
}

fn sink(%a: i64, %b: f32) -> void {
entry:
  ret
}

fn exotic(%p: ptr, %n: i64, %q: ptr) -> i64 {
entry:
  %s: ptr = str "a=b, c\\n"
  %fa: ptr = fnaddr helper
  %x: f32 = icall %fa(%n, 1.5:f32)
  %y: f32 = call helper(3:i64, %x)
  %old: i64 = atomic_add.i64 %q, 1:i64
  atomic_store.i64 %q, 7:i64
  %ok: bool = ge.i64 %n, 0:i64
  check %ok
  %v: f32 = load.f32 %p @prefetch(l1, 64)
  %e: ptr = elem_ptr.f32 %p, %n
  %c: i64 = clamp.i64 %n, 0:i64, 9:i64
  %m: i64 = max.i64 %c, %old
  %w: i64 = syscall 1:i64, 1:i64, %s, 7:i64
  %z: f32x4 = splat.f32x4 %y
  %z2: f32x4 = swizzle.f32x4 %z, yzxw
  %l: f32 = extract.f32 %z2, 2:i64
  %z3: f32x4 = insert.f32x4 %z2, %v, 1:i64
  %i8: i32x8 = splat.i32x8 %m
  %i8s: i32x8 = shr.i32x8 %i8, 3:i64
  %f8: f32x8 = sitofp.f32x8 %i8s
  %al: ptr = alloca 64:i64
  storeu.f32x8 %al, %f8
  store16.f32 %al, %l
  %h: f32 = load16.f32 %al
  %hb: i64 = bitcast.i64 %h
  fence
  call sink(1:i64, %h)
  br.prob(0.9) %ok, yes(%hb, %m), no
yes(%a: i64, %b: i64 @reduce) @unroll(2):
  %b2: i64 = add.i64 %b, %a
  %a2: i64 = add.i64 %a, 1:i64
  %more: bool = lt.i64 %a2, %n
  br %more, yes(%a2, %b2), no
no:
  ret 0:i64
}

fn main() -> i64 {
entry:
  ret 0:i64
}
"""
    fn = parse_functions(src)["exotic"]
    wire = rig_to_wire_v2(fn.body, fn.header)
    for needle in (
        'v3 = str "a=b, c\\n"',
        "v4 = fnaddr:ptr helper",
        "v5 = icall.f32 v4 v1 1.5:f32",
        "v6 = call.f32 helper 3:i64 v5",
        "atomic_store.i64 v2 7",
        "check v8",
        "v9 = load.f32 v0 @prefetch(l1,64)",
        "call sink 1:i64 v22",
        "br.prob(0.9) v8 @1(v23 v12) @2",
        "@1 v24:i64 v25:i64/@reduce [@unroll(2)]",
    ):
        assert needle in wire, f"missing {needle!r} in:\n{wire}"
    decoded = wire_v2_to_rig(wire, fn.header)
    assert rig_to_wire_v2(decoded, fn.header) == wire
    patched, _ = replace_function_body(src, "exotic", decoded)
    _compile_ok(patched, "exotic.rig")


def test_subgroup_lds_and_fp16_kernel_roundtrip_passes_spirv_val() -> None:
    header = "kernel fn k_demo(%in: ptr, %out: ptr, %n: i64) -> void\n  workgroup [32, 1, 1]\n  shared [256]"
    body = """entry:
  %ln: i32 = sg_lane
  %sg: i32 = sg_id
  %ss: i32 = sg_size
  %el: bool = sg_elect
  %any: bool = sg_any %el
  %all: bool = sg_all %el
  %gi: i32 = global_id.i32 0:i64
  %ln64: i64 = zext.i64 %ln
  %byte: i64 = shl.i64 %ln64, 3:i64
  %p: ptr = ptradd.ptr %in, %byte
  %v: f32x4 = load16.f32x4 %p
  %v0: f32 = extract.f32 %v, 0:i64
  %s: f32 = sg_add.f32 %v0
  %sh: i32 = sg_shuffle.i32 %ln, 1:i32
  %bc: i32 = sg_bcast.i32 %sg
  %so: i32 = shl.i32 %ln, 2:i32
  lds_store.f32 %so, %s
  barrier
  %lv: f32 = lds_load.f32 %so
  %s2: i32 = add.i32 %sh, %bc
  %s3: i32 = add.i32 %s2, %ss
  %s4: i32 = add.i32 %s3, %gi
  %cond: bool = and.bool %any, %all
  br %cond, write, done
write:
  %q: ptr = ptradd.ptr %out, %byte
  store16.f32x4 %q, %v
  %sf: f32 = sitofp.f32 %s4
  %sum: f32 = add.f32 %lv, %sf
  store.f32 %out, %sum
  br done
done:
  ret"""
    wire = rig_to_wire_v2(body, header)
    assert "v3 = sg_lane" in wire and "v4 = sg_id" in wire and "lds_store.f32 v18 v15" in wire
    assert "\nbarrier\n" in wire and "v9 = global_id.i32 0\n" in wire
    decoded = wire_v2_to_rig(wire, header)
    spv = validate_rig_spirv(f"{header}\n{{{decoded}}}\n", rigc_bin=_rigc(), stem="wire_v2_sg_demo")
    assert spv.compile_ok and spv.spirv_val_ok, spv.error


def test_decoder_does_not_require_sequential_slot_numbers() -> None:
    """The model never has to count: any unique slot name binds, and re-encoding renumbers."""
    header = "fn f(%x: ptr, %n: i64) -> f32"
    wire = "\n".join(
        [
            "v40 = le.i64 v1 0",
            "br v40 @9 @3(0 0.0)",
            "@3 v7:i64 v12:f32",
            "v30 = elem_ptr.f32 v0 v7",
            "v31 = load.f32 v30",
            "v2 = add.f32 v12 v31",
            "v99 = add.i64 v7 1",
            "v5 = lt.i64 v99 v1",
            "br v5 @3(v99 v2) @4(v2)",
            "@9",
            "ret 0.0",
            "@4 v100:f32",
            "ret v100",
        ]
    )
    decoded = wire_v2_to_rig(wire, header)
    canonical = rig_to_wire_v2(decoded, header)
    assert canonical.splitlines()[0] == "v2 = le.i64 v1 0"
    assert "@1 v3:i64 v4:f32" in canonical
    assert wire_v2_to_rig(canonical, header).count("\n") == decoded.count("\n")
    _compile_ok(f"{header} {{{decoded}}}\n", "nonseq.rig")


@pytest.mark.parametrize(
    ("wire", "message"),
    [
        ("v2 = load.f32 v0\nv2 = add.f32 v2 v2\nret v2", r"line 2: duplicate LHS 'v2': already defined in line 1"),
        ("v1 = load.f32 v0\nret v1", r"duplicate LHS 'v1': already defined in the function header as function parameter %n"),
        ("v2 = load.f32 v0\nbr @1(v2)\n@1 v2:f32\nret v2", r"line 3: duplicate LHS 'v2'"),
        ("load.f32 v0\nret 0.0", r"value-producing op 'load.f32' needs an explicit LHS"),
        ("v2 = store.f32 v0 1.0\nret 0.0", r"void statement 'store.f32' produces no value and cannot have an LHS"),
        ("v2 = barrier\nret 0.0", r"void statement 'barrier'"),
        ("v2 = ret 0.0", r"terminator 'ret' produces no value"),
        ("v2 = load.f32 v0\nbr @1(v2)\n@1 f32\nret v2", r"malformed block param 'f32'.*'vK:type'"),
        ("v2 = load.f32 v0\nbr @1(v2 v2)\n@1 v3:f32\nret v3", r"block '@1' takes 1 argument\(s\) \(v3:f32\) but the branch passes 2"),
        ("v2 = load.f32 v9\nret v2", r"use of undefined slot 'v9'"),
        ("v2 = add.f32 v3 v3\nv3 = load.f32 v0\nret v2", r"slot 'v3' is used before its definition on line 2"),
        ("v2 load.f32 v0\nret v2", r"missing '=' after LHS slot 'v2'"),
        ("%v2: f32 = load.f32 %x\nret %v2", r"looks like ASCII Rig, not Rig-Wire v2"),
        ("v2 = load.f32 %x\nret v2", r"'%x' is ASCII Rig syntax"),
        ("v2 = load.f32 v0\nbr @4", r"branch to undeclared block '@4'"),
        ("v2 = load.f32 v0\nbr @1\n@1\nret v2\n@1\nret v2", r"duplicate block '@1' \(first declared on line 3\)"),
        ("v2 = load.f32 v0\nbr @1\n@1\nret v2\n@0\nret v2", r"'@0' is the implicit entry block"),
        ("v2 = call sin_f32 v0\nret v2", r"value-returning call needs its return type"),
        ("v2 =\nret v2", r"'v2 =' has no operation after '='"),
        ("x2 = load.f32 v0\nret 0.0", r"malformed LHS 'x2'"),
        ("v2 = load.f16 v0\nret 0.0", r"unknown result type 'f16'.*load16.f32"),
        ("v2 = load.f32 v0\nbr v2 @1", r"malformed branch"),
        ("", r"Empty Rig-Wire v2 body"),
    ],
)
def test_malformed_wire_gives_a_clear_error(wire: str, message: str) -> None:
    with pytest.raises(RigWireV2Error, match=message):
        wire_v2_to_rig(wire, "fn f(%x: ptr, %n: i64) -> f32")


def test_encoder_rejects_a_redefined_value_instead_of_hiding_it() -> None:
    body = "entry:\n  %a: i64 = add.i64 %n, 1:i64\n  %a: i64 = add.i64 %a, 1:i64\n  ret %a"
    with pytest.raises(ValueError, match="defined twice"):
        rig_to_wire_v2(body, "fn f(%n: i64) -> i64")


def test_compression_against_v3_compact_and_v4_wire() -> None:
    """Measured on the 19 reference bodies: v2 sits between explicit ASCII Rig and implicit Rig-Wire."""
    pairs = _all_reference_pairs()
    m = measure_wire_v2_compression(pairs)
    assert m["n_bodies"] == 19 and m["token_counter"] == "bpe_proxy"
    f = m["formats"]
    for key in ("chars", "nonws_chars", "tokens"):
        assert f["v4_wire"][key] < f["v4_wire_v2"][key] < f["v3_compact"][key], key

    # At least 35% fewer non-whitespace characters than v3_compact, keeping most of v1's saving.
    nonws = m["nonws_char_reduction_vs_v3_compact"]
    assert nonws["v4_wire_v2"] >= 0.35
    assert nonws["v4_wire_v2"] / nonws["v4_wire"] >= 0.70
    # In BPE-like tokens the explicit `vK =` costs more: about a quarter fewer tokens than v3_compact.
    tok = m["token_reduction_vs_v3_compact"]
    assert tok["v4_wire_v2"] >= 0.22
    assert m["wire_v2_share_of_wire_v1_token_savings"] >= 0.55

    # The price of explicitness is exactly one binding per value line and per block param.
    b = m["explicit_bindings"]
    assert b["value_lines"] > 400 and b["bound_block_params"] == b["block_params"] > 100
    assert m["native_tokens_per_op"]["v4_wire"] < m["native_tokens_per_op"]["v4_wire_v2"] < 5.0


def test_compression_with_the_real_qwen_bpe_tokenizer() -> None:
    if not TOKENIZER_JSON.is_file():
        pytest.skip("Rai tokenizer.json is not on this machine")
    tok = Qwen2BPETokenizer(TOKENIZER_JSON)
    m = measure_wire_v2_compression(_all_reference_pairs(), tok)
    assert m["token_counter"] == "tokenizer"
    red = m["token_reduction_vs_v3_compact"]
    assert red["v4_wire"] > red["v4_wire_v2"] >= 0.22
    assert m["wire_v2_share_of_wire_v1_token_savings"] >= 0.55
    # The stdlib proxy tracks the real tokenizer closely enough to be used when it is absent.
    proxy = measure_wire_v2_compression(_all_reference_pairs())
    assert abs(proxy["token_reduction_vs_v3_compact"]["v4_wire_v2"] - red["v4_wire_v2"]) < 0.05


def test_reply_fence_is_distinct_from_implicit_slot_rigwire() -> None:
    header = "fn f(%x: ptr, %n: i64) -> f32"
    wire = "v2 = load.f32 v0\nret v2"
    reply = f"Here you go.\n```{WIRE_V2_FENCE}\n{wire}\n```\n"
    assert extract_wire_v2_body(reply) == wire
    assert wire_v2_to_rig(extract_wire_v2_body(reply), header).strip() == "entry:\n  %v2: f32 = load.f32 %x\n  ret %v2"
    # An implicit-slot ```rigwire block is a different format and is not picked up.
    assert extract_wire_v2_body("```rigwire\nload.f32 v0\nret v2\n```") is None
    assert extract_wire_v2_body("```rig\nentry:\n  ret 0.0:f32\n```") is None
    assert f"```{WIRE_V2_FENCE} block" in SYSTEM_PROMPT_V4_WIRE_V2 and "vK = op.type args" in SYSTEM_PROMPT_V4_WIRE_V2


def test_measure_accepts_callable_token_counters() -> None:
    pairs = list(_all_reference_pairs().values())[:3]
    by_count = measure_wire_v2_compression(pairs, bpe_proxy_token_count)
    by_ids = measure_wire_v2_compression(pairs, lambda s: list(range(bpe_proxy_token_count(s))))
    assert by_count["formats"] == by_ids["formats"] == measure_wire_v2_compression(pairs)["formats"]
    with pytest.raises(TypeError):
        measure_wire_v2_compression(pairs, 3)
