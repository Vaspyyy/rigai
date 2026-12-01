"""Unit & real-`rigc` oracle tests for Rig-Wire bidirectional codec and Wave-2 ISA sugar/desugarer."""

from __future__ import annotations

import tempfile
from pathlib import Path

from rigai.compiler import compile_rig, default_rigc_bin, ensure_entry_wrapper
from rigai.oracles import run_oracle
from rigai.rig_source import parse_functions, replace_function_body
from rigai.rig_wire import (
    count_native_wire_tokens,
    count_ssa_instructions,
    rig_to_wire,
    wire_to_rig,
)
from rigai.riginfer_suite import (
    RIGINFER_FIXTURE,
    RIGINFER_NODE_SPECS,
    RIGINFER_REFERENCE_BODIES,
    run_riginfer_outer_oracle,
)
from rigai.wave2_isa import WAVE2_CANDIDATES, desugar_wave2_ops, sugar_wave2_ops

ALL_W2 = frozenset(c.name for c in WAVE2_CANDIDATES)


def test_rig_wire_roundtrip_all_9_riginfer_oracles_and_outer_e2e() -> None:
    rb = default_rigc_bin()
    src = RIGINFER_FIXTURE.read_text(encoding="utf-8")
    fns = parse_functions(src)

    rt_src = src
    tot_ascii_bytes = 0
    tot_wire_bytes = 0
    tot_ops = 0
    tot_native_toks = 0

    for spec in RIGINFER_NODE_SPECS:
        body = RIGINFER_REFERENCE_BODIES[spec.fn_name]
        hdr = fns[spec.fn_name].header
        wire = rig_to_wire(body, hdr)
        decoded = wire_to_rig(wire, hdr)
        # Strict idempotence check
        assert rig_to_wire(decoded, hdr) == wire

        rt_src, _ = replace_function_body(rt_src, spec.fn_name, decoded)
        tot_ascii_bytes += len(body)
        tot_wire_bytes += len(wire)
        tot_ops += count_ssa_instructions(body)
        tot_native_toks += count_native_wire_tokens(wire)

    # Rig-Wire achieves ~50% raw byte reduction and ~3.4 native tokens/op
    assert tot_wire_bytes < tot_ascii_bytes * 0.55
    assert 2.5 <= (tot_native_toks / tot_ops) <= 4.0

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / RIGINFER_FIXTURE.name
        p.write_text(rt_src, encoding="utf-8")
        for spec in RIGINFER_NODE_SPECS:
            res = run_oracle(spec.check_name, rb, p, p.name, timeout_s=3.0)
            assert res.passed, f"Rig-Wire round-trip failed unit oracle {spec.fn_name}: {res.summary}"
        outer = run_riginfer_outer_oracle(rb, p)
        assert outer["passed"], outer


def test_rig_wire_preserves_attrs_and_simd_ops() -> None:
    hdr = "fn simd_loop(%a: ptr, %n: i64) -> f32x4 effects [pure] {"
    body = """entry:
  %z: f32x4 = splat.f32x4 0.0:f32
  br loop(0:i64, %z)
loop(%i: i64, %acc: f32x4 @reduce) @unroll(4):
  %off: i64 = mul.i64 %i, 16:i64
  %p: ptr = ptradd.ptr %a, %off
  %v: f32x4 = loadu.f32x4 %p
  %sw: f32x4 = swizzle.f32x4 %v, yzxw
  %acc2: f32x4 = add.f32x4 %acc, %sw
  %i2: i64 = add.i64 %i, 1:i64
  %m: bool = lt.i64 %i2, %n
  br.prob(0.9) %m, loop(%i2, %acc2), done(%acc2)
done(%r: f32x4):
  ret %r"""
    wire = rig_to_wire(body, hdr)
    assert "@unroll(4)" in wire
    assert "@reduce" in wire
    assert "br.prob(0.9)" in wire
    decoded = wire_to_rig(wire, hdr)
    assert rig_to_wire(decoded, hdr) == wire

    rb = default_rigc_bin()
    full_src = f"{hdr}{decoded}}}\n"
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "simd.rig"
        p.write_text(full_src, encoding="utf-8")
        ent = ensure_entry_wrapper(Path(td), p)
        comp = compile_rig(rb, ent, Path(td) / "bin")
        assert comp.ok, comp.stderr_raw


def test_wave2_sugar_desugar_and_rig_wire_composition_roundtrip() -> None:
    rb = default_rigc_bin()
    src = RIGINFER_FIXTURE.read_text(encoding="utf-8")
    fns = parse_functions(src)

    # Also test clamp + abs + min_max + neg + not_bool explicitly on a synthetic pure Rig fn!
    syn_hdr = "fn test_w2(%x: i64, %lo: i64, %hi: i64, %b: bool) -> i64 effects [pure] {"
    syn_body = """entry:
  %c1: bool = lt.i64 %x, %lo
  %m1: i64 = select.i64 %c1, %lo, %x
  %c2: bool = gt.i64 %m1, %hi
  %cl: i64 = select.i64 %c2, %hi, %m1
  %nx: i64 = sub.i64 0:i64, %cl
  %isneg: bool = lt.i64 %cl, 0:i64
  %ab: i64 = select.i64 %isneg, %nx, %cl
  %lt2: bool = lt.i64 %ab, %hi
  %mn: i64 = select.i64 %lt2, %ab, %hi
  %negm: i64 = sub.i64 0:i64, %mn
  %nb: bool = xor.bool %b, 1:bool
  %bi: i64 = zext.i64 %nb
  %out: i64 = add.i64 %negm, %bi
  ret %out"""
    sug, hits = sugar_wave2_ops(syn_body, ALL_W2)
    assert hits["clamp"] == 1
    assert hits["abs"] == 1
    assert hits["min_max"] == 1
    assert hits["neg"] == 1
    assert hits["not_bool"] == 1
    assert "clamp.i64" in sug and "abs.i64" in sug and "min.i64" in sug and "neg.i64" in sug and "not.bool" in sug
    # Compose Wave-2 -> Rig-Wire -> Wave-2 -> Desugar -> rigc compile!
    w_w2 = rig_to_wire(sug, syn_hdr)
    d_w2 = wire_to_rig(w_w2, syn_hdr)
    desug = desugar_wave2_ops(d_w2)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "w2.rig"
        p.write_text(f"{syn_hdr}{desug}}}\n", encoding="utf-8")
        ent = ensure_entry_wrapper(Path(td), p)
        comp = compile_rig(rb, ent, Path(td) / "w2_bin")
        assert comp.ok, comp.stderr_raw

    # Composed Rig -> Wave-2 Sugar -> Rig-Wire -> Wave-2 Decode -> Desugar -> ALL 9 RigInfer Oracles + Outer E2E!
    rt_src = src
    tot_ep_hits = 0
    tot_gid_hits = 0
    for spec in RIGINFER_NODE_SPECS:
        body = RIGINFER_REFERENCE_BODIES[spec.fn_name]
        hdr = fns[spec.fn_name].header
        sug_b, h = sugar_wave2_ops(body, ALL_W2)
        tot_ep_hits += h["elem_ptr"]
        tot_gid_hits += h["global_id_typed"]
        w = rig_to_wire(sug_b, hdr)
        dec_w2 = wire_to_rig(w, hdr)
        desug_b = desugar_wave2_ops(dec_w2)
        rt_src, _ = replace_function_body(rt_src, spec.fn_name, desug_b)

    assert tot_ep_hits >= 10
    assert tot_gid_hits == 1
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / RIGINFER_FIXTURE.name
        p.write_text(rt_src, encoding="utf-8")
        for spec in RIGINFER_NODE_SPECS:
            res = run_oracle(spec.check_name, rb, p, p.name, timeout_s=3.0)
            assert res.passed, f"Wave2+RigWire round-trip failed on {spec.fn_name}: {res.summary}"
        outer = run_riginfer_outer_oracle(rb, p)
        assert outer["passed"], outer
