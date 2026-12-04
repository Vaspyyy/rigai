"""Unit tests for compiler-derived constrained decoding, sampling, and RigTrace diagnostics."""

from __future__ import annotations

import array
import random
from pathlib import Path

from rigai.constrained_decode import (
    RIGC_VALUE_OPS_BY_RET_TYPE,
    RigConstrainedDecoder,
    VocabConstraintIndex,
)
from rigai.rig_source import parse_functions
from rigai.rig_trace import capture_buffer_oracle_trace, capture_compile_scope_trace
from rigai.riginfer_backend import RIGINFER_K_GQA_ATTN_SPLITKV_DEF, sample_next_token
from rigai.riginfer_stage2 import RIGINFER_STAGE2_REFERENCE_BODIES
from rigai.riginfer_suite import RIGINFER_REFERENCE_BODIES


def _make_mini_vocab_index() -> tuple[VocabConstraintIndex, dict[str, int]]:
    """Deterministic mini BPE-like vocab covering Rig tokens + adversarial invalid tokens."""
    toks = [
        "<eos>",
        "```", "rig", "\n", "\n\n", " ", "  ", ":", ": ", " =", " = ", ", ", "(", ")", "%",
        "entry", "entry:", "done", "done:", "loop", "work",
        "i64", "i32", "f32", "f64", "ptr", "bool", "f32x4", "f32x8", "i32x4", "i32x8", "u8x32",
        "i64z", "f16", "u32",
        "add", "sub", "mul", "load", "load16", "store", "lds_load", "lds_store", "sg_add",
        "ptradd", "elem_ptr", "br", "ret", "barrier", "call", "global_id",
        ".", ".f32", ".i64", ".i32", ".ptr", ".f32x4", ".bool",
        "add.f32", "add.i64", "load.f32", "store.f32", "lds_store.f32",
        "group_shared", "shuffz", "return", "let",
        "out", "x", "w", "n", "eps_bits", "acc", "v", "ghost", "0:i64", "1.0:f32",
    ]
    id_to_text = {i: t for i, t in enumerate(toks) if i != 0}
    tok_to_id = {t: i for i, t in enumerate(toks)}
    return VocabConstraintIndex(id_to_text, eos_token_id=0), tok_to_id


def test_constrained_decoder_blocks_hallucinated_ops_types_and_ssa() -> None:
    vidx, t2i = _make_mini_vocab_index()
    hdr = (
        "kernel fn k_rmsnorm(%out: ptr, %x: ptr, %w: ptr, %n: i64, %eps_bits: i64) -> void "
        "workgroup [256, 1, 1] shared [32]"
    )
    dec = RigConstrainedDecoder(vidx, hdr, mode="opcode_type_ssa")

    # 1. Statement head after 2-space indent: blocks group_shared, return, let; allows %, store.f32, barrier, br, ret
    a_stmt = dec.allowed_tokens("```rig\nentry:\n  ")
    assert a_stmt is not None
    assert t2i["group_shared"] not in a_stmt
    assert t2i["return"] not in a_stmt
    assert t2i["let"] not in a_stmt
    assert t2i["%"] in a_stmt
    assert t2i["lds_store.f32"] in a_stmt
    assert t2i["barrier"] in a_stmt
    assert t2i["br"] in a_stmt
    assert t2i["ret"] in a_stmt

    # 2. LHS type after `%v: `: allows f32/i64/ptr/f32x4; blocks i64z/f16/u32
    a_ty = dec.allowed_tokens("```rig\nentry:\n  %v: ")
    assert a_ty is not None
    assert t2i["f32"] in a_ty
    assert t2i["ptr"] in a_ty
    assert t2i["i64z"] not in a_ty
    assert t2i["f16"] not in a_ty
    assert t2i["u32"] not in a_ty

    # 3. RHS opcode for `%v: f32 = `: allows add.f32/load.f32; blocks add.i64, store.f32, group_shared, shuffz
    a_op = dec.allowed_tokens("```rig\nentry:\n  %v: f32 = ")
    assert a_op is not None
    assert t2i["add.f32"] in a_op
    assert t2i["load.f32"] in a_op
    assert t2i["add.i64"] not in a_op
    assert t2i["store.f32"] not in a_op
    assert t2i["group_shared"] not in a_op
    assert t2i["shuffz"] not in a_op

    # 4. RHS SSA operand for `load.f32 %`: requires dominating `ptr` var -> allows out/x/w, blocks ghost & i64 n!
    a_ssa = dec.allowed_tokens("```rig\nentry:\n  %v: f32 = load.f32 %")
    assert a_ssa is not None
    assert t2i["out"] in a_ssa
    assert t2i["x"] in a_ssa
    assert t2i["w"] in a_ssa
    assert t2i["ghost"] not in a_ssa
    assert t2i["n"] not in a_ssa

    # 5. LHS variable name is NOT restricted by RHS SSA mask (`  %` must return None!)
    assert dec.allowed_tokens("```rig\nentry:\n  %") is None

    # 6. After closing fence, only EOS / whitespace allowed
    a_done = dec.allowed_tokens("```rig\nentry:\n  ret\n```")
    assert a_done is not None
    assert 0 in a_done
    assert t2i["group_shared"] not in a_done


def test_constrained_decoder_v2_blocks_stage2_ladder_bugs() -> None:
    """Verify v2 rules block splat literal mismatch, sitofp f32, redefined LHS, and inline parens/opcodes."""
    toks = [
        "<eos>",
        "```", "rig", "\n", " ", "  ", ":", ": ", " = ", ", ", "(", ")", "%",
        "entry:", "i64", "i32", "f32", "f32x4", "i32x8", "i32x4",
        "splat.i32x8", "splat.f32x4", "sitofp.f32", "sub.f32x4", "mul.f32", "sar.i32x4", "zext",
        "4", "28", "0", "x", "n", "eps", "s0", "1", "gv", "z0", "up",
    ]
    vidx = VocabConstraintIndex({i: t for i, t in enumerate(toks) if i != 0}, eos_token_id=0)
    t2i = {t: i for i, t in enumerate(toks)}

    # 1. splat.i32x8 4: -> allows i64, blocks i32/f32
    d1 = RigConstrainedDecoder(vidx, "fn f(%n: i64) -> f32", mode="opcode_type_ssa")
    a1 = d1.allowed_tokens("```rig\nentry:\n  %z4: i32x8 = splat.i32x8 4:")
    assert a1 is not None and t2i["i64"] in a1 and t2i["i32"] not in a1 and t2i["f32"] not in a1

    # 2. sitofp.f32 % -> allows i64 %n, blocks f32 %eps
    d2 = RigConstrainedDecoder(vidx, "fn f(%n: i64, %eps: f32) -> f32", mode="opcode_type_ssa")
    a2 = d2.allowed_tokens("```rig\nentry:\n  %e: f32 = sitofp.f32 %")
    assert a2 is not None and t2i["n"] in a2 and t2i["eps"] not in a2

    # 3. Redefined LHS `%s0` -> blocks `:`, allows fresh suffix `1`
    d3 = RigConstrainedDecoder(vidx, "fn f(%x: f32) -> f32", mode="opcode_type_ssa")
    a3 = d3.allowed_tokens("```rig\nentry:\n  %s0: f32 = mul.f32 %x, %x\n  %s0")
    assert a3 is not None and t2i[":"] not in a3 and t2i["1"] in a3

    # 4. Vector/scalar arg-start -> blocks `(` and `zext`, allows `%` (and scalar shift count on sar.i32x4)
    d4 = RigConstrainedDecoder(vidx, "fn f(%z0: f32, %gv: f32x4, %up: i32x4) -> f32x4", mode="opcode_type_ssa")
    a4 = d4.allowed_tokens("```rig\nentry:\n  %v: f32x4 = splat.f32x4 ")
    assert a4 is not None and t2i["("] not in a4 and t2i["%"] in a4
    a5 = d4.allowed_tokens("```rig\nentry:\n  %ng: f32x4 = sub.f32x4 ")
    assert a5 is not None and t2i["zext"] not in a5 and t2i["0"] not in a5 and t2i["%"] in a5
    a6 = d4.allowed_tokens("```rig\nentry:\n  %q: i32x4 = sar.i32x4 %up, ")
    assert a6 is not None and t2i["28"] in a6 and t2i["%"] in a6


def test_isa_table_covers_all_riginfer_reference_ops() -> None:
    """Every opcode in all 18 RigInfer references + k_gqa_attn must exist in our rigc ISA table."""
    repo = Path(__file__).resolve().parents[1]
    hdrs: dict[str, str] = {}
    for fx in (repo / "fixtures" / "riginfer").glob("*.rig"):
        for name, fn in parse_functions(fx.read_text(encoding="utf-8")).items():
            hdrs[name] = fn.header

    all_bodies = list(RIGINFER_REFERENCE_BODIES.items()) + list(RIGINFER_STAGE2_REFERENCE_BODIES.items())
    k_hdr, k_body = RIGINFER_K_GQA_ATTN_SPLITKV_DEF.split("{\n", 1)
    all_bodies.append(("k_gqa_attn", k_body.rsplit("}", 1)[0].strip()))
    hdrs["k_gqa_attn"] = k_hdr.strip()

    for name, body in all_bodies:
        if name not in hdrs:
            continue
        for ln in body.splitlines():
            s = ln.strip()
            if s.startswith("%") and " = " in s:
                lhs, rhs = s.split(" = ", 1)
                ty = lhs.split(":", 1)[1].strip()
                op = rhs.split()[0].strip()
                assert op in RIGC_VALUE_OPS_BY_RET_TYPE[ty], f"{name}: missing {op} for {ty}"


def test_sample_next_token_mask_greedy_and_temp() -> None:
    logits = array.array("f", [1.0, 10.0, 5.0, 4.9, -2.0])
    # Unmasked greedy picks 1
    assert sample_next_token(logits, temperature=0.0) == 1
    # Masked greedy excludes 1 -> picks 2
    assert sample_next_token(logits, temperature=0.0, allowed_tokens=frozenset({0, 2, 3})) == 2
    # Repetition penalty demotes 1 below 2
    assert sample_next_token(logits, temperature=0.0, repetition_penalty=3.0, recent_tokens=(1,)) == 2
    # Sampled with temperature > 0 stays inside allowed_tokens and produces variety
    rng = random.Random(42)
    picks = {
        sample_next_token(logits, temperature=0.9, top_p=0.95, top_k=3, rng=rng, allowed_tokens=frozenset({2, 3}))
        for _ in range(25)
    }
    assert picks == {2, 3}


def test_buffer_and_compile_rig_traces() -> None:
    tr = capture_buffer_oracle_trace(
        "fn foo(%out: ptr, %x: ptr, %n: i64) -> f32",
        "entry:\n  %v: f32 = load.f32 %x\n  ret %v\n",
        failing_input={"case": 0, "row": 1},
        expected=2.5,
        actual=5.0,
        summary="mismatch",
    )
    assert tr.ok and tr.trace_text is not None
    assert "ratio=2" in tr.trace_text
    assert "power-of-two" in tr.trace_text

    ctr = capture_compile_scope_trace(
        "kernel fn k_rmsnorm(%out: ptr, %x: ptr, %n: i64) -> void",
        "entry:\n  %v: f32 = group_shared %x\n  ret\n",
        {"err": "syntax", "got": "group_shared"},
    )
    assert ctr.ok and ctr.trace_text is not None
    assert "%out:ptr" in ctr.trace_text
    assert "valid `f32` ops" in ctr.trace_text


def test_declaration_collisions_across_bpe_boundaries() -> None:
    pieces = [":", "x: f32", "%x:", "  %x:", "nish:", "finish(", "1:", "ending:",
              "):", "lo", "op(%a: f32, %x:", "op(%a: f32, %a:"]
    vocab = VocabConstraintIndex(dict(enumerate(pieces, 1)), 0)
    decoder = RigConstrainedDecoder(vocab, "fn f(%x: ptr) -> void")
    start = "entry:\n  br finish\nfinish:\n  br loop\n"

    def permits(active: str, piece: str) -> bool:
        mask = decoder.allowed_tokens(start + active)
        return mask is None or pieces.index(piece) + 1 in mask

    for active, piece in [
        ("loop(%a: f32, %x", ":"), ("loop(%a: f32, %", "x: f32"),
        ("loop(", "%x:"), ("loop(%a: f32, %a", ":"), ("lo", "op(%a: f32, %x:"),
        ("lo", "op(%a: f32, %a:"), ("  %", "x: f32"), ("", "  %x:"),
        ("", "finish("), ("fi", "nish:"), ("finish align(16", "):"),
    ]:
        assert not permits(active, piece), (active, piece)
    assert permits("loop(%x", "1:")
    assert permits("finish", "ending:")


def test_blocks_printf_pct_dot_and_inline_parens_in_br_args() -> None:
    pieces = ["%.", " %.", "%v", " %v", "(", " (", ")", "0:f32", "$C", "reduce"]
    vocab = VocabConstraintIndex(dict(enumerate(pieces, 1)), 0)
    dec = RigConstrainedDecoder(vocab, "fn f(%a: f32x4, %i: i64) -> void")
    base = "entry:\n  %v: f32x4 = add.f32x4 %a, %a\n"

    def permits(active: str, piece: str) -> bool:
        mask = dec.allowed_tokens(base + active)
        return mask is None or pieces.index(piece) + 1 in mask

    # Rung 5 regression: forbid C printf `%.` token at vector/scalar operand start
    assert not permits("  %r: f32x4 = mul.f32x4 %v, ", "%.")
    assert not permits("  %r: f32x4 = mul.f32x4 %v,", " %.")
    assert permits("  %r: f32x4 = mul.f32x4 %v, ", "%v")
    assert permits("  %r: f32x4 = mul.f32x4 %v,", " %v")

    # Rung 4 regression: forbid inline `(reduce.f32x4 ...)` inside `br target(...)` args
    assert not permits("  br loop(%i, ", "(")
    assert not permits("  br loop(%i,", " (")
    assert not permits("  br loop(%i, ", "reduce")
    assert not permits("  br loop(", "(")
    assert permits("  br loop(%i, ", "%v")
    assert permits("  br loop(%i, ", "0:f32")
    assert permits("  br loop(%i, ", "$C")
    assert permits("  br loop(", ")")
