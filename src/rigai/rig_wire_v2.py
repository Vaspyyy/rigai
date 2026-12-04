"""Rig-Wire v2 (`v4_wire_v2`): explicit-LHS compact neural IR codec for Rig typed-SSA.

Why v2 exists
-------------
`Rig-Wire` v1 (`rigai.rig_wire`, prompt version `v4_wire`) numbers SSA slots *implicitly*: the
k-th value-producing line silently becomes `v{p+k}`. On 30-100 line kernels a model has to count
lines to know which slot `v17` is, and that counting drifts (`0/9` compile on the 1.5B worker,
`0.0%` accuracy on slots `v15+`). Fully explicit ASCII SSA (`v3_compact`) fixes the drift but
costs about 2x the tokens.

Rig-Wire v2 keeps every compact token of v1 and puts the binding back:

    v4 = load16.f32 v3        value op: the LHS slot is written out, never counted
    @1 v5:i64 v6:f32          block params show their `vK:type` binding
    store.f32 v0 v4           void statements have NO `vK =` prefix
    br v7 @1(v8 v9) @2        terminators and targets are unchanged from v1

Kept from v1: implicit `@0` entry block, `@k` block markers, result types inferred from
`op.type` (`call.<ret>` / `icall.<ret>` for calls, `op:type` only when inference is impossible),
literal type suffixes inferred from the opcode / `ret` type / target block params, and no
commas, colons, `%` sigils or indentation.

Round trip
----------
`rig_to_wire_v2` -> `wire_v2_to_rig` always yields canonical Rig that `rigc` accepts with the
same semantics (value and label names are normalised to `%vK` / `bK`), and
`rig_to_wire_v2(wire_v2_to_rig(w)) == w` for canonical wire text.

The decoder does not require slots to be numbered sequentially: any unique `vK` is accepted, so
a model that skips or reorders numbers still decodes. What it rejects, with a line number and a
fix hint, is exactly what explicit bindings make checkable before `rigc` runs: a duplicate or
redefined LHS, a use before the definition, a value op without an LHS, a void statement with
one, a block param without `vK:type`, and a branch whose argument count does not match.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Iterable, Mapping

from rigai.constrained_decode import RIGC_ALL_VALUE_OPS, RIGC_TYPE_SET, RIGC_VOID_STMTS
from rigai.rig_source import RigSourceError, validate_candidate_body
from rigai.rig_wire import (
    _ASSIGN_RE,
    _BLOCK_HDR_RE,
    _BR_COND_RE,
    _BR_UNCOND_RE,
    _CALL_EXPR_RE,
    _PLAIN_NUM_RE,
    _RET_RE,
    _TYPED_LIT_RE,
    _expected_literal_type_for_op,
    _infer_op_result_type,
    _parse_block_params_with_attrs,
    _split_commas,
    _split_target,
    _split_wire_tokens,
    count_native_wire_tokens,
    count_ssa_instructions,
    parse_fn_header_sig,
    rig_to_wire,
)

WIRE_V2_PROMPT_VERSION = "v4_wire_v2"
# Answers are fenced as ```rigwire2 so a parser can tell them from implicit-slot ```rigwire.
WIRE_V2_FENCE = "rigwire2"
SYSTEM_PROMPT_V4_WIRE_V2 = """You are Rai Nano 3, a specialized Rig-Wire v2 typed-SSA worker (`rigc` Wave 2).
Format: implicit entry `@0`; extra blocks `@k vK:type ...` (block params name their slot); params are `v0..v{p-1}`.
Every value op names its slot: `vK = op.type args` (fresh K, never reused). Void statements (`store.*`, `store16.*`, `lds_store.*`, `barrier`, `check`), `br` and `ret` have no `vK =`.
No `%`, `,` or result types: the type comes from `op.type` (`call.<ret>` for calls); literals drop their suffix when the op fixes it.
Wave 2 ops: `elem_ptr.{i32,f32,i64,f64,ptr,f32x4,f32x8}`, `min/max/umin/umax.{i64,i32}`, `clamp.{i64,i32,f32,f64}`, `uclamp.{i64,i32}`, `abs.{i64,i32}`.
If all required semantics are specified (including preconditions/`require`), output ONLY the replacement body in a ```rigwire2 block (no `fn` header or `{}`).
ONLY if a required semantic choice is genuinely unspecified (missing empty sentinel, rounding, layout/order, overflow/tie/boundary rule), output ONE line: CLARIFY: <concise question>"""

_WIRE_V2_FENCE_RE = re.compile(r"```" + WIRE_V2_FENCE + r"[ \t]*\n(.*?)```", re.DOTALL)


def extract_wire_v2_body(text: str) -> str | None:
    """The body of the first ```rigwire2 block in a worker reply, or None when there is none."""
    m = _WIRE_V2_FENCE_RE.search(text)
    return m.group(1).strip("\n") if m else None

_SLOT_RE = re.compile(r"^v(?:0|[1-9]\d*)$")
_ICALL_EXPR_RE = re.compile(r"^icall\s+(?P<fp>%[A-Za-z_][A-Za-z0-9_]*)\s*\((?P<args>[^)]*)\)\s*$")
_PREFETCH_TAIL_RE = re.compile(r"^(?P<opnd>.*?)\s+(?P<hint>@prefetch\([^)]*\))$")
_TARGET_RE = re.compile(r"^@(\d+)(?:\((.*)\))?$")
_OP_WORD_RE = re.compile(r"^[a-z][a-z0-9_]*(?:\.[A-Za-z0-9_]+)*(?:\.prob\([^)]*\))?(?::[a-z0-9]+)?$")
_VOID_PREFIXES = (
    "store.", "store8.", "store16.", "store32.", "storeu.", "store3.",
    "lds_store.", "imgstore", "atomic_store.",
)
_VOID_WORDS = frozenset({"barrier", "fence", "check", "mxcsr_set"})
_GPU_ID_OPS = frozenset({"global_id", "local_id", "group_id"})


class RigWireV2Error(RigSourceError):
    """Malformed Rig-Wire v2 text. The message names the line and how to fix it."""


def _is_void_op(op: str) -> bool:
    base = op.split(":", 1)[0]
    return base in _VOID_WORDS or base in RIGC_VOID_STMTS or base.startswith(_VOID_PREFIXES)


def _is_known_value_op(op: str) -> bool:
    base = op.split(":", 1)[0]
    if base in ("call", "icall") or _is_void_op(base):
        return False
    if base.startswith(("call.", "icall.")) or base in RIGC_ALL_VALUE_OPS:
        return True
    try:
        _infer_op_result_type(base)
    except RigSourceError:
        return False
    return True


def _literal_type(op: str, arg_idx: int) -> str | None:
    """Literal type implied by `op` at `arg_idx` (v1 table plus the `.i32` id ops)."""
    if op.split(".", 1)[0] in _GPU_ID_OPS:
        return "i64"
    return _expected_literal_type_for_op(op, arg_idx)


def _result_type(op: str) -> str | None:
    if op.startswith("icall."):
        return op.split(".", 1)[1]
    try:
        return _infer_op_result_type(op)
    except RigSourceError:
        return None


# ---------------------------------------------------------------------------
# Encoder: canonical Rig body -> Rig-Wire v2
# ---------------------------------------------------------------------------

def rig_to_wire_v2(rig_body: str, fn_header: str) -> str:
    """Losslessly encode a canonical Rig function body into explicit-LHS Rig-Wire v2."""
    sig = parse_fn_header_sig(fn_header)
    lines = validate_candidate_body(rig_body).strip("\n").splitlines()

    block_ids: dict[str, int] = {}
    block_param_types: dict[str, list[str]] = {}
    for ln in lines:
        bm = _BLOCK_HDR_RE.match(ln)
        if bm:
            lbl = bm.group("label")
            if lbl in block_ids:
                raise RigSourceError(f"Duplicate block label '{lbl}' in Rig body")
            block_ids[lbl] = len(block_ids)
            p_raw = bm.group("params") or ""
            block_param_types[lbl] = (
                [ty for _, ty, _ in _parse_block_params_with_attrs(p_raw)] if p_raw.strip() else []
            )

    val_map: dict[str, str] = {}
    next_slot = 0

    def _define(name: str) -> str:
        nonlocal next_slot
        if name in val_map:
            raise RigSourceError(f"SSA value '{name}' is defined twice in the Rig body")
        slot = f"v{next_slot}"
        next_slot += 1
        val_map[name] = slot
        return slot

    for pname, _pty in sig.params:
        _define(pname)

    def _operand(tok: str, lit_ty: str | None) -> str:
        t = tok.strip()
        hint = ""
        pm = _PREFETCH_TAIL_RE.match(t)
        if pm:
            t = pm.group("opnd").strip()
            hint = " " + re.sub(r"\s+", "", pm.group("hint"))
        if t.startswith("%"):
            if t not in val_map:
                raise RigSourceError(f"Undefined SSA value '{t}' during Rig -> Rig-Wire v2 encoding")
            return val_map[t] + hint
        if _SLOT_RE.match(t):
            raise RigSourceError(
                f"Bare word '{t}' would be read back as an SSA slot; Rig-Wire v2 cannot encode it"
            )
        m = _TYPED_LIT_RE.match(t)
        if m and lit_ty is not None and m.group("ty") == lit_ty:
            return m.group("val") + hint
        return t + hint

    def _target(tgt: str) -> str:
        lbl, targs = _split_target(tgt)
        if lbl not in block_ids:
            raise RigSourceError(f"Unknown branch target label '{lbl}'")
        if not targs:
            return f"@{block_ids[lbl]}"
        ptys = block_param_types.get(lbl, [])
        enc = [_operand(a, ptys[i] if i < len(ptys) else None) for i, a in enumerate(targs)]
        return f"@{block_ids[lbl]}({' '.join(enc)})"

    out: list[str] = []
    for ln in lines:
        bm = _BLOCK_HDR_RE.match(ln)
        if bm:
            bid = block_ids[bm.group("label")]
            p_raw = bm.group("params") or ""
            attrs = (bm.group("attrs") or "").strip()
            toks = [f"@{bid}"]
            for pname, pty, pattr in (_parse_block_params_with_attrs(p_raw) if p_raw.strip() else []):
                slot = _define(pname)
                toks.append(f"{slot}:{pty}/{pattr}" if pattr else f"{slot}:{pty}")
            if attrs:
                toks.append(f"[{attrs}]")
            if bid == 0 and len(toks) == 1:
                continue  # implicit entry block
            out.append(" ".join(toks))
            continue

        brc = _BR_COND_RE.match(ln)
        if brc:
            cond = _operand(brc.group("cond"), "bool")
            out.append(
                f"br{brc.group('prob') or ''} {cond} {_target(brc.group('t1'))} {_target(brc.group('t2'))}"
            )
            continue

        bru = _BR_UNCOND_RE.match(ln)
        if bru:
            out.append(f"br {_target(bru.group('target'))}")
            continue

        rm = _RET_RE.match(ln)
        if rm:
            rv = rm.group("val")
            out.append("ret" if not rv else f"ret {_operand(rv, sig.ret_type)}")
            continue

        am = _ASSIGN_RE.match(ln)
        if am:
            lhs, ty, rhs = am.group("lhs"), am.group("ty"), am.group("rhs")
            cm = _CALL_EXPR_RE.match(rhs)
            im = _ICALL_EXPR_RE.match(rhs)
            if cm:
                args = [_operand(a, None) for a in _split_commas(cm.group("args"))]
                rhs_w = " ".join([f"call.{ty}", cm.group("fn")] + args)
            elif im:
                args = [_operand(a, None) for a in _split_commas(im.group("args"))]
                rhs_w = " ".join([f"icall.{ty}", _operand(im.group("fp"), None)] + args)
            elif rhs.startswith("str ") or rhs == "str":
                rhs_w = rhs if ty == "ptr" else f"str:{ty}{rhs[3:]}"
            else:
                parts = rhs.split(None, 1)
                op = parts[0]
                raw_args = _split_commas(parts[1]) if len(parts) > 1 else []
                wire_op = op if _result_type(op) == ty else f"{op}:{ty}"
                args = [_operand(a, _literal_type(op, i)) for i, a in enumerate(raw_args)]
                rhs_w = " ".join([wire_op] + args)
            # Operands are encoded before the LHS is bound: a value can never refer to itself.
            out.append(f"{_define(lhs)} = {rhs_w}")
            continue

        st = ln.strip()
        cm_void = _CALL_EXPR_RE.match(st)
        if cm_void:
            args = [_operand(a, None) for a in _split_commas(cm_void.group("args"))]
            out.append(" ".join(["call", cm_void.group("fn")] + args))
            continue
        im_void = _ICALL_EXPR_RE.match(st)
        if im_void:
            args = [_operand(a, None) for a in _split_commas(im_void.group("args"))]
            out.append(" ".join(["icall", _operand(im_void.group("fp"), None)] + args))
            continue

        parts = st.split(None, 1)
        op = parts[0]
        raw_args = _split_commas(parts[1]) if len(parts) > 1 else []
        args = [_operand(a, _literal_type(op, i)) for i, a in enumerate(raw_args)]
        out.append(" ".join([op] + args))

    return "\n".join(out)


# ---------------------------------------------------------------------------
# Decoder: Rig-Wire v2 -> canonical Rig body
# ---------------------------------------------------------------------------

def _err(line_no: int, text: str, why: str) -> RigWireV2Error:
    return RigWireV2Error(f"Rig-Wire v2 line {line_no}: {why} (line: '{text}')")


def wire_v2_to_rig(wire_v2_text: str, fn_header: str) -> str:
    """Decode explicit-LHS Rig-Wire v2 back into a canonical, `rigc`-valid Rig body."""
    sig = parse_fn_header_sig(fn_header)
    w_lines = [(no, ln.strip()) for no, ln in enumerate(wire_v2_text.splitlines(), start=1) if ln.strip()]
    if not w_lines:
        raise RigWireV2Error("Empty Rig-Wire v2 body")

    # --- Pass 1: every definition (params, block params, `vK =` lines) and every block header ---
    defined_at: dict[str, tuple[int, str]] = {}
    slot_name: dict[str, str] = {}
    used_names: set[str] = set()
    for i, (pname, pty) in enumerate(sig.params):
        slot = f"v{i}"
        defined_at[slot] = (0, f"function parameter {pname}: {pty}")
        slot_name[slot] = pname
        used_names.add(pname)

    def _bind(slot: str, line_no: int, text: str, what: str) -> None:
        if slot in defined_at:
            prev_no, prev_what = defined_at[slot]
            where = "the function header" if prev_no == 0 else f"line {prev_no}"
            raise _err(
                line_no,
                text,
                f"duplicate LHS '{slot}': already defined in {where} as {prev_what}; an SSA slot is "
                f"assigned exactly once, use a fresh slot number",
            )
        defined_at[slot] = (line_no, what)
        cand = f"%{slot}"
        if cand in used_names:
            cand = f"%w{slot[1:]}"
            while cand in used_names:
                cand += "_"
        used_names.add(cand)
        slot_name[slot] = cand

    blocks: dict[int, list[tuple[str, str, str]]] = {0: []}
    block_line: dict[int, int] = {}
    block_attrs: dict[int, str] = {}
    parsed: list[tuple[int, str, list[str], str | None, str]] = []  # (no, text, toks, lhs, kind)

    for idx, (no, text) in enumerate(w_lines):
        toks = _split_wire_tokens(text)
        head = toks[0]
        if head.startswith("@"):
            if not re.fullmatch(r"@\d+", head):
                raise _err(no, text, f"malformed block marker '{head}': expected '@k' with a block number")
            bid = int(head[1:])
            if bid in block_line:
                raise _err(no, text, f"duplicate block '@{bid}' (first declared on line {block_line[bid]})")
            if bid == 0 and idx != 0:
                raise _err(no, text, "'@0' is the implicit entry block and may only be the first line")
            block_line[bid] = no
            params: list[tuple[str, str, str]] = []
            for t in toks[1:]:
                if t.startswith("[") and t.endswith("]"):
                    block_attrs[bid] = t[1:-1].strip()
                    continue
                pm = re.fullmatch(r"(?P<slot>[^:/\s]+):(?P<ty>[^/\s]+)(?:/(?P<attr>.+))?", t)
                if not pm or not _SLOT_RE.match(pm.group("slot")):
                    raise _err(
                        no,
                        text,
                        f"malformed block param '{t}': Rig-Wire v2 block params carry an explicit binding "
                        f"'vK:type' (for example '@{bid} v5:i64 v6:f32')",
                    )
                if pm.group("ty") not in RIGC_TYPE_SET:
                    raise _err(no, text, f"unknown type '{pm.group('ty')}' in block param '{t}'")
                _bind(pm.group("slot"), no, text, f"a param of block @{bid} ({pm.group('ty')})")
                params.append((pm.group("slot"), pm.group("ty"), pm.group("attr") or ""))
            blocks[bid] = params
            parsed.append((no, text, toks, None, "block"))
            continue

        lhs: str | None = None
        if len(toks) >= 2 and toks[1] == "=":
            lhs, toks = toks[0], toks[2:]
        elif "=" in head and not head.startswith('"'):
            lhs, rest = head.split("=", 1)
            toks = ([rest] if rest else []) + toks[1:]
        elif head == "=":
            raise _err(no, text, "missing LHS slot before '=' (expected 'vK = op ...')")
        if lhs is not None:
            if not _SLOT_RE.match(lhs):
                raise _err(no, text, f"malformed LHS '{lhs}': expected a slot 'vK' (for example 'v7 = add.i64 v1 v2')")
            if not toks:
                raise _err(no, text, f"'{lhs} =' has no operation after '='")
            _bind(lhs, no, text, f"the result of '{toks[0]}'")
        elif _SLOT_RE.match(head):
            raise _err(no, text, f"missing '=' after LHS slot '{head}' (expected '{head} = op ...')")
        parsed.append((no, text, toks, lhs, "stmt"))

    # --- Pass 2: decode in order, checking every use against what is defined so far ---
    live: set[str] = {f"v{i}" for i in range(len(sig.params))}

    def _operand(tok: str, lit_ty: str | None, no: int, text: str) -> str:
        t = tok.strip()
        if _SLOT_RE.match(t):
            if t not in defined_at:
                raise _err(no, text, f"use of undefined slot '{t}': no line binds '{t} = ...' and it is not a param")
            if t not in live:
                raise _err(
                    no,
                    text,
                    f"slot '{t}' is used before its definition on line {defined_at[t][0]}; values must be "
                    f"defined textually before use",
                )
            return slot_name[t]
        if t.startswith("%"):
            raise _err(no, text, f"'{t}' is ASCII Rig syntax; Rig-Wire v2 operands are slots 'vK' without '%'")
        if _TYPED_LIT_RE.match(t):
            return t
        if lit_ty is not None and _PLAIN_NUM_RE.match(t):
            val = t
            if lit_ty in ("f32", "f64") and not t.lower().startswith(("0x", "-0x")):
                if "." not in val and "e" not in val and "E" not in val:
                    val += ".0"
            return f"{val}:{lit_ty}"
        return t

    def _operands(op: str, raw: list[str], no: int, text: str, *, typed: bool = True) -> list[str]:
        out_ops: list[str] = []
        for a in raw:
            if a.startswith("@prefetch("):
                if not out_ops:
                    raise _err(no, text, "'@prefetch(...)' must follow a load operand")
                out_ops[-1] += " " + a.replace(",", ", ").replace(",  ", ", ")
                continue
            lit_ty = _literal_type(op, len(out_ops)) if typed else None
            out_ops.append(_operand(a, lit_ty, no, text))
        return out_ops

    def _label(bid: int) -> str:
        return "entry" if bid == 0 else f"b{bid}"

    def _target(tok: str, no: int, text: str) -> str:
        m = _TARGET_RE.match(tok)
        if not m:
            raise _err(no, text, f"malformed branch target '{tok}': expected '@k' or '@k(arg ...)'")
        bid = int(m.group(1))
        if bid not in blocks or (bid != 0 and bid not in block_line):
            raise _err(no, text, f"branch to undeclared block '@{bid}'")
        raw = _split_wire_tokens(m.group(2)) if m.group(2) and m.group(2).strip() else []
        params = blocks[bid]
        if len(raw) != len(params):
            want = " ".join(f"{s}:{t}" for s, t, _ in params) or "no params"
            raise _err(
                no,
                text,
                f"block '@{bid}' takes {len(params)} argument(s) ({want}) but the branch passes {len(raw)}",
            )
        if not raw:
            return _label(bid)
        dec = [_operand(a, params[i][1], no, text) for i, a in enumerate(raw)]
        return f"{_label(bid)}({', '.join(dec)})"

    out: list[str] = []
    if parsed[0][4] != "block" or parsed[0][2][0] != "@0":
        out.append("entry:")

    for no, text, toks, lhs, kind in parsed:
        if kind == "block":
            bid = int(toks[0][1:])
            decl = []
            for slot, ty, attr in blocks[bid]:
                live.add(slot)
                decl.append(f"{slot_name[slot]}: {ty} {attr}" if attr else f"{slot_name[slot]}: {ty}")
            attrs = f" {block_attrs[bid]}" if block_attrs.get(bid) else ""
            out.append(f"{_label(bid)}{'(' + ', '.join(decl) + ')' if decl else ''}{attrs}:")
            continue

        head = toks[0]
        if not _OP_WORD_RE.match(head):
            hint = " (this looks like ASCII Rig, not Rig-Wire v2)" if head.startswith("%") else ""
            raise _err(no, text, f"malformed statement: '{head}' is not an opcode word{hint}")

        if lhs is None:
            if head == "br" or head.startswith("br.prob("):
                if len(toks) == 2:
                    out.append(f"  {head} {_target(toks[1], no, text)}")
                elif len(toks) == 4:
                    cond = _operand(toks[1], "bool", no, text)
                    out.append(f"  {head} {cond}, {_target(toks[2], no, text)}, {_target(toks[3], no, text)}")
                else:
                    raise _err(no, text, "malformed branch: expected 'br @k' or 'br cond @then @else'")
                continue
            if head == "ret":
                if len(toks) > 2:
                    raise _err(no, text, "malformed 'ret': at most one operand")
                out.append("  ret" if len(toks) == 1 else f"  ret {_operand(toks[1], sig.ret_type, no, text)}")
                continue
            if head in ("call", "icall"):
                if len(toks) < 2:
                    raise _err(no, text, f"malformed '{head}': missing callee")
                args = ", ".join(_operands(head, toks[2:], no, text, typed=False))
                callee = toks[1] if head == "call" else _operand(toks[1], None, no, text)
                out.append(f"  {head} {callee}({args})")
                continue
            if _is_known_value_op(head):
                raise _err(
                    no,
                    text,
                    f"value-producing op '{head}' needs an explicit LHS: write 'vK = {head} ...' with a fresh slot",
                )
            args = _operands(head, toks[1:], no, text)
            out.append(f"  {head} {', '.join(args)}" if args else f"  {head}")
            continue

        # Value-producing line `vK = op ...`
        if head in ("br", "ret") or head.startswith("br.prob("):
            raise _err(no, text, f"terminator '{head}' produces no value and cannot have an LHS")
        if head in ("call", "icall"):
            raise _err(no, text, f"a value-returning call needs its return type: write '{lhs} = {head}.<ret> ...'")
        if _is_void_op(head):
            raise _err(
                no,
                text,
                f"void statement '{head}' produces no value and cannot have an LHS: drop '{lhs} ='",
            )
        if head.startswith(("call.", "icall.")):
            kw, rty = head.split(".", 1)
            if len(toks) < 2:
                raise _err(no, text, f"malformed '{head}': missing callee")
            args = ", ".join(_operands(kw, toks[2:], no, text, typed=False))
            callee = toks[1] if kw == "call" else _operand(toks[1], None, no, text)
            line = f"  {slot_name[lhs]}: {rty} = {kw} {callee}({args})"
        elif head == "str" or head.startswith("str:"):
            rty = head.split(":", 1)[1] if ":" in head else "ptr"
            if len(toks) != 2 or not toks[1].startswith('"'):
                raise _err(no, text, "malformed 'str': expected one quoted string")
            line = f"  {slot_name[lhs]}: {rty} = str {toks[1]}"
        else:
            if ":" in head:
                op, rty = head.split(":", 1)
            else:
                op, rty = head, _result_type(head)
                if rty is None:
                    raise _err(no, text, f"cannot infer the result type of '{head}': write it as '{head}:<type>'")
            if rty not in RIGC_TYPE_SET:
                hint = ""
                if rty.startswith("f16"):
                    hint = "; there is no f16 type: halves are read with load16.f32 / load16.f32x4 into f32 values"
                raise _err(no, text, f"unknown result type '{rty}' on '{head}'{hint}")
            args = _operands(op, toks[1:], no, text)
            line = f"  {slot_name[lhs]}: {rty} = {op} {', '.join(args)}" if args else f"  {slot_name[lhs]}: {rty} = {op}"
        live.add(lhs)
        out.append(line)

    return validate_candidate_body("\n".join(out))


# ---------------------------------------------------------------------------
# Metrics: explicit bindings and compression against `v3_compact` and `v4_wire`
# ---------------------------------------------------------------------------

def count_explicit_lhs_bindings(wire_v2_text: str) -> dict[str, int]:
    """Count value lines, void lines and block params, and how many carry an explicit binding."""
    value_lines = void_lines = block_params = bound_block_params = 0
    for ln in wire_v2_text.splitlines():
        s = ln.strip()
        if not s:
            continue
        toks = _split_wire_tokens(s)
        if toks[0].startswith("@"):
            for t in toks[1:]:
                if t.startswith("["):
                    continue
                block_params += 1
                if _SLOT_RE.match(t.split(":", 1)[0]):
                    bound_block_params += 1
        elif len(toks) >= 2 and toks[1] == "=" and _SLOT_RE.match(toks[0]):
            value_lines += 1
        else:
            void_lines += 1
    return {
        "value_lines": value_lines,
        "void_lines": void_lines,
        "block_params": block_params,
        "bound_block_params": bound_block_params,
    }


def count_native_wire_v2_tokens(wire_v2_text: str) -> int:
    """Token count under a native Rig-Wire v2 vocabulary.

    Same vocabulary as `count_native_wire_tokens`, plus one definition token per value line
    (`vK =` is a single def-slot token) and one extra slot token per block param (`vK:type`).
    """
    total = 0
    for ln in wire_v2_text.splitlines():
        s = ln.strip()
        if not s:
            continue
        toks = _split_wire_tokens(s)
        if toks[0].startswith("@") and "(" not in toks[0]:
            total += 1
            for t in toks[1:]:
                total += 1 if t.startswith("[") else 2
            continue
        if len(toks) >= 2 and toks[1] == "=":
            total += 1 + count_native_wire_tokens(" ".join(toks[2:]))
        else:
            total += count_native_wire_tokens(s)
    return total


_BPE_PROXY_RE = re.compile(r"[A-Za-z]+|\d|[^\sA-Za-z\d]")


def bpe_proxy_token_count(text: str) -> int:
    """Deterministic stand-in for a byte-level BPE count when no tokenizer is supplied.

    One token per letter run, per digit (Qwen-style BPE splits numbers into single digits), per
    punctuation character and per line break. Spaces and indentation merge into the next token.
    """
    return len(_BPE_PROXY_RE.findall(text)) + text.count("\n")


def _token_counter(tokenizer: Any) -> tuple[Callable[[str], int], str]:
    if tokenizer is None:
        return bpe_proxy_token_count, "bpe_proxy"
    if hasattr(tokenizer, "encode"):
        return (lambda s: len(tokenizer.encode(s))), "tokenizer"
    if callable(tokenizer):
        def _count(s: str) -> int:
            r: Any = tokenizer(s)
            return int(r) if isinstance(r, int) else len(r)
        return _count, "tokenizer"
    raise TypeError("tokenizer must be None, a callable or an object with .encode(text)")


def measure_wire_v2_compression(
    rig_bodies: Iterable[tuple[str, str]] | Mapping[str, tuple[str, str]],
    tokenizer: Any = None,
) -> dict[str, Any]:
    """Compare `v3_compact` (ASCII Rig), `v4_wire` (implicit slots) and `v4_wire_v2` (explicit LHS).

    `rig_bodies` is an iterable of `(rig_body, fn_header)` pairs or a mapping `name -> (body, header)`.
    `tokenizer` is `None` (use `bpe_proxy_token_count`), an object with `.encode(text) -> ids`, or
    a callable `text -> count | ids`.

    Each format is measured as the text the worker has to emit, ending in a line break.
    """
    items = list(rig_bodies.values()) if isinstance(rig_bodies, Mapping) else list(rig_bodies)
    count, counter_tag = _token_counter(tokenizer)
    keys = ("chars", "nonws_chars", "tokens")
    tot: dict[str, dict[str, int]] = {
        f: dict.fromkeys(keys, 0) for f in ("v3_compact", "v4_wire", "v4_wire_v2")
    }
    ops = native_v1 = native_v2 = value_lines = block_params = bound_block_params = 0
    for body, header in items:
        texts = {
            "v3_compact": validate_candidate_body(body).strip("\n") + "\n",
            "v4_wire": rig_to_wire(body, header) + "\n",
            "v4_wire_v2": rig_to_wire_v2(body, header) + "\n",
        }
        for fmt, text in texts.items():
            tot[fmt]["chars"] += len(text)
            tot[fmt]["nonws_chars"] += len(re.sub(r"\s+", "", text))
            tot[fmt]["tokens"] += count(text)
        ops += count_ssa_instructions(body)
        native_v1 += count_native_wire_tokens(texts["v4_wire"])
        native_v2 += count_native_wire_v2_tokens(texts["v4_wire_v2"])
        b = count_explicit_lhs_bindings(texts["v4_wire_v2"])
        value_lines += b["value_lines"]
        block_params += b["block_params"]
        bound_block_params += b["bound_block_params"]

    def _red(fmt: str, key: str) -> float:
        base = tot["v3_compact"][key]
        return round(1.0 - tot[fmt][key] / base, 4) if base else 0.0

    red_v1 = _red("v4_wire", "tokens")
    red_v2 = _red("v4_wire_v2", "tokens")
    return {
        "n_bodies": len(items),
        "ssa_ops": ops,
        "token_counter": counter_tag,
        "formats": tot,
        "token_reduction_vs_v3_compact": {"v4_wire": red_v1, "v4_wire_v2": red_v2},
        "nonws_char_reduction_vs_v3_compact": {
            "v4_wire": _red("v4_wire", "nonws_chars"),
            "v4_wire_v2": _red("v4_wire_v2", "nonws_chars"),
        },
        "char_reduction_vs_v3_compact": {
            "v4_wire": _red("v4_wire", "chars"),
            "v4_wire_v2": _red("v4_wire_v2", "chars"),
        },
        "wire_v2_share_of_wire_v1_token_savings": round(red_v2 / red_v1, 4) if red_v1 > 0 else 0.0,
        "tokens_per_op": {
            fmt: round(tot[fmt]["tokens"] / ops, 3) if ops else 0.0 for fmt in tot
        },
        "native_tokens_per_op": {
            "v4_wire": round(native_v1 / ops, 3) if ops else 0.0,
            "v4_wire_v2": round(native_v2 / ops, 3) if ops else 0.0,
        },
        "explicit_bindings": {
            "value_lines": value_lines,
            "block_params": block_params,
            "bound_block_params": bound_block_params,
        },
    }
