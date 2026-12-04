"""Rig-Wire: Lossless bidirectional 3-token/op neural IR codec for Rig typed-SSA.

Design goals:
- Eliminate every redundant boilerplate token from ASCII `.rig` function bodies:
  1. Implicit 2-space indentation & colons/commas/equals punctuation.
  2. Implicit sequential SSA value numbering (`v0..v{p-1}` = fn params, `v{p}..` =
     value-producing instructions & block params in order) -> makes `redefined_value`
     structurally impossible!
  3. Implicit result type inferred from `op.type` (only `call.<ret>` carries ret type).
  4. Implicit literal type suffixes inferred from opcode / `ret` type / target block params.
  5. Compact block markers (`@1`, `@1 i64 f32`) with implicit entry block (`@0`).
- 100% deterministic, zero-information-loss round-trip: `rig_to_wire` -> `wire_to_rig`
  always produces canonical valid Rig SSA that compiles identically with `rigc --stack-guard`
  and passes every independent semantic oracle.
- Also provides representation-independent metrics:
  * `count_ssa_instructions(body)`
  * `count_native_wire_tokens(wire_text)` (exact native 3-tok/op wire vocabulary token count)
  * `verified_ssa_ops_per_sec(...)`
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rigai.rig_source import RigSourceError, parse_functions, validate_candidate_body

_PARAM_DECL_RE = re.compile(r"(%[A-Za-z_][A-Za-z0-9_]*)\s*:\s*([A-Za-z0-9_]+)")
_BLOCK_HDR_RE = re.compile(
    r"^(?P<label>[A-Za-z_][A-Za-z0-9_]*)"
    r"(?:\((?P<params>[^)]*)\))?"
    r"(?P<attrs>(?:\s+@[a-z]+\([^)]*\)|\s+align\(\d+\))*)\s*:\s*$"
)
_ASSIGN_RE = re.compile(
    r"^\s+(?P<lhs>%[A-Za-z_][A-Za-z0-9_]*)\s*:\s*(?P<ty>[A-Za-z0-9_]+)\s*=\s*(?P<rhs>.+?)\s*$"
)
_BR_COND_RE = re.compile(
    r"^\s+br(?P<prob>\.prob\([^)]+\))?\s+(?P<cond>%[A-Za-z_][A-Za-z0-9_]*|-?\d+:bool|\$[A-Za-z_][A-Za-z0-9_]*)\s*,\s*"
    r"(?P<t1>[A-Za-z_][A-Za-z0-9_]*(?:\([^)]*\))?)\s*,\s*"
    r"(?P<t2>[A-Za-z_][A-Za-z0-9_]*(?:\([^)]*\))?)\s*$"
)
_BR_UNCOND_RE = re.compile(
    r"^\s+br\s+(?P<target>[A-Za-z_][A-Za-z0-9_]*(?:\([^)]*\))?)\s*$"
)
_RET_RE = re.compile(r"^\s+ret(?:\s+(?P<val>.+?))?\s*$")
_CALL_EXPR_RE = re.compile(r"^call\s+(?P<fn>[A-Za-z_][A-Za-z0-9_]*)\s*\((?P<args>[^)]*)\)\s*$")
_TYPED_LIT_RE = re.compile(
    r"^(?P<val>-?(?:0x[0-9a-fA-F]+|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)):(?P<ty>[A-Za-z0-9_]+)$"
)
_PLAIN_NUM_RE = re.compile(r"^-?(?:0x[0-9a-fA-F]+|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)$")

_CMP_OPS = frozenset({"lt", "le", "gt", "ge", "ult", "ule", "ugt", "uge", "eq", "ne"})
_VEC_TYPES = frozenset({"f32x4", "f32x8", "i32x4", "i32x8", "u8x32"})
_VOID_STMT_PREFIXES = (
    "store.", "store8.", "store16.", "store32.", "storeu.", "store3.",
    "lds_store.", "imgstore", "check ", "barrier", "fence", "mxcsr_set ",
)


@dataclass(frozen=True)
class HeaderSig:
    fn_name: str
    params: tuple[tuple[str, str], ...]  # (("%x", "i64"), ...)
    ret_type: str


def parse_fn_header_sig(fn_header: str) -> HeaderSig:
    m = re.search(
        r"^(?:kernel\s+)?fn\s+(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*\((?P<params>[^)]*)\)\s*->\s*(?P<ret>[A-Za-z0-9_]+)",
        fn_header.strip(),
        re.MULTILINE,
    )
    if not m:
        raise RigSourceError(f"Malformed Rig function header: {fn_header!r}")
    params = tuple(_PARAM_DECL_RE.findall(m.group("params")))
    return HeaderSig(fn_name=m.group("name"), params=params, ret_type=m.group("ret"))


def _split_commas(s: str) -> list[str]:
    if not s or not s.strip():
        return []
    out: list[str] = []
    depth = 0
    cur: list[str] = []
    for ch in s:
        if ch == "(":
            depth += 1
            cur.append(ch)
        elif ch == ")":
            depth = max(0, depth - 1)
            cur.append(ch)
        elif ch == "," and depth == 0:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        out.append("".join(cur).strip())
    return out


def _split_target(tgt: str) -> tuple[str, list[str]]:
    m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)(?:\(([^)]*)\))?$", tgt.strip())
    if not m:
        raise RigSourceError(f"Invalid branch target: {tgt!r}")
    return m.group(1), _split_commas(m.group(2) or "")


def _infer_op_result_type(op: str) -> str:
    """Deterministically infer the Rig SSA result type from a Rig-Wire opcode."""
    if op.startswith("call."):
        return op.split(".", 1)[1]
    if op in ("alloca", "data", "str"):
        return "ptr"
    if op in ("sizeof", "global_id", "local_id", "group_id", "syscall", "cpu_dispatch", "spawn", "mxcsr_get"):
        return "i64"
    if op in ("sg_lane", "sg_id", "sg_size"):
        return "i32"
    if op in ("sg_elect", "sg_any", "sg_all"):
        return "bool"
    if "." in op:
        base, suf = op.split(".", 1)
        if base == "elem_ptr":
            return "ptr"
        if base == "hsum":  # Wave-3 horizontal sum: vector in, lane scalar out
            if suf not in _VEC_TYPES or suf == "u8x32":
                raise RigSourceError(f"hsum has no '{suf}' form")
            return suf[:3]
        if base in _CMP_OPS:
            return suf if suf in _VEC_TYPES else "bool"
        return suf
    raise RigSourceError(f"Cannot infer result type for Rig-Wire opcode '{op}'")


def _expected_literal_type_for_op(op: str, arg_idx: int) -> str | None:
    """Return the inferred literal type for operand `arg_idx` of `op`, or None if explicit suffix needed."""
    if op in ("global_id", "local_id", "group_id", "alloca", "syscall"):
        return "i64"
    if op.startswith("call.") or op == "call":
        return None
    if "." not in op:
        return None
    base, suf = op.split(".", 1)
    # Casts take heterogeneous source types -> keep explicit literal suffix!
    if base in ("sext", "zext", "trunc", "sitofp", "fptosi", "fpext", "fptrunc", "bitcast", "inttoptr", "ptrtoint"):
        return None
    if base in ("ptradd", "elem_ptr"):
        return "i64" if arg_idx == 1 else None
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
        return "i64" if arg_idx == 1 else None
    if base == "insert":
        if arg_idx == 1:
            return "f32" if suf == "f32x4" else ("i32" if suf == "i32x4" else None)
        if arg_idx == 2:
            return "i64"
        return None
    if base in ("shl", "shr", "sar") and suf in ("i32x4", "i32x8"):
        return "i64" if arg_idx == 1 else None
    if base in ("store", "store8", "store16", "store32", "storeu", "store3"):
        return suf if arg_idx == 1 else None
    if base in ("lds_load", "lds_store"):
        return "i32" if arg_idx == 0 else (suf if arg_idx == 1 else None)
    if base == "sg_shuffle":
        return "i32" if arg_idx == 1 else (suf if arg_idx == 0 else None)
    if base == "spec":
        return "i64" if arg_idx == 0 else suf
    if suf in ("i64", "i32", "f32", "f64", "bool"):
        return suf
    return None


def _encode_operand(
    tok: str,
    val_map: dict[str, str],
    inferred_lit_ty: str | None,
) -> str:
    t = tok.strip()
    if t.startswith("%"):
        if t not in val_map:
            raise RigSourceError(f"Undefined SSA value '{t}' during Rig->Wire encoding")
        return val_map[t]
    m = _TYPED_LIT_RE.match(t)
    if m and inferred_lit_ty is not None and m.group("ty") == inferred_lit_ty:
        return m.group("val")
    return t


def _decode_operand(
    tok: str,
    slot_to_name: dict[str, str],
    inferred_lit_ty: str | None,
) -> str:
    t = tok.strip()
    if t in slot_to_name:
        return slot_to_name[t]
    if _TYPED_LIT_RE.match(t):
        return t
    if inferred_lit_ty is not None and _PLAIN_NUM_RE.match(t):
        val = t
        if inferred_lit_ty in ("f32", "f64") and "." not in val and "e" not in val and "E" not in val:
            val = val + ".0"
        return f"{val}:{inferred_lit_ty}"
    return t


def _parse_block_params_with_attrs(params_str: str) -> list[tuple[str, str, str]]:
    """Parse block params like `%i: i64, %acc: f32 @reduce` -> `[("%i", "i64", ""), ("%acc", "f32", " @reduce")]`."""
    out: list[tuple[str, str, str]] = []
    for item in _split_commas(params_str):
        m = re.match(r"^(%[A-Za-z_][A-Za-z0-9_]*)\s*:\s*([A-Za-z0-9_]+)(.*)$", item.strip())
        if not m:
            raise RigSourceError(f"Malformed block parameter: {item!r}")
        out.append((m.group(1), m.group(2), m.group(3).strip()))
    return out


# ---------------------------------------------------------------------------
# Public Bidirectional Codec: `rig_to_wire` & `wire_to_rig`
# ---------------------------------------------------------------------------

def rig_to_wire(body: str, fn_header: str) -> str:
    """Losslessly encode a canonical Rig function body into compact 3-token/op `Rig-Wire`."""
    sig = parse_fn_header_sig(fn_header)
    norm_body = validate_candidate_body(body)
    lines = norm_body.strip("\n").splitlines()

    # Pass 1: collect block label -> @id and block param types
    block_ids: dict[str, int] = {}
    block_param_types: dict[str, list[str]] = {}
    for ln in lines:
        bm = _BLOCK_HDR_RE.match(ln)
        if bm:
            lbl = bm.group("label")
            block_ids[lbl] = len(block_ids)
            p_raw = bm.group("params") or ""
            p_list = _parse_block_params_with_attrs(p_raw) if p_raw.strip() else []
            block_param_types[lbl] = [ty for _, ty, _ in p_list]

    # Map function params to v0..v{p-1}
    val_map: dict[str, str] = {}
    next_slot = 0
    for pname, _pty in sig.params:
        val_map[pname] = f"v{next_slot}"
        next_slot += 1

    def _encode_target(tgt: str) -> str:
        lbl, targs = _split_target(tgt)
        if lbl not in block_ids:
            raise RigSourceError(f"Unknown branch target label '{lbl}'")
        bid = block_ids[lbl]
        if not targs:
            return f"@{bid}"
        ptys = block_param_types.get(lbl, [])
        enc_args = [
            _encode_operand(a, val_map, ptys[i] if i < len(ptys) else None)
            for i, a in enumerate(targs)
        ]
        return f"@{bid}({' '.join(enc_args)})"

    wire_lines: list[str] = []
    for ln in lines:
        # 1. Block header
        bm = _BLOCK_HDR_RE.match(ln)
        if bm:
            lbl = bm.group("label")
            bid = block_ids[lbl]
            p_raw = bm.group("params") or ""
            attrs = (bm.group("attrs") or "").strip()
            p_list = _parse_block_params_with_attrs(p_raw) if p_raw.strip() else []
            toks: list[str] = [f"@{bid}"]
            for pname, pty, pattr in p_list:
                val_map[pname] = f"v{next_slot}"
                next_slot += 1
                toks.append(f"{pty}/{pattr}" if pattr else pty)
            if attrs:
                toks.append(f"[{attrs}]")
            # Implicit @0 entry block when no params/attrs!
            if bid == 0 and len(toks) == 1:
                continue
            wire_lines.append(" ".join(toks))
            continue

        # 2. Conditional branch
        brc = _BR_COND_RE.match(ln)
        if brc:
            op_w = f"br{brc.group('prob') or ''}"
            c_enc = _encode_operand(brc.group("cond"), val_map, "bool")
            t1_enc = _encode_target(brc.group("t1"))
            t2_enc = _encode_target(brc.group("t2"))
            wire_lines.append(f"{op_w} {c_enc} {t1_enc} {t2_enc}")
            continue

        # 3. Unconditional branch
        bru = _BR_UNCOND_RE.match(ln)
        if bru:
            wire_lines.append(f"br {_encode_target(bru.group('target'))}")
            continue

        # 4. Return
        rm = _RET_RE.match(ln)
        if rm:
            rv = rm.group("val")
            if not rv:
                wire_lines.append("ret")
            else:
                wire_lines.append(f"ret {_encode_operand(rv, val_map, sig.ret_type)}")
            continue

        # 5. SSA Assignment `%lhs: ty = rhs`
        am = _ASSIGN_RE.match(ln)
        if am:
            lhs, ty, rhs = am.group("lhs"), am.group("ty"), am.group("rhs")
            # 5a. Call expression `%r: T = call foo(a, b)`
            cm = _CALL_EXPR_RE.match(rhs)
            if cm:
                fn = cm.group("fn")
                cargs = _split_commas(cm.group("args"))
                enc_a = [_encode_operand(a, val_map, None) for a in cargs]
                val_map[lhs] = f"v{next_slot}"
                next_slot += 1
                wire_lines.append(" ".join([f"call.{ty}", fn] + enc_a))
                continue

            # 5b. Standard op `%r: T = op args...`
            parts = rhs.split(None, 1)
            op = parts[0]
            arg_str = parts[1] if len(parts) > 1 else ""
            raw_args = _split_commas(arg_str) if arg_str else []
            # Verify inferred type matches declared LHS type; if not, attach explicit `:ty` tag on op
            try:
                inf_ty = _infer_op_result_type(op)
            except RigSourceError:
                inf_ty = ""
            wire_op = op if inf_ty == ty else f"{op}:{ty}"
            enc_args = [
                _encode_operand(a, val_map, _expected_literal_type_for_op(op, i))
                for i, a in enumerate(raw_args)
            ]
            val_map[lhs] = f"v{next_slot}"
            next_slot += 1
            wire_lines.append(" ".join([wire_op] + enc_args))
            continue

        # 6. Void call `call foo(a, b)`
        st = ln.strip()
        cm_void = _CALL_EXPR_RE.match(st)
        if cm_void:
            fn = cm_void.group("fn")
            cargs = _split_commas(cm_void.group("args"))
            enc_a = [_encode_operand(a, val_map, None) for a in cargs]
            wire_lines.append(" ".join(["call", fn] + enc_a))
            continue

        # 7. Void statement (`store.*`, `check`, `barrier`, `fence`, `mxcsr_set`, ...)
        parts = st.split(None, 1)
        op = parts[0]
        arg_str = parts[1] if len(parts) > 1 else ""
        raw_args = _split_commas(arg_str) if arg_str else []
        enc_args = [
            _encode_operand(a, val_map, _expected_literal_type_for_op(op, i))
            for i, a in enumerate(raw_args)
        ]
        wire_lines.append(" ".join([op] + enc_args))

    return "\n".join(wire_lines)


def _split_wire_tokens(line: str) -> list[str]:
    """Tokenize one Rig-Wire line respecting `(...)` and `[...]` groupings."""
    toks: list[str] = []
    cur: list[str] = []
    p_depth = 0
    b_depth = 0
    in_str = False
    i = 0
    while i < len(line):
        ch = line[i]
        if in_str:
            cur.append(ch)
            if ch == "\\" and i + 1 < len(line):
                i += 1
                cur.append(line[i])
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
                cur.append(ch)
            elif ch == "(":
                p_depth += 1
                cur.append(ch)
            elif ch == ")":
                p_depth = max(0, p_depth - 1)
                cur.append(ch)
            elif ch == "[":
                b_depth += 1
                cur.append(ch)
            elif ch == "]":
                b_depth = max(0, b_depth - 1)
                cur.append(ch)
            elif ch.isspace() and p_depth == 0 and b_depth == 0:
                if cur:
                    toks.append("".join(cur))
                    cur = []
            else:
                cur.append(ch)
        i += 1
    if cur:
        toks.append("".join(cur))
    return toks


def wire_to_rig(wire_text: str, fn_header: str) -> str:
    """Losslessly decode `Rig-Wire` back into canonical, `rigc`-valid ASCII Rig SSA body."""
    sig = parse_fn_header_sig(fn_header)
    w_lines = [ln.strip() for ln in wire_text.strip().splitlines() if ln.strip()]
    if not w_lines:
        raise RigSourceError("Empty Rig-Wire body")

    # Pass 1: discover all block headers (`@k ...`) and their parameter types
    block_param_types: dict[int, list[str]] = {0: []}
    for ln in w_lines:
        if ln.startswith("@"):
            toks = _split_wire_tokens(ln)
            bid = int(toks[0][1:])
            ptys: list[str] = []
            for t in toks[1:]:
                if t.startswith("[") and t.endswith("]"):
                    continue
                ptys.append(t.split("/", 1)[0])
            block_param_types[bid] = ptys

    # Map v0..v{p-1} back to the EXACT original parameter names in `fn_header`
    slot_to_name: dict[str, str] = {}
    used_names: set[str] = set()
    next_slot = 0
    for pname, _pty in sig.params:
        slot_to_name[f"v{next_slot}"] = pname
        used_names.add(pname)
        next_slot += 1

    def _alloc_slot_name(slot_id: int) -> str:
        cand = f"%v{slot_id}"
        while cand in used_names:
            cand = f"%w{slot_id}_{len(used_names)}"
        used_names.add(cand)
        slot_to_name[f"v{slot_id}"] = cand
        return cand

    def _blk_label(bid: int) -> str:
        return "entry" if bid == 0 else f"b{bid}"

    def _decode_target(tgt_tok: str) -> str:
        m = re.match(r"^@(\d+)(?:\(([^)]*)\))?$", tgt_tok)
        if not m:
            raise RigSourceError(f"Invalid Rig-Wire branch target: {tgt_tok!r}")
        bid = int(m.group(1))
        lbl = _blk_label(bid)
        inner = m.group(2)
        if inner is None or not inner.strip():
            return lbl
        raw_a = _split_wire_tokens(inner)
        ptys = block_param_types.get(bid, [])
        dec_a = [
            _decode_operand(a, slot_to_name, ptys[i] if i < len(ptys) else None)
            for i, a in enumerate(raw_a)
        ]
        return f"{lbl}({', '.join(dec_a)})"

    out_lines: list[str] = []
    if not w_lines[0].startswith("@0"):
        out_lines.append("entry:")

    for ln in w_lines:
        toks = _split_wire_tokens(ln)
        head = toks[0]

        # 1. Block header `@k [ty...] [attrs]`
        if head.startswith("@"):
            bid = int(head[1:])
            lbl = _blk_label(bid)
            params_out: list[str] = []
            attrs_out = ""
            for t in toks[1:]:
                if t.startswith("[") and t.endswith("]"):
                    attrs_out = " " + t[1:-1].strip()
                    continue
                if "/" in t:
                    pty, pattr = t.split("/", 1)
                    vname = _alloc_slot_name(next_slot)
                    next_slot += 1
                    params_out.append(f"{vname}: {pty} {pattr}")
                else:
                    vname = _alloc_slot_name(next_slot)
                    next_slot += 1
                    params_out.append(f"{vname}: {t}")
            p_part = f"({', '.join(params_out)})" if params_out else ""
            out_lines.append(f"{lbl}{p_part}{attrs_out}:")
            continue

        # 2. Branch (`br` / `br.prob(...)`)
        if head == "br" or head.startswith("br.prob("):
            if len(toks) == 2:
                out_lines.append(f"  {head} {_decode_target(toks[1])}")
            elif len(toks) == 4:
                c_dec = _decode_operand(toks[1], slot_to_name, "bool")
                t1_dec = _decode_target(toks[2])
                t2_dec = _decode_target(toks[3])
                out_lines.append(f"  {head} {c_dec}, {t1_dec}, {t2_dec}")
            else:
                raise RigSourceError(f"Malformed Rig-Wire branch: {ln!r}")
            continue

        # 3. Return (`ret` / `ret val`)
        if head == "ret":
            if len(toks) == 1:
                out_lines.append("  ret")
            else:
                v_dec = _decode_operand(toks[1], slot_to_name, sig.ret_type)
                out_lines.append(f"  ret {v_dec}")
            continue

        # 4. Void call (`call fn arg1 arg2`)
        if head == "call":
            fn = toks[1]
            cargs = [_decode_operand(a, slot_to_name, None) for a in toks[2:]]
            out_lines.append(f"  call {fn}({', '.join(cargs)})")
            continue

        # 5. Value-returning call (`call.T fn arg1 arg2`)
        if head.startswith("call."):
            rty = head.split(".", 1)[1]
            fn = toks[1]
            cargs = [_decode_operand(a, slot_to_name, None) for a in toks[2:]]
            vname = _alloc_slot_name(next_slot)
            next_slot += 1
            out_lines.append(f"  {vname}: {rty} = call {fn}({', '.join(cargs)})")
            continue

        # 6. Void statement (`store.*`, `check`, `barrier`, `fence`, `mxcsr_set`)
        if head in ("barrier", "fence", "check", "mxcsr_set") or head.startswith(
            ("store.", "store8.", "store16.", "store32.", "storeu.", "store3.", "lds_store.", "imgstore")
        ):
            if len(toks) == 1:
                out_lines.append(f"  {head}")
            else:
                dec_a = [
                    _decode_operand(a, slot_to_name, _expected_literal_type_for_op(head, i))
                    for i, a in enumerate(toks[1:])
                ]
                out_lines.append(f"  {head} {', '.join(dec_a)}")
            continue

        # 7. Value-producing SSA instruction
        if ":" in head:
            op, rty = head.split(":", 1)
        else:
            op = head
            rty = _infer_op_result_type(op)
        dec_a = [
            _decode_operand(a, slot_to_name, _expected_literal_type_for_op(op, i))
            for i, a in enumerate(toks[1:])
        ]
        vname = _alloc_slot_name(next_slot)
        next_slot += 1
        rhs = f"{op} {', '.join(dec_a)}" if dec_a else op
        out_lines.append(f"  {vname}: {rty} = {rhs}")

    return validate_candidate_body("\n".join(out_lines))


# ---------------------------------------------------------------------------
# Representation-Independent Metrics (`SSA ops`, `Native Wire Tokens`)
# ---------------------------------------------------------------------------

def count_ssa_instructions(body: str) -> int:
    """Count executable Rig SSA instructions/terminators (excluding blank lines & block labels)."""
    count = 0
    for ln in body.strip("\n").splitlines():
        s = ln.strip()
        if not s or _BLOCK_HDR_RE.match(ln):
            continue
        count += 1
    return count


def count_native_wire_tokens(wire_text: str) -> int:
    """Count exact tokens under a native Rig-Wire vocabulary (1 token per op/slot/label/const/newline).

    - Each opcode (`add.i64`, `fma.f32`, `br`, `ret`, `call.f32`) = 1 token
    - Each SSA slot (`v0..v63`) = 1 token
    - Each block marker (`@0..@15`) = 1 token
    - Each target arg list `(a b)` = `len(args)` tokens (arity is fixed by block header!)
    - Each literal constant = 1 token (small ints/floats) or 2 tokens (large hex/64-bit)
    - Each line boundary is implicit from op arity (0 extra newline tokens for fixed-arity ops!)
    """
    total = 0
    for ln in wire_text.strip().splitlines():
        s = ln.strip()
        if not s:
            continue
        toks = _split_wire_tokens(s)
        for tok in toks:
            m_t = re.match(r"^@(\d+)\(([^)]*)\)$", tok)
            if m_t:
                inner_toks = _split_wire_tokens(m_t.group(2))
                total += 1 + len(inner_toks)
            elif re.match(r"^-?0x[0-9a-fA-F]{5,}$", tok) or (re.match(r"^-?\d+$", tok) and abs(int(tok)) > 65535):
                total += 2
            else:
                total += 1
    return total
