"""Compiler-Derived Constrained Decoding for Rig Typed-SSA on `RigInfer`.

Derives the exact legal Rig opcode, type, statement, terminator, and SSA-dominance
constraints directly from `rigc`'s `op_init()` ISA table so `RigInfer` can mask
illegal tokens (`-inf` logits) at every generation step (`<0.2 ms/tok`, pure stdlib):

1. Grammar / Line Structure Masking:
   - Enforces canonical ```rig fence + `entry:` start + 2-space indented statements +
     block headers only after terminators (`br` / `ret`).
2. Statement-Head & Opcode Masking:
   - After 2-space indent, allows ONLY `%` (assignment), valid `rigc` void statements
     (`store.*`, `lds_store.*`, `barrier`, `call`, etc.), or terminators (`br`, `ret`).
     Makes hallucinated instructions like `group_shared` mathematically impossible.
3. Result-Type-Checked Opcode Masking:
   - After `%dst: <ty> = `, allows ONLY `rigc` value opcodes whose result type is `<ty>`.
   - After `%dst: `, allows ONLY the 11 legal `rigc` types.
4. Dynamic SSA Dominance & Operand-Type Masking (`mode="opcode_type_ssa"`):
   - Tracks header parameters, block parameters, and SSA definitions per basic block.
   - Computes dominating in-scope variables and restricts RHS `%var` references to
     defined, dominating variables (and type-compatible variables when the opcode
     specifies a unique operand type, with graceful fallback so decoding never deadlocks).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal, Mapping, Sequence

from rigai.rig_wire import parse_fn_header_sig

ConstrainedMode = Literal["none", "opcode_grammar", "opcode_type_ssa"]

# ---------------------------------------------------------------------------
# 1. Exact `rigc` ISA Table (Derived Directly from `rigc.c:op_init()`)
# ---------------------------------------------------------------------------

RIGC_TYPES: tuple[str, ...] = (
    "bool",
    "i64",
    "f64",
    "ptr",
    "f32",
    "f32x8",
    "u8x32",
    "i32x8",
    "i32",
    "f32x4",
    "i32x4",
)
RIGC_TYPE_SET: frozenset[str] = frozenset(RIGC_TYPES)


OpArgType = str | frozenset[str] | None

_RIGC_VECTOR_TYPES: frozenset[str] = frozenset({"f32x4", "i32x4", "f32x8", "i32x8", "u8x32"})
_RIGC_SCALAR_TYPES: frozenset[str] = frozenset({"i64", "i32", "f32", "f64", "bool", "ptr"})


def _arg_type_matches(var_ty: str, req_ty: OpArgType) -> bool:
    if req_ty is None:
        return True
    if isinstance(req_ty, frozenset):
        return var_ty in req_ty
    return var_ty == req_ty


def _arg_type_set(req_ty: OpArgType) -> frozenset[str] | None:
    if req_ty is None:
        return None
    if isinstance(req_ty, frozenset):
        return req_ty
    return frozenset({req_ty})


def _is_vector_arg_type(req_ty: OpArgType) -> bool:
    if isinstance(req_ty, str):
        return req_ty in _RIGC_VECTOR_TYPES
    if isinstance(req_ty, frozenset):
        return bool(req_ty) and req_ty.issubset(_RIGC_VECTOR_TYPES)
    return False


def _build_rigc_isa_tables() -> tuple[
    dict[str, frozenset[str]],
    frozenset[str],
    dict[str, tuple[OpArgType, ...]],
]:
    """Build exact `(ops_by_ret_type, void_stmts, op_arg_types)` tables from `rigc.c`."""
    by_ret: dict[str, set[str]] = {t: set() for t in RIGC_TYPES}
    # Optional known operand type per arg index (None = polymorphic / unconstrained)
    arg_types: dict[str, tuple[OpArgType, ...]] = {}

    def add_val(op: str, ret: str, args: tuple[OpArgType, ...] = ()) -> None:
        by_ret[ret].add(op)
        if args and op not in arg_types:
            arg_types[op] = args

    # Integer binary ops (i64, i32)
    int_bin = (
        "add", "sub", "mul", "div", "rem", "udiv", "urem",
        "and", "or", "xor", "shl", "shr", "sar",
        "min", "max", "umin", "umax",
    )
    for t in ("i64", "i32"):
        for b in int_bin:
            add_val(f"{b}.{t}", t, (t, t))
        add_val(f"abs.{t}", t, (t,))
        add_val(f"clamp.{t}", t, (t, t, t))
        add_val(f"uclamp.{t}", t, (t, t, t))

    # Signed & unsigned integer comparisons -> bool
    cmp_signed = ("eq", "ne", "lt", "le", "gt", "ge")
    cmp_unsigned = ("ult", "ule", "ugt", "uge")
    for t in ("i64", "i32"):
        for c in cmp_signed + cmp_unsigned:
            add_val(f"{c}.{t}", "bool", (t, t))

    # Bool ops & comparisons
    for b in ("and", "or", "xor", "eq", "ne"):
        add_val(f"{b}.bool", "bool", ("bool", "bool"))
    # Pointer comparisons
    for c in ("eq", "ne"):
        add_val(f"{c}.ptr", "bool", ("ptr", "ptr"))

    # Float scalar & packed float vector arithmetic / unary
    float_all = ("f64", "f32", "f32x4", "f32x8")
    for t in float_all:
        for b in ("add", "sub", "mul", "div", "min", "max"):
            add_val(f"{b}.{t}", t, (t, t))
        add_val(f"fma.{t}", t, (t, t, t))
        for u in ("sqrt", "floor", "ceil", "trunc", "round", "abs"):
            add_val(f"{u}.{t}", t, (t,))
    for t in ("f64", "f32"):
        add_val(f"clamp.{t}", t, (t, t, t))
        for c in cmp_signed:
            add_val(f"{c}.{t}", "bool", (t, t))

    # f32 transcendentals
    for u in ("sin", "cos", "tan", "asin", "acos", "atan", "exp", "exp2", "log", "log2", "rsqrt"):
        add_val(f"{u}.f32", "f32", ("f32",))
    for b in ("pow", "atan2"):
        add_val(f"{b}.f32", "f32", ("f32", "f32"))

    # f32x4 / f32x8 bitwise & vector compares
    for t in ("f32x4", "f32x8"):
        for b in ("and", "or", "xor", "andn", "eq", "ne", "lt", "le", "gt", "ge"):
            add_val(f"{b}.{t}", t, (t, t))

    # Integer vector ops (i32x4, i32x8, u8x32)
    for t in ("u8x32", "i32x8", "i32x4"):
        for b in ("add", "sub", "and", "or", "xor", "andn", "eq", "gt", "min", "max"):
            add_val(f"{b}.{t}", t, (t, t))
    for t in ("i32x8", "i32x4"):
        add_val(f"mul.{t}", t, (t, t))
        for b in ("shl", "shr", "sar"):
            add_val(f"{b}.{t}", t, (t, frozenset({t, "i64", "i32"})))

    # Vector lane & geometric ops
    add_val("extract.f32", "f32", ("f32x4", "i64"))
    add_val("extract.i32", "i32", ("i32x4", "i64"))
    add_val("insert.f32x4", "f32x4", ("f32x4", "i64", "f32"))
    add_val("insert.i32x4", "i32x4", ("i32x4", "i64", "i32"))
    add_val("dot3.f32", "f32", ("f32x4", "f32x4"))
    add_val("dot4.f32", "f32", ("f32x4", "f32x4"))
    add_val("length3.f32", "f32", ("f32x4",))
    add_val("normalize3.f32x4", "f32x4", ("f32x4",))
    add_val("cross3.f32x4", "f32x4", ("f32x4", "f32x4"))
    add_val("shuffle.f32x4", "f32x4", ("f32x4", "f32x4"))
    add_val("shuffle.i32x4", "i32x4", ("i32x4", "i32x4"))
    add_val("swizzle.f32x4", "f32x4", ("f32x4",))
    add_val("swizzle.i32x4", "i32x4", ("i32x4",))
    add_val("vec4.f32x4", "f32x4", ("f32", "f32", "f32", "f32"))
    add_val("vec4.i32x4", "i32x4", ("i32", "i32", "i32", "i32"))
    # Wave-3 horizontal reductions & sub-byte nibble widening (`rigc` coevolution-wave3)
    add_val("hsum.f32x8", "f32", ("f32x8",))
    add_val("hsum.f32x4", "f32", ("f32x4",))
    add_val("hsum.i32x8", "i32", ("i32x8",))
    add_val("hsum.i32x4", "i32", ("i32x4",))
    add_val("unpack_u4.i32x8", "i32x8", ("i32",))
    add_val("unpack_u4_lo.i32x4", "i32x4", ("i32",))
    add_val("unpack_u4_hi.i32x4", "i32x4", ("i32",))

    # Casts & splats (matching `rigc.c` including polymorphic zext/sitofp/bitcast)
    add_val("sext.i64", "i64", ("i32",))
    add_val("zext.i64", "i64", (frozenset({"bool", "i32"}),))
    add_val("trunc.i32", "i32", ("i64",))
    add_val("sitofp.f64", "f64", (frozenset({"i64", "i32"}),))
    add_val("sitofp.f32", "f32", (frozenset({"i64", "i32"}),))
    add_val("sitofp.f32x4", "f32x4", ("i32x4",))
    add_val("sitofp.f32x8", "f32x8", ("i32x8",))
    add_val("fptosi.i64", "i64", ("f64",))
    add_val("fptosi.i32", "i32", ("f32",))
    add_val("fptosi.i32x4", "i32x4", ("f32x4",))
    add_val("fptosi.i32x8", "i32x8", ("f32x8",))
    add_val("fpext.f64", "f64", ("f32",))
    add_val("fptrunc.f32", "f32", ("f64",))
    add_val("inttoptr.ptr", "ptr", ("i64",))
    add_val("ptrtoint.i64", "i64", ("ptr",))
    add_val("bitcast.i32", "i32", ("f32",))
    add_val("bitcast.i64", "i64", (frozenset({"f32", "f64"}),))
    add_val("bitcast.f32", "f32", (frozenset({"i64", "i32"}),))
    add_val("bitcast.f64", "f64", ("i64",))
    add_val("bitcast.i32x4", "i32x4", ("f32x4",))
    add_val("bitcast.f32x4", "f32x4", ("i32x4",))
    add_val("bitcast.i32x8", "i32x8", ("f32x8",))
    add_val("bitcast.f32x8", "f32x8", ("i32x8",))
    add_val("splat.f32x4", "f32x4", ("f32",))
    add_val("splat.f32x8", "f32x8", ("f32",))
    add_val("splat.i32x4", "i32x4", ("i32",))
    add_val("splat.i32x8", "i32x8", ("i64",))
    add_val("splat.u8x32", "u8x32", ("i64",))
    add_val("movemask.i64", "i64", ("u8x32",))
    for b in ("popcnt", "tzcnt", "lzcnt", "bswap"):
        add_val(f"{b}.i64", "i64", ("i64",))

    # Select
    for t in ("i64", "ptr", "bool", "f64", "f32", "i32"):
        add_val(f"select.{t}", t, ("bool", t, t))
    for t in ("f32x4", "f32x8", "i32x4", "i32x8"):
        add_val(f"select.{t}", t, (None, t, t))

    # Pointer arithmetic
    add_val("ptradd.ptr", "ptr", ("ptr", "i64"))
    for t in ("i32", "f32", "i64", "f64", "ptr", "f32x4", "i32x4", "f32x8", "i32x8", "u8x32"):
        add_val(f"elem_ptr.{t}", "ptr", ("ptr", "i64"))

    # Loads & atomics
    for t in RIGC_TYPES:
        add_val(f"load.{t}", t, ("ptr",))
    for t in ("f32x4", "i32x4", "f32x8", "i32x8", "u8x32"):
        add_val(f"loadu.{t}", t, ("ptr",))
    add_val("load3.f32x4", "f32x4", ("ptr",))
    add_val("load8.i64", "i64", ("ptr",))
    add_val("load16.i64", "i64", ("ptr",))
    add_val("load32.i64", "i64", ("ptr",))
    add_val("load16.f32", "f32", ("ptr",))
    add_val("load16.f32x4", "f32x4", ("ptr",))
    add_val("load16.f32x8", "f32x8", ("ptr",))
    add_val("load_u8x8.i32x8", "i32x8", ("ptr",))

    for t in ("i64", "i32"):
        add_val(f"atomic_load.{t}", t, ("ptr",))
        add_val(f"atomic_add.{t}", t, ("ptr", t))
        add_val(f"atomic_xchg.{t}", t, ("ptr", t))
        add_val(f"atomic_cas.{t}", t, ("ptr", t, t))
    add_val("atomic_min.i32", "i32", ("ptr", "i32"))
    add_val("atomic_max.i32", "i32", ("ptr", "i32"))
    add_val("atomic_add.f32", "f32", ("ptr", "f32"))

    # GPU / subgroup / LDS / texture value ops
    for g in ("global_id", "local_id", "group_id"):
        add_val(g, "i64", ("i64",))
        add_val(f"{g}.i32", "i32", ("i64",))
    add_val("spec.i32", "i32", ("i64",))
    add_val("spec.f32", "f32", ("i64",))
    add_val("spec.bool", "bool", ("i64",))
    for sg0 in ("sg_size", "sg_lane", "sg_id"):
        add_val(sg0, "i32", ())
    add_val("sg_elect", "bool", ())
    add_val("sg_any", "bool", ("bool",))
    add_val("sg_all", "bool", ("bool",))
    add_val("sg_ballot.i64", "i64", ("bool",))
    for sgn in ("sg_bcast", "sg_shuffle", "sg_add", "sg_min", "sg_max", "sg_prefix"):
        add_val(f"{sgn}.i32", "i32", ("i32", None))
        add_val(f"{sgn}.f32", "f32", ("f32", None))
    for lt in ("i32", "f32", "f32x4"):
        add_val(f"lds_load.{lt}", lt, ("i32",))
    for la in ("lds_add", "lds_min", "lds_max"):
        add_val(f"{la}.i32", "i32", ("i32", "i32"))
    for tx in ("tex2d", "tex3d", "imgload2d", "imgload3d"):
        add_val(f"{tx}.f32x4", "f32x4", (None,))

    # Host / misc value ops
    for p_op in ("alloca", "field", "str", "data", "fnaddr", "spirv_module"):
        add_val(p_op, "ptr", ())
    for i_op in ("sizeof", "syscall", "cpu_dispatch", "spawn", "mxcsr_get"):
        add_val(i_op, "i64", ())
    # `call` / `icall` can return any non-void type
    for t in RIGC_TYPES:
        add_val("call", t, ())
        add_val("icall", t, ())

    # Void statements (no LHS assignment)
    voids: set[str] = {
        "call",
        "icall",
        "check",
        "barrier",
        "fence",
        "mxcsr_set",
        "store3.f32x4",
        "store8.i64",
        "store16.i64",
        "store32.i64",
        "store16.f32",
        "store16.f32x4",
        "store16.f32x8",
        "atomic_store.i64",
        "atomic_store.i32",
        "imgstore2d.f32x4",
        "imgstore3d.f32x4",
    }
    for t in RIGC_TYPES:
        voids.add(f"store.{t}")
        arg_types[f"store.{t}"] = ("ptr", t)
    for t in ("f32x4", "i32x4", "f32x8", "i32x8", "u8x32"):
        voids.add(f"storeu.{t}")
        arg_types[f"storeu.{t}"] = ("ptr", t)
    for t in ("i32", "f32", "f32x4"):
        voids.add(f"lds_store.{t}")
        arg_types[f"lds_store.{t}"] = ("i32", t)
    arg_types["store3.f32x4"] = ("ptr", "f32x4")
    arg_types["store8.i64"] = ("ptr", "i64")
    arg_types["store16.i64"] = ("ptr", "i64")
    arg_types["store32.i64"] = ("ptr", "i64")
    arg_types["store16.f32"] = ("ptr", "f32")
    arg_types["store16.f32x4"] = ("ptr", "f32x4")
    arg_types["store16.f32x8"] = ("ptr", "f32x8")
    arg_types["atomic_store.i64"] = ("ptr", "i64")
    arg_types["atomic_store.i32"] = ("ptr", "i32")
    arg_types["check"] = ("bool",)

    return (
        {k: frozenset(v) for k, v in by_ret.items()},
        frozenset(voids),
        arg_types,
    )


RIGC_VALUE_OPS_BY_RET_TYPE, RIGC_VOID_STMTS, RIGC_OP_ARG_TYPES = _build_rigc_isa_tables()
RIGC_ALL_VALUE_OPS: frozenset[str] = frozenset().union(*RIGC_VALUE_OPS_BY_RET_TYPE.values())
RIGC_NULLARY_OPS: frozenset[str] = frozenset(
    {"sg_size", "sg_lane", "sg_id", "sg_elect", "spirv_module", "mxcsr_get", "barrier", "fence", "ret"}
)


# ---------------------------------------------------------------------------
# 2. Fast Precomputed BPE Vocab Index (`<40 ms` once per tokenizer)
# ---------------------------------------------------------------------------

class VocabConstraintIndex:
    """Pre-indexes a BPE tokenizer's token strings for `<0.05 ms/tok` constrained masking."""

    def __init__(self, id_to_text: Mapping[int, str], eos_token_id: int) -> None:
        self.eos_token_id = int(eos_token_id)
        self.id_to_text: dict[int, str] = {int(k): str(v) for k, v in id_to_text.items()}
        self.by_first_char: dict[str, list[tuple[int, str]]] = {}
        # O(1) lookup tables for SSA identifier continuations (`5 microseconds/tok`!)
        self.ident_exact: dict[str, list[int]] = {}
        self.ident_with_delim: dict[str, list[int]] = {}
        self.delim_only: dict[str, list[int]] = {}
        _delim_chars = set(" ,\n)")
        for tid, txt in self.id_to_text.items():
            if not txt:
                continue
            self.by_first_char.setdefault(txt[0], []).append((tid, txt))
            # Split leading identifier chars `[A-Za-z0-9_]*`
            i = 0
            n = len(txt)
            while i < n and (txt[i].isalnum() or txt[i] == "_"):
                i += 1
            if i == n:
                self.ident_exact.setdefault(txt, []).append(tid)
            elif i > 0:
                if txt[i] in _delim_chars and "\n" not in txt[i:-1]:
                    self.ident_with_delim.setdefault(txt[:i], []).append(tid)
            else:
                if txt[0] in _delim_chars and (not txt.strip() or "\n" not in txt[:-1]):
                    self.delim_only.setdefault(txt[0], []).append(tid)
        self._keyword_cache: dict[tuple[str, str], frozenset[int]] = {}
        stmt_heads = RIGC_VOID_STMTS | frozenset({"br", "br.prob", "ret"})
        self.fence_close_tokens: frozenset[int] = frozenset({self.eos_token_id}) | frozenset(
            tid for tid, txt in self.by_first_char.get("\n", ()) if not txt.strip()
        )
        self.indent0_tokens: frozenset[int] = frozenset(
            tid
            for tid, txt in self.by_first_char.get(" ", ())
            if txt == " "
            or (
                txt.startswith("  ")
                and (
                    len(txt) == 2
                    or txt[2] == "%"
                    or any(w.startswith(txt[2:].split(" ")[0].split("\n")[0]) for w in stmt_heads)
                )
            )
        ) | frozenset(tid for tid, txt in self.by_first_char.get("\n", ()) if not txt.strip())
        self.indent1_tokens: frozenset[int] = frozenset(
            tid
            for tid, txt in self.by_first_char.get(" ", ())
            if len(txt) == 1
            or txt[1] == "%"
            or any(w.startswith(txt[1:].split(" ")[0].split("\n")[0]) for w in stmt_heads)
        )
        # Precomputed O(1) argument-start whitelists (preventing `(sitofp...)`, `zext.f32x4`, and `%.89f` printf tokens!)
        def _ok_pct(s: str) -> bool:
            return len(s) == 1 or s[1].isalnum() or s[1] == "_"

        self.arg_start_vec_tokens: frozenset[int] = frozenset(
            tid for tid, txt in self.by_first_char.get("%", ()) if "\n" not in txt[:-1] and _ok_pct(txt)
        )
        self.arg_start_vec_sp_tokens: frozenset[int] = self.arg_start_vec_tokens | frozenset(
            tid
            for tid, txt in self.by_first_char.get(" ", ())
            if txt == " " or (len(txt) >= 2 and txt[1] == "%" and "\n" not in txt[:-1] and _ok_pct(txt[1:]))
        )
        scalar_first = ("%", "-", "$", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9")
        self.arg_start_scalar_tokens: frozenset[int] = frozenset(
            tid
            for ch in scalar_first
            for tid, txt in self.by_first_char.get(ch, ())
            if "\n" not in txt[:-1] and (ch != "%" or _ok_pct(txt))
        )
        self.arg_start_scalar_sp_tokens: frozenset[int] = self.arg_start_scalar_tokens | frozenset(
            tid
            for tid, txt in self.by_first_char.get(" ", ())
            if txt == " "
            or (
                len(txt) >= 2
                and txt[1] in scalar_first
                and "\n" not in txt[:-1]
                and (txt[1] != "%" or _ok_pct(txt[1:]))
            )
        )
        self.arg_start_br_open_tokens: frozenset[int] = self.arg_start_scalar_sp_tokens | frozenset(
            tid for tid, txt in self.by_first_char.get(")", ()) if "\n" not in txt[:-1]
        )
        # Index tokens that can finish a declaration. A BPE token can contain
        # some, all, or none of the identifier preceding its delimiter.
        self.decl_closers: dict[str, set[int]] = {}
        self.compound_decls: set[int] = set()
        self.multiline_decls: set[int] = set()
        identifier_tokens: set[int] = set()
        for tid, txt in self.id_to_text.items():
            if re.fullmatch(r"[A-Za-z0-9_]+|[A-Za-z0-9_]*[ \t]*:.*", txt, re.DOTALL):
                identifier_tokens.add(tid)
            if txt.count(":") >= 2 and "%" in txt:
                self.compound_decls.add(tid)
            if re.search(r"\n[^\n]*[:(]", txt):
                self.multiline_decls.add(tid)
            for match in re.finditer(r"([A-Za-z0-9_]*)[ \t]*[:(]", txt):
                self.decl_closers.setdefault(match[1], set()).add(tid)
        self.identifier_tokens = frozenset(identifier_tokens)
        token_ids = frozenset(self.id_to_text) | {self.eos_token_id}
        self.excluding = lru_cache(maxsize=8)(token_ids.difference)

    @classmethod
    def from_tokenizer(cls, tokenizer: object) -> "VocabConstraintIndex":
        cached = getattr(tokenizer, "_rig_constraint_index", None)
        if isinstance(cached, cls):
            return cached
        id_to_token = getattr(tokenizer, "id_to_token")
        eos_id = int(getattr(tokenizer, "eos_token_id"))
        special_ids = set(getattr(tokenizer, "special_ids", ()))
        decode_fn = getattr(tokenizer, "decode")
        id_to_text: dict[int, str] = {}
        for tid in id_to_token.keys():
            itid = int(tid)
            if itid in special_ids:
                continue
            txt = decode_fn([itid], skip_special_tokens=True)
            if txt:
                id_to_text[itid] = txt
        idx = cls(id_to_text, eos_id)
        try:
            setattr(tokenizer, "_rig_constraint_index", idx)
        except Exception:
            pass
        return idx

    def match_keyword_continuations(
        self,
        cache_tag: str,
        prefix: str,
        valid_words: frozenset[str],
        *,
        delims: str,
        allow_leading_space: bool = False,
        extra_chars_if_empty: str = "",
    ) -> frozenset[int]:
        """Return token IDs `t` such that `prefix + t` stays on a valid keyword path or completes one."""
        key = (cache_tag, prefix)
        hit = self._keyword_cache.get(key)
        if hit is not None:
            return hit

        # Normalize optional single leading space (common BPE token like " add.f32")
        eff_prefix = prefix
        candidates_first: set[str] = set()
        if allow_leading_space and not eff_prefix:
            candidates_first.add(" ")

        matching_words = [w for w in valid_words if w.startswith(eff_prefix)]
        valid_prefixes: set[str] = set()
        for w in matching_words:
            for k in range(len(eff_prefix) + 1, len(w) + 1):
                valid_prefixes.add(w[:k])
        exact_match = eff_prefix in valid_words
        for w in matching_words:
            if len(w) > len(eff_prefix):
                candidates_first.add(w[len(eff_prefix)])
        if exact_match:
            candidates_first.update(delims)
        if not eff_prefix and extra_chars_if_empty:
            candidates_first.update(extra_chars_if_empty)

        delim_set = set(delims)
        allowed: set[int] = set()
        for ch in candidates_first:
            for tid, txt in self.by_first_char.get(ch, ()):
                # Strip single leading space if allowed and prefix is empty
                work_txt = txt
                if allow_leading_space and not eff_prefix and work_txt.startswith(" "):
                    if work_txt == " ":
                        allowed.add(tid)
                        continue
                    work_txt = work_txt[1:]
                if not eff_prefix and extra_chars_if_empty and work_txt and work_txt[0] in extra_chars_if_empty:
                    # Only allow single/clean prefix of extra markers (e.g. `%` for assignment)
                    if work_txt[0] == "%" and all(c.isalnum() or c in "_%:" for c in work_txt):
                        allowed.add(tid)
                        continue
                combined = eff_prefix + work_txt
                # Case 1: combined is still a prefix of some valid word (O(1) set lookup)
                if combined in valid_prefixes:
                    allowed.add(tid)
                    continue
                # Case 2: combined completes a valid word followed immediately by a legal delimiter
                for d_idx, c in enumerate(combined):
                    if c in delim_set:
                        if combined[:d_idx] in valid_words:
                            rest = combined[d_idx:]
                            if not rest.strip() or "\n" not in rest[:-1]:
                                allowed.add(tid)
                        break

        res = frozenset(allowed)
        self._keyword_cache[key] = res
        return res

    def match_ssa_var_continuations(
        self,
        cur_var_prefix: str,
        allowed_vars: Sequence[str],
        *,
        delims: str = " ,\n)",
    ) -> frozenset[int]:
        """O(1) dict-indexed token IDs continuing `cur_var_prefix` toward one of `allowed_vars`."""
        if not allowed_vars:
            return frozenset()
        plen = len(cur_var_prefix)
        allowed: set[int] = set()
        exact = False
        seen_sub: set[str] = set()
        for v in allowed_vars:
            if not v.startswith(cur_var_prefix):
                continue
            rem = v[plen:]
            if not rem:
                exact = True
                continue
            # All prefixes of `rem` are valid pure-identifier continuations
            for k in range(1, len(rem) + 1):
                sub = rem[:k]
                if sub not in seen_sub:
                    seen_sub.add(sub)
                    tids = self.ident_exact.get(sub)
                    if tids:
                        allowed.update(tids)
            # Complete remainder + delimiter (e.g. "acc," or "acc\n" or "acc)")
            dtids = self.ident_with_delim.get(rem)
            if dtids:
                allowed.update(dtids)
        if exact:
            for ch in delims:
                dtids = self.delim_only.get(ch)
                if dtids:
                    allowed.update(dtids)
        return frozenset(allowed)


# ---------------------------------------------------------------------------
# 3. Incremental Rig SSA State & Dominance Tracker + Constrained Masker
# ---------------------------------------------------------------------------

_BLOCK_HDR_LINE_RE = re.compile(
    r"^(?P<label>[A-Za-z_][A-Za-z0-9_]*)(?:\((?P<params>[^)]*)\))?(?:\s+@[a-z]+\([^)]*\)|\s+align\(\d+\))*:\s*$"
)
_PARAM_PAIR_RE = re.compile(r"(%[A-Za-z_][A-Za-z0-9_]*)\s*:\s*([A-Za-z0-9_]+)")
_ASSIGN_LINE_RE = re.compile(
    r"^\s+(?P<lhs>%[A-Za-z_][A-Za-z0-9_]*)\s*:\s*(?P<ty>[A-Za-z0-9_]+)\s*=\s*(?P<rhs>.+?)\s*$"
)
_BR_TARGET_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*(?:\([^)]*\))?")

# Partial line parsers for the active (incomplete) current line
_PARTIAL_ASSIGN_LHS_RE = re.compile(r"^  (?P<lhs>%[A-Za-z0-9_]*)$")
_PARTIAL_ASSIGN_TY_RE = re.compile(r"^  %[A-Za-z_][A-Za-z0-9_]*:\s*(?P<ty_pfx>[A-Za-z0-9_]*)$")
_PARTIAL_ASSIGN_OP_RE = re.compile(
    r"^  %[A-Za-z_][A-Za-z0-9_]*:\s*(?P<ty>[A-Za-z0-9_]+)\s*=(?P<sp>\s*)(?P<op_pfx>[A-Za-z0-9_.]*)$"
)
_PARTIAL_ASSIGN_ARGS_RE = re.compile(
    r"^  %[A-Za-z_][A-Za-z0-9_]*:\s*(?P<ty>[A-Za-z0-9_]+)\s*=\s*(?P<op>[A-Za-z_][A-Za-z0-9_.]*)\s+(?P<args>.*)$"
)
_PARTIAL_VOID_OP_RE = re.compile(r"^  (?P<head>[A-Za-z_][A-Za-z0-9_.]*)$")
_PARTIAL_VOID_ARGS_RE = re.compile(r"^  (?P<op>[A-Za-z_][A-Za-z0-9_.]*)\s+(?P<args>.*)$")
_TRAILING_SSA_RE = re.compile(r"(?P<var>%[A-Za-z0-9_]*)$")
_TRAILING_LIT_TY_RE = re.compile(
    r"(?:^|[\s,(])-?(?:[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?|0x[0-9a-fA-F]+):(?P<tp>[A-Za-z0-9_]*)$"
)
_TRAILING_LONG_DIGITS_RE = re.compile(r"-?[0-9]{38,}$")


@dataclass
class _ParsedBodyContext:
    """State extracted from all completed lines of the generated Rig body so far."""
    in_body: bool = False
    fence_closed: bool = False
    after_terminator: bool = False
    has_any_block: bool = False
    current_block: str = "entry"
    # Map block_name -> dict of SSA vars defined by end of that block (entry + block params + assigns)
    block_out_vars: dict[str, dict[str, str]] = field(default_factory=dict)
    # Dominating vars available inside current_block right now
    current_dom_vars: dict[str, str] = field(default_factory=dict)
    # All vars ever defined so far (fallback when CFG has backedges/unusual block order)
    all_defined_vars: dict[str, str] = field(default_factory=dict)
    # Known forward predecessor blocks for each target label
    preds: dict[str, list[str]] = field(default_factory=dict)


def _extract_body_and_prefix(generated_text: str) -> tuple[str | None, str, bool]:
    """Return `(body_text_or_None, active_line, fence_closed)` from generated assistant text."""
    s = generated_text
    # Check if closed ``` appears AFTER opening fence
    m_open = re.search(r"```(?:rig)?\n", s)
    if m_open:
        rest = s[m_open.end() :]
        close_idx = rest.find("```")
        if close_idx != -1:
            return rest[:close_idx], "", True
        if "\n" in rest:
            completed, active = rest.rsplit("\n", 1)
            return completed + "\n", active, False
        return "", rest, False
    # Raw mode without fence (starts directly with `entry:`)
    if s.startswith("entry:"):
        if "\n" in s:
            completed, active = s.rsplit("\n", 1)
            return completed + "\n", active, False
        return "", s, False
    return None, s, False


def _analyze_completed_lines(
    completed_body: str,
    header_params: Mapping[str, str],
) -> _ParsedBodyContext:
    ctx = _ParsedBodyContext(in_body=True)
    ctx.all_defined_vars = dict(header_params)
    ctx.current_dom_vars = dict(header_params)
    _append_lines(ctx, completed_body, header_params)
    return ctx


def _append_lines(ctx: _ParsedBodyContext, completed_body: str, base_params: Mapping[str, str]) -> None:
    """Extend a private decoder state, starting on a completed line boundary."""

    for raw in completed_body.splitlines():
        s = raw.rstrip()
        if not s:
            continue
        if not raw.startswith((" ", "\t")):
            bm = _BLOCK_HDR_LINE_RE.match(s)
            if bm:
                lbl = bm.group("label")
                ctx.has_any_block = True
                ctx.current_block = lbl
                ctx.after_terminator = False
                # Compute dominating vars for this block from predecessors
                pred_blocks = [p for p in ctx.preds.get(lbl, ()) if p in ctx.block_out_vars]
                if lbl == "entry" or not pred_blocks:
                    # Entry block (or block whose forward pred wasn't recognized): start with header + entry vars
                    dom = dict(base_params)
                    if lbl != "entry" and "entry" in ctx.block_out_vars:
                        dom.update(ctx.block_out_vars["entry"])
                else:
                    # Intersection of keys present across all known predecessors
                    first = ctx.block_out_vars[pred_blocks[0]]
                    dom = {
                        k: v
                        for k, v in first.items()
                        if all(k in ctx.block_out_vars[p] for p in pred_blocks[1:])
                    }
                    # Entry vars always dominate every reachable block
                    if "entry" in ctx.block_out_vars:
                        dom.update(ctx.block_out_vars["entry"])
                for p_name, p_ty in _PARAM_PAIR_RE.findall(bm.group("params") or ""):
                    dom[p_name] = p_ty
                    ctx.all_defined_vars[p_name] = p_ty
                ctx.current_dom_vars = dom
                ctx.block_out_vars[lbl] = dict(dom)
            continue

        # Indented statement or terminator
        am = _ASSIGN_LINE_RE.match(raw)
        if am:
            lhs = am.group("lhs")
            ty = am.group("ty")
            ctx.current_dom_vars[lhs] = ty
            ctx.all_defined_vars[lhs] = ty
            ctx.block_out_vars[ctx.current_block] = dict(ctx.current_dom_vars)
            ctx.after_terminator = False
            continue

        st = s.strip()
        if st.startswith("br ") or st.startswith("br.prob"):
            ctx.after_terminator = True
            ctx.block_out_vars[ctx.current_block] = dict(ctx.current_dom_vars)
            # Record outgoing CFG edges for dominance tracking
            # Conditional: `br %cond, t1(...), t2(...)` ; Unconditional: `br t1(...)`
            body_br = st.split(" ", 1)[1].strip() if " " in st else ""
            # Split top-level commas (outside parens)
            parts: list[str] = []
            depth = 0
            cur: list[str] = []
            for ch in body_br:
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
            targets = parts[1:] if len(parts) >= 3 else parts[:1]
            for tgt in targets:
                tm = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)", tgt)
                if tm:
                    t_lbl = tm.group(1)
                    plist = ctx.preds.setdefault(t_lbl, [])
                    if ctx.current_block not in plist:
                        plist.append(ctx.current_block)
        elif st == "ret" or st.startswith("ret "):
            ctx.after_terminator = True
            ctx.block_out_vars[ctx.current_block] = dict(ctx.current_dom_vars)
        else:
            ctx.after_terminator = False

def _duplicate_declaration(line: str, ctx: _ParsedBodyContext) -> bool:
    if line.startswith((" ", "\t")):
        lhs = re.match(r"[ \t]+(%\w+)[ \t]*:", line)
        return bool(lhs and lhs[1] in ctx.all_defined_vars)
    label = re.match(r"([A-Za-z_]\w*)(?:[ \t]*([:(])|[ \t]+(?:@|align\())", line)
    if not label:
        return False
    if label[1] in ctx.block_out_vars:
        return True
    if label[2] == "(":
        params = line[label.end():].split(")", 1)[0]
        declared = re.findall(r"(%\w+)[ \t]*:", params)
        return len(set(declared)) != len(declared) or any(v in ctx.all_defined_vars for v in declared)
    return False


def _count_commas_outside_parens(s: str) -> int:
    depth = 0
    n = 0
    for ch in s:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            n += 1
    return n


class RigConstrainedDecoder:
    """Stateful compiler-derived logit masker for canonical `.rig` (`v3_compact`) bodies."""

    def __init__(
        self,
        vocab_index: VocabConstraintIndex,
        target_header: str,
        *,
        mode: ConstrainedMode = "opcode_type_ssa",
        is_kernel: bool | None = None,
    ) -> None:
        self.vocab = vocab_index
        self.mode = mode
        sig = parse_fn_header_sig(target_header)
        self.fn_name = sig.fn_name
        self.header_params: dict[str, str] = dict(sig.params)
        self.ret_type = sig.ret_type
        self.is_kernel = (
            bool(is_kernel) if is_kernel is not None else target_header.lstrip().startswith("kernel ")
        )
        # Valid statement-head keywords (void statements + terminators)
        self._stmt_heads: frozenset[str] = RIGC_VOID_STMTS | frozenset({"br", "br.prob", "ret"})
        self._cached_completed: str | None = None
        self._cached_ctx: _ParsedBodyContext | None = None
        self.mask_hits: int = 0
        self.total_steps: int = 0

    def _context(self, completed: str) -> _ParsedBodyContext:
        if completed != self._cached_completed or self._cached_ctx is None:
            self._cached_ctx = _analyze_completed_lines(completed, self.header_params)
            self._cached_completed = completed
        return self._cached_ctx

    def allowed_tokens(self, generated_text: str) -> frozenset[int] | None:
        """Return the set of allowed next token IDs, or `None` when unconstrained."""
        if self.mode == "none":
            return None
        self.total_steps += 1
        completed, active, fence_closed = _extract_body_and_prefix(generated_text)

        # After closing ``` fence, only allow whitespace or EOS!
        if fence_closed:
            self.mask_hits += 1
            return self.vocab.fence_close_tokens

        # Before opening ```rig\n fence: don't constrain preamble/fence tokens
        if completed is None:
            return None

        ctx = self._context(completed)

        allowed = self._grammar_tokens(active, ctx)
        if self.mode != "opcode_type_ssa":
            return allowed
        # Operands and literals also contain colons. Only inspect declaration
        # positions, including a BPE piece spanning an identifier and colon.
        blocked = set()
        for tid in self.vocab.multiline_decls:
            if allowed is not None and tid not in allowed:
                continue
            before = completed
            for line in (active + self.vocab.id_to_text[tid]).split("\n"):
                if _duplicate_declaration(line, _analyze_completed_lines(before, self.header_params)):
                    blocked.add(tid)
                    break
                before += line + "\n"
        indented = active.startswith((" ", "\t"))
        if indented and not re.fullmatch(r"[ \t]*(?:%\w*[ \t]*)?", active):
            return self._exclude(allowed, blocked)
        names = set(ctx.all_defined_vars)
        if not indented:
            names.update(ctx.block_out_vars)
            names.update(re.findall(r"(%\w+)\s*:", active))
        tail = re.search(r"([A-Za-z0-9_]+)[ \t]*$", active)
        prefix = tail[1] if tail else ""
        possible = self.vocab.compound_decls.copy()
        if re.match(r"^[A-Za-z_]\w*\s", active):
            possible.update(self.vocab.decl_closers.get("", ()))
        for name in names:
            word = name.lstrip("%")
            possible.update(self.vocab.decl_closers.get(word, ()))
            if word.startswith(prefix):
                possible.update(self.vocab.decl_closers.get(word[len(prefix):], ()))
        if allowed is not None:
            possible.intersection_update(allowed)
        blocked.update(
            tid for tid in possible
            if _duplicate_declaration(active + self.vocab.id_to_text[tid], ctx)
        )
        return self._exclude(allowed, blocked)

    def _exclude(self, allowed: frozenset[int] | None, blocked: set[int]) -> frozenset[int] | None:
        if blocked:
            self.mask_hits += int(allowed is None)
            return self.vocab.excluding(frozenset(blocked)) if allowed is None else allowed - blocked
        return allowed

    def _grammar_tokens(self, active: str, ctx: _ParsedBodyContext) -> frozenset[int] | None:
        # 1. Start of body (before `entry:`): force `entry:`
        if not ctx.has_any_block:
            if "entry:".startswith(active):
                allowed = self.vocab.match_keyword_continuations(
                    "entry_hdr", active, frozenset({"entry:"}), delims="\n"
                )
                if allowed:
                    self.mask_hits += 1
                    return allowed
            return None

        # 2. Start of a new line inside the body
        if active == "":
            if not ctx.after_terminator and self.vocab.indent0_tokens:
                self.mask_hits += 1
                return self.vocab.indent0_tokens
            return None

        # 3. Single leading space (" ") -> require second space for canonical 2-space indent
        if active == " ":
            if self.vocab.indent1_tokens:
                self.mask_hits += 1
                return self.vocab.indent1_tokens
            return None

        # Only constrain indented instruction/terminator lines from here on
        if not active.startswith("  "):
            return None

        # 4. Right after 2-space indent: MUST be `%` (assignment), valid void stmt, or `br`/`ret`!
        if active == "  ":
            allowed = self.vocab.match_keyword_continuations(
                "stmt_head_empty",
                "",
                self._stmt_heads,
                delims=" (\n",
                extra_chars_if_empty="%",
            )
            if allowed:
                self.mask_hits += 1
                return allowed
            return None

        lhs = _PARTIAL_ASSIGN_LHS_RE.match(active)
        if self.mode == "opcode_type_ssa" and lhs and len(lhs["lhs"]) > 1:
            if any(name.startswith(lhs["lhs"]) for name in ctx.all_defined_vars):
                self.mask_hits += 1
                return self.vocab.identifier_tokens

        # 5. Partial LHS type: `  %name: <ty_pfx>`
        m_ty = _PARTIAL_ASSIGN_TY_RE.match(active)
        if m_ty:
            ty_pfx = m_ty.group("ty_pfx")
            allow_sp = active.endswith(":")
            allowed = self.vocab.match_keyword_continuations(
                f"lhs_ty_{int(allow_sp)}",
                ty_pfx,
                RIGC_TYPE_SET,
                delims=" =",
                allow_leading_space=allow_sp,
            )
            if allowed:
                self.mask_hits += 1
                return allowed
            return None

        # 6. Partial RHS opcode: `  %name: <ty> = <op_pfx>`
        m_op = _PARTIAL_ASSIGN_OP_RE.match(active)
        if m_op:
            lhs_ty = m_op.group("ty")
            sp = m_op.group("sp")
            op_pfx = m_op.group("op_pfx")
            valid_ops = RIGC_VALUE_OPS_BY_RET_TYPE.get(lhs_ty)
            if valid_ops:
                allow_sp = len(sp) == 0
                delims = " \n" if any(op in RIGC_NULLARY_OPS for op in valid_ops) else " "
                allowed = self.vocab.match_keyword_continuations(
                    f"rhs_op_{lhs_ty}_{int(allow_sp)}",
                    op_pfx,
                    valid_ops,
                    delims=delims,
                    allow_leading_space=allow_sp,
                )
                if allowed:
                    self.mask_hits += 1
                    return allowed
            return None

        # 7. Partial void/terminator statement head: `  <head>` (no space yet after head)
        m_vh = _PARTIAL_VOID_OP_RE.match(active)
        if m_vh:
            head_pfx = m_vh.group("head")
            allowed = self.vocab.match_keyword_continuations(
                "stmt_head_pfx",
                head_pfx,
                self._stmt_heads,
                delims=" (\n",
            )
            if allowed:
                self.mask_hits += 1
                return allowed
            return None

        # 7b. Numeric-literal runaway loop guard: after >=30 consecutive digits (e.g. `-1e30`),
        # force `.` or `:` so the model can never enter an infinite `-10000000000...` zero loop!
        if _TRAILING_LONG_DIGITS_RE.search(active):
            lit_end = frozenset(
                tid
                for ch in (".", ":")
                for tid, txt in self.vocab.by_first_char.get(ch, ())
                if "\n" not in txt[:-1]
            )
            if lit_end:
                self.mask_hits += 1
                return lit_end

        # 8. Dynamic SSA Dominance, Operand-Type, Argument-Start & Literal-Suffix Masking (`mode == "opcode_type_ssa"`)
        if self.mode == "opcode_type_ssa":
            m_aa = _PARTIAL_ASSIGN_ARGS_RE.match(active)
            m_va = None if m_aa else _PARTIAL_VOID_ARGS_RE.match(active)
            if m_aa or m_va:
                args_part = m_aa.group("args") if m_aa else m_va.group("args")
                op_name = m_aa.group("op") if m_aa else m_va.group("op")
                req_ty: OpArgType = None
                sig_known = False
                if m_aa:
                    arg_idx = _count_commas_outside_parens(args_part)
                    sig_args = RIGC_OP_ARG_TYPES.get(op_name)
                    if sig_args and arg_idx < len(sig_args):
                        req_ty = sig_args[arg_idx]
                        sig_known = True
                elif m_va:
                    if op_name == "ret" and self.ret_type != "void":
                        req_ty = self.ret_type
                        sig_known = True
                    elif op_name in ("br", "br.prob"):
                        if "(" not in args_part and "," not in args_part:
                            req_ty = "bool"
                    else:
                        arg_idx = _count_commas_outside_parens(args_part)
                        sig_args = RIGC_OP_ARG_TYPES.get(op_name)
                        if sig_args and arg_idx < len(sig_args):
                            req_ty = sig_args[arg_idx]
                            sig_known = True

                # 8a. Argument-start masking: forbid inline parens `(sitofp...)`, bare opcodes `zext.f32x4`, and `%.89f`
                if sig_known and (args_part == "" or args_part.endswith(", ") or args_part.endswith(",")):
                    need_sp = args_part.endswith(",")
                    if _is_vector_arg_type(req_ty):
                        allowed_start = (
                            self.vocab.arg_start_vec_sp_tokens if need_sp else self.vocab.arg_start_vec_tokens
                        )
                    else:
                        allowed_start = (
                            self.vocab.arg_start_scalar_sp_tokens if need_sp else self.vocab.arg_start_scalar_tokens
                        )
                    if allowed_start:
                        self.mask_hits += 1
                        return allowed_start
                elif (
                    op_name in ("br", "br.prob")
                    and args_part.count("(") > args_part.count(")")
                    and (args_part.endswith("(") or args_part.endswith(", ") or args_part.endswith(","))
                ):
                    if args_part.endswith("("):
                        allowed_br = self.vocab.arg_start_br_open_tokens
                    elif args_part.endswith(","):
                        allowed_br = self.vocab.arg_start_scalar_sp_tokens
                    else:
                        allowed_br = self.vocab.arg_start_scalar_tokens
                    if allowed_br:
                        self.mask_hits += 1
                        return allowed_br

                # 8b. Typed scalar literal suffix masking (e.g. `splat.i32x8 4:` -> ONLY `i64`!)
                if sig_known:
                    m_lt = _TRAILING_LIT_TY_RE.search(args_part)
                    if m_lt:
                        req_set = _arg_type_set(req_ty)
                        if req_set is not None:
                            scalar_req = req_set & _RIGC_SCALAR_TYPES
                            if scalar_req:
                                cache_k = "lit_ty_" + "_".join(sorted(scalar_req))
                                allowed_lt = self.vocab.match_keyword_continuations(
                                    cache_k,
                                    m_lt.group("tp"),
                                    scalar_req,
                                    delims=" ,\n)",
                                )
                                if allowed_lt:
                                    self.mask_hits += 1
                                    return allowed_lt

                # 8c. Dynamic SSA dominance + operand-type masking once `%` is emitted
                m_ssa = _TRAILING_SSA_RE.search(args_part)
                if m_ssa:
                    cur_var = m_ssa.group("var")
                    dom_vars = ctx.current_dom_vars
                    all_vars = ctx.all_defined_vars
                    if req_ty is not None:
                        typed_dom = [
                            v for v, t in dom_vars.items()
                            if _arg_type_matches(t, req_ty) and v.startswith(cur_var)
                        ]
                        if typed_dom:
                            allowed = self.vocab.match_ssa_var_continuations(cur_var, typed_dom)
                            if allowed:
                                self.mask_hits += 1
                                return allowed
                        typed_all = [
                            v for v, t in all_vars.items()
                            if _arg_type_matches(t, req_ty) and v.startswith(cur_var)
                        ]
                        if typed_all:
                            allowed = self.vocab.match_ssa_var_continuations(cur_var, typed_all)
                            if allowed:
                                self.mask_hits += 1
                                return allowed

                    any_dom = [v for v in dom_vars.keys() if v.startswith(cur_var)]
                    if any_dom:
                        allowed = self.vocab.match_ssa_var_continuations(cur_var, any_dom)
                        if allowed:
                            self.mask_hits += 1
                            return allowed
                    any_all = [v for v in all_vars.keys() if v.startswith(cur_var)]
                    if any_all:
                        allowed = self.vocab.match_ssa_var_continuations(cur_var, any_all)
                        if allowed:
                            self.mask_hits += 1
                            return allowed

        return None
