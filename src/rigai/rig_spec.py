"""RigSpec v1: Non-English typed, machine-parseable, executable formal agent spec IR.

Designed for compact, zero-prose Frontier <-> Puny <-> Nano delegation using standard
pretrained BPE code/math tokens (no custom vocabulary, no English prose heuristics):

Supports two lossless forms:
1. Standalone typed form (self-contained):
    @fn riginfer_dequant_q8_vec(dst:f32*, qs:i8*, scale:f32, n:i64) -> void
      if n<=0: ret
      for i in 0..n: dst[i]=f32(qs[i])*scale

2. Header-delta module form (bound against an existing `.rig` skeleton so Frontier never
   repeats signatures already present in the `.rig` file, cutting spec tokens vs English):
    @ptr f32*
    @riginfer_dequant_q8_vec [i8*:qs]
    if n<=0: ret
    for i in 0..n: dst[i]=f32(qs[i])*scale

Deterministic AST analysis replaces brittle English keyword regexes in Puny:
- Exact pointer element types & strides (`f32*` -> 4B, `i8*` -> 1B signed via `load8.i64`+`shl/sar 56`, etc.)
- Automatic callee dependency graph extraction (`callees`)
- Exact pure-wrapper vs loop vs GPU-kernel classification (`is_pure_wrapper`)
- Safe Python AST interpreter (`eval_rig_spec`) verifies specs directly against reference oracles.
"""

from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass
from typing import Any

from rigai.rig_source import parse_functions


class RigSpecError(ValueError):
    """Raised when a RigSpec declaration or statement is malformed."""


_SCALAR_TYPES = frozenset({
    "void", "bool", "i8", "u8", "i32", "u32", "i64", "u64", "f32", "f64", "ptr", "f32x4", "f32x8"
})
_PTR_ELEM_STRIDE: dict[str, int] = {
    "i8": 1,
    "u8": 1,
    "i32": 4,
    "u32": 4,
    "f32": 4,
    "i64": 8,
    "u64": 8,
    "f64": 8,
    "ptr": 8,
    "f32x4": 16,
    "f32x8": 32,
}
_BUILTIN_FUNCS = frozenset({
    "f32", "f64", "i64", "i32", "i8", "u8", "bool",
    "sqrt", "abs", "min", "max", "clamp", "fma",
    "floor", "ceil", "round", "trunc",
    "gid", "alloca", "sum", "prod",
})

_FULL_HEADER_RE = re.compile(
    r"^@(?P<kind>fn|kernel)\s+"
    r"(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*"
    r"\((?P<params>[^)]*)\)\s*"
    r"(?:->\s*(?P<ret>[A-Za-z0-9_*]+))?\s*"
    r"(?:\[(?P<effects>[^\]]*)\])?\s*$"
)
_DELTA_HEADER_RE = re.compile(
    r"^@(?P<name>[A-Za-z_][A-Za-z0-9_]*)"
    r"(?:\s+\[(?P<ptrs>[^\]]*)\])?\s*$"
)
_PTR_DEFAULT_RE = re.compile(r"^@ptr\s+(?P<ty>[A-Za-z0-9_]+\*)\s*$")
_PARAM_RE = re.compile(r"^(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*:\s*(?P<ty>[A-Za-z0-9_*]+)$")
_RIG_PARAM_DECL_RE = re.compile(r"%(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*:\s*(?P<ty>[A-Za-z0-9_]+)")
_GUARD_ARROW_RE = re.compile(r"^guard\s+(?P<cond>.+?)\s*=>\s*(?P<action>.+?)\s*$")
_GUARD_IF_RE = re.compile(r"^if\s+(?P<cond>.+?)\s*:\s*(?P<action>.+?)\s*$")
_FOR_RE = re.compile(
    r"^for\s+(?P<var>[A-Za-z_][A-Za-z0-9_]*)\s+in\s+(?P<start>.+?)\.\.(?P<end>.+?)\s*:\s*(?P<body>.*)$"
)
_LHS_INDEX_RE = re.compile(r"^(?P<arr>[A-Za-z_][A-Za-z0-9_]*)\s*\[(?P<idx>.+?)\]$")
_LHS_VAR_RE = re.compile(r"^(?P<var>[A-Za-z_][A-Za-z0-9_]*)$")
_CALL_NAME_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")


@dataclass(frozen=True)
class RigSpecParam:
    name: str
    ty: str  # e.g. "f32*", "i8*", "i64", "f32"

    @property
    def is_ptr(self) -> bool:
        return self.ty.endswith("*") or self.ty == "ptr"

    @property
    def elem_type(self) -> str | None:
        return self.ty[:-1] if self.ty.endswith("*") else None

    @property
    def rig_type(self) -> str:
        if self.is_ptr:
            return "ptr"
        if self.ty in ("i8", "u8", "u64"):
            return "i64"
        if self.ty == "u32":
            return "i32"
        return self.ty

    @property
    def elem_stride(self) -> int | None:
        et = self.elem_type
        return _PTR_ELEM_STRIDE.get(et) if et else None

    def canonical(self) -> str:
        return f"{self.name}:{self.ty}"


@dataclass(frozen=True)
class RigSpecFn:
    fn_name: str
    is_kernel: bool
    params: tuple[RigSpecParam, ...]
    ret_type: str
    effects: tuple[str, ...]
    body_lines: tuple[str, ...]
    raw_source: str

    @property
    def param_map(self) -> dict[str, RigSpecParam]:
        return {p.name: p for p in self.params}

    @property
    def ptr_elem_types(self) -> tuple[str, ...]:
        seen: list[str] = []
        for p in self.params:
            if p.elem_type and p.elem_type not in seen:
                seen.append(p.elem_type)
        return tuple(seen)

    @property
    def callees(self) -> tuple[str, ...]:
        seen: list[str] = []
        for ln in self.body_lines:
            for m in _CALL_NAME_RE.finditer(ln):
                name = m.group(1)
                if name not in _BUILTIN_FUNCS and name != self.fn_name and name not in seen:
                    seen.append(name)
        return tuple(seen)

    @property
    def has_loop(self) -> bool:
        for ln in self.body_lines:
            s = ln.strip()
            if s.startswith("for ") or "sum(" in s or "prod(" in s:
                return True
        return False

    @property
    def uses_alloca(self) -> bool:
        return any("alloca(" in ln for ln in self.body_lines)

    @property
    def uses_gid(self) -> bool:
        return any("gid(" in ln for ln in self.body_lines)

    @property
    def uses_int_to_float(self) -> bool:
        joined = "\n".join(self.body_lines)
        return "f32(" in joined or "f64(" in joined

    @property
    def uses_fma(self) -> bool:
        return any("fma(" in ln for ln in self.body_lines)

    @property
    def is_pure_wrapper(self) -> bool:
        return bool(self.callees) and not self.has_loop and not self.uses_alloca and not self.is_kernel

    def canonical_header(self) -> str:
        kind = "@kernel" if self.is_kernel else "@fn"
        params_s = ", ".join(p.canonical() for p in self.params)
        eff_s = f" [{', '.join(self.effects)}]" if self.effects else ""
        return f"{kind} {self.fn_name}({params_s}) -> {self.ret_type}{eff_s}"

    def canonical_text(self) -> str:
        lines = [self.canonical_header()]
        for ln in self.body_lines:
            lines.append("  " + ln)
        return "\n".join(lines)

    def delta_text(self, default_ptr_type: str | None = None) -> str:
        """Compact header-delta serialization (omits scalar sigs already in `.rig` skeleton)."""
        grouped: dict[str, list[str]] = {}
        for p in self.params:
            if p.ty.endswith("*") and p.ty != default_ptr_type:
                grouped.setdefault(p.ty, []).append(p.name)
        if grouped:
            ann = " ".join(f"{ty}:{','.join(names)}" for ty, names in grouped.items())
            hdr = f"@{self.fn_name} [{ann}]"
        else:
            hdr = f"@{self.fn_name}"
        return "\n".join([hdr, *self.body_lines])


@dataclass(frozen=True)
class RigSpecModule:
    functions: tuple[RigSpecFn, ...]

    @property
    def by_name(self) -> dict[str, RigSpecFn]:
        return {fn.fn_name: fn for fn in self.functions}

    def dependency_graph(self) -> dict[str, tuple[str, ...]]:
        known = set(self.by_name.keys())
        return {
            fn.fn_name: tuple(c for c in fn.callees if c in known)
            for fn in self.functions
        }

    def canonical_text(self) -> str:
        return "\n\n".join(fn.canonical_text() for fn in self.functions)

    def delta_text(self, default_ptr_type: str = "f32*") -> str:
        lines = [f"@ptr {default_ptr_type}"]
        for fn in self.functions:
            lines.append(fn.delta_text(default_ptr_type=default_ptr_type))
        return "\n".join(lines)


def _validate_type(ty: str) -> None:
    if ty.endswith("*"):
        base = ty[:-1]
        if base not in _PTR_ELEM_STRIDE:
            raise RigSpecError(f"Unsupported pointer element type: {ty!r}")
        return
    if ty not in _SCALAR_TYPES:
        raise RigSpecError(f"Unsupported RigSpec type: {ty!r}")


def _split_top_level(s: str, sep: str) -> list[str]:
    out: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in s:
        if ch in "([":
            depth += 1
            cur.append(ch)
        elif ch in ")]":
            depth -= 1
            if depth < 0:
                raise RigSpecError(f"Unbalanced closing bracket in {s!r}")
            cur.append(ch)
        elif ch == sep and depth == 0:
            part = "".join(cur).strip()
            if part:
                out.append(part)
            cur = []
        else:
            cur.append(ch)
    if depth != 0:
        raise RigSpecError(f"Unbalanced brackets in {s!r}")
    tail = "".join(cur).strip()
    if tail:
        out.append(tail)
    return out


def _split_top_level_assign(stmt: str) -> tuple[str, str] | None:
    """Split `lhs = rhs` on the first top-level single `=` (ignoring `==`, `!=`, `<=`, `>=`, `=>`)."""
    depth = 0
    n = len(stmt)
    for i, ch in enumerate(stmt):
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        elif ch == "=" and depth == 0:
            prev_ch = stmt[i - 1] if i > 0 else ""
            next_ch = stmt[i + 1] if i + 1 < n else ""
            if prev_ch in ("=", "!", "<", ">") or next_ch in ("=", ">"):
                continue
            return stmt[:i].strip(), stmt[i + 1 :].strip()
    return None


def _match_guard(s: str) -> tuple[str, str] | None:
    gm = _GUARD_ARROW_RE.match(s)
    if gm:
        return gm.group("cond").strip(), gm.group("action").strip()
    im = _GUARD_IF_RE.match(s)
    if im:
        return im.group("cond").strip(), im.group("action").strip()
    return None


def _validate_simple_stmt(stmt: str) -> None:
    s = stmt.strip()
    if not s:
        return
    gm = _match_guard(s)
    if gm is not None:
        _validate_simple_stmt(gm[1])
        return
    if s == "ret" or s.startswith("ret "):
        return
    asgn = _split_top_level_assign(s)
    if asgn is not None:
        lhs_s, rhs_s = asgn
        if not lhs_s or not rhs_s:
            raise RigSpecError(f"Malformed assignment: {stmt!r}")
        lhs_targets = _split_top_level(lhs_s, ",")
        for tgt in lhs_targets:
            if not (_LHS_INDEX_RE.match(tgt) or _LHS_VAR_RE.match(tgt)):
                raise RigSpecError(f"Invalid assignment target {tgt!r} in {stmt!r}")
        return
    if _CALL_NAME_RE.match(s):
        return
    raise RigSpecError(f"Invalid RigSpec statement: {stmt!r}")


def _validate_body_lines(body_lines: list[str]) -> None:
    if not body_lines:
        raise RigSpecError("RigSpec function body cannot be empty")
    for raw in body_lines:
        s = raw.strip()
        if not s:
            continue
        fm = _FOR_RE.match(s)
        if fm:
            body = fm.group("body").strip()
            if body:
                for sub in _split_top_level(body, ";"):
                    _validate_simple_stmt(sub)
            continue
        for sub in _split_top_level(s, ";"):
            _validate_simple_stmt(sub)


def _parse_ptr_annotations(ptrs_str: str) -> dict[str, str]:
    """Parse `[i8*:qs f32*:dst,x]` into `{param_name: ptr_type}`."""
    overrides: dict[str, str] = {}
    if not ptrs_str.strip():
        return overrides
    for token in ptrs_str.strip().split():
        if ":" not in token:
            raise RigSpecError(f"Invalid pointer annotation {token!r}; expected `type*:p1,p2`")
        left, right = token.split(":", 1)
        if left.endswith("*"):
            _validate_type(left)
            for pname in right.split(","):
                pn = pname.strip()
                if not pn:
                    raise RigSpecError(f"Empty param name in pointer annotation {token!r}")
                overrides[pn] = left
        elif right.endswith("*"):
            _validate_type(right)
            overrides[left.strip()] = right
        else:
            raise RigSpecError(f"Pointer annotation must end with '*': {token!r}")
    return overrides


def _params_from_rig_header(
    fn_header: str,
    ptr_overrides: dict[str, str],
    default_ptr_type: str | None,
) -> tuple[RigSpecParam, ...]:
    m = re.search(r"\((?P<params>[^)]*)\)", fn_header)
    if not m:
        raise RigSpecError(f"Cannot extract parameters from Rig header: {fn_header!r}")
    out: list[RigSpecParam] = []
    for pm in _RIG_PARAM_DECL_RE.finditer(m.group("params")):
        name = pm.group("name")
        rty = pm.group("ty")
        if rty == "ptr":
            ty = ptr_overrides.get(name) or default_ptr_type or "ptr"
        else:
            ty = rty
        _validate_type(ty)
        out.append(RigSpecParam(name=name, ty=ty))
    return tuple(out)


def parse_rig_spec(text: str, *, rig_source: str | None = None, default_ptr_type: str | None = None) -> RigSpecFn:
    """Parse a single `@fn`/`@kernel` or header-delta `@fn_name` RigSpec declaration."""
    mod = parse_rig_spec_module(text, rig_source=rig_source, default_ptr_type=default_ptr_type)
    if len(mod.functions) != 1:
        raise RigSpecError(f"Expected 1 RigSpec function, found {len(mod.functions)}")
    return mod.functions[0]


def parse_rig_spec_module(
    text: str,
    *,
    rig_source: str | None = None,
    default_ptr_type: str | None = None,
) -> RigSpecModule:
    """Parse one or more RigSpec declarations (standalone or header-delta against `rig_source`)."""
    rig_fns = parse_functions(rig_source) if rig_source else {}
    cur_default_ptr = default_ptr_type
    blocks: list[tuple[str, list[str]]] = []
    cur_header: str | None = None
    cur_body: list[str] = []

    for ln in text.splitlines():
        stripped = ln.strip()
        if not stripped or stripped.startswith("#"):
            continue
        pm = _PTR_DEFAULT_RE.match(stripped)
        if pm:
            _validate_type(pm.group("ty"))
            cur_default_ptr = pm.group("ty")
            continue
        if stripped.startswith("@"):
            if cur_header is not None:
                blocks.append((cur_header, cur_body))
            cur_header = stripped
            cur_body = []
        else:
            if cur_header is None:
                raise RigSpecError(f"Unexpected RigSpec line before @ header: {ln!r}")
            indent = len(ln) - len(ln.lstrip(" "))
            norm = ("  " if indent >= 4 else "") + stripped
            cur_body.append(norm)

    if cur_header is not None:
        blocks.append((cur_header, cur_body))
    if not blocks:
        raise RigSpecError("No @fn, @kernel, or @<fn_name> declarations found in RigSpec text")

    fns: list[RigSpecFn] = []
    for hdr, body in blocks:
        fm = _FULL_HEADER_RE.match(hdr)
        if fm:
            is_kernel = fm.group("kind") == "kernel"
            fn_name = fm.group("name")
            ret_type = (fm.group("ret") or "void").strip()
            _validate_type(ret_type)
            params_raw = fm.group("params").strip()
            params: list[RigSpecParam] = []
            if params_raw:
                for item in _split_top_level(params_raw, ","):
                    pm2 = _PARAM_RE.match(item)
                    if not pm2:
                        raise RigSpecError(f"Malformed RigSpec parameter {item!r} in {fn_name}")
                    pty = pm2.group("ty")
                    _validate_type(pty)
                    params.append(RigSpecParam(name=pm2.group("name"), ty=pty))
            eff_raw = (fm.group("effects") or "").strip()
            effects = tuple(e.strip() for e in eff_raw.split(",") if e.strip()) if eff_raw else ()
            _validate_body_lines(body)
            fns.append(
                RigSpecFn(
                    fn_name=fn_name,
                    is_kernel=is_kernel,
                    params=tuple(params),
                    ret_type=ret_type,
                    effects=effects,
                    body_lines=tuple(body),
                    raw_source="\n".join([hdr] + ["  " + b for b in body]),
                )
            )
            continue

        dm = _DELTA_HEADER_RE.match(hdr)
        if dm and dm.group("name") not in ("fn", "kernel", "ptr"):
            fn_name = dm.group("name")
            if fn_name not in rig_fns:
                raise RigSpecError(
                    f"Header-delta RigSpec `@{fn_name}` requires `rig_source` containing `{fn_name}`"
                )
            rfn = rig_fns[fn_name]
            ptr_ov = _parse_ptr_annotations(dm.group("ptrs") or "")
            params_t = _params_from_rig_header(rfn.header, ptr_ov, cur_default_ptr)
            _validate_body_lines(body)
            fns.append(
                RigSpecFn(
                    fn_name=fn_name,
                    is_kernel=rfn.is_kernel,
                    params=params_t,
                    ret_type=rfn.ret,
                    effects=rfn.effects,
                    body_lines=tuple(body),
                    raw_source="\n".join([hdr] + list(body)),
                )
            )
            continue

        raise RigSpecError(f"Malformed RigSpec header: {hdr!r}")

    return RigSpecModule(functions=tuple(fns))


def format_rig_spec(spec: RigSpecFn) -> str:
    return spec.canonical_text()


def format_rig_spec_module(mod: RigSpecModule) -> str:
    return mod.canonical_text()


# ---------------------------------------------------------------------------
# Safe Executable Reference Interpreter (zero `eval()`, exact i8/f32/ptr views)
# ---------------------------------------------------------------------------

class _PtrView:
    """Pointer view into a backing Python list with element type & base offset."""

    def __init__(self, buf: list[Any], elem_type: str, offset: int = 0) -> None:
        self.buf = buf
        self.elem_type = elem_type
        self.offset = offset

    def __getitem__(self, idx: int) -> Any:
        raw = self.buf[self.offset + int(idx)]
        if self.elem_type == "i8":
            b = int(raw) & 0xFF
            return b - 256 if b >= 128 else b
        if self.elem_type == "u8":
            return int(raw) & 0xFF
        if self.elem_type in ("f32", "f64"):
            return float(raw)
        return int(raw)

    def __setitem__(self, idx: int, val: Any) -> None:
        pos = self.offset + int(idx)
        if self.elem_type in ("f32", "f64"):
            self.buf[pos] = float(val)
        elif self.elem_type in ("i8", "u8"):
            self.buf[pos] = int(val) & 0xFF
        else:
            self.buf[pos] = int(val)

    def __add__(self, delta: int) -> "_PtrView":
        return _PtrView(self.buf, self.elem_type, self.offset + int(delta))


class _ReturnSignal(Exception):
    def __init__(self, value: Any) -> None:
        self.value = value


def _find_matching_paren(s: str, open_idx: int) -> int:
    depth = 0
    for i in range(open_idx, len(s)):
        if s[i] == "(":
            depth += 1
        elif s[i] == ")":
            depth -= 1
            if depth == 0:
                return i
    raise RigSpecError(f"Unbalanced '(' in expression: {s!r}")


def _eval_expr(
    expr_str: str,
    env: dict[str, Any],
    module_fns: dict[str, RigSpecFn],
    *,
    gid_vals: tuple[int, int, int] = (0, 0, 0),
) -> Any:
    """Safely evaluate a RigSpec expression using Python's `ast` module."""
    s = expr_str.strip()
    red_prefix = re.search(r"\b(sum|prod)\(", s)
    if red_prefix is not None:
        kind = red_prefix.group(1)
        open_idx = red_prefix.end() - 1
        close_idx = _find_matching_paren(s, open_idx)
        inner = s[open_idx + 1 : close_idx].strip()
        colon_parts = _split_top_level(inner, ":")
        if len(colon_parts) != 2:
            raise RigSpecError(f"Malformed {kind}(...) reduction: {s[red_prefix.start():close_idx+1]!r}")
        hdr_s, body_expr = colon_parts[0].strip(), colon_parts[1].strip()
        hm = re.match(r"^(?P<var>[A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?P<start>.+?)\.\.(?P<end>.+?)$", hdr_s)
        if not hm:
            raise RigSpecError(f"Malformed {kind}(...) header: {hdr_s!r}")
        var = hm.group("var")
        lo = int(_eval_expr(hm.group("start"), env, module_fns, gid_vals=gid_vals))
        hi = int(_eval_expr(hm.group("end"), env, module_fns, gid_vals=gid_vals))
        acc = 0.0 if kind == "sum" else 1.0
        for val_i in range(lo, hi):
            sub_env = dict(env)
            sub_env[var] = val_i
            term = _eval_expr(body_expr, sub_env, module_fns, gid_vals=gid_vals)
            acc = (acc + term) if kind == "sum" else (acc * term)
        tmp_name = f"__red_{len(env)}"
        next_env = dict(env)
        next_env[tmp_name] = acc
        replaced = s[: red_prefix.start()] + tmp_name + s[close_idx + 1 :]
        return _eval_expr(replaced, next_env, module_fns, gid_vals=gid_vals)

    try:
        tree = ast.parse(s, mode="eval")
    except SyntaxError as exc:
        raise RigSpecError(f"Invalid RigSpec expression {s!r}: {exc}") from exc

    def _eval_node(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval_node(node.body)
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise RigSpecError(f"Undefined RigSpec variable: {node.id!r}")
            return env[node.id]
        if isinstance(node, ast.UnaryOp):
            v = _eval_node(node.operand)
            if isinstance(node.op, ast.USub):
                return -v
            if isinstance(node.op, ast.UAdd):
                return +v
            if isinstance(node.op, ast.Invert):
                return ~int(v)
            if isinstance(node.op, ast.Not):
                return not bool(v)
            raise RigSpecError(f"Unsupported unary op: {type(node.op).__name__}")
        if isinstance(node, ast.BinOp):
            l = _eval_node(node.left)
            r = _eval_node(node.right)
            if isinstance(node.op, ast.Add):
                return l + r
            if isinstance(node.op, ast.Sub):
                return l - r
            if isinstance(node.op, ast.Mult):
                return l * r
            if isinstance(node.op, ast.Div):
                return float(l) / float(r)
            if isinstance(node.op, ast.FloorDiv):
                return int(l) // int(r)
            if isinstance(node.op, ast.Mod):
                return int(l) % int(r)
            if isinstance(node.op, ast.Pow):
                return l ** r
            if isinstance(node.op, ast.BitAnd):
                return int(l) & int(r)
            if isinstance(node.op, ast.BitOr):
                return int(l) | int(r)
            if isinstance(node.op, ast.BitXor):
                return int(l) ^ int(r)
            if isinstance(node.op, ast.LShift):
                return int(l) << int(r)
            if isinstance(node.op, ast.RShift):
                return int(l) >> int(r)
            raise RigSpecError(f"Unsupported binary op: {type(node.op).__name__}")
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                return all(bool(_eval_node(v)) for v in node.values)
            if isinstance(node.op, ast.Or):
                return any(bool(_eval_node(v)) for v in node.values)
            raise RigSpecError(f"Unsupported bool op: {type(node.op).__name__}")
        if isinstance(node, ast.Compare):
            left = _eval_node(node.left)
            for op, comp in zip(node.ops, node.comparators):
                right = _eval_node(comp)
                if isinstance(op, ast.Lt):
                    ok = left < right
                elif isinstance(op, ast.LtE):
                    ok = left <= right
                elif isinstance(op, ast.Gt):
                    ok = left > right
                elif isinstance(op, ast.GtE):
                    ok = left >= right
                elif isinstance(op, ast.Eq):
                    ok = left == right
                elif isinstance(op, ast.NotEq):
                    ok = left != right
                else:
                    raise RigSpecError(f"Unsupported comparison: {type(op).__name__}")
                if not ok:
                    return False
                left = right
            return True
        if isinstance(node, ast.IfExp):
            return _eval_node(node.body) if _eval_node(node.test) else _eval_node(node.orelse)
        if isinstance(node, ast.Subscript):
            arr = _eval_node(node.value)
            idx = int(_eval_node(node.slice))
            return arr[idx]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fname = node.func.id
            args = [_eval_node(a) for a in node.args]
            if fname in ("f32", "f64"):
                return float(args[0])
            if fname in ("i64", "i32"):
                return int(args[0])
            if fname == "i8":
                b = int(args[0]) & 0xFF
                return b - 256 if b >= 128 else b
            if fname == "u8":
                return int(args[0]) & 0xFF
            if fname == "bool":
                return bool(args[0])
            if fname == "sqrt":
                return math.sqrt(float(args[0]))
            if fname == "abs":
                return abs(args[0])
            if fname == "min":
                return min(args[0], args[1])
            if fname == "max":
                return max(args[0], args[1])
            if fname == "clamp":
                return max(args[1], min(args[2], args[0]))
            if fname == "fma":
                if len(args) == 2:
                    return float(args[0]) * float(args[1])
                return float(args[0]) * float(args[1]) + float(args[2])
            if fname == "floor":
                return float(math.floor(float(args[0])))
            if fname == "ceil":
                return float(math.ceil(float(args[0])))
            if fname == "round":
                return float(round(float(args[0])))
            if fname == "trunc":
                return float(math.trunc(float(args[0])))
            if fname == "gid":
                return gid_vals[int(args[0])]
            if fname == "alloca":
                nbytes = int(args[0])
                return _PtrView([0.0] * max(1, nbytes // 4), "f32", 0)
            if fname in module_fns:
                return _exec_rig_spec_fn(module_fns[fname], args, module_fns, gid_vals=gid_vals)
            raise RigSpecError(f"Unknown RigSpec callee: {fname!r}")
        raise RigSpecError(f"Unsupported AST node in RigSpec expression: {type(node).__name__}")

    return _eval_node(tree)


def _exec_simple_stmt(
    stmt: str,
    env: dict[str, Any],
    module_fns: dict[str, RigSpecFn],
    *,
    gid_vals: tuple[int, int, int],
) -> None:
    s = stmt.strip()
    if not s:
        return
    gm = _match_guard(s)
    if gm is not None:
        if bool(_eval_expr(gm[0], env, module_fns, gid_vals=gid_vals)):
            _exec_simple_stmt(gm[1], env, module_fns, gid_vals=gid_vals)
        return
    if s == "ret":
        raise _ReturnSignal(None)
    if s.startswith("ret "):
        raise _ReturnSignal(_eval_expr(s[4:], env, module_fns, gid_vals=gid_vals))
    asgn = _split_top_level_assign(s)
    if asgn is not None:
        lhs_s, rhs_s = asgn
        lhs_targets = _split_top_level(lhs_s, ",")
        rhs_exprs = _split_top_level(rhs_s, ",")
        if len(lhs_targets) != len(rhs_exprs):
            raise RigSpecError(f"Assignment arity mismatch ({len(lhs_targets)} vs {len(rhs_exprs)}): {stmt!r}")
        # Evaluate all RHS values first (simultaneous assignment for swaps/rotations!)
        vals = [_eval_expr(rx, env, module_fns, gid_vals=gid_vals) for rx in rhs_exprs]
        for tgt, val in zip(lhs_targets, vals):
            im = _LHS_INDEX_RE.match(tgt)
            if im:
                arr = env[im.group("arr")]
                idx = int(_eval_expr(im.group("idx"), env, module_fns, gid_vals=gid_vals))
                arr[idx] = val
            else:
                vm = _LHS_VAR_RE.match(tgt)
                assert vm is not None
                env[vm.group("var")] = val
        return
    _eval_expr(s, env, module_fns, gid_vals=gid_vals)


def _exec_rig_spec_fn(
    spec: RigSpecFn,
    arg_values: list[Any],
    module_fns: dict[str, RigSpecFn],
    *,
    gid_vals: tuple[int, int, int] = (0, 0, 0),
) -> Any:
    if len(arg_values) != len(spec.params):
        raise RigSpecError(f"{spec.fn_name} expects {len(spec.params)} args, got {len(arg_values)}")
    env: dict[str, Any] = {}
    for param, raw_val in zip(spec.params, arg_values):
        if param.is_ptr and not isinstance(raw_val, _PtrView):
            if not isinstance(raw_val, list):
                raise RigSpecError(f"Pointer param {param.name}:{param.ty} requires a list or _PtrView")
            env[param.name] = _PtrView(raw_val, param.elem_type or "i64", 0)
        else:
            env[param.name] = raw_val

    lines = list(spec.body_lines)
    idx = 0
    try:
        while idx < len(lines):
            ln = lines[idx]
            s = ln.strip()
            fm = _FOR_RE.match(s)
            if fm:
                var = fm.group("var")
                lo = int(_eval_expr(fm.group("start"), env, module_fns, gid_vals=gid_vals))
                hi = int(_eval_expr(fm.group("end"), env, module_fns, gid_vals=gid_vals))
                inline_body = fm.group("body").strip()
                sub_stmts: list[str] = []
                if inline_body:
                    sub_stmts.extend(_split_top_level(inline_body, ";"))
                else:
                    idx += 1
                    while idx < len(lines) and lines[idx].startswith("  "):
                        sub_stmts.extend(_split_top_level(lines[idx].strip(), ";"))
                        idx += 1
                    idx -= 1
                for val_i in range(lo, hi):
                    env[var] = val_i
                    for sub in sub_stmts:
                        _exec_simple_stmt(sub, env, module_fns, gid_vals=gid_vals)
            else:
                for sub in _split_top_level(s, ";"):
                    _exec_simple_stmt(sub, env, module_fns, gid_vals=gid_vals)
            idx += 1
    except _ReturnSignal as ret:
        return ret.value
    return None


def eval_rig_spec(
    spec: RigSpecFn | str,
    args: dict[str, Any] | list[Any],
    *,
    module: RigSpecModule | dict[str, RigSpecFn] | None = None,
    gid_vals: tuple[int, int, int] = (0, 0, 0),
) -> Any:
    """Execute a `RigSpecFn` directly in Python for formal oracle cross-checking."""
    fn = parse_rig_spec(spec) if isinstance(spec, str) else spec
    if isinstance(module, RigSpecModule):
        mod_map = dict(module.by_name)
    elif isinstance(module, dict):
        mod_map = dict(module)
    else:
        mod_map = {}
    mod_map[fn.fn_name] = fn
    arg_list = [args[p.name] for p in fn.params] if isinstance(args, dict) else list(args)
    return _exec_rig_spec_fn(fn, arg_list, mod_map, gid_vals=gid_vals)


def eval_rig_spec_kernel(
    spec: RigSpecFn | str,
    args: dict[str, Any] | list[Any],
    *,
    grid_x: int,
    module: RigSpecModule | dict[str, RigSpecFn] | None = None,
) -> None:
    """Execute a `@kernel` RigSpec across lanes `0 .. grid_x - 1`."""
    fn = parse_rig_spec(spec) if isinstance(spec, str) else spec
    for gx in range(grid_x):
        eval_rig_spec(fn, args, module=module, gid_vals=(gx, 0, 0))


# ---------------------------------------------------------------------------
# Deterministic AST-Driven Rig ABI Compilers (zero English regex heuristics!)
# ---------------------------------------------------------------------------

def _normalize_body_expr_for_rig(spec: RigSpecFn) -> list[str]:
    """Lower RigSpec body statements to cleanly spaced Rig-parameterized form (no conflicting header types)."""
    param_names = {p.name for p in spec.params}
    callee_names = set(spec.callees)

    def _subst_idents(text: str) -> str:
        def _repl(m: re.Match[str]) -> str:
            tok = m.group(0)
            if tok in param_names:
                return "%" + tok
            return tok
        return re.sub(r"\b[A-Za-z_][A-Za-z0-9_]*\b", _repl, text)

    out: list[str] = []
    for raw in spec.body_lines:
        s = raw.strip()
        # Normalize compact operators for clean BPE tokenization (`r*r*up[i]` -> `r * r * up[i]`)
        s = re.sub(r"\s*(<=|>=|==|!=|=>)\s*", r" \1 ", s)
        s = re.sub(r"(?<![<>=!])=(?![=>])", " = ", s)
        s = re.sub(r"\s*\+\s*", " + ", s)
        s = re.sub(r"\s*\*\s*", " * ", s)
        s = re.sub(r"\s*/\s*", " / ", s)
        s = re.sub(r"(?<=[A-Za-z0-9_\]\)])-(?=[A-Za-z0-9_%\(])", " - ", s)
        s = re.sub(r"\s*,\s*", ", ", s)
        s = re.sub(r"\s+", " ", s).strip()
        # Lower RigSpec builtins to exact Rig ISA forms
        s = re.sub(r"\balloca\((\d+)\)", r"alloca \1:i64", s)
        s = re.sub(r"\bgid\((\d+)\)", r"global_id \1:i64", s)
        # Prefix param names with `%` (skipping callee names & keywords)
        s = _subst_idents(s)
        for cname in callee_names:
            s = re.sub(rf"\b(?<!call ){re.escape(cname)}\(", f"call {cname}(", s)
        out.append(s)
    return out


def compile_rig_spec_to_formal_ir(
    spec: RigSpecFn,
    dep_signatures: tuple[str, ...] = (),
) -> str:
    """Emit a pure non-English formal contract + symbolic `@abi` metadata line from AST.

    Omits the synthetic `@fn (...:i8*)` header so non-Rig pointer element types never
    conflict with the immutable Rig `@hdr` (`%p: ptr`) right below it.
    """
    body_joined = "\n".join(spec.body_lines)
    lines = _normalize_body_expr_for_rig(spec)
    abi_tags: list[str] = []
    if dep_signatures:
        abi_tags.append("calls={" + "; ".join(dep_signatures) + "}")
    if not spec.is_pure_wrapper:
        f32_ptrs = [f"%{p.name}" for p in spec.params if p.elem_type == "f32"]
        i64_ptrs = [f"%{p.name}" for p in spec.params if p.elem_type in ("i64", "f64")]
        i8_ptrs = [p.name for p in spec.params if p.elem_type == "i8"]
        u8_ptrs = [p.name for p in spec.params if p.elem_type == "u8"]
        if f32_ptrs:
            abi_tags.append(f"f32*({','.join(f32_ptrs)})=4B(elem_ptr.f32|ptradd+i*4,load/store.f32)")
        if i64_ptrs:
            abi_tags.append(f"64b*({','.join(i64_ptrs)})=8B(ptradd+i*8)")
        if i8_ptrs:
            loaded_i8 = [f"%{n}" for n in i8_ptrs if f"{n}[" in body_joined]
            if loaded_i8:
                abi_tags.append(f"i8*({','.join(loaded_i8)})=1B(load8.i64,shl.i64 56,sar.i64 56,sitofp.f32)")
            else:
                abi_tags.append(f"i8*({','.join('%' + n for n in i8_ptrs)})=1B(ptradd.ptr)")
        elif u8_ptrs:
            abi_tags.append(f"u8*({','.join('%' + n for n in u8_ptrs)})=1B(load8.i64)")
        if spec.uses_int_to_float and not any(f"{n}[" in body_joined for n in i8_ptrs):
            abi_tags.append("i64->f32=sitofp.f32")
        if spec.is_kernel or spec.uses_gid:
            abi_tags.append("lane=global_id 0:i64")
    if abi_tags:
        lines.append("@abi " + " | ".join(abi_tags))
    return "\n".join(lines)


def _space_expr(expr: str) -> str:
    """Insert clean spacing around binary/comparison operators for readable BPE tokenization."""
    s = expr.strip()
    s = re.sub(r"\s*\*\*\s*", "^", s)
    s = re.sub(r"\s*(<=|>=|==|!=|=>)\s*", r" \1 ", s)
    s = re.sub(r"(?<![<>=!])=(?![=>])", " = ", s)
    s = re.sub(r"\s*\+\s*", " + ", s)
    s = re.sub(r"\s*\*\s*", " * ", s)
    s = re.sub(r"\s*/\s*", " / ", s)
    s = re.sub(r"(?<=[A-Za-z0-9_\]\)])-(?=[A-Za-z0-9_%\(])", " - ", s)
    s = re.sub(r"\s*,\s*", ", ", s)
    return re.sub(r"\s+", " ", s).strip()


def _lower_expr_for_contract(expr: str, spec: RigSpecFn) -> str:
    """Lower a RigSpec expression AST string into clean, in-distribution math/Rig notation."""
    s = _space_expr(expr)
    # Lower `sum(v = lo..hi: fma(a, b))` and `sum(v = lo..hi: body)`
    def _repl_sum(m: re.Match[str]) -> str:
        var = m.group("var")
        lo = m.group("start").strip()
        hi = m.group("end").strip()
        body = m.group("expr").strip()
        fm = re.match(r"^fma\((.+?),\s*(.+?)\)$", body)
        if fm:
            return f"sum_{{{var}={lo}}}^{{{hi}-1}} {fm.group(1)} * {fm.group(2)} using fma.f32"
        return f"sum_{{{var}={lo}}}^{{{hi}-1}} ({body})"

    s = re.sub(
        r"\bsum\(\s*(?P<var>[A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?P<start>[^:]+?)\.\.(?P<end>[^:]+?)\s*:\s*(?P<expr>[^()]+(?:\([^()]*\)[^()]*)*)\)",
        _repl_sum,
        s,
    )
    # Lower `f32(qs[i])` -> `float(qs[i])` (with signed int8 note if qs is i8*)
    i8_names = {p.name for p in spec.params if p.elem_type == "i8"}
    def _repl_f32(m: re.Match[str]) -> str:
        inner = m.group(1).strip()
        bm = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\[(.+)\]$", inner)
        if bm and bm.group(1) in i8_names:
            return f"signed int8 {inner} (u8 sign-extended via shl 56/sar 56, sitofp.f32)"
        return f"float({inner})"

    s = re.sub(r"\bf32\(([^()]+)\)", _repl_f32, s)
    s = re.sub(r"\balloca\((\d+)\)", r"alloca \1:i64", s)
    s = re.sub(r"\bgid\((\d+)\)", r"global_id \1:i64", s)
    return s


def _lower_stmt_for_contract(stmt: str, spec: RigSpecFn) -> str:
    """Lower one RigSpec statement into a clean sentence fragment matching Nano's training style."""
    s = stmt.strip()
    if not s:
        return ""
    fm = _FOR_RE.match(s)
    if fm:
        var = fm.group("var")
        lo = _space_expr(fm.group("start"))
        hi = _space_expr(fm.group("end"))
        body_parts = [_lower_stmt_for_contract(sub, spec) for sub in _split_top_level(fm.group("body"), ";")]
        body_s = "; ".join(p for p in body_parts if p)
        return f"for {var} in [{lo}, {hi}): {body_s}"
    gm = _match_guard(s)
    if gm is not None:
        cond = _space_expr(gm[0])
        act = gm[1].strip()
        if act == "ret":
            return f"if {cond}, return immediately"
        if act.startswith("ret "):
            rval = _space_expr(act[4:])
            if spec.ret_type in ("f32", "f64", "i64", "i32") and re.match(r"^-?\d+(?:\.\d+)?$", rval):
                rval = f"{rval}:{spec.ret_type}"
            return f"if {cond}, return {rval}"
        return f"if {cond}, {_lower_stmt_for_contract(act, spec)}"
    if s == "ret":
        return "return"
    if s.startswith("ret "):
        return f"return {_lower_expr_for_contract(s[4:], spec)}"
    asgn = _split_top_level_assign(s)
    if asgn is not None:
        lhs_s, rhs_s = _space_expr(asgn[0]), _lower_expr_for_contract(asgn[1], spec)
        if rhs_s.startswith("alloca "):
            return f"allocate stack scratch {lhs_s} = {rhs_s}"
        return f"{lhs_s} = {rhs_s}"
    return f"call {_lower_expr_for_contract(s, spec)}"


def compile_rig_spec_to_abi_contract(
    spec: RigSpecFn,
    dep_signatures: tuple[str, ...] = (),
) -> str:
    """Compile a non-English `RigSpecFn` AST into a protocol-neutral, in-distribution Rig ABI contract.

    Zero extra Frontier tokens: Frontier emits ONLY compact non-English `RigSpec`; Puny parses
    the typed AST and deterministically lowers it into cleanly separated statements + exact
    AST-derived ABI rules (no conflicting `i8*` header leakage, no brittle English regexes).
    """
    body_joined = "\n".join(spec.body_lines)
    clauses: list[str] = []
    if spec.is_kernel:
        clauses.append("SPIR-V GPU kernel:")

    idx = 0
    lines = list(spec.body_lines)
    while idx < len(lines):
        ln = lines[idx].strip()
        fm = _FOR_RE.match(ln)
        if fm and not fm.group("body").strip():
            # Multi-line for block
            sub_lines: list[str] = []
            idx += 1
            while idx < len(lines) and lines[idx].startswith("  "):
                sub_lines.append(lines[idx].strip())
                idx += 1
            merged = f"for {fm.group('var')} in {fm.group('start')}..{fm.group('end')}: " + "; ".join(sub_lines)
            clauses.append(_lower_stmt_for_contract(merged, spec) + ".")
            continue
        sub_clauses = [_lower_stmt_for_contract(sub, spec) for sub in _split_top_level(ln, ";")]
        joined = "; ".join(c for c in sub_clauses if c)
        if joined:
            if joined.startswith(("if ", "for ", "return", "call ", "allocate ")):
                joined = joined[0].upper() + joined[1:]
            clauses.append(joined + ".")
        idx += 1

    if dep_signatures:
        clauses.append(
            "Use explicit `call <fn>(...)` statements for upstream helpers: " + "; ".join(dep_signatures) + "."
        )

    if not spec.is_pure_wrapper:
        f32_ptrs = [p.name for p in spec.params if p.elem_type == "f32"]
        i64_ptrs = [p.name for p in spec.params if p.elem_type == "i64"]
        i8_ptrs = [p.name for p in spec.params if p.elem_type == "i8"]
        u8_ptrs = [p.name for p in spec.params if p.elem_type == "u8"]
        if f32_ptrs:
            clauses.append(
                "Contiguous f32 arrays use 4-byte element stride "
                "(use `elem_ptr.f32` or byte offset `i * 4` with `ptradd.ptr`, `load.f32`/`store.f32`)."
            )
        if i64_ptrs:
            clauses.append("Contiguous i64 arrays use 8-byte element stride (`elem_ptr.i64` or `i * 8`).")
        if i8_ptrs:
            loaded_i8 = [n for n in i8_ptrs if f"{n}[" in body_joined]
            if loaded_i8:
                clauses.append(
                    "Load 1-byte elements via `load8.i64` at 1-byte stride and convert signed `i64` values to `f32` via `sitofp.f32`."
                )
            else:
                clauses.append("Byte array pointer offsets use 1-byte stride via `ptradd.ptr`.")
        elif u8_ptrs:
            clauses.append("Load 1-byte elements via `load8.i64` at 1-byte stride.")
        if spec.uses_int_to_float and not any(f"{n}[" in body_joined for n in i8_ptrs):
            clauses.append("Convert signed `i64` values to `f32` via `sitofp.f32`.")
        if spec.is_kernel or spec.uses_gid:
            clauses.append("Read lane index via `global_id 0` and return immediately if `i >= n`.")
    return " ".join(clauses)
