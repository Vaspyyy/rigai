"""Shared building blocks of the `v7.1-Kernel` curriculum (`rigai.kernel_curriculum_v71`).

- `KernelProblemSpecV71`: a `KernelProblemSpec` that also records the algorithmic family, its
  weakness category, the train/val split and the contract phrasing style.
- `Brief` + `render_contract`: one set of facts per problem, rendered in four contract styles
  (terse, bulleted memory layout, step-by-step maths, edge-cases-first) so a model cannot fit a
  single template wording.
- `Driver`: builds the self-contained Rig oracle driver. Every input buffer is packed in Python
  and embedded as an `i64` data table, so one mechanism covers f32, f16, packed nibbles, bytes,
  `i64` arrays and descriptor structs.
"""

from __future__ import annotations

import random
import re
import struct
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from rigai.kernel_curriculum import KernelProblemSpec, guard_curriculum_fn_name

CURRICULUM_TAG = "v7.1-kernel"

CATEGORIES: tuple[str, ...] = (
    "quant_subbyte",      # scalar & AVX2 packed 4/8-bit quantisation
    "meta_descriptor",    # packed `meta: ptr` structs, pointer chasing, sentinel guards
    "stable_reduction",   # multi-pass numerically stable reductions
    "fp16_strided",       # FP16 storage and strided tensor / cache indexing
    "tree_scan",          # tree, prefix-scan and compaction control flow
    "gpu_vulkan",         # Vulkan 1.2 `kernel fn` families
)

PHRASING_STYLES: tuple[str, ...] = ("terse", "bulleted_layout", "stepwise_math", "edge_first")


@dataclass(frozen=True)
class KernelProblemSpecV71(KernelProblemSpec):
    category: str = ""
    split: str = "train"
    phrasing: str = ""
    variant: str = ""
    targets: tuple[str, ...] = ()

    def to_rlvr_record(self) -> dict[str, Any]:
        rec = super().to_rlvr_record()
        rec.update(
            {
                "curriculum": CURRICULUM_TAG,
                "category": self.category,
                "split": self.split,
                "phrasing": self.phrasing,
                "variant": self.variant,
                "targets": list(self.targets),
                "body_lines": body_line_count(self.reference_body),
            }
        )
        return rec


def body_line_count(body: str) -> int:
    return sum(1 for ln in body.splitlines() if ln.strip())


# ---------------------------------------------------------------------------
# Contract paraphrasing
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Brief:
    """Everything a contract has to say, split so it can be told in different orders."""

    summary: str                 # one sentence: what the function computes
    formula: str                 # compact, complete mathematical definition
    layout: tuple[str, ...]      # memory layout and parameter facts
    steps: tuple[str, ...]       # the procedure, in order
    edges: tuple[str, ...]       # guards, sentinels, tie rules
    result: str                  # what is returned or written
    isa: tuple[str, ...] = ()    # opcodes or structure the body has to use


def _sent(text: str) -> str:
    t = text.strip()
    return t if t[-1:] in (".", "!", "?", ":") else t + "."


def render_contract(brief: Brief, style: str, rng: random.Random) -> str:
    """Render `brief` in one of `PHRASING_STYLES`. Every style states every fact."""
    b = brief
    isa = "; ".join(b.isa)
    if style == "terse":
        parts = [_sent(b.summary), _sent(b.formula)]
        parts.append(_sent(rng.choice(("Layout", "Memory", "Data")) + ": " + "; ".join(b.layout)))
        parts.append(_sent(rng.choice(("Edge", "Guards", "Special cases")) + ": " + "; ".join(b.edges)))
        parts.append(_sent(b.result))
        if isa:
            parts.append(_sent(rng.choice(("Use", "ISA", "Ops")) + ": " + isa))
        return " ".join(parts)

    if style == "bulleted_layout":
        out = [_sent(b.summary), rng.choice(("Memory layout:", "Buffers and parameters:", "Layout:"))]
        out += [f"- {_sent(x)}" for x in b.layout]
        out.append(rng.choice(("Semantics:", "Behaviour:", "What to compute:")))
        out.append(f"- {_sent(b.formula)}")
        out.append(f"- {_sent(b.result)}")
        out.append(rng.choice(("Edge cases:", "Guards:", "Corner cases:")))
        out += [f"- {_sent(x)}" for x in b.edges]
        if b.isa:
            out.append(rng.choice(("Required ops:", "Instruction notes:", "ISA notes:")))
            out += [f"- {_sent(x)}" for x in b.isa]
        return "\n".join(out)

    if style == "stepwise_math":
        word = rng.choice(("Step", "Stage", "Phase"))
        out = [rng.choice(("Goal: ", "Task: ", "Objective: ")) + _sent(b.summary)]
        out.append(rng.choice(("Inputs: ", "Given: ", "Operands: ")) + _sent("; ".join(b.layout)))
        out += [f"{word} {i}. {_sent(s)}" for i, s in enumerate(b.steps, start=1)]
        out.append(rng.choice(("In closed form: ", "Equivalently: ", "Definition: ")) + _sent(b.formula))
        out.append(rng.choice(("Finally: ", "Output: ", "Result: ")) + _sent(b.result))
        out.append(rng.choice(("Guards: ", "Before the steps: ", "Preconditions handled in code: ")) + _sent("; ".join(b.edges)))
        if isa:
            out.append(rng.choice(("Use: ", "Write it with: ", "Opcodes: ")) + _sent(isa))
        return "\n".join(out)

    if style == "edge_first":
        out = [rng.choice((
            "Handle these cases before anything else:",
            "Edge cases come first:",
            "Decide the special cases up front:",
        ))]
        out += [f"{i}) {_sent(x)}" for i, x in enumerate(b.edges, start=1)]
        out.append(rng.choice(("Otherwise: ", "In the normal case: ", "When none of them applies: ")) + _sent(b.summary))
        out.append(rng.choice(("Exact definition: ", "Precisely: ", "Maths: ")) + _sent(b.formula))
        out.append(rng.choice(("Data: ", "Where things live: ", "Storage: ")) + _sent("; ".join(b.layout)))
        out.append(rng.choice(("Output: ", "Deliver: ", "Return contract: ")) + _sent(b.result))
        if isa:
            out.append(rng.choice(("Constraints on the code: ", "Use: ", "Opcode notes: ")) + _sent(isa))
        return "\n".join(out)

    raise ValueError(f"Unknown contract phrasing style: {style}")


def rename_values(text: str, mapping: dict[str, str]) -> str:
    """Rename `%name` values everywhere in `text` (whole names only, all at once)."""
    if not mapping:
        return text
    pat = re.compile(r"%(" + "|".join(sorted((re.escape(k.lstrip("%")) for k in mapping), key=len, reverse=True)) + r")(?![A-Za-z0-9_])")
    return pat.sub(lambda m: mapping["%" + m.group(1)], text)


# ---------------------------------------------------------------------------
# Byte packing
# ---------------------------------------------------------------------------

def pk_f32(vals: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vals)}f", *vals)


def pk_f16(vals: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vals)}e", *vals)


def pk_i64(vals: Sequence[int]) -> bytes:
    return struct.pack(f"<{len(vals)}q", *vals)


def pk_i32(vals: Sequence[int]) -> bytes:
    return struct.pack(f"<{len(vals)}i", *vals)


def pk_u32(vals: Sequence[int]) -> bytes:
    return struct.pack(f"<{len(vals)}I", *vals)


def pk_u8(vals: Sequence[int]) -> bytes:
    return bytes(vals)


def r32(v: float) -> float:
    """Round a Python float to the nearest f32."""
    return struct.unpack("<f", struct.pack("<f", v))[0]


def r16(v: float) -> float:
    """Round a Python float to the nearest IEEE half."""
    return struct.unpack("<e", struct.pack("<e", v))[0]


def f32_bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", v))[0]


def rand_f32(rng: random.Random, n: int, lo: float = -2.0, hi: float = 2.0, digits: int = 3) -> list[float]:
    return [r32(round(rng.uniform(lo, hi), digits)) for _ in range(n)]


def rand_f16(rng: random.Random, n: int, lo: float = -2.0, hi: float = 2.0) -> list[float]:
    return [r16(round(rng.uniform(lo, hi), 3)) for _ in range(n)]


def f32_lit(v: float) -> str:
    """A Rig f32 literal that parses back to exactly `r32(v)`."""
    return f"{r32(v)!r}:f32"


# ---------------------------------------------------------------------------
# Oracle driver builder
# ---------------------------------------------------------------------------

_HELPERS_COMMON = """fn _v71_cpy(%d: ptr, %s: ptr, %n: i64) -> void {
entry:
  %any: bool = gt.i64 %n, 0:i64
  br %any, loop(0:i64), done
loop(%i: i64):
  %sp: ptr = ptradd.ptr %s, %i
  %b: i64 = load8.i64 %sp
  %dp: ptr = ptradd.ptr %d, %i
  store8.i64 %dp, %b
  %i2: i64 = add.i64 %i, 1:i64
  %m: bool = lt.i64 %i2, %n
  br %m, loop(%i2), done
done:
  ret
}

fn _v71_fill(%d: ptr, %n: i64, %byte: i64) -> void {
entry:
  %any: bool = gt.i64 %n, 0:i64
  br %any, loop(0:i64), done
loop(%i: i64):
  %dp: ptr = ptradd.ptr %d, %i
  store8.i64 %dp, %byte
  %i2: i64 = add.i64 %i, 1:i64
  %m: bool = lt.i64 %i2, %n
  br %m, loop(%i2), done
done:
  ret
}

fn _v71_rec(%bits: i64) -> void {
entry:
  %p: ptr = alloca 8:i64
  store.i64 %p, %bits
  %_w: i64 = syscall 1:i64, 1:i64, %p, 8:i64
  ret
}
"""

_HELPERS_F32_MODE = """fn _v71_ef(%v: f32) -> void {
entry:
  %bits: i64 = bitcast.i64 %v
  call _v71_rec(%bits)
  ret
}

fn _v71_ei(%v: i64) -> void {
entry:
  %f: f32 = sitofp.f32 %v
  call _v71_ef(%f)
  ret
}
"""

_HELPERS_I64_MODE = """fn _v71_ei(%v: i64) -> void {
entry:
  call _v71_rec(%v)
  ret
}
"""


def _dump_fn(name: str, stride: int, load_lines: str, emit: str) -> str:
    return f"""fn {name}(%p: ptr, %n: i64) -> void {{
entry:
  %any: bool = gt.i64 %n, 0:i64
  br %any, loop(0:i64), done
loop(%i: i64):
  %o: i64 = mul.i64 %i, {stride}:i64
  %q: ptr = ptradd.ptr %p, %o
{load_lines}
  call {emit}(%v)
  %i2: i64 = add.i64 %i, 1:i64
  %m: bool = lt.i64 %i2, %n
  br %m, loop(%i2), done
done:
  ret
}}
"""


_DUMPS: dict[str, tuple[int, str, str]] = {
    "f32": (4, "  %v: f32 = load.f32 %q", "_v71_ef"),
    "f16": (2, "  %v: f32 = load16.f32 %q", "_v71_ef"),
    "i64": (8, "  %v: i64 = load.i64 %q", "_v71_ei"),
    "i32": (4, "  %v32: i32 = load.i32 %q\n  %v: i64 = sext.i64 %v32", "_v71_ei"),
    "u8": (1, "  %v: i64 = load8.i64 %q", "_v71_ei"),
}


# Every buffer is followed by bytes of this value. Read as f32 it is 1.19e30, as a half 11144.0,
# as i64 a huge positive number, as a mask byte "keep": an off-by-one read changes the result,
# and an off-by-one write is seen because `Driver.dump` reads the guard back.
GUARD_BYTE = 0x71
# The same idea with the sign bit set (f32 -2.39e30, negative i64), for minimum-style reductions.
GUARD_BYTE_NEG = 0xF1
_GUARD_LEN = 16


def guard_value(kind: str, byte: int = GUARD_BYTE) -> float | int:
    """What a dump of `kind` reads from a guard region."""
    raw = bytes([byte]) * 8
    if kind == "f32":
        return struct.unpack("<f", raw[:4])[0]
    if kind == "f16":
        return struct.unpack("<e", raw[:2])[0]
    if kind == "i64":
        return struct.unpack("<q", raw)[0]
    if kind == "i32":
        return struct.unpack("<i", raw[:4])[0]
    return byte


class Driver:
    """Builds a straight-line `main` that sets up buffers, calls the target and emits records.

    Every emitted record is 8 bytes. In mode `f32` each record holds an f32 (integers are
    converted with `sitofp.f32`); in mode `i64` each record is an exact signed integer.

    Read-only tables end in poison bytes and writable buffers end in a guard region, so a body
    that reads or writes one element too far fails the oracle instead of passing by luck.
    """

    def __init__(self, prob_id: str, fn_name: str, *, mode: str = "f32", kernel: bool = False,
                 imports: Sequence[str] = ()) -> None:
        if mode not in ("f32", "i64"):
            raise ValueError(mode)
        self.prob_id = prob_id
        self.fn_name = fn_name
        self.mode = mode
        self.kernel = kernel
        self.imports = tuple(imports)
        self._data: list[str] = []
        self._lines: list[str] = []
        self._dumps: set[str] = set()
        self._bufs: dict[str, int] = {}
        self._n = 0
        self.expected: list[float | int] = []

    def _v(self, stem: str) -> str:
        self._n += 1
        return f"%{stem}{self._n}"

    # --- buffers -----------------------------------------------------------
    def ro(self, raw: bytes, *, poison: int | None = GUARD_BYTE) -> str:
        """A read-only 64B-aligned data table holding `raw`, followed by poison bytes."""
        k = len(self._data)
        if poison is not None:
            raw = raw + bytes([poison]) * _GUARD_LEN
        padded = raw + b"\0" * (-len(raw) % 8)
        words = struct.unpack(f"<{len(padded) // 8}q", padded) if padded else ()
        self._data.append(f"data V71_D{k}: i64 [ {', '.join(str(w) for w in words)} ]")
        v = self._v("ro")
        self._lines.append(f"  {v}: ptr = data V71_D{k}")
        return v

    def buf(self, raw: bytes, *, extra: int = 0, fill: int = 0) -> str:
        """A writable 64B-aligned stack buffer: `raw`, then `extra` fill bytes, then a guard region."""
        logical = len(raw) + extra
        total = logical + _GUARD_LEN
        total += -total % 8
        v = self._v("buf")
        self._lines.append(f"  {v}: ptr = alloca {total}:i64")
        self._lines.append(f"  call _v71_fill({v}, {total}:i64, {GUARD_BYTE}:i64)")
        if extra:
            self._lines.append(f"  call _v71_fill({v}, {logical}:i64, {fill}:i64)")
        if raw:
            src = self.ro(raw, poison=None)
            self._lines.append(f"  call _v71_cpy({v}, {src}, {len(raw)}:i64)")
        self._bufs[v] = logical
        return v

    def zeros(self, nbytes: int, *, fill: int = 0) -> str:
        return self.buf(b"", extra=nbytes, fill=fill)

    def store_ptr(self, base: str, off: int, val: str) -> None:
        p = self._v("sp")
        self._lines.append(f"  {p}: ptr = ptradd.ptr {base}, {off}:i64")
        self._lines.append(f"  store.ptr {p}, {val}")

    def store_i64(self, base: str, off: int, val: int | str) -> None:
        p = self._v("sp")
        self._lines.append(f"  {p}: ptr = ptradd.ptr {base}, {off}:i64")
        self._lines.append(f"  store.i64 {p}, {val if isinstance(val, str) else f'{val}:i64'}")

    def offset(self, base: str, off: int) -> str:
        p = self._v("op")
        self._lines.append(f"  {p}: ptr = ptradd.ptr {base}, {off}:i64")
        return p

    # --- calls and records ---------------------------------------------------
    def call(self, args: Sequence[str], ret: str) -> str | None:
        a = ", ".join(args)
        if ret == "void":
            self._lines.append(f"  call {self.fn_name}({a})")
            return None
        v = self._v("r")
        self._lines.append(f"  {v}: {ret} = call {self.fn_name}({a})")
        return v

    def call_emit(self, args: Sequence[str], ret: str, expected: float | int) -> None:
        v = self.call(args, ret)
        assert v is not None
        self.emit(v, ret, expected)

    def emit(self, val: str, ty: str, expected: float | int) -> None:
        if ty == "f32":
            if self.mode != "f32":
                raise ValueError("f32 record in an i64-mode driver")
            self._lines.append(f"  call _v71_ef({val})")
        elif ty == "i64":
            self._lines.append(f"  call _v71_ei({val})")
        else:
            raise ValueError(ty)
        self.expected.append(r32(float(expected)) if self.mode == "f32" else int(expected))

    def dump(self, ptr: str, kind: str, expected: Sequence[float | int]) -> None:
        """Emit `expected` from `ptr`. A dump of a whole buffer also reads back its guard region."""
        if kind in ("f32", "f16") and self.mode != "f32":
            raise ValueError("float dump in an i64-mode driver")
        stride = _DUMPS[kind][0]
        vals = list(expected)
        if self._bufs.get(ptr) == len(vals) * stride:
            vals += [guard_value(kind)] * (8 // stride)
        self._dumps.add(kind)
        self._lines.append(f"  call _v71_d{kind}({ptr}, {len(vals)}:i64)")
        self.expected.extend(r32(float(v)) if self.mode == "f32" else int(v) for v in vals)

    def dispatch(self, pc_vals: Sequence[str | int], gx: int, gy: int = 1, gz: int = 1) -> None:
        """Run the kernel on the CPU. `pc_vals` are the kernel params in order (ptr vars or ints)."""
        pc = self._v("pc")
        self._lines.append(f"  {pc}: ptr = alloca 128:i64")
        self._lines.append(f"  call _v71_fill({pc}, 128:i64, 0:i64)")
        for i, val in enumerate(pc_vals):
            if isinstance(val, str):
                self.store_ptr(pc, 8 * i, val)
            else:
                self.store_i64(pc, 8 * i, val)
        rc = self._v("rc")
        self._lines.append(f"  {rc}: i64 = cpu_dispatch {self.fn_name}, {pc}, {gx}:i64, {gy}:i64, {gz}:i64")

    def raw(self, line: str) -> None:
        self._lines.append(line)

    def render(self) -> str:
        parts: list[str] = []
        imports = list(self.imports)
        if self.kernel and "std/kcpu.rig" not in imports:
            imports.insert(0, "std/kcpu.rig")
        for imp in imports:
            parts.append(f'import "{imp}"')
        parts.append(f'import "{self.prob_id}.rig"')
        parts.append("")
        parts.append(_HELPERS_COMMON)
        parts.append(_HELPERS_F32_MODE if self.mode == "f32" else _HELPERS_I64_MODE)
        for kind in sorted(self._dumps):
            stride, load_lines, emit = _DUMPS[kind]
            parts.append(_dump_fn(f"_v71_d{kind}", stride, load_lines, emit))
        parts.extend(self._data)
        parts.append("")
        parts.append("fn main() -> i64 {")
        parts.append("entry:")
        parts.extend(self._lines)
        parts.append("  ret 0:i64")
        parts.append("}")
        return "\n".join(parts) + "\n"


# ---------------------------------------------------------------------------
# Family registry
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FamilyDef:
    family: str                    # algorithmic family id: the unit of the train/val split
    category: str                  # one of CATEGORIES
    split: str                     # "train" | "val"
    targets: tuple[str, ...]       # Stage-2 / Phase D weaknesses this family trains
    gen: Callable[["FamilyDef", random.Random, int, str], KernelProblemSpecV71]


def pick_aliases(
    rng: random.Random,
    params: Sequence[tuple[str, str]],
    body: str,
    brief: Brief,
    aliases: dict[str, Sequence[str]],
) -> tuple[tuple[tuple[str, str], ...], str, Brief]:
    """Rename params to a randomly chosen alias in the header, the body and the contract.

    An alias is skipped when the body already uses that name for another value.
    """
    taken = set(re.findall(r"%[A-Za-z_][A-Za-z0-9_]*", body)) | {n for n, _ in params}
    mapping: dict[str, str] = {}
    for old, options in aliases.items():
        new = rng.choice(list(options))
        if new == old or new in taken:
            continue
        mapping[old] = new
        taken.add(new)
    if not mapping:
        return tuple(params), body, brief
    ren = lambda s: rename_values(s, mapping)  # noqa: E731
    new_brief = Brief(
        summary=ren(brief.summary),
        formula=ren(brief.formula),
        layout=tuple(ren(x) for x in brief.layout),
        steps=tuple(ren(x) for x in brief.steps),
        edges=tuple(ren(x) for x in brief.edges),
        result=ren(brief.result),
        isa=tuple(ren(x) for x in brief.isa),
    )
    return tuple((mapping.get(n, n), t) for n, t in params), ren(body), new_brief


def make_spec(
    fam: "FamilyDef",
    *,
    fn_name: str,
    variant: str,
    phrasing: str,
    rng: random.Random,
    params: Sequence[tuple[str, str]],
    ret: str,
    brief: Brief,
    body: str,
    stub: str,
    driver: Driver,
    acceptance: str,
    is_kernel: bool = False,
    workgroup: tuple[int, int, int] | None = None,
    shared_bytes: int | None = None,
    imports: Sequence[str] = (),
    effects: Sequence[str] = (),
    tol: float = 1e-3,
) -> KernelProblemSpecV71:
    guard_curriculum_fn_name(fn_name)
    return KernelProblemSpecV71(
        prob_id=fn_name,
        family=fam.family,
        archetype=f"{fam.family}:{variant}",
        fn_name=fn_name,
        params=tuple(params),
        ret=ret,
        effects=tuple(effects),
        is_kernel=is_kernel,
        workgroup=workgroup,
        shared_bytes=shared_bytes,
        imports=tuple(imports),
        contract=render_contract(brief, phrasing, rng),
        acceptance_desc=acceptance,
        stub_body=stub,
        reference_body=body.strip("\n"),
        oracle_driver=driver.render(),
        oracle_mode="f32_vec" if driver.mode == "f32" else "i64_vec",
        expected_values=tuple(driver.expected),
        tol=tol,
        is_optimization_pair=False,
        category=fam.category,
        split=fam.split,
        phrasing=phrasing,
        variant=variant,
        targets=fam.targets,
    )
