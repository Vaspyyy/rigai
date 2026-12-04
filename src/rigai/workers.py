"""Pluggable worker backends (scripted mock + OpenAI-compatible local/remote server)."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from typing import Callable, Literal, Protocol

PromptVersion = Literal[
    "v1", "v2", "nano", "v3_compact", "v3_wave3", "v4_wire", "v3_compact_formal", "v4_wire_formal"
]

from rigai.grammar import GrammarMode, build_rig_body_grammar
from rigai.protocol import TokenUsage, WorkerCandidate, WorkerContext
from rigai.repair_slice import format_compact_repair_tail
from rigai.rig_source import RigSourceError
from rigai.rig_wire import wire_to_rig

_FENCE_RE = re.compile(r"```(?:rigwire|wire|rig)?\s*\n(.*?)```", re.DOTALL)
_WIRE_FENCE_RE = re.compile(r"```(?:rigwire|wire)\s*\n(.*?)```", re.DOTALL)
_CLARIFY_RE = re.compile(r"^\s*CLARIFY(?:\[(?P<tag>[A-Za-z0-9_.-]+)\])?:\s*(?P<q>[^\r\n]+)", re.MULTILINE)


class WorkerBackend(Protocol):
    def propose(self, context: WorkerContext) -> WorkerCandidate: ...


class ScriptedWorker:
    """Deterministic worker for automated tests and local vertical-slice demos."""

    def __init__(
        self,
        responses: list[WorkerCandidate] | Callable[[WorkerContext], WorkerCandidate],
    ) -> None:
        self._responses = responses
        self._calls = 0

    def propose(self, context: WorkerContext) -> WorkerCandidate:
        if callable(self._responses):
            return self._responses(context)
        idx = min(self._calls, len(self._responses) - 1)
        self._calls += 1
        return self._responses[idx]


_SYSTEM_PROMPT = """You are Rai Nano 1, a specialized worker writing Rig (typed-SSA source compiled by rigc).

Strict Rig rules:
- No infix operators, no type inference, no implicit casts, no comment syntax (`;` and `#` are errors).
- Every value and literal carries an explicit type: `%a: i64`, `16:i64`, `0:bool`.
- Ops carry their type suffix: `add.i64`, `sub.i64`, `mul.i64`, `shl.i64`, `lt.i64`, `ge.i64`, `and.bool`.
- `,` and `:` attach to the word before and need a space after: `%a, 16:i64`.
- Block labels start at column 0 (`entry:`); instructions are indented with 2 spaces.

Example of a valid Rig function body (lines strictly inside `{ ... }`):
```rig
entry:
  %t: i64 = mul.i64 %a, 4:i64
  %r: i64 = add.i64 %t, %b
  ret %r
```

Output rules:
- If the contract leaves a required implementation choice ambiguous (for example missing axis order, rounding mode, or boundary rule), DO NOT guess. Reply with exactly:
  CLARIFY: <one concise question stating what is unspecified>
- Otherwise, reply with ONLY the replacement function body (the lines strictly inside `{ ... }`, starting with `entry:`) wrapped in a ```rig fenced block. Do NOT repeat the `fn ...` header or outer `{` `}` braces."""


_SYSTEM_PROMPT_RAW_GRAMMAR = """You are Rai Nano 1, a specialized worker writing Rig (typed-SSA source compiled by rigc).

Strict Rig rules:
- No infix operators, no type inference, no implicit casts, no comment syntax (`;` and `#` are errors).
- Every value and literal carries an explicit type: `%a: i64`, `16:i64`, `0:bool`.
- Ops carry their type suffix: `add.i64`, `sub.i64`, `mul.i64`, `shl.i64`, `shr.i64`, `and.i64`, `or.i64`, `xor.i64`, `lt.i64`, `le.i64`, `gt.i64`, `ge.i64`, `eq.i64`, `ne.i64`, `and.bool`, `or.bool`, `xor.bool`, `zext.i64`, `select.i64`, `ptradd.ptr`, `load.i64`.
- `,` and `:` attach to the word before and need a space after: `%a, 16:i64`.
- Block labels start at column 0 (`entry:`); instructions are indented with 2 spaces.
- Loops use block parameters (`loop(%i: i64, %acc: i64):`) and `br %cond, target1(...), target2(...)`. Every value used in another block must dominate it or be passed as a block argument.

Example of a valid Rig function body:
entry:
  %t: i64 = mul.i64 %a, 4:i64
  %r: i64 = add.i64 %t, %b
  ret %r

Output rules:
- If the contract leaves a required implementation choice ambiguous (for example missing axis order or unspecified invalid-input behavior), output ONLY one line:
CLARIFY: <one concise question>
- Otherwise, output ONLY the raw Rig function body starting directly with `entry:` (no markdown fences, no prose, no outer `{` `}` braces)."""


_SYSTEM_PROMPT_V2 = """You are Rai Nano 1, a specialized worker writing Rig (typed-SSA source compiled by rigc).

STRICT RIG RULES (never violate):
1. Pure typed SSA: every value name `%v` may be defined ONLY ONCE per function (never reassign `%x` or `%acc` -> `redefined_value`). Use fresh names (`%x1`, `%acc2`).
2. No infix operators, no implicit casts, no type inference, no comments (`;` `#` `//` are errors).
3. Every literal and value has an explicit type: `0:i64`, `8:i64`, `1:bool`, `0.0:f32`, `0:i32`.
4. Every op has an explicit type suffix and exact spacing (`,` and `:` attach to preceding word, space after):
   - Signed int (`i64`/`i32`): `add`, `sub`, `mul`, `div`, `rem`, `and`, `or`, `xor`, `shl`, `shr` (logical), `sar` (arithmetic), `eq`, `ne`, `lt`, `le`, `gt`, `ge`.
   - Unsigned int (`i64`/`i32`): `ult`, `ule`, `ugt`, `uge`, `udiv`, `urem`.
   - Bool: `and.bool`, `or.bool`, `xor.bool` (NOT `not`; invert bool `%b` via `xor.bool %b, 1:bool`).
   - Casts: `zext.i64 %b` (bool/i32 -> i64), `sext.i64 %x` (i32 -> i64), `trunc.i32 %x` (i64 -> i32).
   - Select: `%r: i64 = select.i64 %cond, %when_true, %when_false` (branchless).
   - Float (`f32`/`f64`): `add.f32`, `sub.f32`, `mul.f32`, `div.f32`, `fma.f32 %a, %b, %c` (`a*b+c`), `min.f32`, `max.f32`.
   - Memory: `%p: ptr = ptradd.ptr %base, %byte_offset` (`i64` elements are 8 bytes: `mul.i64 %i, 8:i64`; `f32`/`i32` are 4 bytes; bytes are 1 byte). `load.i64 %p`, `store.i64 %p, %v`, `load8.i64 %p` (zero-extends byte to i64), `load.f32 %p`, `store.f32 %p, %v`.
   - Calls: `%r: T = call fn_name(%a, %b)` or `call void_fn(%a)`.
   - GPU kernels (`kernel fn`): `%i: i64 = global_id 0:i64`.
5. Control flow uses blocks with params (no `if`/`while`). Block labels start at column 0; instructions are indented 2 spaces. A value used in a block must dominate it or be passed as a block param (`use_not_dominated`). Every `br target(args...)` must match target's exact param count (`block_args`). For `-> void` functions, return with bare `ret`.

GENERIC SYNTAX EXAMPLES:
Example A (loop with block params + memory load):
```rig
entry:
  %bad: bool = le.i64 %n, 0:i64
  br %bad, done(0:i64), loop(0:i64, 0:i64)
loop(%i: i64, %s: i64):
  %off: i64 = mul.i64 %i, 8:i64
  %p: ptr = ptradd.ptr %arr, %off
  %v: i64 = load.i64 %p
  %s2: i64 = add.i64 %s, %v
  %i2: i64 = add.i64 %i, 1:i64
  %more: bool = lt.i64 %i2, %n
  br %more, loop(%i2, %s2), done(%s2)
done(%out: i64):
  ret %out
```

Example B (bool -> i64 and select):
```rig
entry:
  %c: bool = gt.i64 %a, %b
  %inv: bool = xor.bool %c, 1:bool
  %bit: i64 = zext.i64 %inv
  %m: i64 = select.i64 %c, %a, %b
  %r: i64 = add.i64 %m, %bit
  ret %r
```

OUTPUT RULES:
- Read the Contract carefully. If ALL required behavior is specified (including when the contract says out-of-range inputs are the caller's responsibility or checked by `require`), DO NOT ask for clarification—implement the body.
- ONLY if a genuinely required semantic choice is completely unspecified (e.g., missing axis order, missing overflow policy when out-of-range inputs are explicitly allowed, missing sentinel for empty input, missing rounding mode), output ONE line:
  CLARIFY: <one concise question>
- Otherwise output ONLY the replacement function body (strictly inside `{ ... }`, starting with `entry:`) in a ```rig fenced block. Never repeat the `fn ...` header or `{` `}`."""


_SYSTEM_PROMPT_NANO = """You are Rai Nano 1, a Rig typed-SSA worker.
Replace ONLY the target function body (strictly inside `{ ... }`, starting with `entry:`) in a ```rig block.
Never repeat the `fn` header, outer braces, or comments. Every value is single-assignment SSA with explicit types.
If a required semantic choice is genuinely unspecified, output ONLY one line: CLARIFY: <question>."""


_SYSTEM_PROMPT_V3_COMPACT = """You are Rai Nano 2, a specialized Rig typed-SSA worker (`rigc`).

RIG ISA & RULES:
- Single-assignment SSA: define each `%v` once; no infix/inference/comments; `:` and `,` attach to word before with space after; labels at col 0 (`entry:`), instructions indented 2 spaces.
- Typed literals: `0:i64`, `0:i32`, `0.0:f32`, `0.0:f64`, `1:bool`. Bare `ret` for `-> void`.
- Int (`i64`/`i32`): `add sub mul div rem and or xor shl shr`(logical) `sar`(arith) `eq ne lt le gt ge`; unsigned `ult ule ugt uge udiv urem`; bit64 `popcnt.i64 tzcnt.i64 lzcnt.i64 bswap.i64`. No `min/max.i64`: use `lt/gt` + `select.i64`.
- Bool: `and.bool or.bool xor.bool` (not = `xor.bool %b, 1:bool`). Select: `select.T %c, %t, %f`.
- Casts: `zext.i64`(bool/i32), `sext.i64`(i32), `trunc.i32`(i64), `sitofp.f32/f64`, `fptosi.i64/i32`, `fpext.f64`, `fptrunc.f32`.
- Float (`f32`/`f64`): `add sub mul div min max fma sqrt abs floor ceil round trunc` + compares.
- SIMD `f32x4`: `add sub mul div min max fma abs floor dot3.f32 dot4.f32 cross3.f32x4 length3.f32 normalize3.f32x4 splat.f32x4 vec4.f32x4 swizzle.f32x4 extract.f32 insert.f32x4 loadu/storeu.f32x4`; `f32x8`: `splat/loadu/storeu/add/sub/mul/fma/min/max/abs.f32x8`.
- Memory: `ptradd.ptr %p, %bytes` (stride: `i64`/`f64`=8, `i32`/`f32`=4, `f32x4`=16, byte=1); `load/store.{i64,i32,f32,f64}`, `load8/store8.i64`.
- Calls/Effects: `%r: T = call f(...)` / `call f(...)`; respect `pure`(no store), `no_alloc`(no `alloca`), `leaf`(no `call`).
- GPU `kernel fn`: `%i: i64 = global_id 0:i64` (or `1:i64` for y); always bounds-check `ge.i64 %i, %n` before load/store.
- Control flow: block params `loop(%i: i64, %acc: i64):`, `br %cond, t(...), f(...)`, dominating values only.

OUTPUT:
- If all required semantics are specified (including caller preconditions/`require`), output ONLY the replacement body (starting with `entry:`, no `fn` header or `{}`) in a ```rig block.
- ONLY if a required semantic choice is genuinely unspecified (missing empty sentinel, rounding, layout/order, overflow/tie/boundary rule), output ONE line: CLARIFY: <concise question>"""


# Kept <= 120 extra tokens on the 32k Qwen2 tokenizer (every digit is its own token).
_W3_BULLETS = (
    "- Wave 2: `elem_ptr.T`, `min/max/abs/clamp.T`.\n"
    "- Wave 3: `hsum.f32x8/f32x4` (f32), `hsum.i32x8/i32x4` (i32), `unpack_u4.i32x8`, "
    "`unpack_u4_lo/hi.i32x4` (i32 arg), `load_u8x8.i32x8`, `load16/store16.f32x8`."
)
_SYSTEM_PROMPT_V3_WAVE3 = _SYSTEM_PROMPT_V3_COMPACT.replace(
    "\n\nOUTPUT:", "\n" + _W3_BULLETS + "\n\nOUTPUT:", 1
)


def system_prompt_for_version(prompt_version: str, *, raw_output: bool = False) -> str:
    """Return canonical system prompt for `prompt_version` (`v3_compact` default behavior preserved)."""
    if raw_output:
        return _SYSTEM_PROMPT_RAW_GRAMMAR
    if prompt_version == "v4_wire_formal":
        return _SYSTEM_PROMPT_V4_WIRE_FORMAL
    if prompt_version == "v3_compact_formal":
        return _SYSTEM_PROMPT_V3_COMPACT_FORMAL
    if prompt_version == "v4_wire":
        return _SYSTEM_PROMPT_V4_WIRE
    if prompt_version == "v3_wave3":
        return _SYSTEM_PROMPT_V3_WAVE3
    if prompt_version == "v3_compact":
        return _SYSTEM_PROMPT_V3_COMPACT
    if prompt_version == "nano":
        return _SYSTEM_PROMPT_NANO
    if prompt_version == "v2":
        return _SYSTEM_PROMPT_V2
    if prompt_version == "v1":
        return _SYSTEM_PROMPT
    raise ValueError(f"Unknown prompt_version: {prompt_version!r}")


_SYSTEM_PROMPT_V4_WIRE = """You are Rai Nano 3, a specialized Rig-Wire typed-SSA worker (`rigc` Wave 2).
Format: implicit entry `@0`; extra blocks `@k [types...]`; sequential SSA slots `v0..v{p-1}` (params) then `v{p}..` (each block param & value op); no `%`, `=`, `,`, or result types.
Wave 2 ops: `elem_ptr.{i32,f32,i64,f64,ptr,f32x4,f32x8}`, `min/max/umin/umax.{i64,i32}`, `clamp.{i64,i32,f32,f64}`, `uclamp.{i64,i32}`, `abs.{i64,i32}`.
If all required semantics are specified (including preconditions/`require`), output ONLY the replacement body in a ```rigwire block (no `fn` header or `{}`).
ONLY if a required semantic choice is genuinely unspecified (missing empty sentinel, rounding, layout/order, overflow/tie/boundary rule), output ONE line: CLARIFY: <concise question>"""


_SYSTEM_PROMPT_V3_COMPACT_FORMAL = """@role rig-ssa-worker(rigc)
@ssa def_once(%v); no:infix|infer|comments; lbl=col0(`entry:`), op=2sp; lit=0:i64,0:i32,0.0:f32,0.0:f64,1:bool; void=ret
@int i64|i32: add sub mul div rem and or xor shl shr sar eq ne lt le gt ge | u: ult ule ugt uge udiv urem | b64: popcnt tzcnt lzcnt bswap
@bool and.bool or.bool xor.bool (not=xor.bool %b, 1:bool); select.T %c, %t, %f
@cast zext.i64 sext.i64 trunc.i32 sitofp.f32|f64 fptosi.i64|i32 fpext.f64 fptrunc.f32
@flt f32|f64: add sub mul div min max fma sqrt abs floor ceil round trunc cmp
@simd f32x4: add sub mul div min max fma abs floor dot3.f32 dot4.f32 cross3 length3.f32 normalize3 splat vec4 swizzle extract.f32 insert loadu storeu | f32x8: splat loadu storeu add sub mul fma min max abs
@mem ptradd.ptr %p, %bytes (i64|f64=8, i32|f32=4, f32x4=16, byte=1); load/store.{i64,i32,f32,f64}; load8/store8.i64
@call %r: T = call f(...); eff: pure(!store) no_alloc(!alloca) leaf(!call)
@gpu %i: i64 = global_id 0:i64; guard ge.i64 %i, %n
@cfg blk(%p: T): br %c, t(...), f(...)
@out ```rig\n<body_only>\n``` | CLARIFY[<missing_rule>]: <item>"""


_SYSTEM_PROMPT_V4_WIRE_FORMAL = """@role rig-wire-ssa-worker(rigc-wave2)
@fmt entry=@0; blk=@k [T...]; slots=v0..v{p-1},v{p}..; omit:% = , ret_ty
@wave2 elem_ptr.{i32,f32,i64,f64,ptr,f32x4,f32x8} min|max|umin|umax.{i64,i32} clamp.{i64,i32,f32,f64} uclamp.{i64,i32} abs.{i64,i32}
@out ```rigwire\n<body_only>\n``` | CLARIFY[<missing_rule>]: <item>"""


def is_wire_prompt_version(prompt_version: str) -> bool:
    return prompt_version in ("v4_wire", "v4_wire_formal")


def is_formal_prompt_version(prompt_version: str) -> bool:
    return prompt_version in ("v3_compact_formal", "v4_wire_formal")


def build_worker_messages(
    context: WorkerContext,
    *,
    raw_output: bool = False,
    prompt_version: PromptVersion = "v1",
) -> list[dict[str, str]]:
    wo = context.work_order
    wire_mode = is_wire_prompt_version(prompt_version)
    formal_mode = is_formal_prompt_version(prompt_version)

    if formal_mode:
        eff_s = ",".join(wo.scope.expected_effects) if wo.scope.expected_effects else "-"
        parts = [
            f"@fn {wo.scope.function_name}",
            f"@sig ({', '.join(wo.scope.expected_params)}) -> {wo.scope.expected_ret} [{eff_s}]",
            f"@spec\n{wo.contract}",
            f"@hdr\n{context.target_header}",
            f"@cur\n{context.current_function_source}",
        ]
        if context.helper_signatures:
            parts.append("@helpers\n" + "\n".join(context.helper_signatures))
        if context.neighbor_sources:
            parts.append("@neighbors\n" + "\n\n".join(context.neighbor_sources))
        if wo.acceptance.description:
            parts.append(f"@check {wo.acceptance.check_name}: {wo.acceptance.description}")
        if context.feedback is not None:
            parts.append(
                format_compact_repair_tail(
                    context.feedback,
                    wire_mode=wire_mode,
                    target_header=context.target_header,
                    formal_mode=True,
                )
            )
    else:
        parts = [
            f"Task: Replace ONLY the body of `{wo.scope.function_name}`.",
            f"Required signature: params={list(wo.scope.expected_params)}, "
            f"ret={wo.scope.expected_ret}, effects={list(wo.scope.expected_effects)}",
            f"\nContract:\n{wo.contract}",
            f"\nTarget function header (immutable):\n{context.target_header}",
            f"\nCurrent function definition:\n{context.current_function_source}",
        ]
        if context.helper_signatures:
            parts.append("\nAvailable helpers:\n" + "\n".join(context.helper_signatures))
        if context.neighbor_sources:
            parts.append(
                "\nNeighboring function(s) showing module conventions:\n"
                + "\n\n".join(context.neighbor_sources)
            )
        if wo.acceptance.description:
            parts.append(f"\nAcceptance check ({wo.acceptance.check_name}):\n{wo.acceptance.description}")

        if context.feedback is not None:
            fb = context.feedback
            if prompt_version in ("v3_compact", "v3_wave3", "v4_wire") or fb.failed_body is not None or fb.error_slice is not None:
                parts.append(
                    format_compact_repair_tail(
                        fb,
                        wire_mode=wire_mode,
                        target_header=context.target_header,
                    )
                )
            else:
                fb_lines = [f"\nPrevious attempt failed ({fb.kind}): {fb.summary}"]
                if fb.diagnostic:
                    fb_lines.append(f"Compiler diagnostic: {json.dumps(fb.diagnostic)}")
                if fb.source_excerpt:
                    fb_lines.append(f"Source excerpt:\n{fb.source_excerpt}")
                if fb.failing_input is not None:
                    fb_lines.append(
                        f"Failing input: {json.dumps(fb.failing_input)} | "
                        f"expected={fb.expected} | actual={fb.actual}"
                    )
                fb_lines.append("Provide a corrected replacement body only.")
                parts.append("\n".join(fb_lines))

    if raw_output:
        sys_prompt = _SYSTEM_PROMPT_RAW_GRAMMAR
    elif prompt_version == "v4_wire_formal":
        sys_prompt = _SYSTEM_PROMPT_V4_WIRE_FORMAL
    elif prompt_version == "v3_compact_formal":
        sys_prompt = _SYSTEM_PROMPT_V3_COMPACT_FORMAL
    elif prompt_version == "v4_wire":
        sys_prompt = _SYSTEM_PROMPT_V4_WIRE
    elif prompt_version == "v3_wave3":
        sys_prompt = _SYSTEM_PROMPT_V3_WAVE3
    elif prompt_version == "v3_compact":
        sys_prompt = _SYSTEM_PROMPT_V3_COMPACT
    elif prompt_version == "nano":
        sys_prompt = _SYSTEM_PROMPT_NANO
    elif prompt_version == "v2":
        sys_prompt = _SYSTEM_PROMPT_V2
    else:
        sys_prompt = _SYSTEM_PROMPT

    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": "\n".join(parts)},
    ]


_THINK_RE = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL)


def parse_worker_text(
    text: str,
    usage: TokenUsage,
    token_logprobs: tuple[dict[str, object], ...] = (),
    *,
    target_header: str = "",
    wire_mode: bool = False,
) -> WorkerCandidate:
    cleaned = _THINK_RE.sub("", text).strip()
    clarify_m = _CLARIFY_RE.match(cleaned)
    if clarify_m:
        return WorkerCandidate(
            kind="clarify",
            question=clarify_m.group("q").strip(),
            reason=clarify_m.group("tag"),
            usage=usage,
            raw_text=text,
            token_logprobs=token_logprobs,
        )

    is_wire = wire_mode or (_WIRE_FENCE_RE.search(cleaned) is not None)
    fence_m = _FENCE_RE.search(cleaned)
    body = fence_m.group(1) if fence_m else cleaned
    if is_wire and target_header:
        # Only decode if it looks like Rig-Wire (not already canonical ASCII `.rig`)
        stripped = body.strip()
        if stripped and not stripped.startswith("entry:"):
            try:
                body = wire_to_rig(stripped, target_header)
            except (RigSourceError, ValueError, IndexError):
                pass
    return WorkerCandidate(
        kind="patch",
        body=body,
        usage=usage,
        raw_text=text,
        token_logprobs=token_logprobs,
    )


class OpenAICompatWorker:
    """Zero-dependency HTTP client for llama-server / vLLM / Ollama / OpenAI-compatible APIs."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str = "local",
        temperature: float = 0.0,
        max_tokens: int = 512,
        timeout_s: float = 30.0,
        grammar_mode: GrammarMode = "none",
        prompt_version: PromptVersion = "v1",
        repair_prompt_version: PromptVersion | None = None,
        capture_logprobs: bool = False,
        top_logprobs: int = 5,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.grammar_mode: GrammarMode = grammar_mode
        self.prompt_version: PromptVersion = prompt_version
        self.repair_prompt_version: PromptVersion | None = repair_prompt_version
        self.capture_logprobs = capture_logprobs
        self.top_logprobs = max(1, int(top_logprobs))

    def propose(self, context: WorkerContext) -> WorkerCandidate:
        use_grammar = self.grammar_mode != "none"
        pv = (
            self.repair_prompt_version
            if (context.attempt > 1 and self.repair_prompt_version is not None)
            else self.prompt_version
        )
        messages = build_worker_messages(
            context, raw_output=use_grammar, prompt_version=pv
        )
        body_obj: dict[str, object] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.capture_logprobs:
            body_obj["logprobs"] = True
            body_obj["top_logprobs"] = self.top_logprobs
        if use_grammar:
            body_obj["grammar"] = build_rig_body_grammar(
                ret_type=context.work_order.scope.expected_ret,
                allow_clarify=(self.grammar_mode == "body-or-clarify"),
            )
        payload = json.dumps(body_obj).encode("utf-8")

        url = f"{self.base_url}/v1/chat/completions"
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )

        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw_resp = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"Worker endpoint {url} returned HTTP {exc.code}: {err_body}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Worker endpoint {url} failed: {exc}") from exc
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        choices = raw_resp.get("choices") or []
        if not choices:
            raise RuntimeError(f"Worker endpoint returned no choices: {raw_resp}")
        text = choices[0].get("message", {}).get("content", "") or ""
        parsed_lps: list[dict[str, object]] = []
        if self.capture_logprobs:
            lp_content = (choices[0].get("logprobs") or {}).get("content") or []
            for item in lp_content:
                tops = item.get("top_logprobs") or []
                margin = (
                    float(tops[0].get("logprob", 0.0)) - float(tops[1].get("logprob", -20.0))
                    if len(tops) >= 2
                    else 20.0
                )
                parsed_lps.append({
                    "token": str(item.get("token", "")),
                    "logprob": float(item.get("logprob", 0.0)),
                    "margin": round(margin, 4),
                    "top_alts": [
                        (str(t.get("token", "")), round(float(t.get("logprob", -20.0)), 3))
                        for t in tops[: self.top_logprobs]
                    ],
                })
        usage_raw = raw_resp.get("usage") or {}
        timings = raw_resp.get("timings") or {}
        prompt_tokens = int(usage_raw.get("prompt_tokens", timings.get("prompt_n", 0)))
        completion_tokens = int(
            usage_raw.get("completion_tokens", timings.get("predicted_n", 0))
        )
        cached_tokens = int(timings.get("cache_n", 0))
        decode_ms = float(timings.get("predicted_ms", elapsed_ms))
        ttft_ms = float(timings["prompt_ms"]) if "prompt_ms" in timings else None
        prompt_tok_s = (
            float(timings["prompt_per_second"])
            if "prompt_per_second" in timings
            else None
        )
        decode_tok_s = (
            float(timings["predicted_per_second"])
            if "predicted_per_second" in timings
            else (
                completion_tokens / (decode_ms / 1000.0)
                if completion_tokens > 0 and decode_ms > 0
                else None
            )
        )
        usage = TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
            decode_ms=decode_ms,
            ttft_ms=ttft_ms,
            prompt_tok_s=prompt_tok_s,
            decode_tok_s=decode_tok_s,
        )
        return parse_worker_text(
            text,
            usage,
            tuple(parsed_lps),
            target_header=context.target_header,
            wire_mode=is_wire_prompt_version(pv),
        )


PreRouteMode = Literal["none", "kernel", "heavy"]


def make_cascade_pre_router(mode: PreRouteMode) -> Callable[[WorkerContext], bool] | None:
    """Deterministic zero-overhead cascade pre-router based strictly on immutable WorkOrder signature."""
    if mode == "none":
        return None
    if mode == "kernel":
        def _route_kernel(ctx: WorkerContext) -> bool:
            return bool(ctx.work_order.scope.is_kernel or ctx.target_header.lstrip().startswith("kernel fn"))
        return _route_kernel
    if mode == "heavy":
        def _route_heavy(ctx: WorkerContext) -> bool:
            sc = ctx.work_order.scope
            if sc.is_kernel or ctx.target_header.lstrip().startswith("kernel fn"):
                return True
            simd_types = {"f32x4", "f32x8", "i32x4", "i32x8"}
            if sc.expected_ret in simd_types or any(t in simd_types for t in sc.expected_params):
                return True
            if any(st in ctx.target_header for st in ("f32x4", "f32x8")):
                return True
            if len(ctx.helper_signatures) >= 2:
                return True
            return False
        return _route_heavy
    raise ValueError(f"Unknown pre-route mode: {mode}")


class CascadedWorker:
    """Compiler-verified two-tier model cascade (`fast` attempt 1 -> `strong` fallback attempt 2+).

    Exploits `rigc`'s 0.2 ms deterministic compiler + sandboxed oracle verification so no
    learned router is needed: ordinary tasks finish on the fast nano tier, and only
    compiler/oracle-rejected attempts escalate to the larger strong tier resident in VRAM.
    Optional deterministic `pre_route_strong` skips doomed Tier-1 attempts on signature-identified
    heavy tasks (e.g. `kernel fn`, SIMD, multi-helper) and gives them a real 2-attempt strong
    repair with prefix-preserving compacted backward-slice feedback.
    When Attempt 1 ran on `fast` and failed, `clean_escalate=True` sends the clean original work
    order to `strong` rather than debugging the weaker fast model's failed draft.
    """

    def __init__(
        self,
        fast: WorkerBackend,
        strong: WorkerBackend,
        *,
        clean_escalate: bool = True,
        pre_route_strong: Callable[[WorkerContext], bool] | None = None,
        verify_tier1_clarify: bool = True,
    ) -> None:
        self.fast = fast
        self.strong = strong
        self.clean_escalate = clean_escalate
        self.pre_route_strong = pre_route_strong
        self.verify_tier1_clarify = verify_tier1_clarify
        self._orig_contexts: dict[str, WorkerContext] = {}
        self._pre_routed: set[str] = set()
        self.total_orders: int = 0
        self.pre_routed_orders: int = 0
        self.escalated_orders: int = 0
        self.clarify_verified_orders: int = 0

    def propose(self, context: WorkerContext) -> WorkerCandidate:
        wo = context.work_order
        wo_key = f"{wo.order_id}:{wo.scope.function_name}:{hash(wo.contract)}"
        if context.attempt <= 1:
            self.total_orders += 1
            self._orig_contexts[wo_key] = context
            if self.pre_route_strong is not None and self.pre_route_strong(context):
                self._pre_routed.add(wo_key)
                self.pre_routed_orders += 1
                return self.strong.propose(context)
            self._pre_routed.discard(wo_key)
            cand = self.fast.propose(context)
            # Never trust a small Tier-1 model's CLARIFY blindly when a strong model is resident!
            if self.verify_tier1_clarify and cand.kind == "clarify":
                self.clarify_verified_orders += 1
                self._pre_routed.add(wo_key)
                return self.strong.propose(context)
            return cand
        # Attempt 2+:
        # If Attempt 1 was pre-routed straight to `strong`, or `strong` already ran on an earlier
        # attempt, stay on `strong` WITH compacted diagnostic/oracle feedback for self-repair!
        if wo_key in self._pre_routed:
            return self.strong.propose(context)
        # First escalation from `fast` -> `strong`: mark as escalated so Attempt 3+ sends feedback!
        self._pre_routed.add(wo_key)
        self.escalated_orders += 1
        if self.clean_escalate and wo_key in self._orig_contexts:
            return self.strong.propose(self._orig_contexts[wo_key])
        return self.strong.propose(context)
