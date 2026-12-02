"""`RigInferWorker` (`P0` WorkerBackend) + Pure-Stdlib Qwen2 ByteLevel BPE Tokenizer.

Connects our static `-nostdlib` Rig-compiled `riginfer_engine` ELF directly into RigAI's
`WorkerBackend` protocol (`propose(ctx: WorkerContext) -> WorkerCandidate`), so `harness.py`,
`PunyOrchestrator`, and `RSICycleRunner` can execute Rai Nano directly on `RigInfer` instead
of `llama-server` — and dynamically pick up newly promoted `RigInfer` binaries from a
`RuntimeRegistry` (`active` symlink) between RSI cycles.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

from rigai.protocol import TokenUsage, WorkerCandidate, WorkerContext
from rigai.rwt_model import read_rwtm_header
from rigai.workers import PromptVersion, build_worker_messages, parse_worker_text

RIGINFER_ENGINE_FIXTURE = (
    Path(__file__).resolve().parents[2] / "fixtures" / "riginfer" / "riginfer_engine.rig"
)
RIGINFER_ENGINE_GPU_FIXTURE = (
    Path(__file__).resolve().parents[2] / "fixtures" / "riginfer" / "riginfer_engine_gpu.rig"
)


# ---------------------------------------------------------------------------
# 1. Pure-Stdlib Qwen2 / GPT-2 ByteLevel BPE Tokenizer (Zero External Deps)
# ---------------------------------------------------------------------------

def _bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


_BYTE_ENCODER = _bytes_to_unicode()
_BYTE_DECODER = {v: k for k, v in _BYTE_ENCODER.items()}

# Exact stdlib equivalent of Qwen2's pre-tokenization pattern:
# `[^\W\d_]` == \p{L}, `(?:[^\r\n\w]|_)` == [^\r\n\p{L}\p{N}], `(?:[^\s\w]|_)` == [^\s\p{L}\p{N}]
_QWEN2_SPLIT_RE = re.compile(
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
    r"|(?:[^\r\n\w]|_)?[^\W\d_]+"
    r"|\d"
    r"| ?(?:[^\s\w]|_)+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


class TokenizerProtocol(Protocol):
    eos_token_id: int

    def encode_chat(self, messages: Sequence[dict[str, str]]) -> list[int]: ...
    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = True) -> str: ...


class Qwen2BPETokenizer:
    """Zero-dependency HuggingFace `tokenizer.json` ByteLevel BPE tokenizer for Qwen2/Rai."""

    def __init__(self, tokenizer_json_path: Path) -> None:
        data = json.loads(tokenizer_json_path.read_text(encoding="utf-8"))
        model = data["model"]
        self.vocab: dict[str, int] = {str(k): int(v) for k, v in model["vocab"].items()}
        self.added_tokens: dict[str, int] = {}
        self.special_ids: set[int] = set()
        for item in data.get("added_tokens", []):
            tok = str(item["content"])
            tid = int(item["id"])
            self.added_tokens[tok] = tid
            self.vocab[tok] = tid
            if item.get("special", False):
                self.special_ids.add(tid)
        self.id_to_token: dict[int, str] = {v: k for k, v in self.vocab.items()}

        self.bpe_ranks: dict[tuple[str, str], int] = {}
        for rank, entry in enumerate(model.get("merges", [])):
            if isinstance(entry, list) and len(entry) == 2:
                self.bpe_ranks[(str(entry[0]), str(entry[1]))] = rank
            elif isinstance(entry, str):
                parts = entry.split(" ")
                if len(parts) == 2:
                    self.bpe_ranks[(parts[0], parts[1])] = rank

        self.eos_token_id: int = self.added_tokens.get(
            "<|im_end|>", self.added_tokens.get("<|endoftext|>", 1)
        )
        self.im_start_id: int | None = self.added_tokens.get("<|im_start|>")
        self.im_end_id: int | None = self.added_tokens.get("<|im_end|>")

        if self.added_tokens:
            ordered = sorted(self.added_tokens.keys(), key=len, reverse=True)
            self._special_re: re.Pattern[str] | None = re.compile(
                "(" + "|".join(re.escape(t) for t in ordered) + ")"
            )
        else:
            self._special_re = None
        self._bpe_cache: dict[str, tuple[str, ...]] = {}

    def _bpe(self, token: str) -> tuple[str, ...]:
        cached = self._bpe_cache.get(token)
        if cached is not None:
            return cached
        word: tuple[str, ...] = tuple(token)
        if len(word) <= 1:
            self._bpe_cache[token] = word
            return word
        while True:
            best_pair: tuple[str, str] | None = None
            best_rank = 10**12
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                r = self.bpe_ranks.get(pair)
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            a, b = best_pair
            merged: list[str] = []
            i = 0
            n = len(word)
            while i < n:
                if i + 1 < n and word[i] == a and word[i + 1] == b:
                    merged.append(a + b)
                    i += 2
                else:
                    merged.append(word[i])
                    i += 1
            word = tuple(merged)
            if len(word) == 1:
                break
        self._bpe_cache[token] = word
        return word

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        segments = self._special_re.split(text) if self._special_re else [text]
        ids: list[int] = []
        for seg in segments:
            if not seg:
                continue
            special_id = self.added_tokens.get(seg)
            if special_id is not None:
                ids.append(special_id)
                continue
            for piece in _QWEN2_SPLIT_RE.findall(seg):
                encoded_bytes = "".join(_BYTE_ENCODER[b] for b in piece.encode("utf-8"))
                for btok in self._bpe(encoded_bytes):
                    tid = self.vocab.get(btok)
                    if tid is not None:
                        ids.append(tid)
                    else:
                        # Fallback byte-by-byte if an unseen piece appears
                        for ch in btok:
                            ctid = self.vocab.get(ch)
                            if ctid is not None:
                                ids.append(ctid)
        return ids

    def encode_chat(self, messages: Sequence[dict[str, str]]) -> list[int]:
        """Format messages with Qwen2 ChatML template and encode to token IDs."""
        parts: list[str] = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        parts.append("<|im_start|>assistant\n")
        return self.encode("".join(parts))

    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        byte_chars: list[int] = []
        out_chunks: list[str] = []
        for tid in token_ids:
            itid = int(tid)
            if skip_special_tokens and itid in self.special_ids:
                continue
            tok = self.id_to_token.get(itid, "")
            if itid in self.special_ids:
                if byte_chars:
                    out_chunks.append(bytes(byte_chars).decode("utf-8", errors="replace"))
                    byte_chars.clear()
                out_chunks.append(tok)
                continue
            for ch in tok:
                b = _BYTE_DECODER.get(ch)
                if b is not None:
                    byte_chars.append(b)
        if byte_chars:
            out_chunks.append(bytes(byte_chars).decode("utf-8", errors="replace"))
        return "".join(out_chunks)


# ---------------------------------------------------------------------------
# 2. Direct Binary Subprocess Runner for Compiled `riginfer_engine` ELF
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RigInferRunResult:
    generated_tokens: tuple[int, ...]
    prompt_tokens: int
    completion_tokens: int
    prefill_ms: float
    decode_ms: float
    wall_ms: float
    prompt_tok_s: float | None
    decode_tok_s: float | None
    engine_path: str
    engine_sha256: str
    final_logits: tuple[float, ...] | None = None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _read_exact_stream(stream: Any, n: int) -> bytes:
    chunks: list[bytes] = []
    got = 0
    while got < n:
        chunk = stream.read(n - got)
        if not chunk:
            break
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)


class RigInferSession:
    """Persistent VRAM-resident `riginfer_engine_gpu` process keeping weights loaded across requests.

    Keeps the static Rig ELF alive over binary stdin/stdout pipes so multi-WorkOrder RSI
    pipelines pay VRAM upload + SPIR-V pipeline preparation ONCE instead of per request.
    Automatically detects when a new `engine_bin` (or SHA-256) is requested (e.g. after a
    `RuntimePromoter` atomic symlink swap) and restarts cleanly onto the new binary!
    """

    def __init__(
        self,
        engine_bin: Path,
        model_path: Path,
        *,
        max_seq_len: int = 2048,
        extra_args: Sequence[str] = (),
    ) -> None:
        self.engine_bin = engine_bin.resolve()
        self.engine_sha256 = sha256_file(self.engine_bin)
        self.model_path = model_path.resolve()
        self.max_seq_len = int(max_seq_len)
        self.extra_args = tuple(str(a) for a in extra_args)
        self.cfg, _ = read_rwtm_header(self.model_path)
        self._proc: subprocess.Popen[bytes] | None = None
        self._start()

    def _start(self) -> None:
        cmd = [str(self.engine_bin), str(self.model_path), *self.extra_args]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )

    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def generate(
        self,
        prompt_tokens: Sequence[int],
        *,
        max_new_tokens: int = 256,
        dump_logits: bool = False,
    ) -> RigInferRunResult:
        if not prompt_tokens:
            raise ValueError("prompt_tokens must be non-empty")
        if not self.is_alive():
            self._start()
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None

        req = struct.pack(
            "<4q",
            len(prompt_tokens),
            max(0, int(max_new_tokens)),
            self.max_seq_len,
            1 if dump_logits else 0,
        ) + struct.pack(f"<{len(prompt_tokens)}q", *(int(t) for t in prompt_tokens))

        t0 = time.perf_counter()
        self._proc.stdin.write(req)
        self._proc.stdin.flush()

        hdr = _read_exact_stream(self._proc.stdout, 24)
        if len(hdr) < 24:
            err = ""
            if self._proc.stderr is not None:
                err = self._proc.stderr.read().decode("utf-8", errors="replace")[:400]
            rc = self._proc.poll()
            self.close()
            raise RuntimeError(f"Persistent riginfer session closed early (rc={rc}): {err}")

        n_gen, pre_ns, dec_ns = struct.unpack("<3q", hdr)
        tok_bytes = _read_exact_stream(self._proc.stdout, n_gen * 8) if n_gen > 0 else b""
        if len(tok_bytes) != n_gen * 8:
            self.close()
            raise RuntimeError(f"Truncated persistent token payload: {len(tok_bytes)}/{n_gen * 8}")

        logits: tuple[float, ...] | None = None
        if dump_logits:
            lg_bytes = _read_exact_stream(self._proc.stdout, self.cfg.vocab_size * 4)
            if len(lg_bytes) != self.cfg.vocab_size * 4:
                self.close()
                raise RuntimeError("Truncated persistent logits payload")
            logits = tuple(float(v) for v in struct.unpack(f"<{self.cfg.vocab_size}f", lg_bytes))
        wall_ms = (time.perf_counter() - t0) * 1000.0

        gen_toks = tuple(int(t) for t in struct.unpack(f"<{n_gen}q", tok_bytes)) if n_gen > 0 else ()
        prefill_ms = pre_ns / 1e6
        decode_ms = dec_ns / 1e6
        prompt_tok_s = (len(prompt_tokens) / (pre_ns / 1e9)) if pre_ns > 0 else None
        decode_tok_s = (n_gen / (dec_ns / 1e9)) if (dec_ns > 0 and n_gen > 0) else None
        return RigInferRunResult(
            generated_tokens=gen_toks,
            prompt_tokens=len(prompt_tokens),
            completion_tokens=n_gen,
            prefill_ms=round(prefill_ms, 3),
            decode_ms=round(decode_ms, 3),
            wall_ms=round(wall_ms, 3),
            prompt_tok_s=round(prompt_tok_s, 2) if prompt_tok_s is not None else None,
            decode_tok_s=round(decode_tok_s, 2) if decode_tok_s is not None else None,
            engine_path=str(self.engine_bin),
            engine_sha256=self.engine_sha256,
            final_logits=logits,
        )

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin is not None and not proc.stdin.closed:
                proc.stdin.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=5.0)
        except Exception:
            proc.kill()
            proc.wait(timeout=2.0)

    def __enter__(self) -> "RigInferSession":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def run_riginfer_engine(
    engine_bin: Path,
    model_path: Path,
    prompt_tokens: Sequence[int],
    *,
    max_new_tokens: int = 256,
    max_seq_len: int = 0,
    dump_logits: bool = False,
    timeout_s: float = 120.0,
    extra_args: Sequence[str] = (),
) -> RigInferRunResult:
    """Invoke a compiled `riginfer_engine` ELF via its binary stdin/stdout protocol."""
    resolved_bin = engine_bin.resolve()
    if not resolved_bin.is_file():
        raise FileNotFoundError(f"riginfer_engine binary not found at {resolved_bin}")
    if not model_path.is_file():
        raise FileNotFoundError(f"RWTM model file not found at {model_path}")
    if not prompt_tokens:
        raise ValueError("prompt_tokens must be non-empty")

    cfg, _ = read_rwtm_header(model_path)
    req = struct.pack(
        "<4q",
        len(prompt_tokens),
        max(0, int(max_new_tokens)),
        max(0, int(max_seq_len)),
        1 if dump_logits else 0,
    ) + struct.pack(f"<{len(prompt_tokens)}q", *(int(t) for t in prompt_tokens))

    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(resolved_bin), str(model_path), *(str(a) for a in extra_args)],
        input=req,
        capture_output=True,
        timeout=timeout_s,
        check=False,
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        raise RuntimeError(
            f"riginfer_engine exited with code {proc.returncode}: "
            f"{proc.stderr.decode('utf-8', errors='replace')[:400]}"
        )
    if len(proc.stdout) < 24:
        raise RuntimeError(f"Truncated riginfer_engine header ({len(proc.stdout)} bytes)")

    n_gen, pre_ns, dec_ns = struct.unpack_from("<3q", proc.stdout, 0)
    expected_min = 24 + n_gen * 8 + (cfg.vocab_size * 4 if dump_logits else 0)
    if len(proc.stdout) < expected_min:
        raise RuntimeError(
            f"Truncated riginfer_engine payload: got {len(proc.stdout)} bytes, expected {expected_min}"
        )

    gen_toks = tuple(int(t) for t in struct.unpack_from(f"<{n_gen}q", proc.stdout, 24))
    logits: tuple[float, ...] | None = None
    if dump_logits:
        lg_off = 24 + n_gen * 8
        logits = tuple(float(v) for v in struct.unpack_from(f"<{cfg.vocab_size}f", proc.stdout, lg_off))

    prefill_ms = pre_ns / 1e6
    decode_ms = dec_ns / 1e6
    prompt_tok_s = (len(prompt_tokens) / (pre_ns / 1e9)) if pre_ns > 0 else None
    decode_tok_s = (n_gen / (dec_ns / 1e9)) if (dec_ns > 0 and n_gen > 0) else None

    return RigInferRunResult(
        generated_tokens=gen_toks,
        prompt_tokens=len(prompt_tokens),
        completion_tokens=n_gen,
        prefill_ms=round(prefill_ms, 3),
        decode_ms=round(decode_ms, 3),
        wall_ms=round(wall_ms, 3),
        prompt_tok_s=round(prompt_tok_s, 2) if prompt_tok_s is not None else None,
        decode_tok_s=round(decode_tok_s, 2) if decode_tok_s is not None else None,
        engine_path=str(resolved_bin),
        engine_sha256=sha256_file(resolved_bin),
        final_logits=logits,
    )


# ---------------------------------------------------------------------------
# 3. `RigInferWorker` — Drop-In `WorkerBackend` Consuming Live `RigInfer` Runtime
# ---------------------------------------------------------------------------

class RigInferWorker:
    """`WorkerBackend` implementation running Rai Nano directly on our Rig-compiled `RigInfer` ELF.

    Accepts either a static `engine_bin` path OR a dynamic `engine_bin_resolver` callable
    (e.g., `registry.active_binary`) so promoting a new `RigInfer` revision immediately takes
    effect on the very next `WorkOrder` without restarting the orchestrator!

    When `persistent=True`, keeps the VRAM-resident `RigInferSession` alive across calls
    (zero model reload overhead) and automatically hot-swaps the session whenever the resolved
    active binary path or SHA-256 changes.
    """

    def __init__(
        self,
        *,
        model_path: Path,
        tokenizer: TokenizerProtocol,
        engine_bin: Path | None = None,
        engine_bin_resolver: Callable[[], Path] | None = None,
        max_new_tokens: int = 256,
        max_seq_len: int = 2048,
        prompt_version: PromptVersion = "v3_compact",
        raw_output: bool = False,
        timeout_s: float = 120.0,
        persistent: bool = False,
        extra_args: Sequence[str] = (),
    ) -> None:
        if engine_bin is None and engine_bin_resolver is None:
            raise ValueError("Provide either engine_bin or engine_bin_resolver")
        self.model_path = model_path
        self.tokenizer = tokenizer
        self._engine_bin = engine_bin
        self._engine_bin_resolver = engine_bin_resolver
        self.max_new_tokens = max_new_tokens
        self.max_seq_len = max_seq_len
        self.prompt_version = prompt_version
        self.raw_output = raw_output
        self.timeout_s = timeout_s
        self.persistent = persistent
        self.extra_args = tuple(str(a) for a in extra_args)
        self.last_run: RigInferRunResult | None = None
        self._session: RigInferSession | None = None

    def resolve_engine_bin(self) -> Path:
        if self._engine_bin_resolver is not None:
            return self._engine_bin_resolver()
        assert self._engine_bin is not None
        return self._engine_bin

    def close(self) -> None:
        if self._session is not None:
            self._session.close()
            self._session = None

    def __enter__(self) -> "RigInferWorker":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def propose(self, context: WorkerContext) -> WorkerCandidate:
        messages = build_worker_messages(
            context,
            raw_output=self.raw_output,
            prompt_version=self.prompt_version,
        )
        prompt_ids = self.tokenizer.encode_chat(messages)
        resolved = self.resolve_engine_bin().resolve()
        if self.persistent:
            want_sha = sha256_file(resolved)
            need_seq = len(prompt_ids) + self.max_new_tokens + 64
            if (
                self._session is None
                or not self._session.is_alive()
                or self._session.engine_sha256 != want_sha
                or need_seq > self._session.max_seq_len
            ):
                self.close()
                self._session = RigInferSession(
                    resolved,
                    self.model_path,
                    max_seq_len=max(self.max_seq_len, need_seq),
                    extra_args=self.extra_args,
                )
            run_res = self._session.generate(prompt_ids, max_new_tokens=self.max_new_tokens)
        else:
            run_res = run_riginfer_engine(
                resolved,
                self.model_path,
                prompt_ids,
                max_new_tokens=self.max_new_tokens,
                timeout_s=self.timeout_s,
                extra_args=self.extra_args,
            )
        self.last_run = run_res
        text = self.tokenizer.decode(run_res.generated_tokens, skip_special_tokens=True)
        usage = TokenUsage(
            prompt_tokens=run_res.prompt_tokens,
            completion_tokens=run_res.completion_tokens,
            cached_tokens=0,
            decode_ms=run_res.decode_ms,
            ttft_ms=run_res.prefill_ms,
            prompt_tok_s=run_res.prompt_tok_s,
            decode_tok_s=run_res.decode_tok_s,
        )
        return parse_worker_text(
            text,
            usage,
            target_header=context.target_header,
            wire_mode=(self.prompt_version == "v4_wire"),
        )


# ---------------------------------------------------------------------------
# 4. `v3_gpu` 8-Warp Split-KV Flash-Decoding Attention Upgrade
# ---------------------------------------------------------------------------

RIGINFER_K_GQA_ATTN_SPLITKV_DEF = """kernel fn k_gqa_attn(%out: ptr, %q: ptr, %kc_layer: ptr, %vc_layer: ptr, %seq_len: i64, %n_qh: i64, %n_kvh: i64, %hd: i64) -> void
  workgroup [256, 1, 1]
  shared [4160]
{
entry:
  %h: i64 = group_id 0:i64
  %sg32: i32 = sg_id
  %sg: i64 = zext.i64 %sg32
  %ln32: i32 = sg_lane
  %lane: i64 = zext.i64 %ln32
  %d0: i64 = shl.i64 %lane, 2:i64
  %in_d: bool = lt.i64 %d0, %hd

  %group_sz: i64 = div.i64 %n_qh, %n_kvh
  %kvh: i64 = div.i64 %h, %group_sz
  %kv_dim: i64 = mul.i64 %n_kvh, %hd
  %kv_stride_b: i64 = shl.i64 %kv_dim, 1:i64

  %q_head_off: i64 = mul.i64 %h, %hd
  %q_elem_off: i64 = add.i64 %q_head_off, %d0
  %q_byte_off: i64 = shl.i64 %q_elem_off, 2:i64
  %qp: ptr = ptradd.ptr %q, %q_byte_off

  %kvh_off: i64 = mul.i64 %kvh, %hd
  %kv_elem_off: i64 = add.i64 %kvh_off, %d0
  %kv_byte_off: i64 = shl.i64 %kv_elem_off, 1:i64
  %kc_h0: ptr = ptradd.ptr %kc_layer, %kv_byte_off
  %vc_h0: ptr = ptradd.ptr %vc_layer, %kv_byte_off

  %hdf: f32 = sitofp.f32 %hd
  %inv_shd: f32 = rsqrt.f32 %hdf
  %z4: f32x4 = splat.f32x4 0.0:f32
  br %in_d, load_q, zero_q
load_q:
  %ql: f32x4 = load.f32x4 %qp
  br have_q(%ql)
zero_q:
  br have_q(%z4)
have_q(%qv: f32x4):
  br t_chk(%sg, -1000000000000000000000000000000.0:f32, 0.0:f32, %z4)
t_chk(%tc: i64, %mc: f32, %lc: f32, %accc: f32x4):
  %tmore: bool = lt.i64 %tc, %seq_len
  br %tmore, t_body(%tc, %mc, %lc, %accc), t_done(%mc, %lc, %accc)
t_body(%t: i64, %m: f32, %l: f32, %acc: f32x4):
  %toff: i64 = mul.i64 %t, %kv_stride_b
  br %in_d, load_k(%toff), skip_k
load_k(%to_k: i64):
  %kp: ptr = ptradd.ptr %kc_h0, %to_k
  %kv: f32x4 = load16.f32x4 %kp
  %dp_k: f32 = dot4.f32 %qv, %kv
  br have_dot(%dp_k)
skip_k:
  br have_dot(0.0:f32)
have_dot(%dp: f32):
  %raw_s: f32 = sg_add.f32 %dp
  %sc: f32 = mul.f32 %raw_s, %inv_shd
  %m_new: f32 = max.f32 %m, %sc
  %dm: f32 = sub.f32 %m, %m_new
  %alpha: f32 = exp.f32 %dm
  %ds: f32 = sub.f32 %sc, %m_new
  %p: f32 = exp.f32 %ds
  %l_new: f32 = fma.f32 %l, %alpha, %p
  br %in_d, load_v(%toff, %alpha, %p, %acc), skip_v(%acc)
load_v(%to_v: i64, %al_v: f32, %p_v: f32, %acc_v: f32x4):
  %vp: ptr = ptradd.ptr %vc_h0, %to_v
  %vv: f32x4 = load16.f32x4 %vp
  %av4: f32x4 = splat.f32x4 %al_v
  %pv4: f32x4 = splat.f32x4 %p_v
  %sc_acc: f32x4 = mul.f32x4 %acc_v, %av4
  %pv_v: f32x4 = mul.f32x4 %vv, %pv4
  %acc_u: f32x4 = add.f32x4 %sc_acc, %pv_v
  br have_acc(%acc_u)
skip_v(%acc_s: f32x4):
  br have_acc(%acc_s)
have_acc(%acc2: f32x4):
  %t2: i64 = add.i64 %t, 8:i64
  br t_chk(%t2, %m_new, %l_new, %acc2)
t_done(%m_fin: f32, %l_fin: f32, %acc_fin: f32x4):
  %is_l0: bool = eq.i32 %ln32, 0:i32
  br %is_l0, st_ml(%m_fin, %l_fin), st_acc_chk(%acc_fin)
st_ml(%mf_s: f32, %lf_s: f32):
  %moff: i32 = shl.i32 %sg32, 2:i32
  %loff: i32 = add.i32 %moff, 32:i32
  lds_store.f32 %moff, %mf_s
  lds_store.f32 %loff, %lf_s
  br st_acc_chk(%acc_fin)
st_acc_chk(%af_chk: f32x4):
  br %in_d, st_acc(%af_chk), sync_warps
st_acc(%af_s: f32x4):
  %sg_b: i32 = shl.i32 %sg32, 9:i32
  %ln_b: i32 = shl.i32 %ln32, 4:i32
  %aoff0: i32 = add.i32 %sg_b, %ln_b
  %aoff: i32 = add.i32 %aoff0, 64:i32
  lds_store.f32x4 %aoff, %af_s
  br sync_warps
sync_warps:
  barrier
  %is_w0: bool = eq.i32 %sg32, 0:i32
  br %is_w0, merge_start, done
merge_start:
  %m0: f32 = lds_load.f32 0:i32
  %m1: f32 = lds_load.f32 4:i32
  %m2: f32 = lds_load.f32 8:i32
  %m3: f32 = lds_load.f32 12:i32
  %m4: f32 = lds_load.f32 16:i32
  %m5: f32 = lds_load.f32 20:i32
  %m6: f32 = lds_load.f32 24:i32
  %m7: f32 = lds_load.f32 28:i32
  %mx01: f32 = max.f32 %m0, %m1
  %mx23: f32 = max.f32 %m2, %m3
  %mx45: f32 = max.f32 %m4, %m5
  %mx67: f32 = max.f32 %m6, %m7
  %mx03: f32 = max.f32 %mx01, %mx23
  %mx47: f32 = max.f32 %mx45, %mx67
  %m_glob: f32 = max.f32 %mx03, %mx47
  %ln_b0: i32 = shl.i32 %ln32, 4:i32
  %ln_b64: i32 = add.i32 %ln_b0, 64:i32
  br m_chk(0:i32, 0.0:f32, %z4)
m_chk(%w: i32, %ltot: f32, %atot: f32x4):
  %wmore: bool = lt.i32 %w, 8:i32
  br %wmore, m_body(%w, %ltot, %atot), m_done(%ltot, %atot)
m_body(%wb: i32, %ltb: f32, %atb: f32x4):
  %wmo: i32 = shl.i32 %wb, 2:i32
  %wlo: i32 = add.i32 %wmo, 32:i32
  %lw: f32 = lds_load.f32 %wlo
  %has_w: bool = gt.f32 %lw, 0.0:f32
  br %has_w, m_add(%wb, %wmo, %lw, %ltb, %atb), m_skip(%wb, %ltb, %atb)
m_add(%wa: i32, %wmoa: i32, %lwa: f32, %lta: f32, %ata: f32x4):
  %mw: f32 = lds_load.f32 %wmoa
  %dmw: f32 = sub.f32 %mw, %m_glob
  %sw: f32 = exp.f32 %dmw
  %lt_n: f32 = fma.f32 %lwa, %sw, %lta
  br %in_d, m_add_v(%wa, %sw, %lt_n, %ata), m_next(%wa, %lt_n, %ata)
m_add_v(%wav: i32, %swv: f32, %ltnv: f32, %atav: f32x4):
  %wb_off: i32 = shl.i32 %wav, 9:i32
  %wao: i32 = add.i32 %wb_off, %ln_b64
  %aw: f32x4 = lds_load.f32x4 %wao
  %sw4: f32x4 = splat.f32x4 %swv
  %aw_sc: f32x4 = mul.f32x4 %aw, %sw4
  %at_n: f32x4 = add.f32x4 %atav, %aw_sc
  br m_next(%wav, %ltnv, %at_n)
m_skip(%ws: i32, %lts: f32, %ats: f32x4):
  br m_next(%ws, %lts, %ats)
m_next(%wn: i32, %ltn: f32, %atn: f32x4):
  %w2: i32 = add.i32 %wn, 1:i32
  br m_chk(%w2, %ltn, %atn)
m_done(%lf: f32, %af: f32x4):
  br %in_d, store_o(%lf, %af), done
store_o(%lff: f32, %aff: f32x4):
  %inv_l: f32 = div.f32 1.0:f32, %lff
  %ilv: f32x4 = splat.f32x4 %inv_l
  %ov: f32x4 = mul.f32x4 %aff, %ilv
  %op: ptr = ptradd.ptr %out, %q_byte_off
  store.f32x4 %op, %ov
  br done
done:
  ret
}"""


def build_v3_gpu_source(base_gpu_source: str | None = None) -> str:
    """Apply the 8-warp Split-KV Flash-Decoding `k_gqa_attn` upgrade to `riginfer_engine_gpu.rig`."""
    src = base_gpu_source if base_gpu_source is not None else RIGINFER_ENGINE_GPU_FIXTURE.read_text(encoding="utf-8")
    out, n = re.subn(
        r"kernel fn k_gqa_attn\(.*?\n\}",
        RIGINFER_K_GQA_ATTN_SPLITKV_DEF,
        src,
        count=1,
        flags=re.DOTALL,
    )
    if n != 1:
        raise RuntimeError(f"Expected 1 k_gqa_attn definition in riginfer_engine_gpu.rig, replaced {n}")
    return out
