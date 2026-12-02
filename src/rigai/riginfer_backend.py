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


def run_riginfer_engine(
    engine_bin: Path,
    model_path: Path,
    prompt_tokens: Sequence[int],
    *,
    max_new_tokens: int = 256,
    max_seq_len: int = 0,
    dump_logits: bool = False,
    timeout_s: float = 120.0,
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
        [str(resolved_bin), str(model_path)],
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
    # First generated token comes from prefill logits; subsequent (n_gen - 1) run decode forwards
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
    """

    def __init__(
        self,
        *,
        model_path: Path,
        tokenizer: TokenizerProtocol,
        engine_bin: Path | None = None,
        engine_bin_resolver: Callable[[], Path] | None = None,
        max_new_tokens: int = 256,
        prompt_version: PromptVersion = "v3_compact",
        raw_output: bool = False,
        timeout_s: float = 120.0,
    ) -> None:
        if engine_bin is None and engine_bin_resolver is None:
            raise ValueError("Provide either engine_bin or engine_bin_resolver")
        self.model_path = model_path
        self.tokenizer = tokenizer
        self._engine_bin = engine_bin
        self._engine_bin_resolver = engine_bin_resolver
        self.max_new_tokens = max_new_tokens
        self.prompt_version = prompt_version
        self.raw_output = raw_output
        self.timeout_s = timeout_s
        self.last_run: RigInferRunResult | None = None

    def resolve_engine_bin(self) -> Path:
        if self._engine_bin_resolver is not None:
            return self._engine_bin_resolver()
        assert self._engine_bin is not None
        return self._engine_bin

    def propose(self, context: WorkerContext) -> WorkerCandidate:
        messages = build_worker_messages(
            context,
            raw_output=self.raw_output,
            prompt_version=self.prompt_version,
        )
        prompt_ids = self.tokenizer.encode_chat(messages)
        run_res = run_riginfer_engine(
            self.resolve_engine_bin(),
            self.model_path,
            prompt_ids,
            max_new_tokens=self.max_new_tokens,
            timeout_s=self.timeout_s,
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
        return parse_worker_text(text, usage)
