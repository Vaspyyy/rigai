"""`RigInferWorker` (`P0` WorkerBackend) + Pure-Stdlib Qwen2 ByteLevel BPE Tokenizer.

Connects our static `-nostdlib` Rig-compiled `riginfer_engine` ELF directly into RigAI's
`WorkerBackend` protocol (`propose(ctx: WorkerContext) -> WorkerCandidate`), so `harness.py`,
`PunyOrchestrator`, and `RSICycleRunner` can execute Rai Nano directly on `RigInfer` instead
of `llama-server` — and dynamically pick up newly promoted `RigInfer` binaries from a
`RuntimeRegistry` (`active` symlink) between RSI cycles.
"""

from __future__ import annotations

import array
import hashlib
import heapq
import json
import math
import random
import re
import struct
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

from rigai.constrained_decode import ConstrainedMode, RigConstrainedDecoder, VocabConstraintIndex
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


def sample_next_token(
    logits: Sequence[float],
    *,
    temperature: float = 0.0,
    top_p: float = 0.95,
    top_k: int = 50,
    rng: random.Random | None = None,
    allowed_tokens: frozenset[int] | set[int] | None = None,
    repetition_penalty: float = 1.0,
    recent_tokens: Sequence[int] = (),
) -> int:
    """Fast pure-stdlib token sampler with optional grammar mask, top-K, top-P, and repetition penalty."""
    vocab_n = len(logits)
    if vocab_n == 0:
        raise ValueError("Empty logits")

    # Apply repetition penalty only to unique recent tokens inside candidate space
    pen_map: dict[int, float] | None = None
    if repetition_penalty > 1.0 and recent_tokens:
        pen_map = {}
        for rt in recent_tokens:
            if 0 <= rt < vocab_n:
                val = logits[rt]
                pen_map[rt] = (val / repetition_penalty) if val > 0.0 else (val * repetition_penalty)

    def _score(tid: int) -> float:
        if pen_map is not None and tid in pen_map:
            return pen_map[tid]
        return logits[tid]

    # Candidate token IDs (if grammar mask provided and non-empty, only score allowed IDs!)
    cand_ids: Sequence[int] | frozenset[int] | set[int] | range
    if allowed_tokens:
        cand_ids = allowed_tokens
    else:
        cand_ids = range(vocab_n)

    if temperature <= 0.0:
        if pen_map is None:
            return max(cand_ids, key=logits.__getitem__)
        return max(cand_ids, key=_score)

    k = max(1, int(top_k)) if top_k > 0 else vocab_n
    if pen_map is None:
        top_ids = heapq.nlargest(k, cand_ids, key=logits.__getitem__)
        top_vals = [logits[i] for i in top_ids]
    else:
        top_ids = heapq.nlargest(k, cand_ids, key=_score)
        top_vals = [_score(i) for i in top_ids]

    if len(top_ids) == 1:
        return int(top_ids[0])

    inv_t = 1.0 / float(temperature)
    mx = top_vals[0]
    weights = [math.exp((v - mx) * inv_t) for v in top_vals]
    total = sum(weights)
    if total <= 0.0 or not math.isfinite(total):
        return int(top_ids[0])

    # Top-P (nucleus) truncation
    if 0.0 < top_p < 1.0:
        cum = 0.0
        cut = len(weights)
        thresh = top_p * total
        for i, w in enumerate(weights):
            cum += w
            if cum >= thresh:
                cut = i + 1
                break
        top_ids = top_ids[:cut]
        weights = weights[:cut]
        total = cum

    r = (rng.random() if rng is not None else random.random()) * total
    acc = 0.0
    for tid, w in zip(top_ids, weights):
        acc += w
        if r <= acc:
            return int(tid)
    return int(top_ids[-1])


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
        self._kv_tokens: list[int] = []
        self._last_prompt_tokens: tuple[int, ...] | None = None
        self._last_prompt_logits: array.array | None = None
        self._start()

    def _reset_kv_state(self) -> None:
        self._kv_tokens.clear()
        self._last_prompt_tokens = None
        self._last_prompt_logits = None

    def _start(self) -> None:
        self._reset_kv_state()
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
        # Non-step `generate()` overwrites GPU KV cache starting at pos=0.
        self._reset_kv_state()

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

    def step_logits(
        self,
        token_ids: Sequence[int],
        *,
        start_pos: int = 0,
    ) -> tuple[array.array, float]:
        """Run KV-preserving GPU forward (`flags=2`) starting at `start_pos` and return `(logits_f32, gpu_ms)`."""
        if not token_ids:
            raise ValueError("token_ids must be non-empty")
        if start_pos < 0 or start_pos + len(token_ids) > self.max_seq_len:
            raise ValueError(
                f"step_logits out of bounds: start_pos={start_pos}, n={len(token_ids)}, max_seq={self.max_seq_len}"
            )
        if not self.is_alive():
            self._start()
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None

        req = struct.pack(
            "<4q",
            len(token_ids),
            int(start_pos),
            self.max_seq_len,
            2,
        ) + struct.pack(f"<{len(token_ids)}q", *(int(t) for t in token_ids))
        self._proc.stdin.write(req)
        self._proc.stdin.flush()

        hdr = _read_exact_stream(self._proc.stdout, 24)
        if len(hdr) < 24:
            err = ""
            if self._proc.stderr is not None:
                err = self._proc.stderr.read().decode("utf-8", errors="replace")[:400]
            rc = self._proc.poll()
            self.close()
            raise RuntimeError(f"Persistent riginfer step_logits closed early (rc={rc}): {err}")

        n_gen, pre_ns, _dec_ns = struct.unpack("<3q", hdr)
        if n_gen != 0:
            self.close()
            raise RuntimeError(
                f"Engine binary {self.engine_bin} returned n_gen={n_gen} for flags=2 (upgrade to v3_gpu_step)"
            )
        need_bytes = self.cfg.vocab_size * 4
        lg_bytes = _read_exact_stream(self._proc.stdout, need_bytes)
        if len(lg_bytes) != need_bytes:
            self.close()
            raise RuntimeError(f"Truncated step_logits payload: {len(lg_bytes)}/{need_bytes}")
        lg = array.array("f")
        lg.frombytes(lg_bytes)
        sp = int(start_pos)
        if self._last_prompt_tokens is not None and sp < len(self._last_prompt_tokens):
            self._last_prompt_tokens = None
            self._last_prompt_logits = None
        if sp > len(self._kv_tokens):
            self._kv_tokens.extend([-1] * (sp - len(self._kv_tokens)))
        else:
            del self._kv_tokens[sp:]
        self._kv_tokens.extend(int(t) for t in token_ids)
        return lg, pre_ns / 1e6

    def generate_sampled(
        self,
        prompt_tokens: Sequence[int],
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 50,
        seed: int = 0,
        repetition_penalty: float = 1.0,
        eos_token_id: int | None = None,
        token_mask_fn: Callable[[list[int]], frozenset[int] | set[int] | None] | None = None,
        stop_fn: Callable[[list[int]], bool] | None = None,
        prefill_logits: array.array | None = None,
    ) -> tuple[RigInferRunResult, array.array]:
        """Step-by-step GPU generation supporting sampling, compiler logit masks, and zero-copy KV prefix reuse."""
        if not prompt_tokens:
            raise ValueError("prompt_tokens must be non-empty")
        if not self.is_alive():
            self._start()
        t_wall0 = time.perf_counter()
        eos = int(eos_token_id) if eos_token_id is not None else int(self.cfg.eos_token_id)
        rng = random.Random(int(seed))

        prompt_tup = tuple(int(t) for t in prompt_tokens)
        if prefill_logits is not None and self._last_prompt_tokens == prompt_tup:
            cur_logits = prefill_logits
            saved_prefill_logits = prefill_logits
            prefill_ms = 0.0
        elif self._last_prompt_tokens == prompt_tup and self._last_prompt_logits is not None:
            cur_logits = self._last_prompt_logits
            saved_prefill_logits = self._last_prompt_logits
            prefill_ms = 0.0
        else:
            lcp = 0
            lim = min(len(self._kv_tokens), len(prompt_tup))
            while lcp < lim and self._kv_tokens[lcp] == prompt_tup[lcp]:
                lcp += 1
            # Never pass empty suffix to bin_v3_gpu_step (`n_prompt <= 0` exits the session).
            if lcp == len(prompt_tup):
                lcp = len(prompt_tup) - 1
            cur_logits, prefill_ms = self.step_logits(prompt_tup[lcp:], start_pos=lcp)
            saved_prefill_logits = cur_logits
            self._last_prompt_tokens = prompt_tup
            self._last_prompt_logits = cur_logits

        gen_ids: list[int] = []
        decode_gpu_ms = 0.0
        t_dec0 = time.perf_counter()
        n_prompt = len(prompt_tokens)
        max_new = max(0, int(max_new_tokens))

        for step in range(max_new):
            allowed = token_mask_fn(gen_ids) if token_mask_fn is not None else None
            recent = gen_ids[-64:] if repetition_penalty > 1.0 else ()
            nxt = sample_next_token(
                cur_logits,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                rng=rng,
                allowed_tokens=allowed,
                repetition_penalty=repetition_penalty,
                recent_tokens=recent,
            )
            gen_ids.append(nxt)
            if nxt == eos or (step + 1) >= max_new:
                break
            if stop_fn is not None and stop_fn(gen_ids):
                break
            if n_prompt + step + 1 >= self.max_seq_len:
                break
            cur_logits, step_ms = self.step_logits((nxt,), start_pos=n_prompt + step)
            decode_gpu_ms += step_ms

        decode_wall_ms = (time.perf_counter() - t_dec0) * 1000.0
        wall_ms = (time.perf_counter() - t_wall0) * 1000.0
        n_gen = len(gen_ids)
        eff_dec_ms = max(decode_gpu_ms, decode_wall_ms)
        prompt_tok_s = (n_prompt / (prefill_ms / 1000.0)) if prefill_ms > 0.0 else None
        decode_tok_s = (n_gen / (eff_dec_ms / 1000.0)) if (eff_dec_ms > 0.0 and n_gen > 0) else None
        res = RigInferRunResult(
            generated_tokens=tuple(gen_ids),
            prompt_tokens=n_prompt,
            completion_tokens=n_gen,
            prefill_ms=round(prefill_ms, 3),
            decode_ms=round(eff_dec_ms, 3),
            wall_ms=round(wall_ms, 3),
            prompt_tok_s=round(prompt_tok_s, 2) if prompt_tok_s is not None else None,
            decode_tok_s=round(decode_tok_s, 2) if decode_tok_s is not None else None,
            engine_path=str(self.engine_bin),
            engine_sha256=self.engine_sha256,
            final_logits=None,
        )
        return res, saved_prefill_logits

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        self._reset_kv_state()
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
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 50,
        seed: int = 0,
        repetition_penalty: float = 1.0,
        constrained_mode: ConstrainedMode = "none",
        stop_on_fence_close: bool = True,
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
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.top_k = int(top_k)
        self.seed = int(seed)
        self.repetition_penalty = float(repetition_penalty)
        self.constrained_mode: ConstrainedMode = constrained_mode
        self.stop_on_fence_close = bool(stop_on_fence_close)
        self.last_run: RigInferRunResult | None = None
        self.last_mask_hits: int = 0
        self._session: RigInferSession | None = None
        self._call_counter: int = 0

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

    def _ensure_session(self, resolved: Path, need_seq: int) -> RigInferSession:
        want_sha = sha256_file(resolved)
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
        return self._session

    def _make_step_hooks(
        self,
        context: WorkerContext,
        constrained_mode: ConstrainedMode,
    ) -> tuple[
        Callable[[list[int]], frozenset[int] | None] | None,
        Callable[[list[int]], bool] | None,
        RigConstrainedDecoder | None,
    ]:
        use_mask = constrained_mode != "none" and self.prompt_version != "v4_wire" and bool(context.target_header)
        vidx = VocabConstraintIndex.from_tokenizer(self.tokenizer) if (use_mask or self.stop_on_fence_close) else None
        decoder: RigConstrainedDecoder | None = None
        if use_mask and vidx is not None:
            decoder = RigConstrainedDecoder(
                vidx,
                context.target_header,
                mode=constrained_mode,
                is_kernel=context.work_order.scope.is_kernel,
            )

        # Track decoded string incrementally in O(1) per token!
        state: list[Any] = [0, ""]  # [last_len, decoded_text]

        def _sync_text(gen_ids: list[int]) -> str:
            prev_n = state[0]
            if len(gen_ids) < prev_n:
                state[0] = 0
                state[1] = ""
                prev_n = 0
            if len(gen_ids) > prev_n:
                if vidx is not None:
                    piece = "".join(vidx.id_to_text.get(tid, "") for tid in gen_ids[prev_n:])
                else:
                    piece = self.tokenizer.decode(gen_ids[prev_n:], skip_special_tokens=True)
                state[1] += piece
                state[0] = len(gen_ids)
            return state[1]

        mask_fn: Callable[[list[int]], frozenset[int] | None] | None = None
        if decoder is not None:
            def _mask(gen_ids: list[int]) -> frozenset[int] | None:
                return decoder.allowed_tokens(_sync_text(gen_ids))
            mask_fn = _mask

        stop_fn: Callable[[list[int]], bool] | None = None
        if self.stop_on_fence_close:
            def _stop(gen_ids: list[int]) -> bool:
                txt = _sync_text(gen_ids)
                if "```" in txt:
                    first = txt.find("```")
                    nl = txt.find("\n", first)
                    if nl != -1 and "```" in txt[nl + 1 :]:
                        return True
                return False
            stop_fn = _stop

        return mask_fn, stop_fn, decoder

    def _run_to_candidate(
        self,
        run_res: RigInferRunResult,
        context: WorkerContext,
        *,
        cached_tokens: int = 0,
    ) -> WorkerCandidate:
        self.last_run = run_res
        text = self.tokenizer.decode(run_res.generated_tokens, skip_special_tokens=True)
        usage = TokenUsage(
            prompt_tokens=run_res.prompt_tokens,
            completion_tokens=run_res.completion_tokens,
            cached_tokens=cached_tokens,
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

    def propose(self, context: WorkerContext) -> WorkerCandidate:
        messages = build_worker_messages(
            context,
            raw_output=self.raw_output,
            prompt_version=self.prompt_version,
        )
        prompt_ids = self.tokenizer.encode_chat(messages)
        resolved = self.resolve_engine_bin().resolve()
        need_step = (
            self.temperature > 0.0
            or self.constrained_mode != "none"
            or self.repetition_penalty > 1.0
        )
        self._call_counter += 1
        self.last_mask_hits = 0

        if self.persistent or need_step:
            need_seq = len(prompt_ids) + self.max_new_tokens + 64
            sess = self._ensure_session(resolved, need_seq)
            if need_step:
                mask_fn, stop_fn, decoder = self._make_step_hooks(context, self.constrained_mode)
                run_res, _ = sess.generate_sampled(
                    prompt_ids,
                    max_new_tokens=self.max_new_tokens,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    top_k=self.top_k,
                    seed=self.seed + self._call_counter - 1,
                    repetition_penalty=self.repetition_penalty,
                    eos_token_id=self.tokenizer.eos_token_id,
                    token_mask_fn=mask_fn,
                    stop_fn=stop_fn,
                )
                self.last_mask_hits = decoder.mask_hits if decoder is not None else 0
            else:
                run_res = sess.generate(prompt_ids, max_new_tokens=self.max_new_tokens)
            if not self.persistent:
                self.close()
        else:
            run_res = run_riginfer_engine(
                resolved,
                self.model_path,
                prompt_ids,
                max_new_tokens=self.max_new_tokens,
                timeout_s=self.timeout_s,
                extra_args=self.extra_args,
            )
        return self._run_to_candidate(run_res, context)

    def propose_batch(
        self,
        context: WorkerContext,
        n: int = 8,
        *,
        temperature: float = 0.65,
        top_p: float = 0.95,
        top_k: int = 50,
        base_seed: int = 100,
        repetition_penalty: float = 1.05,
        constrained_mode: ConstrainedMode | None = None,
        include_greedy_first: bool = True,
        early_stop_fn: Callable[[WorkerCandidate], bool] | None = None,
    ) -> list[WorkerCandidate]:
        """Generate `n` diverse candidates sharing ONE VRAM KV-cache prefill (`flags=2`)."""
        messages = build_worker_messages(
            context,
            raw_output=self.raw_output,
            prompt_version=self.prompt_version,
        )
        prompt_ids = self.tokenizer.encode_chat(messages)
        resolved = self.resolve_engine_bin().resolve()
        need_seq = len(prompt_ids) + self.max_new_tokens + 64
        sess = self._ensure_session(resolved, need_seq)
        cmode = constrained_mode if constrained_mode is not None else self.constrained_mode

        candidates: list[WorkerCandidate] = []
        prefill_logits: array.array | None = None
        for idx in range(max(1, int(n))):
            eff_temp = 0.0 if (idx == 0 and include_greedy_first) else float(temperature)
            mask_fn, stop_fn, decoder = self._make_step_hooks(context, cmode)
            run_res, prefill_logits = sess.generate_sampled(
                prompt_ids,
                max_new_tokens=self.max_new_tokens,
                temperature=eff_temp,
                top_p=top_p,
                top_k=top_k,
                seed=int(base_seed) + idx,
                repetition_penalty=repetition_penalty,
                eos_token_id=self.tokenizer.eos_token_id,
                token_mask_fn=mask_fn,
                stop_fn=stop_fn,
                prefill_logits=prefill_logits,
            )
            self.last_mask_hits = decoder.mask_hits if decoder is not None else 0
            cand = self._run_to_candidate(
                run_res,
                context,
                cached_tokens=len(prompt_ids) if idx > 0 else 0,
            )
            candidates.append(cand)
            if early_stop_fn is not None and early_stop_fn(cand):
                break
        if not self.persistent:
            self.close()
        return candidates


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
