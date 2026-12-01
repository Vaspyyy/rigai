#!/usr/bin/env python3
"""Build a COMPACT-32k HF base checkpoint with ~256 atomic Native `Rig-Wire` tokens (Track B)
or unmodified COMPACT-32k (Track A), with semantic mean-init embeddings and exact HF <-> llama.cpp
tokenization parity verification.

Total vocabulary stays EXACTLY 32,768 (128-aligned for GA104 Tensor Cores).
Every added wire token is strictly domain-specific (`\\n<op.ty>`, ` v0..v55`, `(v0..v23`, ` @0..@15`,
`\\n@1..@15`) so it never perturbs English/ASCII-Rig prompt tokenization while compressing
`Rig-Wire` completions down to ~3.8-4.5 tokens/op!
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from prune_vocab import _gpt2_bytes_to_unicode, _is_ascii_token  # noqa: E402


def collect_wire_tokens_from_corpus(corpus_path: Path, max_op_tokens: int = 152) -> list[str]:
    """Deterministically collect ~256 high-frequency atomic `Rig-Wire` tokens from training corpus."""
    text = corpus_path.read_text(encoding="utf-8")
    op_counts: Counter[str] = Counter()
    for ln in text.splitlines():
        s = ln.strip()
        if not s or s.startswith("```"):
            continue
        head = s.split(None, 1)[0]
        if head.startswith("@"):
            continue
        if "." in head or head in ("br", "ret", "alloca", "global_id", "local_id", "group_id", "barrier", "fence", "check", "call"):
            # Skip rare explicit type-tagged ops `op:ty` or prob branches
            if ":" in head or "(" in head:
                continue
            op_counts[f"\n{head}"] += 1

    wire_toks: list[str] = []
    seen: set[str] = set()

    def _add(tok_s: str) -> None:
        if tok_s not in seen:
            seen.add(tok_s)
            wire_toks.append(tok_s)

    # 1. Fence token
    _add("```rigwire")

    # 2. Top newline-prefixed opcodes (`\nadd.i64`, `\nelem_ptr.f32`, `\nbr`, `\nret`, ...)
    for op_s, _cnt in op_counts.most_common(max_op_tokens):
        _add(op_s)

    # 3. Block headers `\n@1`..`\n@15` and branch targets ` @0`..` @15`
    # Order longest first (2-digit before 1-digit) just in case any matcher checks list order
    for k in list(range(15, 0, -1)):
        _add(f"\n@{k}")
    for k in list(range(15, -1, -1)):
        _add(f" @{k}")

    # 4. SSA operand slots ` v0`..` v55` and first-block-arg `(v0`..`(v23`
    for k in list(range(55, -1, -1)):
        _add(f" v{k}")
    for k in list(range(23, -1, -1)):
        _add(f"(v{k}")

    return wire_toks


def build_compact_wire_base(
    src_model: str,
    dst_dir: Path,
    *,
    corpus_paths: list[Path],
    target_vocab_size: int = 32768,
    add_wire_tokens: bool = True,
    max_op_tokens: int = 152,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    dst_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(src_model, trust_remote_code=False)
    tmp_tok_dir = dst_dir / "_src_tok"
    tmp_tok_dir.mkdir(parents=True, exist_ok=True)
    tok.save_pretrained(tmp_tok_dir)

    tok_json = json.loads((tmp_tok_dir / "tokenizer.json").read_text(encoding="utf-8"))
    model_sec = tok_json["model"]
    assert model_sec.get("type") == "BPE", f"Expected BPE, got {model_sec.get('type')}"

    old_vocab: dict[str, int] = model_sec["vocab"]
    id_to_tok: dict[int, str] = {i: t for t, i in old_vocab.items()}
    old_merges_raw = model_sec["merges"]
    old_merges: list[tuple[str, str]] = [
        (m[0], m[1]) if isinstance(m, list) else tuple(m.split(" ", 1))  # type: ignore[misc]
        for m in old_merges_raw
    ]

    b2u = _gpt2_bytes_to_unicode()
    u2b = {v: k for k, v in b2u.items()}
    parents: dict[str, tuple[str, str]] = {}
    for a, b in old_merges:
        if (a + b) not in parents:
            parents[a + b] = (a, b)

    # Collect new wire tokens (only those not already in old_vocab or added_tokens)
    existing_added = {at["content"] for at in tok_json.get("added_tokens", [])}
    wire_toks: list[str] = []
    if add_wire_tokens:
        raw_wire = collect_wire_tokens_from_corpus(corpus_paths[0], max_op_tokens=max_op_tokens)
        wire_toks = [w for w in raw_wire if w not in old_vocab and w not in existing_added]

    # Pre-encode each wire token with ORIGINAL tokenizer for exact semantic mean-init!
    wire_sub_ids: list[list[int]] = [tok.encode(w, add_special_tokens=False) for w in wire_toks]

    keep_tokens: set[str] = set()
    # 1. All 256 single-byte base tokens
    for ch in b2u.values():
        if ch in old_vocab:
            keep_tokens.add(ch)
    # 2. All original special/added tokens
    added_tokens = tok_json.get("added_tokens", [])
    for at in added_tokens:
        if at["content"] in old_vocab:
            keep_tokens.add(at["content"])
    # 3. All tokens observed in domain corpora (supports .txt and chat .jsonl)
    for cp in corpus_paths:
        if not cp.is_file():
            continue
        if cp.suffix == ".jsonl":
            texts: list[str] = []
            for ln in cp.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                for m in obj.get("messages", []):
                    c = m.get("content", "")
                    if c:
                        texts.append(c)
            for i in range(0, len(texts), 2048):
                for ids in tok(texts[i : i + 2048], add_special_tokens=False)["input_ids"]:
                    for tid in ids:
                        t = id_to_tok.get(tid)
                        if t is not None:
                            keep_tokens.add(t)
        else:
            txt = cp.read_text(encoding="utf-8", errors="ignore")
            for tid in tok.encode(txt, add_special_tokens=False):
                t = id_to_tok.get(tid)
                if t is not None:
                    keep_tokens.add(t)

    extra_added = [at for at in added_tokens if at["content"] not in old_vocab]
    max_base_vocab = target_vocab_size - len(extra_added) - len(wire_toks)
    assert max_base_vocab > 10000, f"Budget too small: {max_base_vocab}"

    def add_with_closure(token: str) -> None:
        stack = [token]
        while stack:
            cur = stack.pop()
            if cur in keep_tokens or cur not in old_vocab:
                continue
            keep_tokens.add(cur)
            p = parents.get(cur)
            if p is not None:
                stack.append(p[0])
                stack.append(p[1])

    for t in list(keep_tokens):
        p = parents.get(t)
        if p is not None:
            add_with_closure(p[0])
            add_with_closure(p[1])

    for old_id in range(len(old_vocab)):
        if len(keep_tokens) >= max_base_vocab:
            break
        t = id_to_tok.get(old_id)
        if t is None or t in keep_tokens:
            continue
        if _is_ascii_token(t, u2b):
            needed: list[str] = []
            stack = [t]
            seen: set[str] = set()
            while stack:
                cur = stack.pop()
                if cur in keep_tokens or cur in seen or cur not in old_vocab:
                    continue
                seen.add(cur)
                needed.append(cur)
                p = parents.get(cur)
                if p is not None:
                    stack.append(p[0])
                    stack.append(p[1])
            if len(keep_tokens) + len(needed) <= max_base_vocab:
                keep_tokens.update(needed)

    kept_base_sorted = sorted(keep_tokens, key=lambda t: old_vocab[t])
    old_to_new: dict[int, int] = {}
    new_vocab: dict[str, int] = {}
    keep_old_ids: list[int] = []
    for new_id, t in enumerate(kept_base_sorted):
        oid = old_vocab[t]
        old_to_new[oid] = new_id
        new_vocab[t] = new_id
        keep_old_ids.append(oid)

    new_added: list[dict[str, Any]] = []
    next_id = len(kept_base_sorted)
    for at in sorted(added_tokens, key=lambda x: int(x["id"])):
        oid = int(at["id"])
        if oid in old_to_new:
            nid = old_to_new[oid]
        else:
            nid = next_id
            next_id += 1
            old_to_new[oid] = nid
            keep_old_ids.append(oid)
        at_copy = dict(at)
        at_copy["id"] = nid
        new_added.append(at_copy)

    # Append Native Rig-Wire tokens right after existing added_tokens as USER_DEFINED (special=False)!
    wire_id_start = next_id
    wire_token_map: dict[str, int] = {}
    for w in wire_toks:
        nid = next_id
        next_id += 1
        wire_token_map[w] = nid
        new_added.append({
            "id": nid,
            "content": w,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": False,
        })

    real_vocab_n = next_id
    padded_vocab_n = ((real_vocab_n + 127) // 128) * 128

    merge_is_list = bool(old_merges_raw and isinstance(old_merges_raw[0], list))
    new_merges = [
        ([a, b] if merge_is_list else f"{a} {b}")
        for a, b in old_merges
        if a in new_vocab and b in new_vocab and (a + b) in new_vocab
    ]

    tok_json["model"]["vocab"] = new_vocab
    tok_json["model"]["merges"] = new_merges
    tok_json["added_tokens"] = new_added

    for f in tmp_tok_dir.iterdir():
        if f.name in ("tokenizer.json", "vocab.json", "merges.txt"):
            continue
        (dst_dir / f.name).write_bytes(f.read_bytes())

    (dst_dir / "tokenizer.json").write_text(json.dumps(tok_json, ensure_ascii=False), encoding="utf-8")
    (dst_dir / "vocab.json").write_text(json.dumps(new_vocab, ensure_ascii=False), encoding="utf-8")
    with (dst_dir / "merges.txt").open("w", encoding="utf-8") as mf:
        mf.write("#version: 0.2\n")
        for m in new_merges:
            mf.write(f"{m[0]} {m[1]}\n" if isinstance(m, list) else f"{m}\n")

    tc_path = dst_dir / "tokenizer_config.json"
    if tc_path.is_file():
        tc = json.loads(tc_path.read_text(encoding="utf-8"))
        if "added_tokens_decoder" in tc:
            new_dec = {}
            for k_str, val in tc["added_tokens_decoder"].items():
                oid = int(k_str)
                if oid in old_to_new:
                    new_dec[str(old_to_new[oid])] = val
            for w, nid in wire_token_map.items():
                new_dec[str(nid)] = {
                    "content": w,
                    "lstrip": False,
                    "normalized": False,
                    "rstrip": False,
                    "single_word": False,
                    "special": False,
                }
            tc["added_tokens_decoder"] = new_dec
        tc_path.write_text(json.dumps(tc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    for f in tmp_tok_dir.iterdir():
        f.unlink()
    tmp_tok_dir.rmdir()

    # Load model on CPU BF16, slice embeddings, and semantic-mean-init the new wire tokens!
    print(f"[wire_vocab] Loading {src_model} on CPU BF16 -> {padded_vocab_n} vocab ({len(wire_toks)} native wire tokens)...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(src_model, dtype=torch.bfloat16, device_map="cpu")
    idx_tensor = torch.tensor(keep_old_ids, dtype=torch.long)

    def _build_weight(orig_w: torch.Tensor) -> torch.Tensor:
        base_part = orig_w.data.index_select(0, idx_tensor)
        parts = [base_part]
        if wire_sub_ids:
            wire_rows = []
            for sub_ids in wire_sub_ids:
                sub_t = torch.tensor(sub_ids, dtype=torch.long)
                row = orig_w.data.index_select(0, sub_t).float().mean(dim=0).to(orig_w.dtype)
                wire_rows.append(row)
            parts.append(torch.stack(wire_rows, dim=0))
        combined = torch.cat(parts, dim=0)
        if padded_vocab_n > combined.shape[0]:
            pad = torch.zeros((padded_vocab_n - combined.shape[0], orig_w.shape[1]), dtype=orig_w.dtype)
            combined = torch.cat([combined, pad], dim=0)
        return combined

    tied = bool(getattr(model.config, "tie_word_embeddings", False))
    new_emb = _build_weight(model.model.embed_tokens.weight)
    new_lm = None if tied else _build_weight(model.lm_head.weight)

    model.model.embed_tokens = torch.nn.Embedding(padded_vocab_n, new_emb.shape[1], dtype=new_emb.dtype)
    model.model.embed_tokens.weight.data.copy_(new_emb)
    model.lm_head = torch.nn.Linear(new_emb.shape[1], padded_vocab_n, bias=False, dtype=new_emb.dtype)
    if tied:
        model.lm_head.weight = model.model.embed_tokens.weight
    else:
        assert new_lm is not None
        model.lm_head.weight.data.copy_(new_lm)

    model.config.vocab_size = padded_vocab_n
    if hasattr(model.config, "eos_token_id"):
        eos = model.config.eos_token_id
        if isinstance(eos, int) and eos in old_to_new:
            model.config.eos_token_id = old_to_new[eos]
        elif isinstance(eos, list):
            model.config.eos_token_id = [old_to_new[x] for x in eos if x in old_to_new]
    if hasattr(model.config, "bos_token_id") and isinstance(model.config.bos_token_id, int):
        if model.config.bos_token_id in old_to_new:
            model.config.bos_token_id = old_to_new[model.config.bos_token_id]
    if hasattr(model.config, "pad_token_id") and isinstance(model.config.pad_token_id, int):
        if model.config.pad_token_id in old_to_new:
            model.config.pad_token_id = old_to_new[model.config.pad_token_id]

    if hasattr(model, "generation_config") and model.generation_config is not None:
        gc = model.generation_config
        if isinstance(gc.eos_token_id, int) and gc.eos_token_id in old_to_new:
            gc.eos_token_id = old_to_new[gc.eos_token_id]
        elif isinstance(gc.eos_token_id, list):
            gc.eos_token_id = [old_to_new[x] for x in gc.eos_token_id if x in old_to_new]
        if isinstance(gc.bos_token_id, int) and gc.bos_token_id in old_to_new:
            gc.bos_token_id = old_to_new[gc.bos_token_id]
        if isinstance(gc.pad_token_id, int) and gc.pad_token_id in old_to_new:
            gc.pad_token_id = old_to_new[gc.pad_token_id]

    model.save_pretrained(dst_dir, safe_serialization=True)
    meta = {
        "src_model": src_model,
        "dst_dir": str(dst_dir),
        "orig_vocab": len(old_vocab),
        "kept_base_vocab": len(kept_base_sorted),
        "orig_added_tokens": len(extra_added),
        "wire_tokens_added": len(wire_toks),
        "wire_id_range": [wire_id_start, wire_id_start + len(wire_toks)],
        "real_vocab_size": real_vocab_n,
        "padded_vocab_size": padded_vocab_n,
        "tied_embeddings": tied,
        "wire_tokens": wire_toks,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (dst_dir / "wire_vocab_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def verify_hf_vs_llamacpp_parity(hf_dir: Path, corpus_path: Path, n_samples: int = 25) -> dict[str, Any]:
    """Convert HF model to temp GGUF (or vocab-only) and verify 100% exact token-ID match vs llama-tokenize!"""
    tok = AutoTokenizer.from_pretrained(str(hf_dir), trust_remote_code=False)
    blocks = [b.strip() for b in corpus_path.read_text(encoding="utf-8").split("\n\n") if b.strip()]
    samples = blocks[:n_samples] + [
        "Task: Replace ONLY the body of `foo`.\nContract: Return sum of v0..v15 elements.\n```rigwire\nle.i64 v1 0\nbr v2 @2(0) @1(0 0)\n@1 i64 i64\nelem_ptr.i64 v0 v3\nload.i64 v5\nadd.i64 v4 v6\nadd.i64 v3 1\nlt.i64 v8 v1\nbr v9 @1(v8 v7) @2(v7)\n@2 i64\nret v10\n```",
        "```rigwire\nadd.i64 v10 v11\nsub.i64 v1 v12\nmul.i64 v13 v14\nret v15\n```",
    ]
    with tempfile.TemporaryDirectory(prefix="wire_parity_") as td:
        gguf_p = Path(td) / "vocab_test.gguf"
        subprocess.run(
            [
                sys.executable, str(ROOT / "scripts" / "convert_to_gguf.py"),
                "--force-pre-tokenizer", "qwen2",
                "--vocab-only",
                str(hf_dir), "--outfile", str(gguf_p),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        mismatches = []
        tot_hf_toks = 0
        for si, s in enumerate(samples):
            hf_ids = tok.encode(s, add_special_tokens=False)
            tot_hf_toks += len(hf_ids)
            p = subprocess.run(
                ["llama-tokenize", "-m", str(gguf_p), "--no-bos", "--ids", "-p", s],
                capture_output=True, text=True, check=True,
            )
            # Parse `[1, 2, 3]` from stdout
            m = re.search(r"\[([0-9,\s]+)\]", p.stdout)
            llama_ids = [int(x.strip()) for x in m.group(1).split(",") if x.strip()] if m else []
            if hf_ids != llama_ids:
                mismatches.append({
                    "sample_idx": si,
                    "hf_len": len(hf_ids),
                    "llama_len": len(llama_ids),
                    "hf_ids": hf_ids[:20],
                    "llama_ids": llama_ids[:20],
                    "text_head": s[:120],
                })
        return {
            "samples_tested": len(samples),
            "exact_matches": len(samples) - len(mismatches),
            "mismatches": mismatches[:5],
            "total_tokens": tot_hf_toks,
        }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--wire-corpus", default="data/rig_wire_ngram_corpus_v6.txt")
    ap.add_argument("--extra-corpus", default="data/rig_sft_v6.jsonl")
    ap.add_argument("--target-vocab", type=int, default=32768)
    ap.add_argument("--no-wire-tokens", action="store_true", help="Build unmodified COMPACT-32k (Track A)")
    ap.add_argument("--max-op-tokens", type=int, default=152)
    ap.add_argument("--verify-parity", action="store_true")
    args = ap.parse_args()

    corpora = [ROOT / args.wire_corpus]
    if args.extra_corpus and (ROOT / args.extra_corpus).is_file():
        corpora.append(ROOT / args.extra_corpus)

    meta = build_compact_wire_base(
        args.src,
        ROOT / args.dst,
        corpus_paths=corpora,
        target_vocab_size=args.target_vocab,
        add_wire_tokens=not args.no_wire_tokens,
        max_op_tokens=args.max_op_tokens,
    )
    print(json.dumps({k: v for k, v in meta.items() if k != "wire_tokens"}, indent=2), flush=True)

    if args.verify_parity:
        par = verify_hf_vs_llamacpp_parity(ROOT / args.dst, ROOT / args.wire_corpus)
        print("[parity] HF <-> llama.cpp:", json.dumps(par, indent=2), flush=True)
        if par["exact_matches"] != par["samples_tested"]:
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
