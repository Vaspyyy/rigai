#!/usr/bin/env python3
"""RESEARCH.md §1.7 (COMPACT / VocabTrim): Exact BPE-closure dead-vocabulary pruning.

Prunes dead multilingual/CJK/rare tokens from a Qwen2.5/Qwen3 HF checkpoint down
to a compact English + ASCII + Rig vocabulary (multiple of 128 for Tensor Core alignment)
while preserving:
- All special / added tokens
- All 256 byte-level BPE base tokens (100% UTF-8 byte-fallback safety)
- Downward BPE merge closure (every kept merged token keeps its constituent pieces)
- Exact weight slicing for `embed_tokens` and `lm_head` (handling tied & untied weights)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def _gpt2_bytes_to_unicode() -> dict[int, str]:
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


def _is_ascii_token(tok_str: str, u2b: dict[str, int]) -> bool:
    try:
        raw = bytes(u2b[ch] for ch in tok_str)
    except KeyError:
        return False
    return all(b < 128 for b in raw)


def prune_hf_checkpoint(
    src_model: str,
    dst_dir: Path,
    *,
    target_vocab_size: int = 32768,
    corpus_paths: list[Path] | None = None,
) -> dict[str, Any]:
    dst_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(src_model, trust_remote_code=False)
    tmp_tok_dir = dst_dir / "_src_tok"
    tmp_tok_dir.mkdir(parents=True, exist_ok=True)
    tok.save_pretrained(tmp_tok_dir)

    tok_json_path = tmp_tok_dir / "tokenizer.json"
    tok_json = json.loads(tok_json_path.read_text(encoding="utf-8"))
    model_section = tok_json["model"]
    if model_section.get("type") != "BPE":
        raise ValueError(f"Expected BPE tokenizer, got {model_section.get('type')}")

    old_vocab: dict[str, int] = model_section["vocab"]
    id_to_tok: dict[int, str] = {i: t for t, i in old_vocab.items()}
    old_merges_raw = model_section["merges"]
    old_merges: list[tuple[str, str]] = []
    for m in old_merges_raw:
        if isinstance(m, str):
            a, b = m.split(" ", 1)
            old_merges.append((a, b))
        else:
            old_merges.append((m[0], m[1]))

    b2u = _gpt2_bytes_to_unicode()
    u2b = {v: k for k, v in b2u.items()}

    # Build merge parent lookup: product_token -> (left, right)
    parents: dict[str, tuple[str, str]] = {}
    for a, b in old_merges:
        prod = a + b
        if prod not in parents:
            parents[prod] = (a, b)

    keep_tokens: set[str] = set()

    # 1. Always keep all 256 single-byte base tokens
    for ch in b2u.values():
        if ch in old_vocab:
            keep_tokens.add(ch)

    # 2. Always keep all added / special tokens
    added_tokens = tok_json.get("added_tokens", [])
    special_ids: set[int] = set()
    for at in added_tokens:
        special_ids.add(int(at["id"]))
        content = at["content"]
        if content in old_vocab:
            keep_tokens.add(content)

    # 3. Always keep every token observed in provided domain corpora (e.g. Rig + English prompts)
    if corpus_paths:
        for cp in corpus_paths:
            if not cp.is_file():
                continue
            text = cp.read_text(encoding="utf-8", errors="ignore")
            for tid in tok.encode(text, add_special_tokens=False):
                t = id_to_tok.get(tid)
                if t is not None:
                    keep_tokens.add(t)

    # 4. Fill remaining budget up to target_vocab_size with lowest-ID (highest BPE frequency) pure-ASCII tokens
    # Reserve space for special/added tokens that live outside model.vocab
    extra_added = [at for at in added_tokens if at["content"] not in old_vocab]
    max_base_vocab = target_vocab_size - len(extra_added)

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

    # Close initial seeds
    for t in list(keep_tokens):
        p = parents.get(t)
        if p is not None:
            add_with_closure(p[0])
            add_with_closure(p[1])

    # Add ASCII tokens in merge-frequency (old_id) order until hitting budget
    for old_id in range(len(old_vocab)):
        if len(keep_tokens) >= max_base_vocab:
            break
        t = id_to_tok.get(old_id)
        if t is None or t in keep_tokens:
            continue
        if _is_ascii_token(t, u2b):
            # Check closure size so we don't overshoot target_vocab_size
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

    # Sort kept base tokens by original ID so relative ordering is preserved
    kept_base_sorted = sorted(keep_tokens, key=lambda t: old_vocab[t])
    old_to_new: dict[int, int] = {}
    new_vocab: dict[str, int] = {}
    keep_old_ids: list[int] = []

    for new_id, t in enumerate(kept_base_sorted):
        old_id = old_vocab[t]
        old_to_new[old_id] = new_id
        new_vocab[t] = new_id
        keep_old_ids.append(old_id)

    # Remap extra added_tokens right after base vocab
    new_added: list[dict[str, Any]] = []
    next_id = len(kept_base_sorted)
    for at in sorted(added_tokens, key=lambda x: int(x["id"])):
        old_id = int(at["id"])
        if old_id in old_to_new:
            nid = old_to_new[old_id]
        else:
            nid = next_id
            next_id += 1
            old_to_new[old_id] = nid
            keep_old_ids.append(old_id)
        at_copy = dict(at)
        at_copy["id"] = nid
        new_added.append(at_copy)

    # Filter merges strictly to those where a, b, and a+b are all kept
    new_merges: list[Any] = []
    merge_is_list = bool(old_merges_raw and isinstance(old_merges_raw[0], list))
    for a, b in old_merges:
        if a in new_vocab and b in new_vocab and (a + b) in new_vocab:
            new_merges.append([a, b] if merge_is_list else f"{a} {b}")

    # Pad final embedding table to multiple of 128 for GPU Tensor Core alignment
    real_vocab_n = len(keep_old_ids)
    padded_vocab_n = ((real_vocab_n + 127) // 128) * 128

    tok_json["model"]["vocab"] = new_vocab
    tok_json["model"]["merges"] = new_merges
    tok_json["added_tokens"] = new_added

    # Copy tokenizer sidecar files and patch tokenizer_config.json / tokenizer.json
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

    # Patch added_tokens_decoder in tokenizer_config.json if present
    tc_path = dst_dir / "tokenizer_config.json"
    if tc_path.is_file():
        tc = json.loads(tc_path.read_text(encoding="utf-8"))
        if "added_tokens_decoder" in tc:
            new_dec = {}
            for k_str, val in tc["added_tokens_decoder"].items():
                oid = int(k_str)
                if oid in old_to_new:
                    new_dec[str(old_to_new[oid])] = val
            tc["added_tokens_decoder"] = new_dec
        tc_path.write_text(json.dumps(tc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Clean temp source tokenizer dir
    for f in tmp_tok_dir.iterdir():
        f.unlink()
    tmp_tok_dir.rmdir()

    # Load HF model on CPU and slice embedding + lm_head weights cleanly
    print(f"Loading {src_model} on CPU to slice embeddings {len(old_vocab)} -> {padded_vocab_n} ...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(src_model, dtype=torch.bfloat16, device_map="cpu")
    idx_tensor = torch.tensor(keep_old_ids, dtype=torch.long)

    def _slice_weight(w: torch.Tensor) -> torch.Tensor:
        sliced = w.data.index_select(0, idx_tensor)
        if padded_vocab_n > real_vocab_n:
            pad = torch.zeros((padded_vocab_n - real_vocab_n, w.shape[1]), dtype=w.dtype)
            sliced = torch.cat([sliced, pad], dim=0)
        return sliced

    in_emb = model.get_input_embeddings()
    new_in = torch.nn.Embedding(padded_vocab_n, in_emb.weight.shape[1], dtype=in_emb.weight.dtype)
    new_in.weight.data.copy_(_slice_weight(in_emb.weight))
    model.set_input_embeddings(new_in)

    out_emb = model.get_output_embeddings()
    if out_emb is not None:
        if getattr(model.config, "tie_word_embeddings", False):
            new_out = torch.nn.Linear(out_emb.weight.shape[1], padded_vocab_n, bias=False, dtype=out_emb.weight.dtype)
            new_out.weight = new_in.weight
            model.set_output_embeddings(new_out)
        else:
            new_out = torch.nn.Linear(out_emb.weight.shape[1], padded_vocab_n, bias=out_emb.bias is not None, dtype=out_emb.weight.dtype)
            new_out.weight.data.copy_(_slice_weight(out_emb.weight))
            if out_emb.bias is not None:
                b_sliced = out_emb.bias.data.index_select(0, idx_tensor)
                if padded_vocab_n > real_vocab_n:
                    b_sliced = torch.cat([b_sliced, torch.zeros(padded_vocab_n - real_vocab_n, dtype=b_sliced.dtype)])
                new_out.bias.data.copy_(b_sliced)
            model.set_output_embeddings(new_out)

    # Update special token IDs in config and generation_config
    model.config.vocab_size = padded_vocab_n
    for field in ("bos_token_id", "eos_token_id", "pad_token_id"):
        val = getattr(model.config, field, None)
        if isinstance(val, int) and val in old_to_new:
            setattr(model.config, field, old_to_new[val])
        elif isinstance(val, list):
            setattr(model.config, field, [old_to_new[v] for v in val if v in old_to_new])

    if getattr(model, "generation_config", None) is not None:
        for field in ("bos_token_id", "eos_token_id", "pad_token_id"):
            val = getattr(model.generation_config, field, None)
            if isinstance(val, int) and val in old_to_new:
                setattr(model.generation_config, field, old_to_new[val])
            elif isinstance(val, list):
                setattr(model.generation_config, field, [old_to_new[v] for v in val if v in old_to_new])

    model.save_pretrained(dst_dir, safe_serialization=True)

    # Verify roundtrip tokenization on Rig + English test text!
    pruned_tok = AutoTokenizer.from_pretrained(dst_dir, trust_remote_code=False)
    sample = (
        "fn chunk_index(%x: i64, %y: i64, %z: i64) -> i64\n  effects [pure]\n{\nentry:\n"
        "  %z256: i64 = mul.i64 %z, 256:i64\n  ret %z256\n}\n"
    )
    rt = pruned_tok.decode(pruned_tok.encode(sample, add_special_tokens=False))
    assert rt == sample, f"Roundtrip mismatch!\nExpected: {sample!r}\nGot: {rt!r}"
    old_n_tok = len(tok.encode(sample, add_special_tokens=False))
    new_n_tok = len(pruned_tok.encode(sample, add_special_tokens=False))

    stats = {
        "src_model": src_model,
        "dst_dir": str(dst_dir),
        "old_vocab_size": len(old_vocab) + len(extra_added),
        "pruned_real_vocab": real_vocab_n,
        "pruned_padded_vocab": padded_vocab_n,
        "kept_merges": len(new_merges),
        "sample_tokens_before": old_n_tok,
        "sample_tokens_after": new_n_tok,
    }
    (dst_dir / "prune_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print("PRUNE DONE:", json.dumps(stats, indent=2), flush=True)
    return stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--target-vocab", type=int, default=32768)
    ap.add_argument("--corpus", nargs="*", default=[])
    args = ap.parse_args()
    prune_hf_checkpoint(
        args.src,
        Path(args.dst),
        target_vocab_size=args.target_vocab,
        corpus_paths=[Path(p) for p in args.corpus],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
