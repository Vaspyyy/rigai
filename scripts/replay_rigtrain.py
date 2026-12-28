"""Measure accepted proposal prefixes against saved generations. No model or GPU timings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def replay(rows, tok, block, templates):
    from rigai.rigtrain.draft import Lookup

    accepted = steps = checked = tokens = 0
    longest = 0
    for target in rows:
        # A prefill produces the first token. Never expose a suffix to the proposer.
        lookup = Lookup([], [])
        pos = 1
        lookup.extend(target[:pos])
        tokens += len(target) - pos
        while pos < len(target):
            prefix = tok.decode(target[:pos])
            proposed = lookup.guess(block - 1, tok.eos_token_id, templates, prefix)
            steps += 1
            n = 0
            for tid, truth in zip(proposed, target[pos:]):
                checked += 1
                if tid != truth:
                    break
                n += 1
            longest = max(longest, n)
            accepted += n
            lookup.extend(target[pos : pos + n + 1])
            pos += n + 1  # target also supplies the first mismatch or the bonus token
    return {
        "block": block,
        "tokens_after_prefill": tokens,
        "proposed_slots": steps * (block - 1),
        "checked": checked,
        "accepted": accepted,
        "longest_match": longest,
        "target_blocks": steps,
        "tokens_per_block": round(tokens / steps, 3),
    }


def profile_masks(rows, headers, tok):
    from rigai.constrained_decode import RigConstrainedDecoder
    from rigai.hf_constrained import build_vocab_index_from_hf_tokenizer
    from rigai.rigtrain.grammar import IncrementalDecoder, IndexedVocabulary

    vocab = build_vocab_index_from_hf_tokenizer(tok)
    indexed = IndexedVocabulary(vocab)
    checked = forced = small = mismatches = 0
    for target, header in zip(rows, headers):
        reference = RigConstrainedDecoder(vocab, header)
        fast = IncrementalDecoder(indexed, header)
        prefix = ""
        for token in target:
            allowed = fast.allowed_tokens(prefix)
            if allowed != reference.allowed_tokens(prefix):
                raise ValueError(f"Mask divergence at {header} near {prefix[-32:]!r}")
            checked += 1
            if allowed:
                forced += int(len(allowed) == 1 and token in allowed)
                small += int(len(allowed) <= 8 and token in allowed)
                mismatches += int(token not in allowed)
            prefix += vocab.id_to_text.get(token, "")
    return {
        "matching_masks": checked,
        "singleton_matches": forced,
        "at_most_eight_matches": small,
        "outside_mask": mismatches,
    }


def main():
    from ablate_v73_iterative import render_header
    from transformers import AutoTokenizer

    from rigai.kernel_curriculum_v71 import TRAIN_FAMILIES, generate_v71_specs
    from rigai.opt_pair_curriculum_v72 import generate_v72_opt_pairs
    from rigai.rigtrain.templates import RigTemplates

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--archive", type=Path, default=Path("results/rsi/ablate_v73_4arm_v74_wave3_sft.json"))
    ap.add_argument("--write-templates", type=Path, help="Export training proposals for --rig-drafts")
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    lineages = json.loads(args.archive.read_text())["arms"]["single_turn"]["lineages"]
    if any(row["family"] in TRAIN_FAMILIES for row in lineages):
        raise ValueError("Replay families overlap the template corpus")
    specs = generate_v71_specs(per_family=4, families=tuple(TRAIN_FAMILIES))
    answers = ["```rig\n" + s.reference_body.strip() + "\n```" for s in specs]
    templates = RigTemplates(answers, tok)
    if args.write_templates:
        with args.write_templates.open("x") as f:
            for answer in answers:
                msg = {"role": "assistant", "content": answer}
                print(json.dumps({"split": "train", "messages": [msg]}), file=f)
    rows = [
        tok.encode("```rig\n" + row["nodes"][1]["body"].strip() + "\n```", add_special_tokens=False)
        for row in lineages
    ]
    report = {"archive": args.archive.name, "rows": len(rows), "training_examples": len(specs)}
    # Use the declarations only to check the masks on recorded model outputs.
    families = tuple(row["family"] for row in lineages)
    headers = {
        spec.fn_name: render_header(spec.to_rlvr_record())
        for spec in generate_v71_specs(per_family=1, families=families)
    }
    headers.update({s.fn_name: s.render_header() for s in generate_v72_opt_pairs(per_family=1)})
    report["grammar"] = profile_masks(rows, [headers[x["fn_name"]] for x in lineages], tok)
    for name, corpus in [("self_lookup", None), ("rig_templates", templates)]:
        report[name] = [replay(rows, tok, k, corpus) for k in (4, 8, 16, 32, 64)]
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
