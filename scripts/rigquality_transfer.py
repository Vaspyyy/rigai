"""Public memory layouts for the eight pre-existing validation requests.

The caller supplies pointer element types and the role of each buffer. The
model still has to select an algorithm. No oracle or reference body is sent.
"""

from rigai.kernel_curriculum_v71 import generate_v71_specs
from rigai.rigtrain.intent import choose, question

# Manual buffer annotations in the order of the pinned v7.1 validation fixture.
# These are an additional input. A ptr by itself has no element type.
LAYOUTS = (
    ("pair", "f32"),
    ("scalar", "f32"),
    ("pair", "i64"),
    ("scalar", "f32"),
    ("mask", "i64"),
    ("threshold", "f32"),
    ("index", "i64"),
    ("inplace", "i64"),
)


def validation():
    specs = generate_v71_specs(
        per_family=4, families=("scan_argsel", "scan_prefix", "scan_mask_compact", "scan_top2")
    )
    return [s for s in specs if s.split == "val"]


def transfer_requests():
    return [
        (s.to_rlvr_record()["contract"], question(kind))
        for s, (kind, _) in zip(validation(), LAYOUTS, strict=True)
    ]


def controls():
    """Each pointer layout is constant while the required behavior changes."""
    clauses = {
        "pair": (
            "Write the positions of the two cheapest prices in ascending price order.",
            "Put the winner's position before the runner-up's. Higher scores win.",
            "Find the two lowest prices. Report the second cheapest position then the cheapest.",
            "Report the runner-up's position before the winner's. Higher scores win.",
        ),
        "scalar": (
            "Return the peak reading.",
            "Give me the runner-up reading. Count repeated peaks separately.",
            "How much does the winner lead the next highest score by?",
            "Return the lowest reading.",
        ),
        "mask": (
            "Copy the payloads only where the corresponding flag is off (0).",
            "Save the positions of enabled flags (anything except 0), ignoring the payloads.",
            "Save the payloads for all flags except 0.",
            "Discard the payloads. Save the positions of the disabled flags (0).",
        ),
        "threshold": (
            "Reject everything at or above the limit.",
            "Accept readings at the limit and above.",
            "Reject only readings that exceed the limit.",
            "Drop everything up to and including the limit.",
        ),
        "index": (
            "Where is the byte different from zero?",
            "Locate all unset bytes (0).",
            "Find the offsets having exactly the byte 1.",
            "Save the positions where the byte is at least 2.",
        ),
        "inplace": (
            "Discard zeros and negatives.",
            "Discard all values at or above zero.",
            "Drop zeros only.",
            "Discard all entries except zeros.",
        ),
    }
    suffix = {
        "pair": "Break ties by earlier positions.",
        "scalar": "Higher readings rank first.",
        "inplace": "Preserve order in place and zero the unused space.",
    }
    return [
        (kind, i, (text + " " + suffix.get(kind, "Preserve input order.")).strip())
        for kind, variants in clauses.items()
        for i, text in enumerate(variants)
    ]


def evaluate_transfer(choices, control_scores, rigc):
    from rigai.kernel_curriculum_v71 import run_v71_candidate
    from rigai.rigtrain.scan_lowering import lower

    specs = validation()
    decisions = {}
    for model in ("base", "rig"):
        for mode, limit in (("single", 1), ("pooled", 4)):
            predicted = [choose(rows[:limit]) for rows in choices[model]["transfer"]]
            balanced = [choose(rows[:limit]) for rows in control_scores[model]["controls"]]
            decisions[model + "_" + mode] = {"chosen": predicted, "control_chosen": balanced}
    # All choices are frozen. Check every distractor as well to detect vacuous wins.
    passes = []
    for spec, layout in zip(specs, LAYOUTS, strict=True):
        valid = []
        for i in range(4):
            proposal = lower(layout, spec.params, spec.ret, i)
            ok, reason = run_v71_candidate(spec, proposal, rigc_bin=rigc)
            if reason.startswith(("compile_failed", "run_failed")):
                raise RuntimeError(reason)
            if ok:
                valid.append(i)
        if len(valid) != 1:
            raise RuntimeError(f"Expected a unique candidate for {spec.variant}, got {valid}")
        passes.append(valid[0])
    labels = [i for _, i, _ in controls()]
    for row in decisions.values():
        row["native_correct"] = sum(i == j for i, j in zip(row["chosen"], passes, strict=True))
        row["control_correct"] = sum(i == j for i, j in zip(row["control_chosen"], labels, strict=True))
    return {
        "variants": [s.variant for s in specs],
        "native_passing_option": passes,
        "controls": len(labels),
        "arms": decisions,
    }
