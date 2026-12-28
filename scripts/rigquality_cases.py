"""RigQuality stream contracts and independent executable specification.

The contract text is the only input to the policy. Only public examples
requested by the decoder are ever returned to it.
"""

import itertools
import operator
import random

from rigai.rigtrain.behavior import GATES, PLANS, SCANS, VALUES, Plan

# Each language column belongs to one style. The last column is never used in fitting.
COMPARISONS = {
    "gt": ("is positive", "exceeds zero", "has sign strictly above 0"),
    "ge": ("is nonnegative", "is zero or positive", "never falls below 0"),
    "lt": ("is negative", "is below zero", "is strictly less than 0"),
    "ne": ("is nonzero", "differs from zero", "has either sign but cannot equal 0"),
}
EXPRESSIONS = {
    "a": ("the first input", "x", "the left reading alone"),
    "b": ("the second input", "y", "just the right reading"),
    "add": ("their sum", "x + y", "the combined total of both readings"),
    "sub": ("first minus second", "x - y", "the left reading reduced by the right"),
    "rsub": ("second minus first", "y - x", "the right reading reduced by the left"),
    "mul": ("their product", "x * y", "the result of multiplying the readings"),
    "min": ("the smaller input", "min(x, y)", "the lower of the two readings"),
    "max": ("the larger input", "max(x, y)", "the higher of the two readings"),
}
OUTPUTS = {
    "copy": ("each value unchanged", "the value itself", "Write these measurements directly."),
    "sum": (
        "the inclusive running sum",
        "the sum through this value",
        "Include today's measurement in each cumulative total.",
    ),
    "exclusive": (
        "the exclusive running sum starting at zero",
        "the sum before this value starting with 0",
        "Report the cumulative total just before each addition, initially 0.",
    ),
    "xor": (
        "the inclusive running XOR",
        "the bitwise XOR through this value",
        "Fold bits through the current measurement using exclusive-or.",
    ),
    "min": (
        "the inclusive running minimum",
        "the minimum through this value",
        "Record the lowest measurement seen so far, including today.",
    ),
    "max": (
        "the inclusive running maximum",
        "the maximum through this value",
        "Record the highest measurement seen so far, including today.",
    ),
}
OUTSIDE = {
    "reverse": "Write all left inputs in reverse order.",
    "sort": "Write all right inputs in ascending order.",
    "difference": "Write each left input minus the preceding left input, starting with a predecessor of zero.",
    "unique": "Write the first occurrence of each distinct left input in order.",
    "adjacent": "Write the sum of each right input and its predecessor, using zero before the first.",
    "suffix": "For each row, sum left inputs from that row through the end.",
    "saturate": "Write each left input clamped to the interval from -8 to 8.",
    "window": "Write the last four left inputs in order, or all if shorter.",
}
ABI = "Pack results in dst, preserve its tail and return the count. Use signed i64 with wraparound."


def split(plan: Plan):
    # No (gate, expression) pair crosses a split, even with a different scan.
    return ("test", "dev", "train", "train")[(GATES.index(plan.gate) + VALUES.index(plan.value)) % 4]


def contract(plan: Plan, style: int):
    val = EXPRESSIONS[plan.value][style]
    out = OUTPUTS[plan.scan][style]
    if plan.gate == "all":
        keep = ("every pair", "all rows", "every day")[style]
    else:
        source, cmp = plan.gate.split(".")
        name = (
            ("the first input", "x", "the left reading")
            if source == "a"
            else ("the second input", "y", "the right reading")
        )[style]
        keep = ("pairs where ", "rows where ", "days when ")[style] + name + " " + COMPARISONS[cmp][style]
    text = (
        f"Visit n pairs (a,b) in order. Keep {keep}. Take {val}. Emit {out}.",
        f"From n aligned rows (x,y), use {keep} in sequence. For each value defined by {val}, output {out}.",
        f"{out} A measurement is {val}. Of n daily reading pairs (left,right), only process {keep} in chronological order.",
    )[style]
    params = ("a", "b") if style == 0 else ("x", "y") if style == 1 else ("left", "right")
    return f"fn stream(%dst: ptr, %{params[0]}: ptr, %{params[1]}: ptr, %n: i64) -> i64\n{text} {ABI}"


def prompts():
    return {
        "train": [contract(p, s) for p in PLANS if split(p) == "train" for s in (0, 1)],
        "dev": [contract(p, 0) for p in PLANS if split(p) == "dev"],
        "test": [contract(p, 0) for p in PLANS if split(p) == "test"],
        "shift": [contract(p, 2) for p in PLANS if split(p) == "test"],
        "outside": [f"Given n pairs (left,right). {desc} {ABI}" for desc in OUTSIDE.values()],
    }


def train_targets():
    return [
        (GATES.index(p.gate), VALUES.index(p.value), SCANS.index(p.scan))
        for p in PLANS
        if split(p) == "train"
        for _ in (0, 1)
    ]


def i64(value):
    return (value + 2**63) % 2**64 - 2**63


def reference(task, rows):
    """Pure Python teacher. Never use native code or a predicted output as the target."""
    a = [x for x, _ in rows]
    b = [y for _, y in rows]
    if isinstance(task, str):
        return tuple(
            map(
                i64,
                {
                    "reverse": lambda: a[::-1],
                    "sort": lambda: sorted(b),
                    "difference": lambda: [x - y for x, y in zip(a, [0] + a)],
                    "unique": lambda: list(dict.fromkeys(a)),
                    "adjacent": lambda: [x + y for x, y in zip(b, [0] + b)],
                    "suffix": lambda: [sum(a[i:]) for i in range(len(a))],
                    "saturate": lambda: [max(-8, min(8, x)) for x in a],
                    "window": lambda: a[-4:],
                }[task](),
            )
        )
    keep = {
        "all": lambda x, y: True,
        "a.gt": lambda x, y: x > 0,
        "a.ge": lambda x, y: x >= 0,
        "a.lt": lambda x, y: x < 0,
        "a.ne": lambda x, y: x != 0,
        "b.gt": lambda x, y: y > 0,
        "b.ge": lambda x, y: y >= 0,
        "b.lt": lambda x, y: y < 0,
        "b.ne": lambda x, y: y != 0,
    }[task.gate]
    fn = {
        "a": lambda x, y: x,
        "b": lambda x, y: y,
        "add": operator.add,
        "sub": operator.sub,
        "rsub": lambda x, y: y - x,
        "mul": operator.mul,
        "min": min,
        "max": max,
    }[task.value]
    values = tuple(i64(fn(x, y)) for x, y in rows if keep(x, y))
    if task.scan == "copy":
        return values
    if task.scan == "exclusive":
        return tuple(map(i64, itertools.accumulate(values, initial=0)))[:-1]
    combine = {"sum": operator.add, "xor": operator.xor, "min": min, "max": max}[task.scan]
    return tuple(map(i64, itertools.accumulate(values, combine)))


def audit_inputs(seed):
    """Expand weak suites using only the public operator set, never the chosen predictions."""
    rng = random.Random(seed)
    edge = (-(2**63), 2**63 - 1, 0, 1, -1, 0)
    inputs = (
        (),
        ((0, 0),),
        tuple(zip(edge, reversed(edge))),
        ((0, -1),) * 8,
        ((-12, 9), (0, -7), (12, 0), (1, 8), (3, 2)),
    ) + tuple(
        tuple((rng.randint(-80, 80), rng.randint(-80, 80)) for _ in range(n))
        for n in (1, 2, 4, 5, 7, 9, 13, 16, 23, 37, 64)
    )
    signatures = {p: tuple(reference(p, r) for r in inputs) for p in (*PLANS, *OUTSIDE)}
    for _ in range(64):
        if len(set(signatures.values())) == len(signatures):
            return inputs
        extra = tuple((rng.randint(-80, 80), rng.randint(-80, 80)) for _ in range(12))
        inputs += (extra,)
        for p in signatures:
            signatures[p] += (reference(p, extra),)
    raise RuntimeError("The audit does not distinguish all known behaviors")


def discover_witness():
    """Replay the offline search. Score all public operators equally, without selecting a target.

    Start with a longer separating input. Delete three rows, then hill-climb
    on distinct nonempty behavior signatures. Finally insist on a repeated
    left operand, so copying and dropping duplicate values can be distinguished.
    """
    initial = (
        (34, 53),
        (3, 0),
        (51, 11),
        (75, 37),
        (-53, -31),
        (-15, -22),
        (-46, -22),
        (-17, 23),
        (0, 59),
        (-1, -56),
        (0, 0),
        (-28, -48),
    )
    rng = random.Random(67)

    def score(pairs):
        return len({reference(p, pairs) for p in PLANS} - {()})

    best, start = max((score(s), s) for s in itertools.combinations(initial, 9))
    for _ in range(8):
        current, quality = list(start), best
        for _ in range(3400):
            trial = current.copy()
            i, j = rng.sample(range(len(trial)), 2)
            if rng.random() < 0.2:
                trial[i], trial[j] = trial[j], trial[i]
            elif rng.random() < 0.5:
                trial[i] = tuple(rng.choice([rng.randint(-90, 90)] * 6 + [0]) for _ in range(2))
            elif rng.random() < 0.5:
                trial[i] = trial[i][0], trial[j][1]
            else:
                trial[i] = trial[j][0], trial[i][1]
            cost = score(trial)
            if cost >= quality or rng.random() < 0.024:
                current, quality = trial, cost
            if cost == len(PLANS):
                for i, j in itertools.permutations(range(len(trial)), 2):
                    repeated = trial.copy()
                    repeated[i] = trial[j][0], trial[i][1]
                    if score(repeated) == len(PLANS):
                        return tuple(repeated)
    raise RuntimeError("Search exhausted without a separating input")
