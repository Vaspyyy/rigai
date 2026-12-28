"""Generate typed stream programs and select one by asking a bounded example oracle.

Only the finite plans below can become native code. No reference body,
benchmark task identifier or hidden check enters the decoder.
"""

from __future__ import annotations

import itertools
import math
import random
import re
import struct
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from rigai.compiler import VerifierInfraError, compile_rig, run_sandboxed_binary
from rigai.kernel_v71_core import Driver, guard_value, pk_i64

GATES = ("all", "a.gt", "a.ge", "a.lt", "a.ne", "b.gt", "b.ge", "b.lt", "b.ne")
VALUES = ("a", "b", "add", "sub", "rsub", "mul", "min", "max")
SCANS = ("copy", "sum", "exclusive", "xor", "min", "max")
HEADER = "fn stream(%dst: ptr, %a: ptr, %b: ptr, %n: i64) -> i64"
Probe = tuple[tuple[int, int], ...]
SENTINEL = -3471318452


@dataclass(frozen=True)
class Plan:
    gate: str
    value: str
    scan: str

    def __post_init__(self):
        if self.gate not in GATES or self.value not in VALUES or self.scan not in SCANS:
            raise ValueError("Unrecognized stream instruction")

    def body(self) -> str:
        # Keep the induction variable and packed output offset separate.
        initial = {"max": -(1 << 63), "min": (1 << 63) - 1}.get(self.scan, 0)
        lines = [
            "entry:",
            f"  br test(0:i64, 0:i64, {initial}:i64)",
            "test(%i: i64, %k: i64, %state: i64):",
            "  %more: bool = lt.i64 %i, %n",
            "  br %more, read, done",
            "read:",
            "  %ip: i64 = add.i64 %i, 1:i64",
        ]
        for col in ("a", "b"):
            if self.value in ("a", "b") and self.value != col and not self.gate.startswith(col + "."):
                continue
            lines += [f"  %{col}p: ptr = elem_ptr.i64 %{col}, %i", f"  %{col}v: i64 = load.i64 %{col}p"]
        if self.gate != "all":
            col, op = self.gate.split(".")
            lines += [
                f"  %keep: bool = {op}.i64 %{col}v, 0:i64",
                "  br %keep, emit, test(%ip, %k, %state)",
                "emit:",
            ]
        if self.value in ("a", "b"):
            v = f"%{self.value}v"
        else:
            expr = "sub.i64 %bv, %av" if self.value == "rsub" else f"{self.value}.i64 %av, %bv"
            lines.append(f"  %v: i64 = {expr}")
            v = "%v"
        state = "%state"
        if self.scan != "copy":
            op = "add" if self.scan in ("sum", "exclusive") else self.scan
            lines.append(f"  %next: i64 = {op}.i64 %state, {v}")
            v = "%state" if self.scan == "exclusive" else "%next"
            state = "%next"
        lines += [
            "  %out: ptr = elem_ptr.i64 %dst, %k",
            f"  store.i64 %out, {v}",
            "  %kp: i64 = add.i64 %k, 1:i64",
            f"  br test(%ip, %kp, {state})",
            "done:",
            "  ret %k",
        ]
        return "\n".join(lines)

    def source(self, names=("a", "b")):
        """Bind the two input identifiers, avoiding capture of internal SSA names."""
        if names not in (("a", "b"), ("x", "y"), ("left", "right")):
            raise ValueError("Unsupported argument layout")
        code = f"{HEADER} {{\n{self.body()}\n}}\n"
        return re.sub(r"%([ab])\b", lambda m: "%" + names[m[1] == "b"], code)


PLANS = tuple(Plan(*p) for p in itertools.product(GATES, VALUES, SCANS))


def execute(
    plan: Plan, inputs: tuple[Probe, ...], rigc: Path, *, names=("a", "b")
) -> tuple[tuple[int, ...], ...]:
    """Compile and run the entire program. Decode count and check every unwritten slot."""
    drv = Driver("candidate", "stream", mode="i64")
    for probe in inputs:
        n = len(probe)
        a = drv.ro(pk_i64([x for x, _ in probe]))
        b = drv.ro(pk_i64([y for _, y in probe]))
        blank = [SENTINEL] * (n + 1)
        dst = drv.buf(pk_i64(blank))
        drv.call_emit([dst, a, b, f"{n}:i64"], "i64", 0)
        drv.dump(dst, "i64", blank)
    with tempfile.TemporaryDirectory(prefix="rig_stream_") as folder:
        root = Path(folder)
        (root / "candidate.rig").write_text(plan.source(names))
        main = root / "main.rig"
        main.write_text(drv.render())
        binary = root / "check"
        compiled = compile_rig(rigc.resolve(), main, binary)
        if not compiled.ok:
            raise VerifierInfraError(f"Invalid lowering {plan}: {compiled.stderr_raw[:300]}")
        run = run_sandboxed_binary(binary, root, timeout_s=1)
    if not run.ok or len(run.stdout) != len(drv.expected) * 8:
        raise VerifierInfraError(f"Invalid run {plan}: {run.returncode} {run.stderr[:200]}")
    values = iter(struct.unpack(f"<{len(drv.expected)}q", run.stdout))
    answers = []
    for probe in inputs:
        count = next(values)
        buf = tuple(itertools.islice(values, len(probe) + 1))
        if (
            not 0 <= count <= len(probe)
            or any(t != SENTINEL for t in buf[count:])
            or next(values) != guard_value("i64")
        ):
            raise VerifierInfraError(f"Invalid write by {plan}")
        answers.append(buf[:count])
    return tuple(answers)


def probe_pool(seed=83, count=64):
    rng = random.Random(seed)
    universe = tuple(itertools.product((-4, -2, -1, 0, 1, 2, 4), repeat=2))
    if not 0 < count <= math.perm(len(universe), 3):
        raise ValueError("Invalid probe count")
    probes = {}
    while len(probes) < count:
        probes[tuple(rng.sample(universe, 3))] = None
    return tuple(probes)


@dataclass(frozen=True)
class Decision:
    plan: Plan | None
    survivors: int
    questions: tuple[int, ...]


class BehaviorIndex:
    """One native truth table shared by all requests with the same ABI."""

    def __init__(self, probes, columns):
        self.probes = tuple(probes)
        self.columns = tuple(columns)
        if (
            not self.probes
            or len(self.columns) != len(self.probes)
            or len(set(self.probes)) != len(self.probes)
        ):
            raise ValueError("Expected distinct probes and one column per probe")
        if any(len(col) != len(PLANS) for col in self.columns):
            raise ValueError("Incomplete native behavior index")

    @classmethod
    def build(cls, rigc, probes):
        rows = [execute(plan, probes, rigc) for plan in PLANS]
        return cls(probes, tuple(zip(*rows, strict=True)))

    def decode(self, prior, ask, *, budget, strategy="active", seed=0):
        """Yield a decision at each budget. A contradiction forces abstention.

        The active query minimizes the probability of agreement between two
        surviving hypotheses. Five percent uniform mass protects against
        overconfident priors. Keep checking singletons for out-of-class targets.
        """
        if not 0 <= budget <= len(self.probes) or strategy not in ("active", "random"):
            raise ValueError("Invalid probe budget or strategy")
        if (
            len(prior) != len(PLANS)
            or any(not math.isfinite(w) or w < 0 for w in prior)
            or not 0 < sum(prior) < math.inf
        ):
            raise ValueError("Expected finite nonnegative plan probabilities")
        rng = random.Random(seed)
        order = list(range(len(PLANS)))
        rng.shuffle(order)
        alive = sorted(order, key=lambda i: -prior[i])
        available = list(range(len(self.probes)))
        rng.shuffle(available)
        used = []
        for step in range(budget + 1):
            yield Decision(PLANS[alive[0]] if alive else None, len(alive), tuple(used))
            if step == budget or not alive:
                continue
            total = sum(prior[i] for i in alive)
            weights = [
                0.95 * prior[i] / total + 0.05 / len(alive) if total else 1 / len(alive) for i in alive
            ]

            def cost(j, alive=alive, weights=weights):
                groups = Counter()
                col = self.columns[j]
                for i, w in zip(alive, weights):
                    groups[col[i]] += w
                return sum(w * w for w in groups.values())

            j = min(available, key=cost) if strategy == "active" and len(alive) > 1 else available[0]
            available.remove(j)
            used.append(j)
            observed = tuple(ask(self.probes[j]))
            alive = [i for i in alive if self.columns[j][i] == observed]


# Synthesized offline by maximizing distinct outputs across the *whole* grammar.
# Never infer that an unseen function belongs to this grammar from one observation.
WITNESS = ((38, 39), (38, 0), (86, 30), (-55, -87), (41, 47), (-31, 39), (0, 0), (-36, -29), (-88, -87))
CROSS_CHECK = (
    (0, 1),
    (0, 1),
    (-1, 0),
    (127, -128),
    (128, -129),
    (2**63 - 1, 2),
    (-(2**63), -1),
    (3, 3),
    (8, 0),
    (-3, -8),
    (-5, 9),
    (0, 127),
    (0, -1),
    (129, 7),
    (-1, 0),
    (5, 5),
    (1000, 1),
    (-1000, 2),
)


class StreamCatalog:
    """Identify a stream from a packed output, optionally requiring a second observation."""

    def __init__(self, rigc: Path):
        self.by_output = {}
        for plan in PLANS:
            key, check = execute(plan, (WITNESS, CROSS_CHECK), rigc)
            if key in self.by_output:
                raise VerifierInfraError(f"Ambiguous witness after lowering {plan}")
            self.by_output[key] = (plan, check)

    def identify(self, answer, check=None) -> Plan | None:
        for response, probe in ((answer, WITNESS), (check, CROSS_CHECK)):
            if response is None and probe is CROSS_CHECK:
                continue
            if (
                not isinstance(response, (tuple, list))
                or len(response) > len(probe)
                or any(type(v) is not int or not -(2**63) <= v < 2**63 for v in response)
            ):
                raise ValueError("Expected a packed list of signed 64-bit results")
        match = self.by_output.get(tuple(answer))
        if match is None or (check is not None and tuple(check) != match[1]):
            return None
        return match[0]
