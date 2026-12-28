"""Finite two-site Rig repairs. Only the fixture builder sees the missing instructions."""

from __future__ import annotations

import itertools
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

# One canonical spelling per commutative operation. For comparisons gt(b,a)
# has the same semantics as lt(a,b), including unordered IEEE comparisons.
DOMAINS = {
    "arithmetic": ("add", "mul", "max", "sub", "sub~", "div", "div~"),
    "compare": ("lt", "lt~"),
    "test": ("eq", "ne"),
    "select": ("select", "select~"),
}
ACTIONS = tuple(itertools.chain.from_iterable(DOMAINS.values()))
OPCODES = tuple(dict.fromkeys(a.rstrip("~") for a in ACTIONS))
_SITE = re.compile(
    r"(?P<lhs>\s*%\w+: (?P<result>f32|bool|i64) = )"
    r"(?P<op>add|mul|max|sub|div|lt|gt|ne|eq|select)\.(?P<dtype>f32|i64) "
    r"(?P<args>[^\n]+)"
)
_VALUE = re.compile(r"%\w+|-?\d+(?:\.\d+)?:(?:f32|i64)")


@dataclass(frozen=True)
class Site:
    line: int
    lhs: str
    domain: str
    dtype: str
    condition: str
    operands: tuple[str, str]

    @property
    def legal(self):
        return DOMAINS[self.domain]

    def render(self, action=None):
        if action is not None and action not in self.legal:
            raise ValueError(f"{action} outside {self.domain}")
        op = action.rstrip("~") if action else f"?{self.domain}"
        args = self.operands[::-1] if action and action.endswith("~") else self.operands
        return f"{self.lhs}{op}.{self.dtype} {self.condition}{', '.join(args)}"


def parse_site(i, line):
    """Recognize only data operations in the generated CPU curriculum."""
    m = _SITE.fullmatch(line)
    if not m:
        return None
    op, dtype, result = m["op"], m["dtype"], m["result"]
    args = m["args"].split(", ")
    if len(args) != 2 + (op == "select") or not all(_VALUE.fullmatch(x) for x in args):
        return None
    condition = ""
    if op == "select" and result == dtype:
        domain = "select"
        condition = args.pop(0) + ", "
    elif dtype == "f32" and result == "f32" and op in DOMAINS["arithmetic"]:
        domain = "arithmetic"
    elif dtype == "f32" and result == "bool" and op in ("lt", "gt"):
        domain = "compare"
        if op == "gt":
            op = "lt"
            args.reverse()
    elif dtype == "i64" and result == "bool" and op in DOMAINS["test"]:
        domain = "test"
    else:
        return None
    if args[0] == args[1]:
        return None
    ordered = tuple(sorted(args))
    if args[0] != ordered[0] and op + "~" in DOMAINS[domain]:
        op += "~"
    return Site(i, m["lhs"], domain, dtype, condition, ordered), op


@dataclass(frozen=True)
class Puzzle:
    lines: tuple[str, ...]
    holes: tuple[Site, Site]
    contract: str

    def lower(self, path):
        if len(path) != len(self.holes) or None in path:
            raise ValueError("Incomplete program")
        body = list(self.lines)
        for site, action in zip(self.holes, path):
            body[site.line] = site.render(action)
        return "\n".join(body)


def mask(body, contract, rng):
    sites = [i for i, line in enumerate(body.splitlines()) if parse_site(i, line)]
    if len(sites) < 2:
        return None
    return mask_sites(body, contract, rng.sample(sites, 2))


def mask_sites(body, contract, indices):
    """Replace two suspect instructions at zero-based body lines, retaining their operand sets."""
    lines = body.splitlines()
    if len(indices) != 2 or len(set(indices)) != 2 or min(indices) < 0 or max(indices) >= len(lines):
        raise ValueError("Expected two distinct line indices in the function body")
    sites = [parse_site(i, lines[i]) for i in sorted(indices)]
    if not all(sites):
        raise ValueError("Unsupported instruction at a repair site")
    holes, labels = zip(*sites)
    for site in holes:
        lines[site.line] = site.render()
    return Puzzle(tuple(lines), holes, contract), labels


def visible(puzzle):
    return [p for i, line in enumerate(puzzle.lines) if (p := parse_site(i, line))]


def signature(puzzle, site):
    """Back off from SSA producer/consumer shapes to the type signature."""
    producers = {}
    for line in puzzle.lines[: site.line]:
        if m := re.match(r"\s*(%\w+): \w+ = (\S+)", line):
            producers[m[1]] = m[2]
    name = site.lhs.strip().split(":")[0]
    use = next((line for line in puzzle.lines[site.line + 1 :] if name in re.findall(r"%\w+", line)), "")
    consumer = use.split(" = ")[-1].split()
    args = tuple(producers.get(a, "var" if a.startswith("%") else "literal") for a in site.operands)
    return (site.domain, site.dtype, *args, consumer[0] if consumer else "")


class TypedDraft:
    """Rank legal instructions from training counts and analogous visible statements."""

    def __init__(self):
        self.counts = defaultdict(Counter)

    def observe(self, puzzle, labels, *, split):
        if split != "train":
            raise ValueError("Drafts must come from training data")
        for site, action in zip(puzzle.holes, labels, strict=True):
            key = signature(puzzle, site)
            for n in (2, 4, 5):
                self.counts[key[:n]][action] += 1

    def save(self, path):
        path.write_text(json.dumps(sorted(self.counts.items())) + "\n")

    @classmethod
    def load(cls, path):
        obj = cls()
        for key, counts in json.loads(path.read_text()):
            obj.counts[tuple(key)] = Counter(counts)
        return obj

    def repair(self, body, contract, indices, verify, *, budget=49):
        """Return the first accepted body. The caller supplies the task-specific verifier."""
        puzzle, _ = mask_sites(body, contract, indices)
        for path in program_tree(self.rank(puzzle), budget):
            candidate = puzzle.lower(path)
            if verify(candidate):
                return candidate
        return None

    def rank(self, puzzle):
        # A corresponding visible instruction can be a better draft than
        # any training match (e.g. two rows of the same matrix multiply).
        local = [(signature(puzzle, s), a) for s, a in visible(puzzle)]
        result = []
        for site in puzzle.holes:
            key = signature(puzzle, site)
            scores = {a: 0.0 for a in site.legal}
            for n in (2, 4, 5):
                counts = self.counts.get(key[:n], Counter())
                for a in scores:
                    scores[a] += counts[a] / max(1, counts.total())
            for k, action in local:
                if key[:4] == k[:4]:
                    scores[action] += 3
            result.append(scores)
        return result


def program_tree(scores, budget, draft=None):
    """Best-first legal paths, with an optional speculative first leaf inside the cap."""
    if budget < 1:
        raise ValueError("Positive candidate budget required")
    paths = itertools.product(*scores)
    ranked = sorted(paths, key=lambda p: -sum(row[a] for row, a in zip(scores, p)))
    if draft is not None:
        ranked.remove(draft)
        ranked.insert(0, draft)
    return ranked[:budget]
