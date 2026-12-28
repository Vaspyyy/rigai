"""Fresh hidden register machines. The interviewer only sees answer(rows)."""

import random
from dataclasses import dataclass

from . import behavior
from .verified_library import digest


@dataclass(frozen=True)
class Case:
    family: str
    graph: tuple
    seed: int

    def answer(self, rows):
        # Independent arithmetic and state traversal for the regulator.
        l, r = 3, 7
        state = 0
        outputs = []
        for event, x in rows:
            op, state = self.graph[state][0 if event < 0 else 1]
            if op == 0:
                value = l + x
            elif op == 1:
                value = l - x
            elif op == 2:
                value = r + x
            elif op == 3:
                value = r - x
            elif op == 4:
                value = x - r
            else:
                value = x - l
            value = (value + 2**63) % 2**64 - 2**63
            if op in (0, 1, 4):
                l = value
            else:
                r = value
            outputs.append(value)
        return tuple(outputs)

    def equivalent(self, program):
        # Bisimulation over *all* sign histories. Requiring identical actions
        # on every reachable pair implies identical register updates by induction.
        queue = [(0, 0)]
        seen = set()
        while queue:
            pair = queue.pop()
            if pair in seen:
                continue
            seen.add(pair)
            left, right = pair
            for (op, a), (other, b) in zip(self.graph[left], program.edges[right], strict=True):
                if op != other:
                    return False
                queue.append((a, b))
        return True

    def native(self, program, rigc):
        rng = random.Random(self.seed ^ 0xDA59)
        extremes = (-(1 << 63), -1, 0, 1, (1 << 63) - 1)
        probes = (
            (),
            tuple((a, b) for a in extremes for b in extremes),
            tuple((rng.choice(extremes), rng.randrange(-(2**63), 2**63)) for _ in range(129)),
        )
        return behavior.execute(program, probes, rigc) == tuple(self.answer(p) for p in probes)


def generate(seed, family, depth):
    """Sample a rooted graph with access sequences no longer than depth-1."""
    if family == "mirrored":
        original = generate(seed, "delayed", depth)
        return Case(family, tuple((b, a) for a, b in original.graph), seed)
    rng = random.Random(seed)
    n = rng.randint(2 ** (depth - 1), 2**depth - 1)
    targets = [[None, None] for _ in range(n)]
    # Select a frontier edge at random. Every new vertex has a short
    # access sequence, but its label, address and routing are hidden.
    frontier = [(0, 0, 1), (0, 1, 1)]
    for node in range(1, n):
        i, b, d = frontier.pop(rng.randrange(len(frontier)))
        targets[i][b] = node
        if d < depth - 1:
            frontier.extend([(node, 0, d + 1), (node, 1, d + 1)])
    actions = rng.sample(range(6), rng.randint(2, 4))
    graph = []
    for i, pair in enumerate(targets):
        edges = []
        for b, t in enumerate(pair):
            if family == "mixed":
                op = rng.choice(actions)
            elif family == "switching":
                # A different event is informative in different internal states.
                op = actions[0] if b == i % 2 else rng.choice(actions[1:])
            elif family == "delayed":
                # Ordinary debits reset the ledger. Credits often reveal
                # dormant states, but may also take an unrelated route.
                op = actions[0] if not b or rng.random() < 0.72 else rng.choice(actions[1:])
            else:
                raise ValueError("Unknown procedural market")
            if t is None:
                t = 0 if family == "delayed" and not b else rng.randrange(n)
            edges.append((op, t))
        graph.append(tuple(edges))
    return Case(family, tuple(graph), seed)


def panel(seed, size, depth, role):
    # Permanent graph split across ALL rounds, also for the reflected family.
    roles = ("practice", "gate", "exam", "transfer", "switching")
    split = roles.index(role)
    excluded = set()
    rng = random.Random(seed)
    tasks = []
    while len(tasks) < size:
        family = {"transfer": "mirrored", "switching": "switching"}.get(
            role, ("mixed", "delayed")[len(tasks) % 2]
        )
        task = generate(rng.getrandbits(63), family, depth)
        key = digest(task.graph)
        if int(key, 16) % len(roles) == split and key not in excluded:
            excluded.add(key)
            tasks.append(task)
    return tasks
