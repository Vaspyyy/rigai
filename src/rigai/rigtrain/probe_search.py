"""Search over executable diagnostic programs, without test feedback."""

import random
from dataclasses import astuple

from .procedure import Interview, infer


def _random(rng, length):
    bit = str(rng.randrange(2))
    other = "1" if bit == "0" else "0"

    def tail():
        return "".join(rng.choices("01", k=length - 1))

    return Interview(bit + tail(), other + tail(), other + tail(), rng.choice((True, False)))


def _mutate(rng, parent):
    branches = list(astuple(parent)[:3])
    if rng.random() < 0.2:
        return Interview(*branches, not parent.orient)
    # Reverse query order, specialize a continuation or copy a tail.
    if rng.random() < 0.2:
        branches = [s.translate(str.maketrans("01", "10")) for s in branches]
    if rng.random() < 0.25:
        branches[rng.randrange(1, 3)] = rng.choice(branches[1:])
    i = rng.randrange(3)
    s = branches[i]
    j = rng.randrange(1, len(s))
    branches[i] = s[:j] + str(1 - int(s[j])) + s[j + 1 :]
    return Interview(*branches, parent.orient)


def train(tasks, start, seed, count, depth, checkpoint, *, random_search=False):
    """Both competitors evaluate count programs including the same incumbent."""
    length = len(start.first)
    if length < 2 or not 1 <= count <= 2 ** (3 * length - 1):
        raise ValueError("Invalid program search budget")
    rng = random.Random(seed)
    scores = {}
    best = start
    for i in range(count):
        checkpoint()
        if i == 0:
            policy = start
        elif random_search or rng.random() < 0.25:
            policy = _random(rng, len(start.first))
        else:
            policy = _mutate(rng, best)
        while policy in scores:
            policy = _random(rng, len(start.first))
        solved = 0
        for task in tasks:
            p = infer(task.answer, policy, depth=depth)
            if p is not None and task.equivalent(p):
                solved += 1
        scores[policy] = solved
        if solved > scores[best]:
            best = policy
    return best, [(astuple(p), n) for p, n in scores.items()]
