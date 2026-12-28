"""Append-only language with a compact shared DAG and a transient search window."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from functools import lru_cache

from . import bank_recall, lex_search, lexicon, state_ir
from .discovery_library import _tree
from .packed_search import WORD
from .relational import OPS

ROOTS = tuple(OPS)


def _varint(n):
    while n >= 128:
        yield (n & 127) | 128
        n >>= 7
    yield n


def _numbers(raw):
    n = shift = 0
    for b in raw:
        n |= (b & 127) << shift
        if b & 128:
            shift += 7
            if shift > len(raw).bit_length() + 14:
                raise ValueError("Invalid archive index")
        else:
            yield n
            n = shift = 0
    if shift:
        raise ValueError("Truncated archive index")


def _encode(words, votes):
    data = bytearray()
    for (op, a, b), weight in zip(words, votes, strict=True):
        tag = ROOTS.index(op) if type(op) is str else len(ROOTS) + op
        if type(weight) is not int or weight < 1:
            raise ValueError("Invalid practice support")
        data.extend(_varint(tag))
        data.extend(_varint(lexicon.BINDINGS.index((a, b))))
        data.extend(_varint(weight))
    return base64.b64encode(data).decode("ascii")


@dataclass(frozen=True)
class Archive:
    words: tuple
    bodies: tuple
    votes: tuple

    @classmethod
    def build(cls, raw, votes=None):
        words = tuple(_tree(w) for w in raw)
        bodies = []
        seen = set(lexicon.BASIC)
        for word in words:
            body = lexicon._expand(word, bodies)
            key = lexicon.column(body)
            if key in seen:
                raise ValueError("Duplicate or basic calculation")
            seen.add(key)
            bodies.append(body)
        weights = (1,) * len(words) if votes is None else tuple(votes)
        _encode(words, weights)
        return cls(words, tuple(bodies), weights)

    @property
    def encoded(self):
        return _encode(self.words, self.votes)

    @classmethod
    def unpack(cls, text):
        if type(text) is not str:
            raise ValueError("Invalid language archive")
        numbers = iter(_numbers(base64.b64decode(text, validate=True)))
        words = []
        votes = []
        for tag, arg, support in zip(numbers, numbers, numbers, strict=True):
            if arg >= len(lexicon.BINDINGS):
                raise ValueError("Invalid argument pair")
            op = ROOTS[tag] if tag < len(ROOTS) else tag - len(ROOTS)
            words.append((op, *lexicon.BINDINGS[arg]))
            votes.append(support)
        archive = cls.build(words, votes)
        if archive.encoded != text:
            raise ValueError("Noncanonical language archive")
        return archive

    def window(self, priority, space=lexicon.MAX_WORDS):
        """Keep dependencies of selected words and renumber every call locally."""
        ids = {}
        local = []
        for index in priority:
            path = []
            while index not in ids:
                path.append(index)
                parent = self.words[index][0]
                if type(parent) is str:
                    break
                index = parent
            if len(ids) + len(path) > space:
                continue
            for i in reversed(path):
                op, a, b = self.words[i]
                ids[i] = len(ids)
                local.append((ids[op] if type(op) is int else op, a, b))
            if len(ids) == space:
                break
        return tuple(local), tuple(ids)

    def ranking(self, facts):
        """Estimate support using only the supplied observations and practice counts."""
        score = {}
        for group in facts:
            if not group:
                continue
            # One informative pair suffices for a necessary test. A second
            # reduces ambiguities such as zero products and signed bounds.
            chosen = sorted(group, key=lambda row: abs(row[2]), reverse=True)
            s, x, y = chosen[0]
            candidates = [
                (start + i, j)
                for start in range(0, len(self.bodies), lexicon.MAX_WORDS)
                for i, j in _lookup(self.bodies[start : start + lexicon.MAX_WORDS], s, x).get(y & WORD, ())
            ]
            if not candidates:
                continue
            # Ambiguous products can match hundreds of bindings. A vote
            # requires a single binding that explains the complete group.
            for n, (u, v, target) in enumerate(chosen[1:], 1):
                if len(candidates) <= 4:

                    def fits(i, j, tail=chosen[n:]):
                        expr = lexicon.apply(self.bodies[i], *lexicon.BINDINGS[j])
                        return all(state_ir.evaluate(expr, {"s": a, "x": b}) == z for a, b, z in tail)

                    candidates = [(i, j) for i, j in candidates if fits(i, j)]
                    break
                inputs = lexicon._columns(u, v)
                trials = {}
                surviving = []
                for i, j in candidates:
                    if i not in trials:
                        trials[i] = lexicon.CALLS.unpack(
                            lexicon.packed(self.bodies[i], lexicon.CALLS, *inputs)
                        )
                    if trials[i][j] == (target & WORD):
                        surviving.append((i, j))
                candidates = surviving
                if not candidates:
                    break
            for i in {i for i, _ in candidates}:
                score[i] = score.get(i, 0) + len(group)
        return sorted(score, key=lambda i: (-score[i], -self.votes[i], i))

    def study(self, tasks, rigc, checkpoint, limit):
        # Search for parents by undoing the possible final adjustments
        # on two examples, then hand the regular inducer a closed subgraph.
        def contexts():
            for task in tasks:
                values = task.answer(lexicon.ROWS)[1::2]
                for term in ("s", "x", *lexicon.TERMS):
                    t = lexicon.column(term)
                    target = lexicon.LANES.pack(values)
                    for result in (lexicon.LANES.sub(target, t), lexicon.LANES.add(target, t), target ^ t):
                        ys = lexicon.LANES.unpack(result)
                        yield [(*lexicon.GRID[k], ys[k]) for k in (14, 71)]

        # Include recent words for less discriminating examples.
        priority = self.ranking(contexts())
        local, ids = self.window([*priority, *reversed(range(len(self.words)))], lexicon.MAX_WORDS - limit)
        _, proofs = lexicon.invent([p.answer for p in tasks], local, rigc, checkpoint, limit=limit)
        words = list(self.words)
        votes = list(self.votes)
        seen = {lexicon.column(e) for e in self.bodies}
        learned = []
        for proof in proofs:
            op, a, b = proof["definition"]
            word = (ids[op] if type(op) is int else op, a, b)
            signature = lexicon.column(lexicon._expand(word, self.bodies))
            if signature in seen:
                continue
            seen.add(signature)
            if type(word[0]) is int:
                votes[word[0]] += 1
            words.append(word)
            votes.append(len(proof["solutions"]))
            learned.append({**proof, "definition": word})
        return Archive.build(words, votes), learned


@lru_cache(maxsize=32)
def _lookup(bodies, s, x):
    """Reusable inverted index for repeated public input pairs. Never stores answers."""
    result = {}
    inputs = lexicon._columns(s, x)
    for i, body in enumerate(bodies):
        values = lexicon.CALLS.unpack(lexicon.packed(body, lexicon.CALLS, *inputs))
        for j, y in enumerate(values):
            result.setdefault(y, []).append((i, j))
    return result


def extend(ask, rigc, prefix, archive, question_budget=64):
    base, seen = prefix
    if base.reason != "no join" or base.plan or not archive.words:
        return base
    singles = {rows[0]: ys[0] for rows, ys in seen.items() if len(rows) == 1}
    streams = [(rows, ys) for rows, ys in seen.items() if len(rows) > 1]
    priority = archive.ranking(bank_recall._partitions(singles, streams))
    local, ids = archive.window(priority)
    result = lex_search.extend(ask, rigc, prefix, local, question_budget)
    if result is not base:
        stats = result.attempts[-1]
        stats.update(archive=len(archive.words), working=len(ids))
        if "call" in stats:
            index, a, b = stats["call"]
            stats["call"] = (ids[index], a, b)
    return result
