"""Evaluate and join whole i64 observation vectors using Python integers."""

from __future__ import annotations

import itertools
from struct import Struct

WORD = 2**64 - 1
STRIDE = 72


class Lanes:
    """One unsigned 64-bit residue and a guard byte per observation.

    The guard absorbs carries and prevents borrowing from adjacent examples.
    Multiplication is lane-local, with explicit truncation after every product.
    """

    def __init__(self, width):
        ones = sum(1 << (STRIDE * i) for i in range(width))
        self.mask = ones * WORD
        self.sign = ones << 63
        self.guard = ones << 64
        self.layout = Struct("<" + "Qx" * width)
        self.ops = {
            "sub": self.sub,
            "add": self.add,
            "min": self.minimum,
            "max": self.maximum,
            "mul": self.mul,
            "xor": int.__xor__,
        }

    def pack(self, seq):
        return int.from_bytes(self.layout.pack(*(x & WORD for x in seq)), "little")

    def unpack(self, x):
        return self.layout.unpack(x.to_bytes(self.layout.size, "little"))

    def add(self, x, y):
        return (x + y) & self.mask

    def sub(self, x, y):
        return ((x | self.guard) - y) & self.mask

    def mul(self, x, y):
        return self.pack(a * b for a, b in zip(self.unpack(x), self.unpack(y)))

    def ge(self, x, y):
        # Flip each sign bit so unsigned order matches signed order.
        return (((x ^ self.sign) | self.guard) - (y ^ self.sign)) & self.guard

    def maximum(self, x, y):
        take_x = (self.ge(x, y) >> 64) * WORD
        return y ^ ((x ^ y) & take_x)

    def minimum(self, x, y):
        take_x = (self.ge(y, x) >> 64) * WORD
        return y ^ ((x ^ y) & take_x)

    def join(self, pool, target):
        """Close a binary root. These tests are exact on the entire sample."""
        bounds = {"min": {}, "max": {}}
        for v, expr in pool.items():
            for op, other, reverse in (
                ("add", self.sub(target, v), False),
                ("sub", self.add(target, v), False),
                ("sub", self.sub(v, target), True),
                ("xor", target ^ v, False),
            ):
                if other in pool:
                    return (op, expr, pool[other]) if reverse else (op, pool[other], expr)
            ge = self.ge(v, target)
            le = self.ge(target, v)
            # If one side bounds the target, the other must attain every
            # coordinate where this side did not. Equal coverage is equivalent.
            if ge == self.guard and le:
                bounds["min"].setdefault(le, expr)
            if le == self.guard and ge:
                bounds["max"].setdefault(ge, expr)
        for op, coverage in bounds.items():
            for hits, x in coverage.items():
                for other, y in coverage.items():
                    if hits | other == self.guard:
                        return op, x, y
        # Bucket products using one informative coordinate. A match still
        # requires agreement on every lane, including i64 overflow.
        coords = self.unpack(target)
        idx = max(range(len(coords)), key=coords.__getitem__)
        shift = STRIDE * idx
        want = (target >> shift) & WORD
        buckets = {}
        for value in pool:
            buckets.setdefault((value >> shift) & WORD, []).append(value)
        for left, x in itertools.islice(pool.items(), 48):
            a = (left >> shift) & WORD
            for b, values in buckets.items():
                if a * b & WORD == want:
                    for right in values:
                        if self.mul(left, right) == target:
                            return "mul", x, pool[right]
        return None
