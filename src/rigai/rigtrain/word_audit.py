"""Fresh market comparison and reconstruction of the latest archive promotion."""

import inspect
import json
import secrets
import sys

from . import (
    autonomy,
    bank_recall,
    lex_audit,
    lex_world,
    lexicon,
    tomorrow,
    word_service,
)
from . import bank_products as products
from .verified_library import digest
from .word_memory import Archive


def _version():
    return digest([inspect.getsource(m) for m in (lex_audit, sys.modules[__name__])])


def _evaluate(frozen, rigc, seed):
    state = frozen["state"]
    if frozen["storage"] != _version() or state["version"] != word_service.version(rigc):
        raise ValueError("Different archive or compiler")
    book = word_service._book(state["active"])
    notebook = bank_recall.Notebook.load(state["base"])
    first = Archive.build(book.words[: lexicon.MAX_WORDS])
    recent = Archive.build(book.window(reversed(range(len(book.words))))[0])
    policies = {"frozen": first, "recent": recent, "archive": book}
    seen = set(state["tested"]) | {products.signature(e) for e in book.bodies}
    pairs = []
    # One equal-sized panel for every distinct promoted market and level.
    families = dict.fromkeys(
        (step["world"], step["level"]) for step in [*state["previous"], state["active"]] if step["level"]
    )
    for i, (world, level) in enumerate(families):
        autonomy.idle()
        tasks = lex_world.exam(world, level, seed + i, "audit", 16, seen)
        batch = word_service.compare(tasks, notebook, policies, rigc, seed + 1000 + i * 16, lambda: None)
        seen.update(p["signature"] for p in batch)
        pairs.extend(batch)
    return {
        "freeze": digest(frozen),
        "audit": digest(pairs),
        "seed": seed,
        "words": len(book.words),
        "working_limit": lexicon.MAX_WORDS,
        "max_selected": max(p["scores"]["archive"]["working"] for p in pairs),
        "tasks": len(pairs),
        "scores": lex_audit._summarize(pairs),
    }, pairs


def audit(root, rigc, output):
    autonomy.idle()
    with autonomy._lock(root):
        state = word_service.load(root, rigc)
        generation = state["active"]["generation"]
        receipt = (
            tomorrow.read(root / "rounds" / f"{generation:08d}.gz") if "archive" in state["active"] else None
        )
        frozen = {"storage": _version(), "state": state, "receipt": receipt}
    output.mkdir(parents=True, exist_ok=False)
    tomorrow.save(output / "freeze.gz", frozen)
    report, pairs = _evaluate(frozen, rigc, secrets.randbits(63))
    tomorrow.save(output / "audit.gz", {"pairs": pairs})
    autonomy._atomic(output / "report.json", json.dumps(report, indent=2).encode() + b"\n")
    return report


def replay(rigc, output):
    autonomy.idle()
    frozen = tomorrow.read(output / "freeze.gz")
    report = json.loads((output / "report.json").read_text())
    if (
        report["freeze"] != digest(frozen)
        or frozen["storage"] != _version()
        or frozen["state"]["version"] != word_service.version(rigc)
    ):
        raise ValueError("Different memory freeze")
    receipt = frozen["receipt"]
    if receipt:
        start = receipt["start"]
        seeds = iter(receipt["seeds"])
        candidate = word_service.propose(start, rigc, seeds.__next__, lambda: None)
        word_service.retain(start, candidate, rigc, lambda: None)
        active = frozen["state"]["active"]
        if (
            next(seeds, None) is not None
            or digest(candidate) != digest(receipt["report"])
            or not candidate["summary"]["accepted"]
        ):
            raise ValueError("Different admission")
        # advance appends to tested. Never mutate the frozen receipt.
        before = {
            **start,
            "tested": start["tested"].copy(),
            "cycles": active["generation"] - 1,
            "previous": [],
        }
        word_service.advance(before, candidate)
        if digest(before["active"]) != digest(active):
            raise ValueError("Unmatched promotion")
    result, pairs = _evaluate(frozen, rigc, report["seed"])
    if digest(result) != digest(report) or digest(pairs) != digest(
        tomorrow.read(output / "audit.gz")["pairs"]
    ):
        raise ValueError("Memory replay drift")
    return {"verified": True, "audit": report["audit"], "tasks": len(pairs)}
