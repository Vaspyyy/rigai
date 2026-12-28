"""Practice beyond desk capacity. Retention and exams are vetoes only."""

from __future__ import annotations

import random
from dataclasses import asdict
from functools import lru_cache

from . import bank_practice as bank
from . import bank_products as products
from . import bank_recall as recall
from . import bank_search as search
from . import bank_teacher as teacher
from . import behavior

PANEL = 64


@lru_cache(maxsize=1)
def repertoire():
    return tuple(e for e in search.vocabulary() if products._interesting(e))


def challenges(seed, role, count, exclude=()):
    """More register pairs than the original exam, with the same four-way split.

    Mix familiar and broader registers. Generate exams without access to the
    notebooks, teacher model, prior answers, or the practice generator's seed.
    """
    if role not in ("gate", "confirm", "audit") or not 1 <= count <= 512:
        raise ValueError("Invalid memory exam")
    seen = set(exclude)
    rng = random.Random(seed)
    ops = tuple(products.ARITHMETIC)
    for _ in range(1000 * count):
        if rng.randrange(2):
            law = products._exam(rng, True)
        else:
            right = rng.choice(repertoire()) if rng.randrange(2) else (rng.choice(ops), "s", "x")
            law = (rng.choice(ops), rng.choice(repertoire()), right)
        key = products.signature(law)
        if int(key, 16) % len(products.ROLES) != products.ROLES.index(role) or key in seen:
            continue
        if key in products._simple() or not products._interesting(law):
            continue
        seen.add(key)
        account = rng.choice(("b", "spread", "i"))
        yield products.Product(
            law,
            account,
            rng.randint(2, 9) if account != "b" or rng.randrange(2) else 0,
            rng.choice(("xor", "add", "mul", "sub")),
            rng.choice((0, 0, 3, 5, 8)),
            rng.choice((None, None, None, 1, -2)),
        )
        count -= 1
        if not count:
            return
    raise RuntimeError("Insufficient independent memory challenges")


def _book(seed, known):
    """Offer remaining two-operation lessons, even after the first curriculum runs out."""
    pending = tuple(e for e in repertoire() if e not in known)
    if not pending:
        return
    rng = random.Random(seed)
    ops = tuple(products.ARITHMETIC)
    seen = set()
    for _ in range(100 * bank.LESSONS):
        left = rng.choice(pending)
        right = rng.choice(known) if rng.randrange(2) else (rng.choice(ops), "s", "x")
        law = (rng.choice(ops), left, right)
        key = products.signature(law)
        if int(key, 16) % len(products.ROLES) != products.ROLES.index("practice"):
            continue
        if key in seen or key in products._simple() or not products._interesting(law):
            continue
        seen.add(key)
        yield products.Product(law)
        if len(seen) == bank.LESSONS:
            break


def _mask(skills):
    return int(recall.encode(skills), 16)


def textbook(model, catalog, known):
    """Use the elected teacher's utility on the union of desk and archive."""
    rng = random.Random(catalog)
    if not model.demand:
        return rng.getrandbits(63)
    start = _mask(known)
    index = teacher._index()

    def forecast(seed):
        mask = start
        for product in _book(seed, known):
            options = index.needs.get(teacher._observe(product.update), ())
            if teacher._covered(options, mask):
                continue
            proposed = mask | _mask((product.update[1],))
            if teacher._covered(options, proposed):
                mask = proposed
            if (mask ^ start).bit_count() >= bank.ADDITIONS:
                break
        return teacher.utility(model, start, mask ^ start)

    return max((rng.getrandbits(63) for _ in range(teacher.BOOKS)), key=forecast)


def arrange(model, known, size=search.CAPACITY):
    """Move the least costly rule off the desk, recomputing after each move.

    Count a customer once even when several alternative pairs work. Removing
    one substitute may make the remaining one essential on the next step.
    """
    remaining = {recall._bits()[expr]: expr for expr in known}
    mask = _mask(known)
    costs = []
    while len(remaining) > size:
        losses = dict.fromkeys(remaining, 0)
        for options, weight in model.demand.items():
            essential = None
            for option in options:
                if option & mask == option:
                    essential = option if essential is None else essential & option
            while essential:
                bit = essential & -essential
                losses[bit] += weight
                essential ^= bit
        # Prefer the existing front section when marginal costs tie.
        removed = min(reversed(remaining), key=losses.get)
        mask ^= removed
        costs.append((remaining.pop(removed), losses[removed]))
    return tuple(remaining.values()), costs


def consolidate(model, known):
    desk, costs = arrange(model, known)
    archive = recall.decode(recall.encode(e for e, _ in costs))
    return recall.Notebook(desk, archive), costs


def attempt(product, notebook, rigc, seed):
    """Grade the same guarded search used for deployment, including dormant rules."""
    result = recall.solve(product.answer, rigc, notebook=notebook)
    plan = result.plan
    score = {
        "status": "abstain",
        "reason": result.reason,
        "questions": result.questions,
        **{
            k: sum(t.get(k, 0) for t in result.attempts)
            for k in ("transitions", "joins", "fits", "partitions")
        },
        "restored": sum(len(t.get("restored", ())) for t in result.attempts),
    }
    if plan:
        private = products.private_probes(seed)
        expected = tuple(product.answer(rows) for rows in private)
        actual = behavior.execute(plan, private, rigc)
        passed = actual == expected == tuple(plan.run(rows) for rows in private)
        score.update(status="correct" if passed else "wrong", plan=plan.key)
    return score


def compare(tasks, policies, rigc, seed, checkpoint):
    pairs = []
    for i, task in enumerate(tasks):
        checkpoint()
        scores = {name: attempt(task, book, rigc, seed + i) for name, book in policies.items()}
        pairs.append(
            {"problem": asdict(task), "signature": products.signature(task.update), "scores": scores}
        )
    return pairs


def practice(before, model, rigc, seed, checkpoint):
    current = before
    trace = []
    acquired = []
    costs = []
    for i, problem in enumerate(_book(seed, before.known)):
        checkpoint()
        original = attempt(problem, current, rigc, seed + i)
        record = {"problem": asdict(problem), "before": original}
        trace.append(record)
        if original["status"] == "correct":
            continue
        lesson = products.Product(problem.update[1])
        answer = bank.attempt(lesson, (), rigc, seed + i + bank.LESSONS, lesson=True)
        record["lesson"] = answer
        if answer["status"] != "correct":
            continue
        skill = answer["plan"][1][-1]
        if skill not in search.vocabulary() or skill in current.known:
            continue
        proposal, moves = consolidate(model, (*before.known, *acquired, skill))
        repaired = attempt(problem, proposal, rigc, seed + i + 2 * bank.LESSONS)
        record["retry"] = repaired
        if repaired["status"] == "correct":
            current, costs = proposal, moves
            acquired.append(skill)
            record["acquired"] = skill
            if len(acquired) == bank.ADDITIONS:
                break
    return current, trace, costs


def experiment(active, model, seed, rigc, draw, checkpoint, tested):
    before = recall.Notebook.load(active)
    after, trace, costs = practice(before, model, rigc, seed, checkpoint)
    report = {
        "practice_seed": seed,
        "parent": active,
        "proposal": after.data,
        "practice": trace,
        "moves": costs,
    }
    summary = {
        "accepted": False,
        "reason": "no new skill",
        "acquired": len(after.known) - len(before.known),
        "invented": len(trace),
        "lessons": sum("lesson" in r for r in trace),
        "displaced": len(set(before.desk) - set(after.desk)),
        "archived": len(after.archive),
    }
    retain = list(active["retain"])
    if before == after:
        return report, summary, retain
    for role, minimum in (("gate", 2), ("confirm", 1)):
        exam = draw()
        tasks = challenges(exam, role, PANEL, tested)
        pairs = compare(tasks, {"before": before, "after": after}, rigc, exam, checkpoint)
        report[role] = {"seed": exam, "pairs": pairs}
        summary[role] = bank.verdict(pairs, minimum)
        if not summary[role]["accepted"]:
            summary["reason"] = f"failed {role}"
            return report, summary, retain
        retain.extend({"signature": p["signature"], "problem": p["problem"]} for p in pairs if bank.wins(p))
    if active["retain"]:
        seed = draw()
        retained = compare(
            (bank._restore(x["problem"]) for x in active["retain"]), {"after": after}, rigc, seed, checkpoint
        )
        report["retention"] = {"seed": seed, "pairs": retained}
        summary["retained"] = bank.totals(retained)["after"]["correct"]
        if summary["retained"] != len(retained):
            summary["reason"] = "lost an earlier win"
            return report, summary, retain
    summary.update(accepted=True, reason="passed both banks and retention")
    return report, summary, retain
