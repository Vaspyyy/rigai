"""Generate new, executable training contrasts without exposing audit tasks."""

from __future__ import annotations

import random
from dataclasses import dataclass

from rigloop_tasks import Task

from rigai.rigtrain.induction import VOCABS, Failure, counterexample, rank
from rigai.rigtrain.pipeline import Pipeline
from rigai.rigtrain.verified_library import checks


@dataclass(frozen=True)
class Lesson:
    task: Task
    guess: Pipeline | None = None
    failure: Failure | None = None
    discovered: Pipeline | None = None
    search: tuple = ()

    @property
    def positive(self):
        return self.discovered or self.task.plan


def mistake(task, scores):
    if task.split != "train":
        raise ValueError("The curriculum cannot query a held-out task")
    guess = next(rank(scores, limit=1))
    if guess == task.plan:
        return Lesson(task, guess)
    return Lesson(task, guess, counterexample(guess, task.answer, limit=32))


def sibling(lesson, rng, seen, directed):
    """Change one operator. Prefer the actual confusion and require a behavioral contrast."""
    task = lesson.task
    parent = task.plan
    if task.split != "train":
        raise ValueError("No mutation of evaluation tasks")
    atoms = (parent.gate, parent.value, *parent.steps)
    edits = [(i, op) for i, x in enumerate(atoms) for op in VOCABS[i] if op not in (x, "end")]
    rng.shuffle(edits)
    bad = lesson.failure if directed else None
    if bad:
        wrong = (lesson.guess.gate, lesson.guess.value, *lesson.guess.steps)
        edits.sort(key=lambda t: not (t[0] < len(wrong) and wrong[t[0]] == t[1]))
    for i, op in edits:
        gate, value, *steps = atoms[:i] + (op,) + atoms[i + 1 :]
        p = Pipeline(gate, value, tuple(steps))
        if p in seen or Task(p, task.style).split != "train":
            continue
        alternate = Task(p, task.style)
        if bad:
            if alternate.answer(bad.probe) == bad.expected:
                continue
        elif all(task.answer(r) == alternate.answer(r) for r in checks(780)[:7]):
            continue
        return alternate
    return None


def expand(tasks, logits, seen, *, directed, seed, pairs, prioritize=True):
    """One new batch, matched by depth and number of pairs across arms."""
    if len({len(t.plan.steps) for t in tasks}) != 1:
        raise ValueError("Use a single depth per expansion")
    rng = random.Random(seed)
    used = set(seen)
    lessons = [mistake(t, s) for t, s in zip(tasks, logits, strict=True)]
    rng.shuffle(lessons)
    if directed and prioritize:
        # Prefer failures near the decision boundary.
        def priority(item):
            p, g = item.task.plan, item.guess
            distance = sum(a != b for a, b in zip(p.steps, g.steps)) + abs(len(p.steps) - len(g.steps))
            return (item.failure is None, (p.gate != g.gate) + (p.value != g.value), distance)

        lessons.sort(key=priority)
    result = []
    for item in lessons:
        if item.task.plan in used:
            continue
        twin = sibling(item, rng, used, directed)
        if twin is None:
            continue
        used.update((item.task.plan, twin.plan))
        result.append((item, twin))
        if len(result) == pairs:
            return result
    raise RuntimeError("Too few distinct training contrasts")


def recover(lesson, cycle):
    """Solve a generated request from observations. Only the teacher can see its source."""
    from rigai.rigtrain.pipeline import ROOTS
    from rigai.rigtrain.verified_library import discover

    if lesson.task.split != "train":
        raise ValueError("Recovery is restricted to training tasks")
    allowed = {r for r in ROOTS if Task(Pipeline(*r), 0).split == "train"}
    p, trace = discover(lesson.task.answer, cycle=cycle, allowed=allowed, known=lesson.failure)
    if p is None:
        raise RuntimeError("No matching training solution within the recovery budget")
    return Lesson(lesson.task, lesson.guess, lesson.failure, p, trace)
