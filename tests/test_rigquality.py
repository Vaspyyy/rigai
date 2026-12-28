"""RigQuality can be audited without any local training or model downloads."""

import functools
import hashlib
import itertools
import json
import operator
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from rigai.compiler import default_rigc_bin
from rigai.kernel_curriculum_v71 import run_v71_candidate
from rigai.kernel_v71_core import Driver, pk_f32, pk_i64
from rigai.rigtrain.behavior import (
    CROSS_CHECK,
    GATES,
    PLANS,
    SCANS,
    VALUES,
    WITNESS,
    BehaviorIndex,
    Plan,
    StreamCatalog,
    execute,
    probe_pool,
)
from rigai.rigtrain.scan_lowering import lower

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    from bench_rigquality import CHALLENGE, identify_programs, prior
    from rigquality_cases import (
        audit_inputs,
        contract,
        prompts,
        reference,
        split,
        train_targets,
    )
    from rigquality_transfer import LAYOUTS, controls, evaluate_transfer, validation
    from score_rigquality import fingerprint, requests
finally:
    sys.path.pop(0)


@pytest.fixture(scope="module")
def rigc():
    path = default_rigc_bin()
    if not path.is_file():
        pytest.skip("Set RIGC_BIN for native verification")
    return path


def test_composition_split_and_contracts():
    assert Counter(map(split, PLANS)) == {"train": 216, "dev": 108, "test": 108}
    assert len({(p.gate, p.value, split(p)) for p in PLANS}) == len(GATES) * len(VALUES)
    text = prompts()
    assert len(set(functools.reduce(operator.iadd, text.values(), []))) == sum(map(len, text.values()))
    for i, ((g, v, s), request) in enumerate(zip(train_targets(), text["train"], strict=True)):
        p = Plan(GATES[g], VALUES[v], SCANS[s])
        assert split(p) == "train" and contract(p, i % 2) == request
    assert not set(audit_inputs(43039)).intersection((*probe_pool(), WITNESS, CROSS_CHECK, CHALLENGE))
    # The first sixteen tests formerly let two different running maxima tie.
    suite = audit_inputs(43167)
    assert len(suite) > 16
    assert len({tuple(reference(p, r) for r in suite) for p in PLANS}) == len(PLANS)


def test_duplicate_probes_are_resampled():
    assert len(set(probe_pool(seed=101))) == 64
    with pytest.raises(ValueError):
        probe_pool(count=1_000_000)


def test_decode_is_bounded_and_abstains():
    probes = probe_pool(count=6)
    columns = [tuple(reference(p, r) for p in PLANS) for r in probes]
    index = BehaviorIndex(probes, columns)
    calls = []

    def inconsistent(r):
        calls.append(r)
        return (900000,)

    stream = index.decode([1] * len(PLANS), inconsistent, budget=3)
    assert next(stream).survivors == len(PLANS)
    assert calls == []
    assert all(d.plan is None and d.survivors == 0 for d in stream)
    assert len(calls) == 1
    # Uniform posterior must select a minimum-collision partition.
    cost = [sum(n * n for n in Counter(c).values()) for c in columns]
    assert cost[probes.index(calls[0])] == min(cost)
    for invalid in ([], [0] * 432, [-1] * 432, [float("inf")] * 432):
        with pytest.raises(ValueError):
            list(index.decode(invalid, inconsistent, budget=1))
    with pytest.raises(ValueError):
        list(index.decode([1] * 432, inconsistent, budget=7))


def test_active_zero_weight_recovery_and_reproducibility():
    probes = probe_pool()
    index = BehaviorIndex(probes, [tuple(reference(p, r) for p in PLANS) for r in probes])
    weights = [1] + [0] * (len(PLANS) - 1)
    target = Plan("b.gt", "sub", "sum")

    def run():
        return list(index.decode(weights, lambda r: reference(target, r), budget=5, seed=101))

    path = run()
    assert path == run()
    assert path[0].plan == PLANS[0] and path[-1].plan == target
    assert path[-1].survivors == 1 and len(set(path[-1].questions)) == 5
    assert all(a.survivors >= b.survivors for a, b in itertools.pairwise(path))
    assert len(prior([0] * 23)) == len(PLANS)


def test_native_catalog_and_collisions(rigc):
    catalog = StreamCatalog(rigc)
    assert identify_programs(catalog) == {
        "all": {"one_match": 432, "two_match": 432},
        "outside": {"one_abstain": 8, "two_abstain": 8},
        "collisions": {"one_wrong": 2, "two_abstain": 2},
    }
    for bad in ([False], [1 << 63], ["100"], [0] * 10, None):
        with pytest.raises(ValueError):
            catalog.identify(bad)
    assert catalog.identify([38, 38, 86, 41]) == Plan("a.gt", "a", "copy")
    assert catalog.identify([38, 38, 86, 41], []) is None


def test_validated_symbols_only():
    with pytest.raises(ValueError):
        Plan("all", "call main", "sum")
    with pytest.raises(ValueError):
        PLANS[0].source(("n", "dst"))
    for name in ("%x\nret", "%rq_a", "%n"):
        with pytest.raises(ValueError):
            lower(("scalar", "f32"), ((name, "ptr"), ("%n", "i64")), "f32", 1)
    with pytest.raises(ValueError):
        lower(("pair", "i64"), (("%x", "ptr"), ("%n", "i64")), "f32", 0)


def test_extra_native_unseen_inputs(rigc):
    probes = audit_inputs(seed=884311)
    for i, plan in enumerate(PLANS):
        names = (("a", "b"), ("x", "y"), ("left", "right"))[i % 3]
        assert execute(plan, probes, rigc, names=names) == tuple(reference(plan, r) for r in probes)


def test_pinned_artifacts_and_transfer(rigc):
    root = ROOT / "results/rigquality"
    report = json.loads((root / "report.json").read_text())
    for name, digest in report["artifact_sha256"].items():
        assert hashlib.sha256((root / f"{name}.json").read_bytes()).hexdigest() == digest
    data = json.loads((root / "choices.json").read_text())
    extra = json.loads((root / "controls.json").read_text())
    assert fingerprint(requests()) == data["sha256"]
    assert fingerprint(requests(controls_only=True)) == extra["sha256"]
    assert Counter(kind for kind, _, _ in controls()) == {k: 4 for k, _ in LAYOUTS}
    assert evaluate_transfer(data, extra, rigc) == report["transfer"]


@pytest.mark.parametrize("option", range(4))
def test_every_alternative_has_the_advertised_behavior(rigc, option):
    # Independent from the old verifier. Exercise the distractors as positive cases too.
    xs = [-7, 3, 7, 0, 7, -4, -7]
    flags = [2, 0, 255, 1, 1, 0, 3]
    for spec, layout in zip(validation(), LAYOUTS, strict=True):
        kind, ty = layout
        mode = "f32" if ty == "f32" and kind != "pair" else "i64"
        d = Driver(spec.prob_id, spec.fn_name, mode=mode)
        pack = pk_f32 if ty == "f32" else pk_i64
        n = f"{len(xs)}:i64"
        if kind == "pair":
            dst = d.buf(pk_i64([-1, -1]))
            d.call_emit([dst, d.ro(pack(xs)), n], "i64", 2)
            d.dump(dst, "i64", [[0, 6], [2, 4], [6, 0], [4, 2]][option])
        elif kind == "scalar":
            d.call_emit([d.ro(pack(xs)), n], "f32", [7, 7, 0, -7][option])
        else:
            out = {
                "threshold": [[-7, -4, -7], [3, 7, 0, 7], [-7, 0, -4, -7], [3, 7, 7]],
                "mask": [[3, -4], [0, 2, 3, 4, 6], [-7, 7, 0, 7, -7], [1, 5]],
                "index": [[0, 2, 3, 4, 6], [1, 5], [3, 4], [0, 2, 6]],
                "inplace": [[3, 7, 7], [-7, -4, -7], [-7, 3, 7, 7, -4, -7], [0]],
            }[kind][option]
            initial = xs if kind == "inplace" else [-111] * len(xs)
            dst = d.buf(pack(initial))
            args = {
                "inplace": [dst, n],
                "index": [dst, d.ro(bytes(flags)), n],
                "threshold": [dst, d.ro(pack(xs)), n, "0.0:f32"],
                "mask": [dst, d.ro(pack(xs)), d.ro(bytes(flags)), n],
            }[kind]
            d.call_emit(args, "i64", len(out))
            d.dump(dst, ty, out + [0 if kind == "inplace" else -111] * (len(xs) - len(out)))
        check = replace(
            spec, oracle_driver=d.render(), oracle_mode=mode + "_vec", expected_values=tuple(d.expected)
        )
        passed, why = run_v71_candidate(check, lower(layout, spec.params, spec.ret, option), rigc_bin=rigc)
        assert passed, (layout, option, why)


def test_replay_public_proposal_api(monkeypatch):
    from rigai.rigtrain import intent

    rows = json.loads((ROOT / "results/rigquality/choices.json").read_text())["rig"]
    spec = validation()[0]

    def recorded(_model, _tok, questions, *, rotations):
        group = "transfer" if len(questions) == 1 else "shift"
        assert questions == requests()[group][: len(questions)]
        return [r[:rotations] for r in rows[group][: len(questions)]]

    monkeypatch.setattr(intent, "score_questions", recorded)
    proposal = intent.propose_scan(
        None, None, spec.contract, layout=LAYOUTS[0], params=spec.params, ret=spec.ret
    )
    assert proposal == lower(LAYOUTS[0], spec.params, spec.ret, 1)
    p = intent.propose_stream(None, None, prompts()["shift"][0])
    assert p in PLANS
