# RigPlan

RigPlan is an opt-in experiment with typed planning, executable hypotheses and adaptive computation. It operates on [RigLoop](RIGLOOP.md) streams. All proposals go through a trusted lowerer and native checks. Existing workers, autonomous practice and sealed evaluations are unchanged.

**Recommendation.** With a trusted teacher and a warm index, start with the symbolic solver and let it ask a third question. If the teacher can only answer twice, neural ranking recovered 30 more requests than a symbolic tie-break. An explicit six-token plan tied the direct neural ranking. There is no evidence here for enabling an extra planning pass on every request.

## What learned

The [training script](../scripts/fit_rigplan.py) ran exclusively on a Colab T4. It merged v5 followed by v52 into Qwen2.5-Coder-1.5B-Instruct, froze the backbone, and cached contextual token states from the middle layer. Three seeds trained independent [decoder heads](../src/rigai/rigtrain/planner.py) for 32 epochs on 3,072 generated programs. Each head took 29–31 seconds to fit after feature extraction. The [archive](../results/rigplan/report.json) records the model, adapter, compiler and head hashes.

Six learned queries attend to the request. The direct read predicts a predicate, a map and up to four passes. Two equally sized refinements consume the same detached states. One gets supervision on six intermediate tokens describing the accepted signs, symmetry of the map and state requirements of each pass. The other learns unlabelled symbols. Both feed their own hard predictions through attention before emitting instructions, even in training. A straight-through estimator carries the gradient. This is a typed intermediate representation. There is no free-form reasoning transcript.

[Training, development and test](../scripts/rigplan_tasks.py) have disjoint predicate/map pairs. Augmentation uses two familiar dialects and a separate training renderer. The daily-pair rewrites are excluded from fitting. The 128 development prompts set a confidence cutoff. Fixed-length fitting uses no evaluation scores. The original 108 test programs remain a regression set. The timing cohort contains **108 additional programs**, each in familiar wording and in one rewrite. These are 216 requests with paired outcomes, from the same bounded grammar. They are neither 216 independent algorithms nor an unseen family test.

On all three seeds, all 108 fresh familiar requests passed first try in each branch. The direct head passed 0, 4 and 1 of the 108 rewrites. The planned head passed 2, 3 and 1. Its full effect sequence was correct on 105–107 familiar prompts and 1–4 rewrites. The model learned this training language very well. It still needs help with a different description of the same task.

## What actually ran

One T4 ran each live arm once per request with seed 17. Timers include tokenization when used, synchronized inference, teacher calls, search, compilation, execution and failed attempts. They exclude loading, warmup and the private audit. The order of requests and arms was shuffled within each experiment. Timing is descriptive. Changes of a few percent need replication. Scores below count correct requests per wall second including failures.

### Without an index

The [solver](../src/rigai/rigtrain/reasoning.py) gives each arm two public examples and ceilings of eight program hypotheses and eight native calls, counting any shortcut or prefix. Retries take independent complete candidates in decreasing neural score order and stop on the first public match. They reuse one prompt encoding. All output passes preserve length. On the fixed probes, the two result lengths uniquely identify all nine predicates. A contradicted prefix can therefore be repaired before trying further candidates. The solver memoizes intermediate vectors, applies the remaining stages in the interpreter and checks finalists with rigc. The interpreted control also computes the initial prefix in the interpreter.

Adaptive execution attempts the direct proposal first when the smallest logit gap reaches the development lower quartile. Low confidence or a failed check triggers the second pass. A successful shortcut skips that neural computation entirely.

| Policy | Correct | Wrong | Abstained | Native calls | Seconds | Correct/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct retries | 117 | 1 | 98 | 931 | 10.21 | 11.46 |
| Unlabelled refinement | 118 | 1 | 97 | 927 | 10.54 | 11.19 |
| Explicit plan | 117 | 1 | 98 | 931 | 10.46 | 11.19 |
| Plan + compiled prefixes | 127 | 1 | 88 | 576 | 9.65 | 13.16 |
| Adaptive + compiled prefixes | 127 | 1 | 88 | 492 | 9.31 | 13.64 |
| Adaptive + interpreted prefixes | 127 | 1 | 88 | 128 | 8.17 | 15.55 |

The final two arms skipped 84 of 216 refinements. The interpreter matched the compiled prefixes and delivered 1.36× the correct requests per second of direct retries. The improvement here comes from checking program behavior and avoiding work. The native final check remains mandatory.

### With the complete behavior index

[Atlas](../src/rigai/rigtrain/atlas.py) enumerates 799,992 syntactic programs once. On each request it retrieves all public matches. An optional third question targets disagreements. Neural variants score only the resulting ties. Selective routing first tests whether the candidates disagree on any of six generated inputs, without consulting the teacher. If they agree it accepts the first native-checked match. Agreement is a heuristic and cost two correct requests in the two-example setting.

| Maximum questions | Tie-break | Neural calls | Correct | Wrong | Warm seconds | Correct/s |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | Symbolic | 0 | 182 | 34 | 1.12 | 163.08 |
| 2 | Direct | 202 | 212 | 4 | 8.59 | 24.69 |
| 2 | Plan | 202 | 212 | 4 | 8.77 | 24.18 |
| 2 | Selective plan | 74 | 210 | 6 | 4.12 | 50.99 |
| 3 | Symbolic | 0 | 214 | 2 | 5.15 | 41.55 |
| 3 | Direct | 182 | 215 | 1 | 11.20 | 19.20 |
| 3 | Plan | 182 | 215 | 1 | 12.09 | 17.78 |
| 3 | Selective plan | 10 | 213 | 3 | 5.50 | 38.75 |

All indexed arms submitted 216 candidates and made one native call per request. Third questions were needed on 202 requests. Add 4.68 seconds to build the shared index in the symbolic and planned run, or 5.54 in the direct and selective follow-up. A single cold request pays that cost in full. The indexed runs allow substantially more search than the eight-hypothesis experiment. They followed the initial run and reused its cohort. A one-request gap here is weak evidence.

## Audit and replay

[The audit](../scripts/bench_rigplan.py) checks stored hashes and budgets, regenerates public probes and runs 1,443 distinct programs natively against packed-buffer guards, the two public probes and 61 private inputs, including zero length, long arrays and signed boundaries. It rechecks third answers independently. Different programs that still match get 165 further stress inputs and a bounded search for counterexamples. Any new mismatch must reproduce natively. This is finite evidence, with no equivalence guarantee.

One apparent simplification dropped a running minimum after negating a running maximum. Negating the lowest signed integer wraps back to itself. An earlier input caught the resulting error, while a later suite of 61 inputs missed it. The original [counterexample](../results/rigplan/report.json) is now a regression test. The two wordings of that case explain both errors in the three-question symbolic arm.

With the recorded rigc build, the audit needs only Python and the checked-in archives. The timed submissions were generated individually. Batched scores support rechecking first choices and calibration. Small numerical differences between batch sizes are possible. Replay audits the recorded submissions and does not recreate wall times.

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts"
python3 scripts/bench_rigplan.py --out /tmp/rigplan.json
cmp /tmp/rigplan.json results/rigplan/report.json
python3 -m pytest -q tests/test_rigplan.py
```

To regenerate on Colab, stage the same weights, compiler and source tree. The recorded environment used torch 2.14.1+cu130, transformers 5.24.1 and PEFT 0.22.0.

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts" OMP_NUM_THREADS=2
model=(--base /content/model --adapters /content/v5 /content/v52)
python scripts/fit_rigplan.py "${model[@]}" --out /content/trained
bench=(python scripts/run_rigplan.py "${model[@]}" --trained /content/trained --rigc /content/rigc)
"${bench[@]}" --out /content/trained/live.json.gz
"${bench[@]}" --indexed --out /content/trained/indexed.json.gz
"${bench[@]}" --routed --out /content/trained/routed.json.gz
python scripts/bench_rigplan.py --archive /content/trained --rigc /content/rigc --out /content/trained/report.json
```

[The CLI](../scripts/rig_plan.py) writes each input array to stderr and reads a JSON array of packed signed i64 results from stdin. It emits only a native-checked candidate on stdout. A trusted reference must supply the answers. Use an independent verifier before relying on the result.

```bash
python scripts/rig_plan.py > /tmp/stream.rig
# On Colab with the same model array as above
python scripts/rig_plan.py "${model[@]}" --head /content/trained/17.pt \
  --scores /content/trained/scores.json.gz --rigc /content/rigc --mode compile \
  --prompt 'From aligned (x,y) use every row. Map to x + y. Pipeline: inclusive prefix total.' > /tmp/proposal.rig
```

The default symbolic mode asks up to three questions. Use `--no-challenge` to cap it at two. Neural modes `direct`, `guided` and `select` use the index and default to two questions, with an optional `--challenge`. Modes `retries`, `compile` and `simulate` use the bounded search. Long-running callers can reuse the index and loaded model via `resolve` or `solve`.
