# Rig discovery

RigLoop can now investigate a stream function without a human proposing the next algorithm. Supply a trusted executable specification. The solver chooses inputs, infers a program, tries to disprove it, and compiles the result to Rig. A training run can also save parts of that program for different tasks.

This is an opt-in CPU experiment. It changes no model weights, production worker or sealed benchmark. The contract still takes aligned pairs of signed i64 inputs, writes a packed prefix, leaves the tail intact and returns its length. Arithmetic wraps. A finite audit cannot prove equivalence to a black box.

## Autonomous practice

[The optional local practice service](RIG_AUTONOMY.md) learns reusable state updates between requests. When an accepted bank is available, discovery uses it automatically. Add `--no-practice` to bypass it. The measurements below predate the service and the extra wide-integer stress probes.

## Run it

Set `RIGC_BIN` to an executable compiler. From the project root, this example teaches a pairwise cost, then asks for the cost restricted to earlier rows. Only the trusted reference implementations below run as Python. The solver sees their answers.

```bash
demo=$(mktemp -d)
export PYTHONPATH="$PWD/src:$PWD/scripts:$demo"
cat > "$demo/teachers.py" <<'PY'
def signed(x):
    return (x + 2**63) % 2**64 - 2**63

def area(rows):
    return tuple(signed(sum(a*y-b*x for x,y in rows)) for a,b in rows)

def earlier(rows):
    return tuple(signed(sum(a*y-b*x for x,y in rows[:i])) for i,(a,b) in enumerate(rows))
PY
python scripts/rig_stream.py --discover teachers:area --learn --archive "$demo/bank.json" > "$demo/area.rig"
python scripts/rig_stream.py --discover teachers:earlier --archive "$demo/bank.json" > "$demo/earlier.rig"
```

The [CLI](../scripts/rig_stream.py) imports the requested module in the current Python process. Use only deterministic code you trust. Diagnostics and the search trace go to stderr. On a match, stdout contains a complete Rig module. Exit status 1 means no code was emitted. The previous catalog, composition and interview modes remain available.

For a stream of tasks, reuse the [Discoverer](../src/rigai/rigtrain/discovery_library.py) in memory. Call `engine.learn(teacher, split="train")` on authorized training tasks and `engine.solve(teacher)` on everything else. Save the archive with `engine.save(path)`. Loading it checks its checksum, compiler digest and a fresh native replay of each stored expression tree. A checksum detects accidental changes. The archive still needs a trusted origin.

## What it can invent

* **State updates.** With one result per input, the previous result is a sample of the loop state. Search arithmetic, extrema and XOR over input values, previous values, position, length and inferred literals. Merge equal observation vectors. Split the default 12,000 binary expansions between broad expressions and deeper expressions over the current inputs and previous output. Join two subtrees by inverse operations, matching coverage of extrema or testing products. Re-run every candidate from zero without feeding it known outputs.
* **Pair rules.** For rows j and i, compare their indices, left values and right values. Each comparison has three outcomes. Nineteen of the 27 combinations are realizable, giving 524,288 possible predicates. To recover a sum or XOR, group contributions by comparison outcome. Meet the two halves of the unknown truth table in the middle. To infer a filter, align input and output in both directions and solve constraints on which neighbors may exist. Alignment is heuristic when values repeat.
* **Write positions.** Search pair predicates as possible precedence relations. A candidate can scatter only after [the checker](../src/rigai/rigtrain/relational.py) excludes self-precedence, missing or double orientations and every three-cycle. Three indices in increasing order and all weak orderings of both columns cover every triple. Within this domain the surviving 26 relations are strict total orders. Counting predecessors gives distinct ranks from zero through the kept length minus one. This certifies the write positions. It does not certify the teacher's intended ordering.
* **Experiments on the teacher.** If direct induction fails on a length-preserving function, add a neighbor on each side of a fixed row. Vary signs and magnitudes. Use changed outputs to hypothesize a relation. Try it with other payloads, accumulators and compositions. If that fails, subtract each singleton answer from its two-row answer. Infer a numerical expression over both endpoints, then test whether those contributions add up on longer inputs. Try zero as both a genuine weight and an absent edge.
* **Correction and transfer.** The [controller](../src/rigai/rigtrain/discovery.py) restarts from concrete counterexamples, for up to eight rounds by default. It retains all teacher observations, including failed shrink attempts. It tests lengths through 256, extreme i64 values and duplicate keys. Every returned program must match every observation in the interpreter and compiled sandbox, including output length, tail and guard checks. The old pipeline search remains a fallback. Only explicit training can admit new relation tables or numeric terms for reuse, after an additional native check. Inference uses them as proposals.

The search is still bounded by typed scalar operations, the stream ABI, carried state, the pair comparison domain and counted loops. Per-row reductions and ordering can cost quadratic time. A learned implementation may be slower than a hand-tuned algorithm. No speed claim follows from these results. The expression budget applies per enumeration, with separate work for inversion, joins, experiments, restarts and verification.

## Measurements

The [benchmark](../scripts/bench_rig_discovery.py) uses 79 tasks. The previous eight tasks and four new controls are diagnostic. The other sets include new combinations of known rules and new randomly sampled rules. A separate set of 102 disjoint inputs per returned program contains every one-to-three-row stream over four paired values plus 18 longer stress cases. The evaluator rejects query overlap. It never uses audit answers to repair a candidate.

| Tasks | Count | Old pipeline | Induction | With interventions | Also reuse |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous challenge | 8 | 4 | 8 | 8 | 8 |
| Reorder a payload by another column | 8 | 0 | 8 | 8 | 8 |
| First or last representative | 4 | 0 | 4 | 4 | 4 |
| Scalars, filters and state | 8 | 0 | 8 | 8 | 8 |
| New pair rules | 8 | 0 | 8 | 8 | 8 |
| Familiar rules with new combinations | 12 | 0 | 0 | 12 | 12 |
| New rules with new combinations | 9 | 0 | 0 | 9 | 9 |
| Numeric pair contributions | 6 | 0 | 0 | 6 | 6 |
| Random nested state updates | 12 | 1 | 11 | 11 | 11 |
| Controls | 4 | 0 | 0 | 0 | 0 |
| **Passed** | **79** | **5** | **47** | **74** | **74** |

All four arms withheld their remaining answers. The active solver missed one random recurrence, running median, rotation, division by three and a behavior change at length 65. The length switch fooled an earlier pilot that only tried short inputs. The expanded stress tests caught it. The diagnostic families influenced development, so this is a capability experiment, not an external generalization score.

**Cost of reuse.** The 12 transfer tasks took 1,128 calls with an empty archive and 719 with four learned predicates. Acquiring those predicates cost 264 calls including admission. The net saving was 145 calls on this workload. Across all 79 tasks the active runs used 6,130 and 5,721 calls respectively before training cost. Calls differ in length and computation. Faster wall time and neural learning remain untested.

**Separate recurrence experiment.** On 48 more generated tasks, broad expression enumeration alone passed 21, produced three wrong answers and withheld 24. With the same expansion budget, the split frontier and extra nonlinear joins passed 41, produced three wrong answers and withheld four. Both comparisons used two examples. The full loop repaired all three errors, passing 44 and withholding four. The joins have additional CPU cost. These tasks share a generator with the main experiment.

Replay with the same compiler and compare the [archive](../results/rig_discovery/archive.json), [task traces](../results/rig_discovery/report.json.gz) and [recurrence traces](../results/rig_discovery/dynamics.json.gz).

```bash
python scripts/bench_rig_discovery.py --out /tmp/rig-discovery
python scripts/bench_rig_discovery.py --out /tmp/rig-discovery --dynamics
```

The most useful next control is a collection of independently authored stream specifications with a fixed teacher and CPU budget, including behaviors that cannot be distinguished on the current stress inputs.
