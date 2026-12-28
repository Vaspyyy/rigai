# RigTomorrow and RigTransfer

Does practice improve a program synthesizer on tasks it has never seen? The unit of learning here is a **library of arithmetic fragments**. Rig learns this library from teacher responses, accepted programs and counterexamples. Neural training stays on Colab.

## Reading the results

The current library plateaued. A better **search order** helped on a fresh cohort. After two broad libraries missed, asking the learned one recovered 17 programs. A third broad library recovered 13. The small margin and losses on individual tasks argue for keeping both controls. Rig still abstained on every unfamiliar-family request in the first four exams.

One concrete limitation is that the solver joins fragments against the final output only. A scan suffix currently requires the inferred inner expression to appear directly in the DAG. A useful next experiment is to join against inverse scan targets and compare to a cost-matched increase in direct search. Keep the four levels of each scale problem together when estimating uncertainty.

## What changed

[Transfer search](../src/rigai/rigtrain/transfer.py) can use a learned fragment with a different source of state. The state can hold the previous output, the preceding input in either column, or a running sum, XOR or maximum of either column. State starts at zero. For example, a multiply-add that fed its result back into the next row can now consume the previous price in a second column. A candidate may combine two fragments with a new root. Up to three subsequent scans can share the same loop. Search works backward from the examples through the inverses of those scans. Feedback search uses the observed preceding output and currently requires an empty suffix.

Use a trusted Python callable that accepts rows of signed 64-bit pairs and returns a sequence of signed integers. Its code executes locally. Only observations enter the solver.

```bash
PYTHONPATH=src:. python3 scripts/rig_stream.py --discover my_teacher:transform --transfer > candidate.rig
```

The opt-in path tries two broad static libraries with different fixed seeds, then the active learned library on a double miss. If practice is unavailable or disabled it skips the third pass. The command now tries [inferred memory](RIG_STATE.md) from scratch after those passes, followed by regular discovery. All passes share public observations and stop on the first verified match. The ordinary discovery budget applies to the final fallback. Archive training with `--learn` stays separate. The historical benchmark scores transfer on its own and the frozen overnight audit retains its original code.

## Exam design

1. Freeze the incumbent, its recent generations, compiler digest, search implementation and excluded task IDs. Keep the existing practice service running. The frozen copy represents discarding all practice updates.
2. Close the window by reading the live policy under a lock. Check the continuous parent and promotion history against both banks. A rollback, missing round, compiler change or corrupt state invalidates the run. The state retains 48 practice reports, so close within 48 completed cycles.
3. Save the final policies **before** drawing a fresh challenge seed. The [exam interpreter](../src/rigai/rigtrain/tomorrow_tasks.py) uses a separate register machine. It reserves challenges by output fingerprint using the practice split, excludes remembered gates and any specified earlier audits, and deduplicates all tasks in the cohort. Fingerprints are finite samples and can miss semantic overlap.
4. Give each solver only public input/output access. A single pass permits 2,048 DAG instructions per state source, at most 256 distinct join operands and four refinement rounds. The empty library can exhaust its expressions earlier. Time every request twice, reversing randomized order. Charge teacher calls, failed searches and native checks. Report the mean per request summed across tasks. The archive records setup separately. Identical policies share trials so an unchanged library cannot claim a timing win.
5. Freeze all submissions **before** drawing independent audit inputs. Run compiled programs on 17 more probes including signed extrema, overflow, repeated values and lengths through 257. Check output counts, values and write guards. Report wrong submissions separately from abstentions. Replay recompiles saved submissions and reconstructs scores. It cannot reproduce elapsed time. The checksums detect accidental changes and are not an external attestation. The exam never authorizes promotion.

Each unit contains 18 requests. Scale levels share a core, so the rows are correlated.

| Suite | Tasks per unit | Question |
| --- | ---: | --- |
| RigEvolution | 3 | Can later generations solve new feedback recurrences? |
| RigTransfer | 8 | Can a recurrence fragment use an unfamiliar history of a different input? |
| RigInvent | 2 | Can Rig compose a circuit generated with five to seven operations? A shorter equivalent may exist. |
| RigScale | 4 | Can the same core survive zero through three successively coupled scans? |
| RigFrontier | 1 | Can Rig handle rolling medians, segmented scans, rolling sums, indexed accumulation, lookahead and periodic branches outside the training curriculum? |

RigInvent measures composition. A new combination of fragments does not establish a novel algorithm. RigTransfer changes information flow inside the same two-column ABI. Generalization across unrelated software domains and natural-language prompts remains untested.

## Local experiments

### Five additional practice cycles

[First report](../results/rig_tomorrow/report.json) · [Frozen state](../results/rig_tomorrow/start.gz) · [Submissions](../results/rig_tomorrow/submissions.gz)

In a separate copy of the active state, six exploratory practice cycles had already failed to promote a candidate. One proposal lost a retained challenge. We froze generation 3 at cycle 11 and ran five more cycles. They used 7,095 training queries and 36.635 seconds through the final checks. Four proposals had insufficient gain and one was slower. The library at cycle 16 was identical. **No measured improvement** across the practice window.

| Library | Correct / 216 | Transfer / 96 | Search time | Public queries |
| --- | ---: | ---: | ---: | ---: |
| Empty | 67 | 47 | 0.84 s | 4,446 |
| Generation 1 | 122 | 70 | 4.70 s | 7,725 |
| Generation 2 | 114 | 65 | 4.82 s | 7,241 |
| Frozen and practiced | 114 | 65 | 4.79 s | 7,278 |
| Untrained breadth-first | 132 | 75 | 5.42 s | 8,473 |

The learned library solved eight tasks the static library missed, and missed 26 the static library solved. No wrong submissions appeared on the private checks. The extra practice plus one practiced search pass cost 41.43 seconds, versus 4.79 seconds for the frozen search alone. Both exclude warmup, generating the exam and the independent audit.

### Rebalancing a fixed library

[Second report](../results/rig_tomorrow/validation/report.json) · [Policy construction](../src/rigai/rigtrain/transfer_bank.py)

Generation 3 contained only 35 of the 42 two-operation shapes. The next comparison reserved the same 42 slots as the untrained control and filled the rest from the learned library, shortest first. We drew 432 fresh tasks, excluding the previous exam, without intervening practice. This tests an engineering change separately from the autonomous practice window.

| Library | Correct / 432 | Transfer / 192 | Invent / 48 | Scale / 96 | Frontier / 24 | Evolution / 72 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Empty | 119 | 89 | 2 | 19 | 0 | 9 |
| Generation 3 | 209 | 144 | 5 | 39 | 0 | 21 |
| Untrained | 230 | 146 | 5 | 48 | 0 | 31 |
| Balanced | 232 | 148 | 5 | 48 | 0 | 31 |

Balanced gained 50 and lost 27 against the raw learned library. Against the untrained control it gained five and lost three. That margin is weak evidence for learning. On matched scale tasks, balanced solved 21 of 24 without a suffix and nine of 24 at every higher depth. The main failure occurs when the first extra scan is added. Neither the old nor the rebalanced library passed a frontier task. No wrong submissions were detected.

### Second pass on misses

[Third report](../results/rig_tomorrow/portfolio/report.json) · [Archived submissions](../results/rig_tomorrow/portfolio/submissions.gz)

Using two passes should be compared to other two-pass searches. The learned library previously found 32 solutions missed by the untrained library on the 432-task test. We tested the fallback on a separate 216-task sample. Both strategies start with exactly the same broad library. They share public observations between passes and only retry an abstention.

| Search | Correct / 216 | Transfer / 96 | Search time | Public queries |
| --- | ---: | ---: | ---: | ---: |
| Learned alone | 100 | 64 | 4.75 s | 6,454 |
| Static alone | 123 | 75 | 5.25 s | 7,778 |
| Static then learned | 132 | 78 | 7.60 s | 8,362 |
| Two static libraries | 139 | 83 | 8.52 s | 8,776 |

The learned second pass solved six tasks that the other two-pass search missed and lost thirteen. That result motivated trying the learned library on misses from both broad passes. The second static library changes the ordering of shapes, which matters under the search ceiling.

### Deployment order

[Fourth report](../results/rig_tomorrow/deployment/report.json) · [Frozen submissions](../results/rig_tomorrow/deployment/submissions.gz)

On another 216 disjoint tasks, the opt-in search solved **130**, abstained on 86 and returned zero detected wrong answers. Its third pass recovered 17 solves from 103 abstentions. Two fixed libraries took 9.78 seconds and solved 113. Adding the learned pass took the total to 12.19 seconds and 8,204 queries. Giving the third pass to a different fixed library instead took 13.50 seconds and 7,983 queries for 126 solves. Against that three-pass control the learned third pass gained 11 and lost seven. Four net wins on one sample are inconclusive. The 130 include 78 of 96 transfer problems, 10 of 24 composition problems, 24 of 48 scale problems, 18 of 36 evolution problems and zero of 12 unfamiliar-family problems.

This experiment tested an engineering change using an existing library. The practice window was empty, so this score cannot be attributed to additional autonomous learning. The numbers are from a different cohort than the two-pass pilot. Compare strategies within each report.

### Starting from an empty library

[Fifth report](../results/rig_tomorrow/bootstrap/report.json) · [Practice records](../results/rig_tomorrow/bootstrap/rounds) · [Earlier warm-start records](../results/rig_tomorrow/rounds)

A separate empty copy practiced for three cycles. It accepted two updates for speed on its internal gates and rejected one for insufficient gain. The independent exam was drawn after these decisions. It measured 108 fresh tasks. There were no detected wrong answers.

| Search | Solved / 108 | Search time | Public queries |
| --- | ---: | ---: | ---: |
| Empty | 27 | 0.38 s | 1,809 |
| Learned alone | 54 | 3.05 s | 3,431 |
| One fixed library | 60 | 2.54 s | 3,799 |
| Two fixed libraries | 67 | 4.11 s | 4,251 |
| Three fixed libraries | 68 | 5.61 s | 4,310 |
| Two fixed then learned | 71 | 5.38 s | 4,485 |

The learned library alone gained 27 solves and lost none against the empty copy, which exhausts search early. A single fixed library still beat it. With both fixed passes enabled, the trained copy gained four and lost none against its frozen counterpart. Against a third fixed pass, the trained copy gained four and lost one. Training used 5,066 public practice queries and 47.972 seconds through the final checks. Charging that to this single exam gives 53.36 seconds for the trained copy versus 4.11 seconds for the frozen copy. Any claim of sustained improvement requires further matched runs.

All five archived exams have disjoint fingerprints, totaling 1,188 tasks. Native replay reproduced all five reports byte for byte. RigFrontier remains unsolved across all 66 cases. No exam response was sent back into the live practice service.

### RigEfficiency

[Benchmark](../scripts/bench_rig_efficiency.py) · [Raw samples](../results/rig_tomorrow/efficiency.json)

These are four separately specified microbenchmarks against C implementations written for this test by a single coding agent. A multi-model frontier comparison remains open. Both loops ran on the same core of a Ryzen 7 5800X. GCC 16.2.1 used `-O3 -march=native -fwrapv`. Each binary warmed up, timed 4,096 calls on identical 4,096-row inputs and returned the count and entire final output for validation against Python. Eight samples per implementation alternated order. A separate set of private probes checked each synthesized Rig program. Reported medians exclude synthesis, compilation, startup and output validation.

| Kernel | Rig ns/row | Optimized C ns/row |
| --- | ---: | ---: |
| Previous-row product | 0.4424 | 0.2425 |
| Running weight | 0.5059 | 0.5924 |
| Running maximum | 0.4512 | 0.4607 |
| Three connected scans | 0.6780 | 0.6937 |

The previous-row product has the clearest optimization opportunity. Small differences near parity need repeat measurements. No result here measures neural training speed.

## Run or replay

Use the repository root, Python 3.11+, the matching `rigc` binary and `pulse` for fresh timing. RigEfficiency also requires GCC and Linux CPU affinity. Archive replays are read-only by default and require no live practice state.

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts"
for match in results/rig_tomorrow{,/validation,/portfolio,/deployment,/bootstrap}; do
    python3 scripts/rig_tomorrow.py replay --match "$match"
done
python3 scripts/bench_rig_efficiency.py --archive results/rig_tomorrow --out /tmp/efficiency.json

trial=$(mktemp -d)
python3 scripts/rig_tomorrow.py freeze --state "$trial/practice" --match "$trial/match" --exclude results/rig_tomorrow/bootstrap
python3 scripts/rig_autonomy.py run --state "$trial/practice" --cycles 5
python3 scripts/rig_tomorrow.py close --state "$trial/practice" --match "$trial/match"
```

The example starts from an empty library. Omit `--state` to compare snapshots of the normal library. Use a new directory per match. A match directory passed with `--exclude` also carries its earlier exclusions forward. Practice defers while the machine is busy. Check how many cycles actually completed.

### One local morning run

The [one-shot installer](../scripts/rig_tomorrow_service.py) requires an active [practice timer](RIG_AUTONOMY.md). It freezes immediately and packages a fixed Python application outside the checkout. The scheduled job always uses that copy and checks the compiler identity. It creates no neural training jobs and sends no messages. A persistent calendar timer catches a missed run when the user manager returns. Busy or locked runs retry every ten minutes with a limit of 24 starts in six hours. A missing practice history or changed compiler fails closed.

```bash
when="$(date -d tomorrow +%F) 08:00"
python3 scripts/rig_tomorrow_service.py install --at "$when" --exclude results/rig_tomorrow/bootstrap
systemctl --user list-timers 'rigai-*'
folder="${XDG_STATE_HOME:-$HOME/.local/state}/rigai/tomorrow/$(date -d "$when" +%Y%m%d-%H%M)"
python3 -I "$folder/audit.pyz" status --match "$folder"
```

After completion, use the same command with `replay` instead of `status` to recheck the published report. To cancel a pending run or retire its units use `python3 scripts/rig_tomorrow_service.py remove --at "$when"` with the original local date and time. The archive is preserved.
