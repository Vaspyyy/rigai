# RigState

Consider three transactions, in order. Alice deposits 5, Bob deposits 7, and Alice withdraws 2. A teacher returns **5, 7, 3**. A single running balance would have returned **5, 12, 10**. Rig can now test whether the teacher remembers each account separately, what changes each balance, and when information expires. Three observations illustrate the behavior. Identification takes many more.

The learned artifact is a small rule for managing memory. Rig can reuse that rule when the amount changes from a simple deposit to a calculation involving both inputs. This is symbolic program synthesis on a CPU. The model weights, autonomous practice service and frozen morning audit are unchanged.

## How discovery works

1. A trusted callable consumes a complete sequence of signed 64-bit pairs. Each call starts fresh. The solver receives only observations. It tests single events to learn the value written by the first event in a cell. It enumerates up to three arithmetic operations over the inputs and zero, merging expressions that agree on all samples.
2. [Search](../src/rigai/rigtrain/state_search.py) tries sharing one cell, indexing by either input or a combination of them, and partitioning events by time. Addresses can be exact signed keys or remainders modulo 2 through 32. The first write to each proposed cell must agree with the isolated value.
3. For each surviving grouping, Rig tries optional resets at signed thresholds from −32 through 32. A reset clears only the selected cell before writing. It tries transitions with up to two operations over the previous result, the current deposit and zero. The first violation bounds how long the cell could remember writes. A finite history folds the last 2 to 32 deposits **to that cell**, oldest first. Alternatively, Rig infers which sorted position to read at each occupancy. Ties constrain an interval and every position must be resolved. There is no built-in median operation.
4. Rig tries to refute its proposal. It forces repeated addresses, changes one early write while holding later rows constant, tests reset boundaries and checks extreme values and overflow. On a disagreement it adds the counterexample, checks the offending event alone and searches again. It gets at most five proposals under a shared transition budget.
5. The [native emitter](../src/rigai/rigtrain/state_ir.py) compiles a Rig function. Counted ring buffers serve small dense addresses. Exact keys scan backwards to avoid collisions, which can take quadratic time. Each call starts with empty memory. The native output count, values and guards must agree with observations. A failed search can abstain.
6. Only explicit training can add to a [memory archive](../src/rigai/rigtrain/state_library.py). Admission calls the teacher again on additional inputs. Loading checks the compiler, archive checksum and native replay of each entry. The next solver receives only the memory rules and must fit its own deposit. There is a 64-rule cap. Checksums guard against accidental changes. They provide no authentication of an untrusted source.

## What went wrong in development

A pilot mistook a ten-write history for permanent memory because many updates erased the effect of an earlier write. The paired history check above now catches that case. An initial draw also repeated task fingerprints. We stopped before sealing submissions, reserved the observed fingerprints and added a duplicate check before the first submission.

In the [first completed exam](../results/rig_state/initial/report.json) the new solver passed 40 of 60 fresh frontier tasks. It passed 59 of 60 changed memory contracts. Both full-budget variants submitted the same wrong answer on one contract. The inferred reset was below 27 and the true reset was below 11. The earlier probe could write to another cell, or leave a value whose effect the update erased. The revised solver tries each possible boundary on each input after priming the same cell. It prefers a primer that changes the predicted output. Two regression tests exercise this failure and a separate abstention. The first run remains archived with its original solver at commit `0b032e8`.

## Confirmation with an independent library

The [confirmation run](../results/rig_state/report.json) reserved 376 earlier problem fingerprints. Each library trained on 20 distinct lessons drawn from five families. Each acquired 19 rules after 1,464 teacher calls. The two libraries naturally shared two rules. The independent library saw other examples from the same distribution. It reused a whole rule four times.

| Test | Empty library | Independent library | Related practice |
| --- | ---: | ---: | ---: |
| Changed deposit, 128 trials | 24/40 | 24/40 | 40/40 |
| Changed memory, 128 trials | 30/60 | 30/60 | 30/60 |
| Changed deposit, 80,000 trials | 40/40 | — | 40/40 |
| Changed memory, 80,000 trials | 60/60 | — | 60/60 |

All arms recorded zero wrong submissions. The remaining cases were abstentions. At 128 trials the related library gained 16 solves and lost none on changed deposits, using 2,408 public queries versus 2,184 for either control. Whole-rule reuse gave no advantage on changed memory. At full budget, the same deposit experiment used 400 transition trials with practice and 5,264 without. Both made 2,408 teacher calls. A trial is one controller check, one rank-table search or one transition candidate, with different costs. This ratio cannot be interpreted as a wall-clock speedup.

On the 66 old frontier problems the new solver passed 44. It passed 40 of 60 independent draws from the same six families, with 3,250 teacher calls. The prior RigTransfer portfolio abstained on all 126 tasks and used 120 calls on the 60 fresh ones. The comparison measures capability under each solver's own limits. It does not isolate a training effect.
