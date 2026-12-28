# RigState

Consider three transactions, in order. Alice deposits 5, Bob deposits 7, and Alice withdraws 2. A teacher returns **5, 7, 3**. A single running balance would have returned **5, 12, 10**. Rig can now test whether the teacher remembers each account separately, what changes each balance, and when information expires. Three observations illustrate the behavior. Identification takes many more.

The learned artifact is a small rule for managing memory. Rig can reuse that rule when the amount changes from a simple deposit to a calculation involving both inputs. This is symbolic program synthesis on a CPU. The model weights, autonomous practice service and frozen morning audit are unchanged.

[RigBank](RIG_BANK.md) extends this experiment. Rig invents harder accounts, practices the parts that defeated it and checks whether those calculations help on other banks. Use `--bank` to try the latest accepted notebook.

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

The [confirmation run](../results/rig_state/confirmation/report.json) reserved 376 earlier problem fingerprints. Each library trained on 20 distinct lessons drawn from five families. Each acquired 19 rules after 1,464 teacher calls. The two libraries naturally shared two rules. The independent library saw other examples from the same distribution. It reused a whole rule four times.

| Test | Empty library | Independent library | Related practice |
| --- | ---: | ---: | ---: |
| Changed deposit, 128 trials | 24/40 | 24/40 | 40/40 |
| Changed memory, 128 trials | 30/60 | 30/60 | 30/60 |
| Changed deposit, 80,000 trials | 40/40 | — | 40/40 |
| Changed memory, 80,000 trials | 60/60 | — | 60/60 |

All arms recorded zero wrong submissions. The remaining cases were abstentions. At 128 trials the related library gained 16 solves and lost none on changed deposits, using 2,408 public queries versus 2,184 for either control. Whole-rule reuse gave no advantage on changed memory. At full budget, the same deposit experiment used 400 transition trials with practice and 5,264 without. Both made 2,408 teacher calls. A trial is one controller check, one rank-table search or one transition candidate, with different costs. This ratio cannot be interpreted as a wall-clock speedup.

On the 66 old frontier problems the new solver passed 44. It passed 40 of 60 independent draws from the same six families, with 3,250 teacher calls. The prior RigTransfer portfolio abstained on all 126 tasks and used 120 calls on the 60 fresh ones. The comparison measures capability under each solver's own limits. It does not isolate a training effect.

## Reusing part of a rule

A cell can move from one key to another, gain a reset and acquire a shorter lifetime, while keeping the same arithmetic. An exact match on the whole controller then misses. Rig now tries that arithmetic early on several possible groupings of events. In a [regression test](../tests/test_rig_state.py), it learned the update `max(x, s + x)` from an indefinite ledger keyed on the first input. It then used the same update with a different deposit, a key from the second input, a reset below −8 and a five-write lifetime. This took 19 transition trials. Both whole-rule lookup and the simple arithmetic comparison exhausted 128.

The third experiment froze two new libraries before drawing an exam and reserved 537 previous problem fingerprints. Each trained on 20 examples and retained 19 controllers. On the memory tests we compared five strategies at the same 128-trial ceiling.

- **Empty** performs the original bounded search from scratch.
- **Whole** tries the related library first. A miss falls back to the original search.
- **Simple** tries the same whole rules. On a miss it tests seven binary interactions between the old and new values and two more expressions from enumeration order on up to six reset choices per key.
- **Parts** uses the same schedule and number of slots. It fills the extra slots with frequent transitions found in the related library.
- **Other practice** uses the parts strategy with independently sampled lessons from the same families. Both libraries happened to learn the same two complex transitions.

In this experiment practice changed only the order of candidate tests. Deferred candidates remained available until the shared budget ran out. The library supplied up to eight additional expressions. Rank tables were refit from observations on a whole-rule miss.

### Results on a third draw

[Report with paired wins and losses](../results/rig_state/parts/report.json) · [Practice archive](../results/rig_state/parts/memory.json) · [Independent archive](../results/rig_state/parts/control.json)

| 128 transition trials per problem | Empty | Whole | Simple | Parts | Other practice |
| --- | ---: | ---: | ---: | ---: | ---: |
| Same memory, different deposit | 24/40 | 40/40 | 40/40 | 40/40 | 40/40 |
| New memory, familiar arithmetic | 34/60 | 34/60 | 50/60 | **60/60** | **60/60** |
| New memory and unfamiliar arithmetic | **7/32** | **7/32** | 6/32 | 6/32 | 6/32 |

The middle row best separates the effects. Relative to whole-rule reuse, testing several resets early with simple arithmetic gained 16 solves. Selecting the extra expressions from practice gained another 10 with no paired losses. Neither practice library matched a single complete controller on that row. The independent lessons gave the same benefit, consistent with learning the arithmetic shared across examples. Both archives took 1,464 teacher calls to build. The empty, simple and parts strategies used 3,258, 3,482 and 3,616 calls respectively on those 60 problems. These are equal trial ceilings with different amounts of supervision.

In the last row, all four new update formulas were absent during practice. Each had eight tasks, spanning four families of memory rules. One ledger needed 93 trials from scratch, 112 with whole-rule reuse and 164 when prioritizing parts. That is a paired loss under the 128-trial cap. **There were no detected wrong submissions** on any panel of this run. The failures were abstentions.

| 80,000 transition trials per problem | Empty | Parts | Trials used, empty | Trials used, parts |
| --- | ---: | ---: | ---: | ---: |
| Different deposit | 40/40 | 40/40 | 4,324 | 392 |
| New memory | 60/60 | 60/60 | 7,263 | 1,834 |
| Unfamiliar arithmetic | 31/32 | 31/32 | 88,345 | 89,879 |

The last columns sum over all problems including failed searches. One bucket task exhausted the full 80,000 trials for both solvers. There was no full-budget accuracy gain. A sensible follow-up is to let evidence from the first few events determine whether to prioritize old transitions, then test on independently written updates with a matched teacher-call budget. Keep this archive opt-in.

The empty solver again solved 44/66 regressions and 40/60 fresh frontier problems. It got all ten fresh examples each of per-key memory, resets, windows and medians. It abstained on all ten each of lookahead and periodic switching. The transfer baseline solved none. On the fresh problems the memory solver asked 3,269 questions and the baseline asked 120.

## Deciding when to abandon a familiar rule

Imagine Alice opens an account with 5 and then deposits 7. The bank shows 19. A normal running balance would give 12. A reset would give 7. Even a bank that remembers only the last two transactions still has both of them. As long as these are the first two transactions in the same account, Rig can reject simple addition immediately. The exact bookkeeping formula remains uncertain.

[Evidence checks](../src/rigai/rigtrain/state_evidence.py) and [search](../src/rigai/rigtrain/state_search.py) now make this decision for each possible account grouping.

1. Skip archived rules whose account grouping violates a first deposit. A rejected rule stays in the archive for other problems.
2. Collect second transactions that could not have reset. If an observed balance differs from the deposit alone, a reset is impossible. A single threshold on either column must also retain every event inside both observed ranges. An unchanged deposit outside those bounds is ambiguous. With no decisive second transaction, fall back to ordinary search.
3. Reject an update that contradicts a decisive balance. On a third transaction, test the running balance and the last two deposits, allowing either to explain the result. A reset can always explain a result equal to the current deposit. A sorted read must return a value present in the largest possible history.
4. Try familiar arithmetic that survives these checks. If it fails, [work backward](../src/rigai/rigtrain/state_evidence.py) from observed balances. For example, if the final step adds Alice's previous balance of 5, the intermediate value must be 14 to reach 19. Look up expressions producing these intermediate values across up to 16 observations. Keep both subtraction orders, treat ties conservatively and test products directly. Candidate generation is bounded by the same 209 update expressions as before.
5. Check every survivor on the full observation history, then challenge and compile it as usual. Each tested rule, extra reset, indexed term and outer lookup spends a trial. Grouping and deposit synthesis are counted separately from transition trials. Cost varies by operation.

### Fourth draw

The [runner](../scripts/bench_rig_state.py) reserved 729 earlier fingerprints, including the third draw used for development. It generated both practice libraries before drawing 322 tasks. The comparison used 128 transition trials per problem and an enforced ceiling of 64 distinct teacher calls. A separate comparison allowed 80,000 trials with the same question cap. One question can contain many transactions. The run records actual calls and input rows. The cap does not imply identical feedback or elapsed time.

A new [two-instruction interpreter](../scripts/rig_state_cases.py) generated 64 additional update formulas, one task each. It used signed arithmetic independent of the solver. It rejected duplicates, simple interactions, updates without detectable use of both operands and overlaps with all nine earlier formulas on a fixed grid of 49 input pairs. These tests cover unseen combinations within the same arithmetic vocabulary. Finite fingerprints cannot prove semantic novelty.

[Full results and paired task IDs](../results/rig_state/report.json) · [Frozen memory rules](../results/rig_state/memory.json) · [Independent rules](../results/rig_state/control.json)

| Bank tasks with a 128-trial cap | Previous search with practice | Check first entries | Adaptive without practice | Adaptive with practice |
| --- | ---: | ---: | ---: | ---: |
| Familiar accounts, new deposit | 40/40 | 40/40 | 40/40 | 40/40 |
| New account rules, familiar arithmetic | 59/60 | 59/60 | 59/60 | 60/60 |
| New instances of four unfamiliar updates | 8/32 | 14/32 | 31/32 | 31/32 |
| 64 independently generated update formulas | 25/64 | 47/64 | 63/64 | 62/64 |
| **Total** | **132/196** | **160/196** | **193/196** | **193/196** |

The previous solver tried stored rules and their parts first. Checking the first entries added early rejection and deferred ordinary enumeration until the preferred updates failed. The adaptive solver also worked backward from observed balances. The no-practice version received an empty archive. All four strategies used the same first 47 teacher inputs on the 64 new formulas.

- **Where the gain came from.** Checking the first entries gained 22 solves on the 64 new formulas. Working backward added another 15. The practiced adaptive solver gained 37 and lost none against the previous solver on these problems. Every one of its 62 successes came through exploration. It used 3,843 teacher calls and 190,758 input rows, against 3,328 calls and 118,517 rows for the previous solver. All 25 jointly solved problems had identical public input hashes in order.
- **Where practice helped.** The related library used 20 lessons and 1,464 teacher calls to acquire 19 rules. On the first panel every answer reused a whole rule. Practice reduced trials from 741 to 158. On the second panel practice gained one answer and reduced trials from 1,406 to 543. A separate library built from 19 different lessons at a cost of 1,392 calls got the same scores as the related one on all four panels.
- **Where practice hurt.** The solver with an empty archive needed 125 trials for one new formula. The practiced solver needed 130, so it abstained at 128. Across the four panels practice gained one answer and lost one compared with empty adaptive search. The change to search accounts for the improved overall score. This run does not demonstrate a net accuracy gain from accumulating rules.
- **At the larger limit.** The practiced previous and adaptive solvers each solved 195 of 196. Both reached the 64-call cap on the same remaining problem. On the 64 newly generated formulas both solved all 64 using 3,871 questions each. The transition counts were 51,541 and 3,347 respectively. These counts include the work of building and querying the new index, but they are not wall-clock measurements.

Across all 322 tasks the private audit detected zero wrong submissions. The remaining cases were abstentions. Adaptive and original memory search each passed 44/66 frontier regressions and 40/60 fresh frontier problems. The earlier problems stayed in the regression panel. A second native replay reproduced the full report byte for byte. The live practice and morning audit services continue using their existing snapshots.

## Evaluation and limits

[Independent programs](../scripts/rig_state_cases.py) generate the answers with Python lists and dictionaries. Only input and output sequences reach the solver. The reference checks signed overflow after each operation. Each [run](../scripts/bench_rig_state.py) follows this sequence.

1. Learn using generated training tasks only. Save replayable archives, source and compiler fingerprints, training seeds, lesson outcomes, exclusions and the original generation-three transfer bank.
2. Draw the exam seed after freezing the libraries. Compare task outputs on three diagnostic sequences to reject duplicates. The 66 historic RigFrontier tasks are deliberate repeats. The fresh frontier tasks are ten new instances per family, drawn from the existing generator. They test new instances of **known** families. Diagnostics can miss semantic overlap.
3. Shuffle solver order per task. Store each submitted plan, hashes of public inputs, teacher-call count, search counters, elapsed time and abstention reason. The transfer baseline is the original portfolio, without the later fallbacks. Each timed solve runs once. Timing includes discovery and its native checks, with practice, loading, exam construction and private scoring outside the solve. The experiment is designed to measure correctness.
4. Save all submissions before drawing a private input seed. Reject any public/private input overlap. Recompile submitted programs against 30 sequences per task, including overflow, repeated keys, reset boundaries and streams up to 733 events. The independent specification and interpreter must agree with the executable for a solve to count. The first run used 26 probes. Replay checks the archived timings and reconstructs scores, without trying to reproduce elapsed time.

A passing candidate is supported by finite tests. Every learned program assumes one output per event and a first result equal to an isolated write. It cannot depend on a future input or freely change the output operation at different positions. This explains the two missing frontier families. A trusted callable can execute arbitrary Python, so only use modules you trust. Search has access to far more feedback than a coding assistant normally gets. No score here establishes general coding ability or improvement in an unassisted model.

## Run locally

Use a working Rig compiler and Python 3.11 or newer. The archived reports require the same compiler binary that created them. No GPU or neural dependencies are required. The benchmark checks `pulse load` and defers on a busy machine.

```bash
export PYTHONPATH=src:.
# Set RIGC_BIN to your rigc executable if the default is unavailable.
python3 scripts/bench_rig_state.py replay --folder results/rig_state
python3 scripts/bench_rig_state.py run --folder "$(mktemp -d)" --exclude results/rig_state
python3 -m pytest -q tests/test_rig_state.py
```

For a trusted `accounts.py` module in the current directory, the following example learns a balance rule from the first function and applies it with one trial to a second deposit formula.

```python
def balance(rows):
    accounts = {}
    for key, amount in rows:
        accounts[key] = (accounts.get(key, 0) + amount + 2**63) % 2**64 - 2**63
        yield accounts[key]


def adjusted(rows):
    return balance((key, key * amount) for key, amount in rows)


def bonus(rows):
    accounts = {}
    for key, amount in rows:
        updated = accounts[key] + 2 * amount if key in accounts else amount
        accounts[key] = (updated + 2**63) % 2**64 - 2**63
        yield accounts[key]


def adjusted_bonus(rows):
    return bonus((key, key * amount) for key, amount in rows)
```

```bash
work="$(mktemp -d)"
python3 scripts/rig_stream.py --discover accounts:balance --stateful \
  --learn --archive "$work/memory.json" > "$work/balance.rig"
python3 scripts/rig_stream.py --discover accounts:adjusted --stateful \
  --archive "$work/memory.json" --budget 1 > "$work/adjusted.rig"
```

`--stateful` uses adaptive search. Add `--budget 128 --question-budget 64` to reproduce the tight discovery limits. Without `--learn`, a supplied archive stays read-only. During learning the question cap also includes extra teacher checks for admission. If those calls would exceed it, Rig leaves the archive unchanged. The ordinary `--transfer` command tries RigTransfer, then memory discovery from scratch, then regular discovery. They share public observations. The `--budget` option controls the final regular fallback in that command. Keep relational archives and memory archives separate.

To see Rig change its mind, keep the same archive. The bank now doubles each deposit after the first one. Alice's 5 and 7 produce 19 even with a transaction from Bob in between. The two read-only tests below use the same adjusted amounts and the same budgets. The middle command teaches the bonus policy using plain amounts.

```bash
for stage in before after; do
  if [ "$stage" = after ]; then
    python3 scripts/rig_stream.py --discover accounts:bonus --stateful \
      --learn --archive "$work/memory.json" > "$work/bonus.rig"
  fi
  python3 scripts/rig_stream.py --discover accounts:adjusted_bonus --stateful \
    --archive "$work/memory.json" --budget 128 --question-budget 64 > "$work/$stage.rig"
done
cmp "$work/before.rig" "$work/after.rig"
```

With only the standard balance rule, the trace reported `explore` and 39 trials. After admission and reload, the same request took two trials via `whole`. Both runs made 61 teacher calls and generated the same program. This measures a reduction in search trials. It excludes practice and archive loading costs.

Replay an earlier report using its matching source snapshot from the repository root. Each snapshot stores its own report at the same path.

```bash
for rev in 0b032e8 3de529b b2c35d6; do
  snapshot="$(mktemp -d)"
  git archive "$rev" src scripts results/rig_tomorrow results/rig_state | tar -xf - -C "$snapshot"
  (cd "$snapshot" && PYTHONPATH=src python3 -S scripts/bench_rig_state.py replay --folder results/rig_state)
done
```
