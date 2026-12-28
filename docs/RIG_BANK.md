# RigBank

Alice deposits €5, then €7. Her balance is €19. The bank doubles deposits after opening the account. A different bank adds a second bonus equal to the old balance times the incoming deposit. Alice now sees €54. Rig can reuse the first calculation, work out the extra €35 and write the combined program.

RigBank lets Rig invent products like these, isolate an easier lesson when it fails and use the lesson in a new product. The examples are synthetic integer programs. No customer data or financial decisions are involved.

[Learning how to teach](RIG_CURRICULUM.md) adds a separate competition between teaching methods. [Managing a full notebook](RIG_MEMORY.md) lets the teller put rarely needed rules on file and bring them back for a particular customer. The figures below describe the original frozen experiments. The current service tests teachers before selecting a textbook and the discovery command makes extra checks for ambiguous memory windows.

## What changed after practice

The [first frozen exam](../results/rig_bank/report.json) followed three rounds. The [second exam](../results/rig_bank/service/report.json) followed a fourth round run by the local service. Each column below holds the exam fixed. [Earlier notebooks](../scripts/bench_rig_bank_history.py) were graded afterward for analysis. Those grades never change a promotion.

| Notebook used by the same solver | [First exam](../results/rig_bank/history.json) | [Second exam](../results/rig_bank/service/history.json) |
| --- | ---: | ---: |
| Empty | 25/160 | 21/160 |
| Round 1, six skills | 50/160 | 43/160 |
| Round 3, twelve skills | 70/160 | 62/160 |
| Round 4, eighteen skills | — | 80/160 |

Every step up in each column kept every previously correct answer. There were zero wrong submissions. The remaining cases were abstentions. In the fourth round Rig gained 17 related problems and one distant problem on the second exam. The service had no access to either exam during practice.

Round 2 proposed twelve skills. It gained only one answer on its 32-problem promotion test, below the required two. Rig kept the first notebook. In hindsight the rejected proposal would have scored 62 and 52. This illustrates a cost of using small promotion tests. Round 3 used earlier discoveries as ingredients for five of its six newly acquired skills. Round 4 did this for three of six.

### Controls and limits

Each exam included 96 related products and 64 products that also changed the distribution of the arithmetic operations. All methods received the same problem and private probes. The three random notebooks have the same number of two-operation formulas as the practiced notebook. Their formulas contain both the old balance and the new deposit. The stronger control can read the exercise generator's formulas directly and sample useful adjustments without solving any exercises.

| Solver | First related | First distant | Second related | Second distant |
| --- | ---: | ---: | ---: | ---: |
| Empty | 19 | 6 | 10 | 11 |
| Random A | 31 | 12 | 22 | 19 |
| Random B | 33 | 11 | 31 | 17 |
| Random C | 32 | 15 | 30 | 22 |
| Read generator formulas | 60 | 12 | 68 | 21 |
| Practiced | 57 | 13 | 60 | 20 |

Practice produced more correct programs than an empty notebook or any random notebook overall. The advantage over random selection disappears on the distant panel. Reading formulas directly scored 72 and 89 overall, ahead of the practiced versions. The next research question is whether Rig can choose better lessons than this simple shortcut when the arithmetic changes.

The two exams used different random draws. No full problem repeated across them, but 39 update fingerprints recurred with changed banking rules. Restricting the second exam to the 121 remaining fingerprints gives 54 correct with practice and 11 with the empty notebook. Fingerprints are finite tests and can miss equivalences. These are experiments in a bounded family of programs. They do not measure unrestricted invention, improvements in model weights or speed. The practiced solver used 8,456 public calls against 7,864 on the first exam and 8,588 against 7,808 on the second.

## How Rig earns a new notebook

1. The [inventor](../src/rigai/rigtrain/bank_products.py) composes arithmetic rules on an account keyed by the first column. It can reuse a previously accepted calculation as one side of the new product. It invents up to 18 products per cycle.
2. On a miss, the inventor supplies a simpler executable teacher for one component. The solver gets only transactions and balances. It has up to 512 ordinary transition trials on this lesson. The scorer checks the resulting program against fresh sequences in the interpreter and as compiled Rig. A two-operation update from that solution enters the proposal only if the new notebook also repairs the original problem. A round can add up to six skills.
3. [Search](../src/rigai/rigtrain/bank_search.py) tries unchanged [RigState](RIG_STATE.md) first. On a miss it tests at most four account groupings using packed values from up to 32 informative pairs per grouping. It combines simple terms and the saved calculations under a new operation. Candidates face all observed transactions, reset and retention checks, challenges and native execution. A wrong answer or exhausted budget leads to abstention during these checks. All exam arms have 128 original trials, four extra joins, up to 96 history fits and a total of 64 distinct teacher calls per problem. A larger notebook does more arithmetic per join.
4. The [promotion test](../src/rigai/rigtrain/bank_practice.py) freezes the proposal before drawing a new bank. Practice, promotion, confirmation and final exams have disjoint partitions by complete update behavior on 100 pairs, including overflow cases. Exam banks change the deposit and switch to the other key, a computed key or a rotating account. They can expire old deposits and reset accounts. An independent Python ledger checks accepted answers on unseen streams, including long histories, repeated keys and signed extremes.
5. The challenger must gain at least two answers on 32 products, gain at least one more on a separate 32 and lose none on either. Any private wrong submission by the challenger vetoes the change. Every earlier promotion win must still pass with fresh probes. The decision applies to a whole proposed notebook. Individual skills are verified on their exercises, but might contribute nothing to the group gain.
6. Only a successful round atomically replaces the active notebook. Rejections still record tested fingerprints so they will be excluded next time. The notebook holds checked expression data and no executable source. Program logic and compiler fingerprints must match. The [audit](../src/rigai/rigtrain/bank_audit.py) freezes all notebooks, then draws a seed and records proposals and individual exam outcomes. Replay rebuilds the practice rounds and scores from those seeds.

## Run locally

Use a working Rig compiler and put `pulse` on PATH. Practice runs on CPU. The default state directory is `$XDG_STATE_HOME/rigai/bank` or `~/.local/state/rigai/bank`. Commands below assume the repository root and an installed compiler or `RIGC_BIN`.

```bash
export PYTHONPATH=src:.
python3 scripts/rig_bank.py status
python3 scripts/rig_bank.py run
python3 scripts/rig_bank.py audit --output "$(mktemp -d)/exam"
python3 scripts/rig_bank.py replay --output results/rig_bank
python3 scripts/rig_bank.py replay --output results/rig_bank/service
python3 scripts/bench_rig_bank_history.py results/rig_bank/service
```

For a trusted local module named `bank_demo.py`, use the following teacher.

```python
def balances(rows):
    accounts = {}
    for key, x in rows:
        if key in accounts:
            s = accounts[key]
            x = s + 2*x + s*x
        accounts[key] = (x + 2**63) % 2**64 - 2**63
        yield accounts[key]
```

```bash
python3 scripts/rig_stream.py --discover bank_demo:balances --bank > /tmp/combined.rig
python3 scripts/rig_stream.py --discover bank_demo:balances --bank --no-practice
```

The measured eighteen-skill notebook produced a native match in 61 calls. The empty notebook abstained after 47. A fresh local notebook may learn different skills. The separate `--bank` mode reads its live policy at each invocation. Existing `--stateful`, `--transfer` and archive behavior is unchanged. Use `--practice-state DIR` to point discovery at a different bank state or `--state DIR` on the management script.

## Unattended operation

```bash
python3 scripts/rig_practice_service.py install --bank
systemctl --user list-timers rigai-bank.timer
python3 scripts/rig_bank.py pause
python3 scripts/rig_bank.py resume
python3 scripts/rig_bank.py rollback
python3 scripts/rig_practice_service.py remove --bank
```

These are separate management actions. Installation runs one round immediately. The timer defaults to a 15-second rest after each completion. The systemd user service executes a fixed Python bundle with no visible GPU, a five-minute timeout and a 768 MiB memory limit. A busy host, pause or competing cycle defers practice. An interrupted cycle leaves the prior notebook intact. Rollback restores the preceding promotion and pauses further practice. Removing the timer preserves the notebook.

At 28 skills the service switches to [the archive curriculum](RIG_MEMORY.md). After six consecutive rejections the [service](../scripts/rig_bank.py) rests for the time between the first and last rejected results and retries automatically. A fully learned repertoire still defers practice. Resume clears an operator pause. Neither the existing discovery timer nor the sealed RigTomorrow exam reads this notebook. See [the limit inventory](RIG_GROWTH.md) for the remaining constraints.
