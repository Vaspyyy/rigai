# Autonomous Rig discovery

Rig practices on synthetic stream programs, identifies failed tasks, generates smaller exercises and turns successful solution fragments into new search operations. The learned state applies to `scripts/rig_stream.py --discover`. Each new invocation reads the most recently accepted bank. It never needs a person to supply practice tasks.

This is symbolic learning on one CPU. It leaves the neural model, compiler, verifier, production worker and repository source unchanged during practice. It does not access Colab or collect private discovery requests. A discovery request still needs a trusted executable specification. Benefits can plateau.

## Operate the loop

From the repository root with Python 3.11 or newer, set `PYTHONPATH` and provide an executable `RIGC_BIN` if the default compiler location is unavailable.

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts"
python3 scripts/rig_autonomy.py status
python3 scripts/rig_autonomy.py pause
python3 scripts/rig_autonomy.py resume
python3 scripts/rig_autonomy.py rollback
```

These commands are independent. Pause leaves the accepted library in use and stops practice at its next checkpoint. Rollback pauses practice and restores the previous bank. If a cycle holds the lock, wait for it to leave and repeat rollback. Use `--no-practice` on a discovery request to bypass the bank. For an isolated experiment use `python3 scripts/rig_autonomy.py run --cycles 3 --state /tmp/rig-lab` and add `--practice-state /tmp/rig-lab` to discovery.

The [installer](../scripts/rig_practice_service.py) uses a user-level systemd timer. It takes a snapshot of the Python implementation, runs a cycle immediately and schedules further cycles about every 30 minutes while the user manager runs. It checks `pulse load` and defers on a busy or unmeasurable host. The service runs with low CPU and I/O priority, a 768 MiB memory limit and a five-minute deadline. Suspended or powered-off machines do no work.

```bash
python3 scripts/rig_practice_service.py install
systemctl --user list-timers rigai-practice.timer
journalctl --user -u rigai-practice.service -n 10
python3 scripts/rig_practice_service.py remove
```

Install again to refresh the snapshot after code changes. Removal stops the timer and service while preserving learning. With default XDG paths, the installed controller also works outside a checkout.

```bash
python3 -I ~/.local/share/rigai/autonomy/practice.pyz status
```

The [controller](../src/rigai/rigtrain/autonomy.py) serializes cycles with a file lock. It atomically replaces a checksummed state file under `~/.local/state/rigai/autonomy`, retains six rollback points and keeps the last 48 compressed cycle reports. A changed compiler hash disables the bank. Preserve the old directory and start with fresh state if changing compilers. The timer never edits the compiler or its own source.

## What changes during practice

1. **Find weaknesses.** The [laboratory](../src/rigai/rigtrain/laboratory.py) generates 18 diverse arithmetic, selection and mixed recurrences. The next cycle favors families with higher failure rates. A deterministic behavioral fingerprint reserves about one quarter of programs for evaluation across cycles. Practice tasks and their subtasks must fall on the training side.
2. **Invent experiments.** The generator splits missed programs into simpler executable exercises. Only observations enter the solver. Each solution has to pass counterexample search, native execution and ten additional independent probes. The learner mines verified program trees, including successful repairs. It never reads the generator's answer tree to obtain a primitive.
3. **Expand the search.** The [miner](../src/rigai/rigtrain/primitives.py) cuts out subexpressions, replacing operands with independent argument slots. One witnessed formula can then apply to different operands, including the preceding result. Learned expressions can be joined and mined again. There are up to 96 fragments of two through four operations. [Packed evaluation](../src/rigai/rigtrain/packed_search.py) checks observation vectors together while preserving signed 64-bit semantics. All candidates still pass through the original typed IR and native verifier.
4. **Select a winner.** Freeze the proposal and draw 24 fresh reserved tasks. Compare both banks twice in alternating order at a 2,400-expansion budget. The challenger must give no wrong answers, preserve every incumbent win and maintain speed across all tasks and shared wins. It must gain coverage or improve both speed measures by at least 8%. Replay up to 16 previous gains and require a second, disjoint 12-task confirmation at the normal 12,000-expansion budget with interventions and fallback enabled. A failed check keeps the incumbent.

The task family is bounded. The stream ABI, primitive arithmetic and the verification criteria remain fixed. Program traces record attempts and counterexamples. There is no neural chain-of-thought training in this experiment.

## First deployment

Three isolated cycles built the initial 96-operation bank. Those bootstrap cycles used the 24-task gate. A separate 48-task full-budget audit validated the bank before deployment. The timer now also requires the 12-task confirmation on future promotions. Its first service run rejected the next candidate for insufficient gain.

| Full-budget audit | Correct / 48 | Wrong | Withheld | All tasks | 41 common wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original search | 41 | 0 | 7 | 15.32 s | 8.01 s |
| New evaluator, empty bank | 41 | 0 | 7 | 13.82 s | 6.51 s |
| After practice | 42 | 0 | 6 | 7.15 s | 1.25 s |

These are local measurements of synthesis and verification wall time. They include unsuccessful searches and teacher calls. They exclude one-time practice, interpreter startup and the separate audit. They say nothing about neural inference, model training speed or the runtime of the generated kernel. Each arm ran twice per task with alternating order. Times sum the per-task means. Half the tasks came from a separate recurrence generator. Every returned program faced ten additional inputs. Finite tests cannot establish universal correctness.

An earlier pilot exposed an overflow alias shared by all three arms. Small operands let an incorrect maximum over a squared input pass the solver's checks. Every arm now receives extra full-width probes. The reported audit used a fresh seed after that fix. On the older 79-task diagnostic suite, the live bank solved 75 tasks and withheld four, retaining every original success.

[Raw audit and frozen bank](../results/rig_autonomy/audit.json.gz) · [Practice records](../results/rig_autonomy/rounds) · [Benchmark](../scripts/bench_rig_autonomy.py)

```bash
python3 scripts/bench_rig_autonomy.py --replay results/rig_autonomy/audit.json.gz
python3 scripts/bench_rig_autonomy.py --out /tmp/rig-audit.json.gz --seed 418302
```

Replay verifies the saved native programs and requires the recorded compiler. A new measurement uses the currently active bank. The benchmark does not change it.

## Independent evaluation

[RigTomorrow](RIG_TOMORROW.md) freezes the current library and compares it with a later copy using fresh, reserved requests. The evaluation reads practice history and never promotes a candidate. The practice timer continues on its own schedule. Use `python3 scripts/rig_practice_service.py refresh` to update a matching installation's packaged code without triggering a cycle or rewriting its units.
