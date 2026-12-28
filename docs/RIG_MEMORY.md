# Managing a full RigBank notebook

A teller has room for 28 handwritten rules on the desk. A customer sometimes needs two rules the teller put away months ago. In one real test problem, the teller had to compare two amounts and keep the smaller one.

* The first amount is the larger of the deposit and twice the old balance.
* The second amount is the deposit plus the square of the old balance.

With a balance of 5 and a deposit of 7, those amounts are 10 and 32. The new balance is 10. In [exam problem 94](../results/rig_memory/audit.gz) the accounts also rotated every six transactions and the deposit came from subtracting two inputs. The original notebook could handle it. After rearrangement both rules were in the archive and the desk alone failed. Rig retrieved both rules and passed the independent checks.

[RigLanguage](RIG_LANGUAGE.md) takes a snapshot of this notebook and learns new operations that can call earlier inventions. It has its own service and independent exams.

## Where 28 came from

[Packed multiplication](../src/rigai/rigtrain/packed_search.py#L95) tries at most 48 different left operands. [The bank join](../src/rigai/rigtrain/bank_search.py#L53) reserves room for the previous balance, the incoming amount, zero and 17 one-operation expressions. That leaves 28 places for learned two-operation expressions. Equal values on the examples can reduce the actual count. Raising only the notebook limit could miss a product of two terms beyond the cutoff. Raising both limits would increase the work of searching. The limit is a software choice.

The [archive](../src/rigai/rigtrain/bank_recall.py) uses the stable ordering of 192 expressions to encode membership in 192 bits, serialized as 48 hexadecimal characters. That size covers the archive payload alone. The desk, compiler and source fingerprints, logs, retention cases and rollback history all take additional space. The extended practice generator currently offers 138 two-operation expressions that depend on both inputs on its probe grid. This remains a finite symbolic language.

## Three live practice rounds

The CPU service started from generation 6 with a full desk and 47 protected wins. Each row describes one successive attempt, including the independent testing that decided admission.

| Round | New rules | Old rules moved off desk | Gains on first 64 | Gains on second 64 | Earlier wins rechecked | Known after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 7 | 6 | 3 | 5 | 5 | 47/47 | 34 |
| 8 | 6 | 2 | 4 | 2 | 57/57 | 40 |
| 9 | 6 | 1 | 4 | 1 | 63/63 | 46 |

All three students passed with zero losses and zero wrong submissions on both panels. Each proposal is judged as a group. Some new rules may contribute nothing on either panel. All three teaching challengers failed their separate election. The existing teacher remained in charge. The [regression test](../tests/test_rig_memory.py) also checks the final 68 protected wins against fresh private streams.

## What made a difference

The [independent audit](../results/rig_memory/report.json) froze the students and teaching receipts before drawing 192 fresh synthetic bank problems, excluding 1,049 update fingerprints from prior published exams. Every row faced the same inputs and private probes. Gains and losses compare each row to the first one, problem by problem.

| Policy | Correct | Gained | Lost | Wrong | Abstained | Public calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original 28 rules | 23 | 0 | 0 | 0 | 169 | 9,332 |
| Newest 28 only | 38 | 28 | 13 | 0 | 154 | 9,548 |
| Teacher's preferred 28 only | 24 | 7 | 6 | 0 | 168 | 9,356 |
| Newest 28 with recall | 53 | 31 | 1 | 0 | 139 | 9,748 |
| Teacher's preferred 28 with recall | 54 | 31 | 0 | 0 | 138 | 9,760 |

**Retrieval mattered most.** Turning it on for the teacher's desk recovered 30 answers and lost none. Four of those returned programs combined two archived formulas. With recall, the two orderings differed on just one outcome. Without recall the teacher's ranking performed worse than keeping the newest rules. The ranking estimates demand from practice, which can differ substantially from this exam. We have little evidence for preferring it over simple replacement with recall.

These controls use the same acquired lessons. They isolate access to those lessons at inference. They do not compare different learning histories or rule out an equally effective search over all possible formulas. Older exams used a different mix of arithmetic and account rules. Compare rows within this audit only. Fingerprints on finite grids and private checks can miss equivalent formulas and errors.

## How it works

1. [Teaching](../src/rigai/rigtrain/bank_consolidation.py) continues at capacity. The third classroom in the election starts with 22 rules so both teachers have six free slots. The elected teacher estimates which textbook would help given everything in storage. The extended generator offers unknown rules and can combine a new lesson with an old one.
2. [Practice](../src/rigai/rigtrain/bank_memory.py) asks for an easier lesson after a miss. A rule has to be rediscovered from public transactions, pass the private interpreter and native tests, then repair the harder problem. The teacher estimates the number of practice customers who would lose their last working method if each rule moved off the desk. It moves the least costly rule and recalculates, accounting for substitutes and pairs. Repetition stops at 28.
3. [Recall](../src/rigai/rigtrain/bank_recall.py) uses cached public answers. It screens up to eight transactions per candidate account grouping for compatible pairs, including two archived factors. It picks a single working set and runs the normal guarded solver. At a requested limit below 64 public questions it uses the desk alone. The screen is heuristic and can miss the right rule.
4. Every method gets at most 128 original transition trials, four full joins, 96 history fits and 64 public calls per problem. Both recall methods also ran 670 preliminary screens across the exam. These screens do extra arithmetic over the larger inventory. The deployed version used 428 more calls than the frozen one as more proposals reached verification. No speedup was measured.
5. The student must gain at least two answers on the first 64 and one on a fresh 64. Losing any previously solved answer on either bank, submitting a wrong answer or losing a protected win vetoes promotion. Rejected exams are excluded from future attempts. After six consecutive student rejections the service now rests and retries. Exhausting the available lessons still stops proposals. The sealed RigTomorrow exam and neural training remain separate. [RigGrowth](RIG_GROWTH.md) describes the separate expandable language and procedure experiments.

## Verify or run

From the repository root with a matching Rig compiler and `pulse` on PATH, set `RIGC_BIN` if needed.

```bash
export PYTHONPATH=src:.
python3 scripts/rig_bank.py status
python3 scripts/rig_bank.py replay-teacher
python3 scripts/rig_bank.py replay --output results/rig_memory
python3 scripts/rig_bank.py audit --output "$(mktemp -d)/exam"
```

[Audit replay](../src/rigai/rigtrain/bank_memory_audit.py) uses the [frozen state](../results/rig_memory/freeze.gz) and original draws. It rebuilds the three teaching and practice decisions, regenerates the exams and compares every recorded score. A new audit reads the previous exam exclusions when run from this repository. A standalone bundle without those earlier files records zero historical exclusions. The local service keeps 48 rounds of receipts.

The [service controls](RIG_BANK.md#unattended-operation) also apply to the archive. Rollback restores the previous desk and archive together and pauses practice. The `--bank` discovery command reads the current notebook. The service runs a fixed snapshot. After a compatible code update use `python3 scripts/rig_practice_service.py refresh --bank` to replace the installed snapshot. Incompatible core fingerprints require separate validation.
