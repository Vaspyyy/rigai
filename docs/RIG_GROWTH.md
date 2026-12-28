# What happens when Rig writes its own interview?

A teller can keep a large reference book and pull a few pages onto the counter for one customer. A harder task is figuring out which questions to ask. Two customers can have the same balance today but require different treatment tomorrow. Can the teller ask a short sequence of questions that reveals the difference, write down a procedure that works, then get better at choosing questions?

Rig can do this for a restricted family of stream programs. The strongest result is better coverage after one round. The six-round study found no acceleration. Everything here runs as local CPU experiments with the existing Rig compiler. The model weights, compiler syntax, sealed morning exam and Colab jobs are unchanged.

## RigMemory

The original [language](RIG_LANGUAGE.md) had 24 slots. The [archive](../src/rigai/rigtrain/word_memory.py) stores a shared expression graph. Each entry encodes the operation or earlier word, the argument binding and the practice support as variable-length integers. Loading verifies references, expanded sizes, behavior fingerprints and canonical encoding. Ordinary arithmetic and public transactions determine which words can explain a problem. Support from verified examples and later reuse breaks ties. This is a simple learned ranking signal. The extra filtering is deterministic.

After a bank miss, each candidate binding must explain a complete group of public transactions to earn a vote. This matters when many calculations initially return zero. In a development replay a useful word was crowded out by 256 checks. With complete-group filtering it passed on check two. The retrieval step asks no extra questions. It scans archive blocks, brings dependencies along and rewrites indices for the existing solver. The working set is at most 24 words. More stored words still mean more screening work.

The [service](../src/rigai/rigtrain/word_service.py) uses a separate memory.gz after upgrading an existing state. The original state.gz remains available to the original experiment. Twelve lessons can yield up to four new words per round. Two independent 16-task admission panels require at least three and two gains respectively, no lost answers and no incorrect submissions. Every protected answer from earlier rounds is checked again. A deferred retention sweep saves completed checks and resumes against the same parent and proposal. A rejection starts a new market. Rollback pauses and restores the preceding language.

The [26-word audit](../results/rig_growth/memory/report.json) compared the same frozen notebook, the same search settings and 128 new laws from familiar markets. The first 24 words solved 101. Filling 24 slots newest first with dependencies solved 102, gaining seven and losing six. Searching the archive solved 108 with seven gains and zero losses. It selected at most four words at once. The archive used 7,532 public queries versus 7,434 for the first 24. Performance comparisons here concern correct answers, with no speed claim.

The [49-word follow-up](../results/rig_growth/expanded/report.json) drew 240 cases across 15 market levels and solved 211. After [excluding 34 fingerprints](../results/rig_growth/expanded/fresh.json) that recurred from the first audit, the archive solved 181 of 206. The first 24 solved 75 and the most recent dependency-closed 24 solved 99. The full archive gained 106 over the first 24 with zero lost answers and zero wrong submissions. It used 12,188 queries versus 10,728. Markets were selected because Rig had already promoted something in them. Compare policies on the same panel. These figures do not estimate success on a completely unfamiliar market.

## RigInvent

The [procedure learner](../src/rigai/rigtrain/procedure.py) observes a black-box stream with two signed 64-bit inputs per transaction. The first input selects debit or credit by sign. The second gives an amount. A hidden branch chooses a register to update, emits its new value and chooses the next state. There are two registers, initially 3 and 7. A branch can add or subtract the amount in either register, or write the amount minus the other register. All arithmetic wraps.

Rig chooses the state graph, branches, register routing and cycles. The register count, test on sign and six arithmetic actions are supplied. This extends symbolic search beyond fixed pipelines while retaining a defined hypothesis class. The [eight-state example](../results/rig_growth/example.rig) uses both registers and cross-register updates. The fixed alternating interview abstained on that teacher. The learned interview recovered the program. The test reproduces it with the delayed case seeded by 5051801107418129439 at depth four.

Two complementary calibration walks measure how varied the answers are on each side. Every history up to depth four then gets two diagnostic continuations. Distinct signed balances on probes with increasing magnitudes allow the learner to deduce actions. Ambiguity causes abstention. Histories with identical continuation responses are merged only when both successors agree. An unknown successor also causes abstention. Lowering emits ordinary typed Rig blocks. There is no injection of teacher source into the program.

The [examiner](../src/rigai/rigtrain/procedure_exam.py) generates separate reference graphs. Each state can be reached within three events at the default depth. The examiner traverses the reachable product of the proposed and reference graphs and checks both outgoing actions at every pair. Identical actions imply identical register values for all histories under this arithmetic model. Separately, the compiler runs each distinct proposed implementation against a second arithmetic interpreter on empty, signed-boundary and longer randomized streams. The graph check covers the model. The native tests sample compiler behavior. Real external teachers only expose public examples and have no such equivalence guarantee.

## RigMeta and RigGrowth

[Practice](../src/rigai/rigtrain/probe_search.py) changes the interview used to find programs. A candidate chooses a first diagnostic sequence, a second sequence conditional on whether the first action trace changed, and whether to orient the sequences using calibration. It can change the sign order or an individual event, copy a continuation, switch orientation or start over. Training scores come from 64 practice graphs. Each strategy evaluates 16 distinct interviews, including its initial one. The three strategies are mutation from the incumbent, mutation from a fixed starting point and random search from the incumbent. They each use 65,536 public practice calls. The search implementation itself stays fixed.

[Promotion](../src/rigai/rigtrain/growth.py) compares the warm candidate to the incumbent on 128 new validation cases. It requires a one-sided paired sign test at 5%, no incorrect submissions and retention of every previously protected gain. The sign test is a per-round selection rule. Repeated trials permit false promotions. This experimental policy can trade some solves for more gains on the validation panel. The separate bank and language gates still veto any loss.

Only after the choice is fixed does the experiment draw three exam seeds. A graph fingerprint assigns an exact graph permanently to one of practice, validation, ordinary exams, reversed exams or switching exams. Fresh draws are deduplicated within each panel. Different graphs may implement equivalent behavior. The ordinary exam mixes arbitrary graphs with rules where one sign usually resets dormant accounts. The reversed exam mirrors that bias. The switching exam changes which sign is informative between states. The generator and verification path are separate from synthesis, but this is still an in-house benchmark. The mirrored family informed design during development. No recorded exam outcomes feed the next lesson.

### Six rounds

The [frozen study](../results/rig_growth/study/report.json) compares all arms on the same fresh problems each round. Each attempt used 64 calls and 482 transactions. This matches the information budget. The computational cost of search and native verification can vary.

| Interview | Ordinary / 576 | Reversed / 288 | Switching / 288 |
| --- | ---: | ---: | ---: |
| Fixed alternating | 254 | 18 | 215 |
| Constant runs | 251 | 22 | 209 |
| Start over and learn | 287 | 33 | 212 |
| Inherit and search randomly | 320 | 74 | 210 |
| Inherit and mutate, before gate | 321 | 80 | 210 |
| Promoted at end of round | 321 | 85 | 209 |

One promotion in round one, then five rejections. Against the alternating policy the promoted strategy gained 99 and lost 32 ordinary cases. It gained 73 and lost six on reversal, and gained 34 and lost 40 on switching. It emitted zero wrong answers across these panels. Remaining misses were abstentions. Matched random search also benefits from the inherited winner. Its near tie on ordinary cases leaves the incremental benefit of mutation unresolved.

For a direct measure of learning progress, each round compares the warm candidate with its own starting point, then does the same for the cold candidate on the same exam. The sum of ordinary gains was 14 after inheritance and 33 after a fresh start. The difference was −19 across six panels. Inheriting a higher score can leave less room to improve. One trajectory and a fixed interview search space cannot establish compounding growth.

### Testing another limit

The [length experiment](../results/rig_growth/study/lengths.json) repeated the winning patterns on 384 additional graphs, 128 per exam family. Calls stayed at 64. Longer histories cost more transactions.

| Events per continuation | Transactions per problem | Correct / 384 | Lost vs four |
| ---: | ---: | ---: | ---: |
| 4 | 482 | 194 | 0 |
| 8 | 730 | 232 | 0 |
| 16 | 1,226 | 234 | 0 |

Eight gained 38 answers. Doubling again gained two more. The deployment command defaults to eight and exposes the length. The study and scheduled search still use four for fixed-budget comparisons. Longer continuations can change which conditional branch executes. The zero losses here are empirical.

## Remaining limits

| Constraint | Role and remaining cost |
| --- | --- |
| 28 bank skills and 24 words | Working sets. Retrieval can miss useful entries. The old frozen decoders still enforce their original widths. |
| 138 available bank lessons | The current generator filters 192 formulas down to 138. Once exhausted, it needs a broader source of lessons. The separate word and procedure learners can continue. |
| 128 transition trials, 4 joins, 96 fits, 64 bank questions, 256 macro checks | Work budgets. These can cause abstentions. Full-history filtering addresses a demonstrated failure without increasing the public question allowance. |
| 3 market levels, 6 levels of expansion, 63 arithmetic nodes, 32 address slots | The market restarts after three levels. Expanded trees and state memory remain bounded. Changing these affects lowering or the validated language. |
| 2 registers and binary events | Procedure invention has a fixed vocabulary of actions. At four diagnostic events the policy class has 2,048 programs. The history tree grows exponentially with depth. |
| 96 older discovery primitives with up to 4 operations | Older discovery can replace entries. Its history retains 48 reports. A faster timer could evict the start of the already sealed overnight comparison. |
| 5 minutes, 768 MiB, low priority, CPU only | Per-service resource protection. Busy hosts defer work. Archive scans, retention time and disk usage can grow even with bounded working sets. |

## Run and inspect

Use the repository root with a matching Rig compiler and pulse on PATH. Set RIGC_BIN when needed.

```bash
export PYTHONPATH=src:.
python3 scripts/rig_language.py replay --output results/rig_growth/memory
python3 scripts/rig_language.py replay --output results/rig_growth/expanded
python3 scripts/rig_language.py rescore --output results/rig_growth/expanded --exclude results/rig_growth/memory
python3 scripts/rig_growth.py replay --state results/rig_growth/study
python3 scripts/rig_growth.py report --state results/rig_growth/study
python3 scripts/bench_rig_limits.py --state results/rig_growth/study --replay
python3 scripts/rig_growth.py run --rounds 6 --state "$(mktemp -d)"
python3 scripts/rig_stream.py --discover trusted_module:callable --invent
```

The discovery command imports trusted Python into its own process. It checks all public replies plus two admission probes against the compiled program before printing source. Default deployment uses up to 66 calls. Use `--no-practice` to select the fixed interview, `--invent-depth` to change the history tree and `--invent-length 4` for the study's diagnostic length. Each new tree level doubles the number of histories at that level. The signed diagnostic sequence requires depth plus length at most 30.

The independent bank, language and growth timers now default to a 15-second rest **after completion**. The previous half-hour rest was a conservative scheduling choice. Fifteen seconds is a tunable rest between jobs. Busy-machine checks, locking, atomic state replacement and operator pause remain in effect. The separate discovery timer keeps its original cadence. Installation takes an immutable copy. Refresh updates compatible code without changing an installed interval. Each command below is independent.

```bash
systemctl --user list-timers 'rigai*'
python3 scripts/rig_practice_service.py install --growth
python3 scripts/rig_practice_service.py pace --growth --interval 15
python3 scripts/rig_growth.py status
python3 scripts/rig_growth.py pause
python3 scripts/rig_growth.py resume
python3 scripts/rig_growth.py rollback
```

Use the same pace command with `--bank` or `--language` for the other timers. Rollback restores a prior promotion and pauses. The growth replay reconstructs all practice and exams from stored seeds, verifies promotion history and checks the active policy. An archive replay reconstructs the latest archived promotion and the frozen comparison. The older language format has its own replay path.
