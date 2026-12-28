# Learning how to teach RigBank

Suppose a customer deposits €5, then €7. One bank reports €19 because it doubles each later deposit. A second bank also pays a bonus based on the old balance. Which lesson belongs in the last slot of a teller's notebook? Practicing the doubling rule helps at both banks. Practicing the bonus first may be useless until the teller knows how to double the deposit.

The [teacher](../src/rigai/rigtrain/bank_teacher.py) estimates which other accounts a lesson will unlock. It can change the textbook given to [RigBank](RIG_BANK.md). The student still has to discover the rules from transactions, compile the programs and earn promotion. These are synthetic signed-integer programs. The experiment changes the teaching policy and the student's notebook. It trains no neural weights.

## Results

The [first experiment](../results/rig_curriculum/report.json) and [confirmation](../results/rig_curriculum/confirmation/report.json) graded separate sets of 12 classrooms. Each classroom started with identical copies of a student, offered the same set of 32 textbooks to the planners and used 32 new problems. The confirmation kept the first experiment's teacher frozen and drew new textbooks and problems.

| How the six new slots were filled | First 384 | Next 384 | Related, 480 | Distant, 288 |
| --- | ---: | ---: | ---: | ---: |
| No extra lessons | 77 | 67 | 124 | 20 |
| Original practice order | 118 | 93 | 185 | 26 |
| Teacher with skill values shuffled | 111 | 95 | 175 | 31 |
| Learned teacher | 123 | 101 | 191 | 33 |
| Equal credit per newly solvable problem | 133 | 103 | 210 | 26 |
| Frequency of the inventor's ingredients | 124 | 104 | 203 | 25 |
| Read six formulas directly | 123 | 105 | 195 | 33 |

**The learned teacher did better than the original order in both runs. The evidence is inconclusive.** It gained 24 answers and lost 19 on the first exam, then gained 29 and lost 21 on the second. The paired 95% bootstrap intervals for the net gains were −2 to +12 and −2 to +18. Each resample draws whole classrooms within each initial notebook size. There were only three classes per size in each run, so these intervals are approximate. No comparison shows that the added calibration reliably beats counting frequent ingredients.

Equal credit was the strongest method in the first experiment. We tested that observation separately in the confirmation. It beat the original by ten answers, with a paired interval of +1 to +19. Its two-answer lead over the calibrated teacher came from a single classroom. They picked the same book in nine of twelve confirmation classrooms. This is a reason to compare simpler policies in future rounds.

Every student had the same ceiling of 18 products and six new verified skills per classroom. Over both exams the learned teacher's students used 263 products and 32,600 public calls during practice. The original used 267 and 33,175. Both added 144 skills. This comparison excludes the extra computation for planning, testing teachers and replaying programs. It measures coverage at the same student limits. It establishes no speedup.

### One shared mistake

All seven methods submitted the same wrong answer on one first-exam problem. A bank remembering the last eight deposits looked like one that remembers all deposits. There were no wrong submissions on the second exam. Unsolved cases otherwise represent abstentions.

The [deployment check](../src/rigai/rigtrain/bank_guard.py) added after the audit tries up to twelve groups of possible deposits for a joined rule that predicts permanent memory. It looks for two histories where only the opening deposit differs and that difference persists through a long common suffix. If the teacher contradicts the prediction, Rig tests every supported window against all public observations. It emits a correction only when exactly one window fits and compiled Rig agrees. The existing 64-call cap applies.

Rechecking the learned teacher's 768 cases with this change preserved all 224 correct answers, corrected the one mistake and left 543 abstentions. This is a regression check on known data. The figures above and the frozen research solver remain unchanged. The additional check applies to user-facing `--bank` synthesis and skips rotating time keys and rules with an explicit window.

## How a teaching method earns promotion

1. **Study demand.** Rig invents practice customers independently of the test generators. For each of 192 possible two-operation rules, it observes the results of 102 pairs of transactions. It indexes combinations that give the same balances. One customer can have several equivalent solutions. Two complementary skills may be required together. An index match is only a prediction.
2. **Learn lesson values.** The first candidate sees two batches of 384 practice products. Later candidates add one batch at a time and keep the latest four. The teacher counts how often new lessons would make other problems solvable, accounting for the student's existing skills and equivalent solutions. It tries giving problems needing two new skills 0, 1, 2 or 4 times the credit of a single skill. Four folds keep identical sets of solutions together. On each fold, simulated students with 0, 6 and 12 skills choose among ten books. The winning weight maximizes predicted problems solved on the omitted folds.
3. **Choose a textbook.** Each book is a seed for the unmodified practice generator. The planner forecasts the first six successful repairs in each book, scoring each customer at most once. Only the chosen seed reaches the student. The original method takes the first seed. The frequency comparison counts the inventor's ingredients directly. The shuffled control permutes the credit assigned to available skills. The direct-reading control bypasses practice and samples formulas.
4. **Test teachers on real students.** The [school](../src/rigai/rigtrain/bank_school.py) compares the incumbent and challenger on three pairs of student copies, starting empty, with the first six skills available and with the current notebook. Early rounds can repeat a starting level with different textbooks. It reserves a fifth of the practice update fingerprints for teaching checks and excludes the products previewed and studied for these comparisons. Each class gets 48 problems after teaching. A challenger needs wins in at least two classes, at least three net additional correct answers and zero wrong submissions. Alternative six-slot notebooks can trade answers in this comparison.
5. **Test the live student separately.** The winning teacher chooses from another fresh catalog. Only after the student finishes practice does Rig draw its normal promotion and confirmation banks. Both require gains, zero losses and zero wrong submissions. Earlier promotion wins must still pass. Rejecting a teacher leaves the incumbent in charge. Rejecting a student leaves the previous notebook active.
6. **Keep the exams separate.** The research run starts a new school for three rounds. The first teacher won two classes and gained seven answers while losing four. The next two challengers tied and lost respectively. All three student notebooks passed. The external comparison then used the four starting notebooks from the [prior service experiment](../results/rig_bank/service/freeze.gz) with 0, 6, 12 and 18 skills. It excluded all 281 distinct prior exam update fingerprints. The confirmation excluded those plus all 384 first-exam fingerprints. The sets were drawn without replacement, so compare policies within each exam. Behavioral fingerprints can miss semantic equivalences.

## Local operation and replay

Use the repository root, an executable Rig compiler, and `pulse` on PATH. Set `RIGC_BIN` if needed.

```bash
export PYTHONPATH=src:.
python3 scripts/rig_bank.py status
python3 scripts/rig_bank.py replay-teacher
python3 scripts/bench_rig_curriculum.py replay --output results/rig_curriculum
python3 scripts/confirm_rig_curriculum.py results/rig_curriculum --replay
```

The first replay checks the latest local teaching decision and the resulting student trial. The [full benchmark](../scripts/bench_rig_curriculum.py) replays the three teaching rounds, rebuilds each textbook and notebook, regenerates the exams and verifies the paired scores. The [confirmation](../scripts/confirm_rig_curriculum.py) reads the first freeze and repeats the comparison with its independent seeds. Both commands support `--jobs 1` through `--jobs 4`.

```bash
work="$(mktemp -d)"
python3 scripts/bench_rig_curriculum.py run --state "$work/school" --output "$work/exam"
python3 scripts/confirm_rig_curriculum.py "$work/exam"
```

The user service runs a single bounded CPU cycle when the machine is quiet, then waits 15 seconds by default. The state file commits teacher and student decisions together. `pause` and `resume` govern both. `rollback` restores the preceding student and pauses. `reset-teacher` clears the teaching history and pauses while preserving the student's notebook. The original study stopped at 28 skills. The service now switches to [a working set and archive](RIG_MEMORY.md) at that point. Six consecutive student rejections trigger a rest followed by automatic retries.

The first live service run after the upgrade rejected its own challenger. Its class scores were 10 to 10, 5 to 9 and 11 to 9, with the challenger listed second. The incumbent taught six more skills, growing the notebook from 18 to 24 and gaining seven new transfer answers while retaining all 32 earlier wins. The research teacher was never copied into the live state.
