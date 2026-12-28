# RigLanguage

A teller studies twelve account rules. Each ends with a different adjustment, but several use the same calculation underneath. The teller works out the common calculation, writes it once with two empty spaces for its inputs, and starts using it as a new word. The next class can use that word to define another one.

Rig now does this inside its symbolic program search. The [inventions](../src/rigai/rigtrain/lexicon.py) are checked expression trees with two parameters. Each word combines two one-operation arguments using either an arithmetic operation or a previously invented word. Calls can change both arguments. The compiler expands them into ordinary Rig before execution. The Rig source syntax, compiler, model weights and general coding worker are unchanged.

## An actual invention

In the [frozen language](../results/rig_language/freeze.gz), Rig invented these words in successive rounds. The numbers are zero-based dictionary positions. Here `s` is the current balance and `x` the new deposit. Operations use wrapping signed 64-bit arithmetic.

```text
word2(s, x) = s * x - max(s, x)
word7(s, x) = word2(max(s, x), s * x)
word9(s, x) = word7(s + s, min(s, x))
```

On problem 21 from the third audit panel, Rig used `word9(x - s, s + x)`. This expands to a tree with 31 arithmetic operations. The problem also required three rotating accounts and a deposit formed by XOR of the incoming columns. The [78-line emitted Rig program](../results/rig_language/example.rig) passed native checks against a separate Python ledger. This example counts operations in the expanded tree, including repeated subexpressions. It measures neither runtime nor intelligence.

## What the experiment found

The [main audit](../results/rig_language/report.json) froze the notebook, the learned definitions and the controls before generating 160 problems. All rows used the same 46-rule [generation 9 notebook](RIG_MEMORY.md). Each column contains 32 different complete update laws. Each version had the same cap of 64 public queries. The first three panels use new inputs to calculations that recur in the practice population.

| Search policy | First generation | Second generation | Third generation | Unrelated market | Ordinary RigBank |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen notebook | 0 | 0 | 0 | 0 | 14 |
| Four words using primitive operations only | 32 | 0 | 0 | 0 | 14 |
| Twelve words with scrambled arguments | 0 | 0 | 0 | 0 | 14 |
| All twelve learned words | 32 | 31 | 29 | 0 | 14 |

**The later words supplied 60 additional answers.** All twelve words appeared in successful programs. No version submitted an incorrect answer. All other outcomes were abstentions. The four misses on related problems reached the search limit without a fitting macro. The unrelated market used new hidden calculations drawn from the same generator. Rig gained nothing there or on ordinary RigBank.

For each of the 92 new correct answers, the old one-join search also failed a stronger check. Even with all 192 old formulas, the terminals and one-operation expressions available at once, no pair combined under a single supported operation could match the target on the 102 test inputs. A disagreement on that grid rules out an exact match within that enumerated family. This says nothing about other ways of writing the same programs.

### Could Rig learn the unfamiliar market?

The [adaptation study](../scripts/confirm_rig_language.py) copied the original 12-word teller. The first audit had already revealed that this market was hard. The follow-up supplied that market to the practice generator and withheld its old exam from the learner. The copy got three rounds of new practice and the usual admission tests. It learned twelve more words. The new test was drawn after freezing the copy and excluded every complete law from the earlier audit.

On the [same 32 fresh problems](../results/rig_language/adaptation/report.json) the original solved zero and the adapted copy solved 30, abstaining twice. The copy kept all 159 earlier protected wins in the first round and all 216 accumulated wins going into the third. The adapted dictionary remained isolated from the live service.

## How a word earns admission

1. The [private generator](../src/rigai/rigtrain/lex_world.py) draws four recurring calculations per market level. It composes them into increasingly deep families and hides each calculation behind varied final adjustments in practice. The learner receives only callable transaction oracles. The reference generator has its own arithmetic and substitution code. Both sides share a designed family of tasks.
2. The learner probes each customer on pairs of transactions. It uses addition, subtraction and XOR inverses to search for shared inner expressions. It scores candidates by how many tree nodes would be saved across distinct programs, charging for the definition and its uses. It requires two or more distinct programs and checks each supporting solution with the interpreter and compiled Rig on more streams. Only acyclic references to earlier words are legal.
3. [Discovery](../src/rigai/rigtrain/lex_search.py) keeps a successful bank answer. Only an ordinary no-join miss can reach the new search. It tries up to four account groupings, uses a public witness to filter 289 argument bindings per word per grouping, and checks at most 256 surviving expressions and 96 history fits. The full public transcript, collision probes, history checks and native execution still have veto power.
4. [Practice](../src/rigai/rigtrain/lex_practice.py) freezes up to four additions before drawing a 16-problem gate and a separate 16-problem confirmation. It requires at least three gains and two gains respectively, zero losses, zero wrong submissions and successful rechecks of all protected wins. Rejecting a proposal leaves the current dictionary active and records the tested fingerprints. Promotion is for a group of words.
5. The three live rounds gained 30, 30 and 31 answers. Retention before each promotion was 68/68, 98/98 and 128/128. The regression suite also rechecks all 159 final wins on fresh private transactions. The [audit](../src/rigai/rigtrain/lex_audit.py) retains the original draws, decisions, control dictionaries and [individual scores](../results/rig_language/audit.gz). Its replay reconstructs the practice path as well as the final programs.

## Limits

This is a deliberately structured benchmark of reusable abstractions. The generator provides related lessons in a useful order, and the search already knows how to bind pairs of one-operation expressions and invert the final adjustments. The learned definitions and argument choices come from examples. A single market and its follow-up give limited evidence about other markets. Finite fingerprints can miss semantic differences, and private streams can miss bugs. Independent replication across more markets and a broader source of practice programs are important next tests.

The scrambled control keeps the root operators, dependency graph and number of possible bindings while randomizing the arguments. It controls for the additional search space. Work performed varies with early stopping. Across the 96 related tasks, the frozen solver used 4,512 public calls and the learned one used 5,786. The latter screened 188,139 bindings. More expressive formulas do not establish a speedup or exponential growth in general coding ability.

## Operation

Use the repository root, an executable Rig compiler and `pulse` on PATH. Set `RIGC_BIN` if needed.

```bash
export PYTHONPATH=src:.
python3 scripts/rig_language.py status
python3 scripts/rig_language.py replay --output results/rig_language
python3 scripts/confirm_rig_language.py results/rig_language --replay
python3 scripts/rig_language.py audit --output "$(mktemp -d)/exam"
```

The first `rig_language.py run` pins a snapshot of the current bank. Use `--bank-state DIR` to choose another initial notebook and `--state DIR` for an independent language. Subsequent rounds never read later changes to the live bank. `rig_stream.py --discover trusted_module:callable --language` uses that pinned bank plus the promoted dictionary. Add `--no-practice` to use the exact same bank without macros. The original `--bank` mode still uses the independently evolving bank.

The [expandable archive](RIG_GROWTH.md) succeeds the 24-definition experiment. The timer now waits 15 seconds after each completed cycle by default. Busy machines and lock contention defer work. Rejections switch markets, as does completing all three levels. A lookup can select up to 24 definitions including dependencies. Updates still have depth at most six and at most 63 arithmetic nodes. The original state and historical replay format remain available. No Colab credits or local GPU training are involved.

```bash
systemctl --user list-timers rigai-language.timer
python3 scripts/rig_language.py pause
python3 scripts/rig_language.py resume
python3 scripts/rig_language.py rollback
python3 scripts/rig_practice_service.py remove --language
```

These are separate management actions. Rollback pauses the service and restores the previous language. Removing the timer preserves saved state.
