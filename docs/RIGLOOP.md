# RigLoop

This opt-in RigQuality experiment links program search, counterexample generation, a persistent library and a three-round training curriculum. Use it when the task fits a signed 64-bit stream with an aligned input pair, a packed output and an unchanged buffer tail. It leaves the production worker and sealed evaluation suites unchanged.

**Main finding.** Access to an executable specification made the biggest difference. On 216 new four-stage programs, searching the whole grammar with up to six example requests gave 214 correct programs and two wrong ones. The learned 128-candidate search was sensitive to the wording of a request. Keep independent verification in the loop.

## Beyond the pipeline

[Discovery mode](RIG_DISCOVERY.md) can ask an executable teacher its own questions, infer new loop expressions, and reuse learned relationships on other tasks. It recovered all four previous rejections. Pairwise programs can require quadratic work.

## Use it

From the checkout root, set `RIGC_BIN` to an executable Rig compiler, then run

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts"
python scripts/rig_stream.py --interview > /tmp/stream.rig
```

The interview writes a JSON object with an `input` array of pairs to stderr. Run the desired function on those pairs and supply the packed output array on one line of stdin. Repeat for each query. The CLI compiles the chosen program, checks all answers, the returned count, tail and guard, and writes the candidate module to stdout. Exit status 1 means no program matched. This is a finite test of a candidate. Multiple programs can agree on every query.

For a noninteractive two-query run, `python scripts/rig_stream.py` prints the fixed inputs. Pass both lists of returned values with `--compose --answer '…' --check '…'`. The existing 432-program lookup remains the default. When processing many requests, reuse one [Atlas](../src/rigai/rigtrain/atlas.py).

```python
from rigai.rigtrain.atlas import Atlas

catalog = Atlas()
def reconstruct(trusted_function):
    path = list(catalog.query(trusted_function, stress=True, challenge=True))
    return path[-1]  # plan, number of surviving programs, and inputs queried
```

A trusted function takes a tuple of pairs and returns a packed sequence of signed i64 results. It must handle wraparound, empty arrays and repeated inputs consistently. The teacher used for experiments is a [separate Python implementation](../scripts/rigloop_tasks.py).

## What the loop does

1. **Generate whole programs.** A typed [pipeline](../src/rigai/rigtrain/pipeline.py) combines nine filters, eight expressions and up to four stages chosen from ten operators. That gives 799,992 syntactic programs. They include reversal, first differences, adjacent sums, negation, absolute value and five scans. Each lowers to a single Rig function. Reversal swaps elements in place. The other stages operate only on the written prefix. Search simulates candidates cheaply and verifies proposed implementations natively.
2. **Find counterexamples.** [Best-first search](../src/rigai/rigtrain/induction.py) uses a heap of partial rankings to avoid materializing every combination. Public examples eliminate contradictory programs. During training, the counterexample finder tries boundary cases, repeated values and randomized inputs. It deletes rows and simplifies integers while preserving the disagreement. Both labels and rejected solutions are checked by `rigc` on the recorded failures.
3. **Grow a checked library.** [Library.learn](../src/rigai/rigtrain/verified_library.py) ranks with existing macros, tries the predicted program, and can reconstruct a replacement from teacher observations. Each admitted solution passes thirteen native checks against the teacher. Loading checks the compiler fingerprint and replays stored programs. The archive contains typed decisions and receipts. Only training requests may add entries. Checksums detect drift, so use a trusted archive.
4. **Turn mistakes into the next curriculum.** [The generator](../scripts/rigloop_curriculum.py) creates pairs that differ in one decision. Directed examples must change the output on the parent's concrete failure. Refit the readout using the cumulative verified positives and a margin loss on incorrect decisions. Newly acquired stage sequences are available to later search. Weight updates run only on Colab.

Macro mining counts distinct filter/expression roots supporting each sequence of two or three stages. It discards sequences with fewer than three contexts and filters out apparent identities, single operations and duplicates on a small signature suite. The eight highest compression scores can supply additional search frontiers. A reused sequence receives two logit units per saved decision. Every expanded program still counts once against the same budget. This is a ranking heuristic. Short signature tests cannot prove algebraic equivalence.

## Controlled experiment

One Tesla T4 ran a frozen FP16 Qwen2.5-Coder-1.5B-Instruct backbone with v5 and v52 merged in order. A linear readout uses mean and final-token features to score the filter, value and four stage slots. Each arm starts from the same 192 examples and adds 64 pairs per round at depths two, three and four. Each refit uses 96 AdamW steps on all accumulated examples. The three arms match example counts and optimizer steps. Reconstruction has extra teacher and search costs.

- **Random** uses randomly ordered anchors and random one-decision mutations with different behavior.
- **Directed** prioritizes near misses and chooses a contrast using the model's mistake.
- **Recovered** keeps shuffled anchors and targeted contrasts, then synthesizes labels from observations. Only the teacher and verification routines have access to the underlying task. This exploratory arm was added after the initial development results.

The recovered arm found 384 new training implementations in 506 searches, refuting 122 candidates. Of those 384 implementations, 149 used a different program from the generator. An additional randomized search for discrepancies on those 149 found none within 384 teacher calls each. Some differences are ordinary algebraic aliases, such as taking an absolute difference after reversing subtraction.

The training, development and test sets use disjoint filter/expression pairs. Test contracts describe 54 programs containing recurring idioms and 54 excluding those idioms. Their rewrites reuse the same 108 target behaviors. The novelty condition applies to the generator's idioms. Other subsequences can occur during training. The evaluation freezes all proposals before running a separate 15-input native audit. The [full report](../results/rigloop/report.json) records 2,727 distinct compiled finalists, failures and abstentions.

| Checkpoint | Text alone, flat | Two active examples, flat | Two active examples, reuse | Two random examples, reuse | Rewritten, two active with reuse |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shared seed | 9 | 34 | 30 | 24 | 2 |
| Random, round 3 | 26 | 74 | 77 | 63 | 0 |
| Directed, round 3 | 26 | 72 | 73 | 64 | 0 |
| Recovered, round 3 | 29 | 72 | 74 | 55 | 2 |

Each score is out of 108. Each example contains four rows. The learned solver always ranks 128 distinct programs. The final random round with reuse returned 77 correct proposals, 13 wrong and 18 abstentions. Its rewritten counterpart returned six wrong proposals and 102 abstentions. No text-only policy solved a rewritten test request. The best development score came from random rounds two and three at 16/64, up from 5/64. Earliest tie wins, so the [live policy](../scripts/rigloop_policy.py) uses round two of the random arm by default. It achieved 67/108 with reuse on the familiar test view. The training loop keeps every snapshot and never replaces an existing production model.

## Follow-up with a trusted teacher

A broader search can group every program by observable behavior on two inputs. The index rechecks complete outputs after bucket lookup and retains aliases for later questions. This path uses no model. The two initial inputs contain 9 and 18 rows. Each ordinary follow-up has eight rows, chosen from 24 possibilities. When the surviving set is large, the active strategy samples up to 48 candidates for query selection and filters the entire set after receiving the answer.

| Programs | Initial pair | Two random follow-ups | Two active follow-ups | Also check 33 rows | Also try a distinguishing input |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original 108 | 100 | 104 | 108 | 108 | 108 |
| Fresh 216 | 179 | 193 | 215 | 215 | 216 |
| Confirmation 216 | 174 | 188 | 212 | 212 | 214 |

The last two columns build on the active path. The 33-row challenge caught both synthetic truncation controls. The final step privately compares the leading program with up to 16 surviving alternatives and asks the teacher at most one more question if it finds a disagreement. This step was designed after observing a remaining error on the fresh set. The confirmation set was generated afterward, excludes the previous programs, uses four stages and omits the recurring idioms. It required 1,088 teacher calls. Two wrong answers remained. In 156 cases several syntactic programs still agreed with the evidence. Keep these exploratory scores separate from general coding accuracy and from the smaller 128-proposal budgets.

The [follow-up report](../results/rigloop/atlas.json) includes a shorter starting pair and the eight formerly unsupported requests. Reversal, adjacent differences, adjacent sums and suffix sums now work. Sorting, global deduplication, clipping and truncation were rejected. Both the original data format and the families of operators are supplied by the experiment.

## Reproduce

CPU replay requires the compiler recorded in the archive and no model downloads. The compact [frozen artifact](../results/rigloop/frozen.json.gz) contains model scores, all round libraries, training examples and contrast traces. The separate readout weights stay in the local checkpoint directory.

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts"
python scripts/bench_rigloop.py --out /tmp/loop.json
cmp /tmp/loop.json results/rigloop/report.json
python scripts/bench_rigloop_atlas.py --out /tmp/atlas.json
python -m pytest -q tests/test_rigloop.py tests/test_rigquality.py
```

On Colab, use the same local model, adapters, compiler and adjacent standard library as [RigQuality](RIGQUALITY.md). The runtime versions and weight hashes are recorded in the report.

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts" OMP_NUM_THREADS=2
python scripts/fit_rigloop.py --base /content/model --adapters /content/v5 /content/v52 --rigc /content/build/rigc --out /content/trained
python scripts/bench_rigloop.py --data /content/trained --pack /content/frozen.json.gz --out /content/report.json
python scripts/rigloop_policy.py --base /content/model --adapters /content/v5 /content/v52 --rigc /content/build/rigc --data /content/frozen.json.gz --heads /content/trained/heads.pt --out /content/live_run
```

The [live check](../results/rigloop/smoke.json) used a fresh Colab process and twelve extra training requests. The limited two-example search passed six. With the training teacher available, library acquisition verified all twelve and reloaded 460 entries, up from 448. The training teacher can be queried many more times than the two-example search. This check is for integration, outside the test scores.

For custom requests use `StreamPolicy` with the loaded CUDA backbone (the inner Qwen model), right-padded tokenizer, archive, readout weights and compiler. Call `propose` with the contract and an optional public example function via `ask`. Use `Library.learn` only with a trusted training teacher.
