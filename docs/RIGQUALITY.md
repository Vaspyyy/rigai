# RigQuality

Rig can use its compiler to choose questions, generate complete implementations, and check whether an evaluation can tell different algorithms apart. This experiment targets small stream kernels. The [training speed study](RIGTRAIN_COMBINATIONS.md) still measures 2.52× end to end. These new numbers measure correctness under different input and verification budgets.

[RigLoop](RIGLOOP.md) adds up to four sequential operations, an interactive example protocol, train-only library growth and a three-round Colab curriculum. The results below describe the original single-stage experiment.

## What to use

- **An executable specification is available.** Run it on a distinguishing input. The [stream catalog](../src/rigai/rigtrain/behavior.py) can identify a matching program among 432 with one call. Use a second, independent input to catch some unsupported functions. Keep the existing verifier.
- **Only short examples are available.** Use the language model to rank plausible programs. Ask about the three-row input that best separates them. Repeating this beats random examples at the same budget.
- **Only prose is available.** Offer the model type-compatible choices, lower the selected plan, and verify. Keep an unrestricted path for other algorithms. The fitted readouts overfit their training language severely.

### One call to a trusted implementation

The input consists of aligned signed 64-bit pairs. The function packs the output in order, preserves the unwritten tail, and returns its length. Arithmetic wraps. The caller supplies correctly sized disjoint buffers.

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts"
# Set RIGC_BIN to the local Rig compiler.
python scripts/rig_stream.py
# For a source routine that copies positive left values, the first answer is
python scripts/rig_stream.py --answer '[38,38,86,41]' > /tmp/stream.rig
```

The first command prints two lists of input pairs. Pass the corresponding packed values as JSON arrays with `--answer` and optionally `--check`. The tool emits a Rig module on stdout or exits without code on a contradiction. Reuse a single `StreamCatalog(rigc_path)` across requests to amortize 432 native builds.

The [offline search](../scripts/rigquality_cases.py) starts from a longer separating input, deletes rows, swaps and perturbs operands, and maximizes distinct outputs over the **entire public grammar**. It also requires a repeated left value. Replay with `python -c 'from rigquality_cases import discover_witness; print(discover_witness())'`. The resulting nine-row input is sufficient. Minimality is unknown. The catalog checks uniqueness on compiled code whenever it is built.

All 432 plans matched their own independent Python results. The first input rejected the original eight unsupported functions. Two additional adversarial controls passed as simple copies, one clipping at ±127 and one truncating after 16 elements. The 18-row second input rejected both. Finite tests cannot establish equivalence for arbitrary programs. The catalog is for a known class of functions, and its uniqueness claim is confined to that class.

## Benchmark protocol

The [grammar](../src/rigai/rigtrain/behavior.py) has nine filters, eight expressions and six output modes. They include exclusive and inclusive scans, XOR and running extrema. Each plan emits a complete loop with SSA block arguments and a separate packed write index. No reference body or edit locations are supplied. A fixed lowering handles the control flow.

Split by the entire (filter, expression) pair. Of 432 programs, 216 train in two styles, 108 form the development set, and 108 are tested twice. The second rendering changes the variable names, wording and order of the clauses together. The two test views share the same answers. The global candidate set contains every plan, including the held-out compositions. This measures selection and recombination within a known language.

**Fitted readouts.** On a Colab Tesla T4, take Qwen2.5-Coder-1.5B-Instruct in FP16 before and after merging v5 then v52. Freeze each backbone. Concatenate the mean and final token representations, standardize using only training rows, and learn three linear classifiers. Average logits across seeds 17, 47 and 83. Each fit uses 80 full-batch AdamW steps on 432 descriptions. The model sees only the signature and prose.

**Explicit choices.** Ask the same frozen model three multiple-choice questions about the filter, value and scan. Read next-letter logits in two answer orders and average them after undoing the permutations. This follow-up was designed after observing the readout failure. Treat it as exploratory. Stored scores use hundredths of a logit. The decoder randomizes ties with a fixed seed.

**Example budget.** All arms use the same set of 64 unlabeled three-row inputs. Compile each plan once to index its outputs. The active policy minimizes the sum of squared output-group probabilities over surviving programs, mixing in 5% uniform mass. Random selection samples without replacement. Only the chosen inputs go to the simulated user, a Python specification that returns the packed values. No audit result enters the search. A contradiction forces abstention. Otherwise we score the highest ranked remaining plan even if several survive. The [report](../results/rigquality/report.json) also records uniqueness and false acceptances.

**Native audit.** Freeze choices first. Compile all candidates for both naming conventions and check the returned length, packed values, untouched tail and guard. Compare with Python on disjoint tests including empty, repeated, overflow and longer inputs. Start with 16 cases. Extend deterministically until all 432 known programs and eight negative controls give different output sequences, or fail closed. Seed 43167 exposed a collision between taking a running maximum of the right value and of the larger value when the left value is negative. The extra audit cases are independent of which plans the model chose.

## Results

Correct first proposals out of 108, by number of three-row examples. Each row uses active queries unless marked random. Full ablations include the base model and mismatched prompt scores.

| Prior and test wording | 0 | 1 | 2 | 3 |
| --- | ---: | ---: | ---: | ---: |
| Rig readouts, familiar | 74 | 108 | 108 | 108 |
| Rig readouts, rewritten | 0 | 27 | 93 | 108 |
| Rig explicit choices, rewritten | 21 | 70 | 107 | 108 |
| Rig explicit choices, rewritten, random | 21 | 58 | 77 | 83 |
| Uniform, either wording | 0 | 16 | 94 | 108 |
| Uniform, random | 0 | 12 | 47 | 68 |

The model helps most when examples are scarce. With three actively chosen examples the uniform policy also solved all 108. Three tiny queries still let three of eight unsupported functions through with unique matches. One more eight-row challenge rejected those three. This challenge is a separate budget.

Two follow-ups changed both the input pool and the shuffle/audit seed. Replay with `--probe-seed 101 --seed 43057` or `--probe-seed 211 --seed 43167`. On rewritten contracts, pooled Rig choices scored 76 and 74 after one example, 106 and 106 after two, and 108 and 108 after three. Uniform active search reached 108 on both after three. Random uniform search reached 68 and 70. Seed 43167 needed 19 audit cases. Extending its initial 16 reduced the one-example Rig score from 75 to 74. These runs reuse the same contracts and model scores. They test sensitivity to examples, ties and audit coverage.

### Transfer to existing kernels

The [eight-task integration fixture](../scripts/rigtrain_fixture.py) contains top-two reductions and stream compaction. We supplied a hand-annotated buffer layout and a menu of four legal operations per request. This is a deliberately specialized solver. The [lowerer](../src/rigai/rigtrain/scan_lowering.py) implements the algorithms. The model reads the public contract and picks one. It gets no example answers or verifier feedback. Every option was compiled and exactly one passed each existing v7.1 native verifier. The earlier unconstrained run solved zero of eight with a different policy and budget. This is a diagnostic on a known fixture, with extra structure and no claim of general code generation improvement.

| Frozen policy | Native passes, one order | Native passes, four orders averaged | Balanced choices, one order | Balanced choices, four orders averaged |
| --- | ---: | ---: | ---: | ---: |
| Base | 7/8 | 6/8 | 16/24 | 16/24 |
| Rig v5 + v52 | 8/8 | 7/8 | 13/24 | 15/24 |

The pooled Rig error reversed the two output indices on the integer task. The [balanced controls](../scripts/rigquality_transfer.py) vary the requested operation four ways for each of six layouts. They measure decision accuracy. A layout-only constant choice gets 6/24. Independent [native tests](../tests/test_rigquality.py) exercise each of the 32 implementations as a positive case. The controls show how much a small fixture can overstate generality.

Use `propose_scan` with typed buffer annotations or `propose_stream` with a contract, a loaded Qwen model and tokenizer in [the inference API](../src/rigai/rigtrain/intent.py). Both return unverified proposals. The research path is opt-in. It leaves production decoding and sealed evaluations unchanged.

## Replay

The [saved readouts](../results/rigquality/predictions.json), [answer scores](../results/rigquality/choices.json) and [control scores](../results/rigquality/controls.json) support CPU replay. The report includes input digests and the compiler hash. Exact JSON reproduction requires the same compiler binary.

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts"
python scripts/bench_rigquality.py --out /tmp/quality.json
cmp /tmp/quality.json results/rigquality/report.json
python -m pytest -q tests/test_rigquality.py
```

To regenerate scores, use Colab with the same model, tokenizer and adapters. The measured runtime used torch 2.14.1+cu130, transformers 5.24.1 and PEFT 0.22.0.

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts" OMP_NUM_THREADS=2
mkdir -p /content/results
python scripts/fit_rigquality.py --base /content/model --adapters /content/v5 /content/v52 --out /content/results
python scripts/score_rigquality.py --base /content/model --adapters /content/v5 /content/v52 --out /content/results/choices.json
python scripts/score_rigquality.py --base /content/model --adapters /content/v5 /content/v52 --controls-only --out /content/results/controls.json
```

The next promotion test should hide the algorithm family, use independently written contracts, include requests outside the grammar, and charge for compiler work and requests for examples. Track correct, wrong and abstained separately. Use time to a correct verified function across new families as the deciding metric.
