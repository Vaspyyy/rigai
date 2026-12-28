# RigTrain combination study

**The measured full training speedup was 2.52×.** The 8× goal remains open. The training benchmark asks how quickly we can run the same policy updates. The instruction experiment asks how cheaply we can repair a known pair of suspect instructions. Each has its own baseline and clock.

## Training and full-program generation

On one Colab Tesla T4 we merged the 1.5B Qwen2.5 Coder Instruct base with v5 and v52, in order, at FP16. The recorded backbone fingerprint matches the previous [chained run](../results/rigtrain/chained/benchmark.json). Both arms trained their own SFT adapter for four steps, then performed two RL updates and two greedy evaluations. The reference ran first in each phase. Treat differences of a second or two as inconclusive on a single pair.

| [Paired measurement](../results/rigtrain/mix/benchmark.json) | HF | RigTrain |
| --- | ---: | ---: |
| SFT process | 32.40 s | 28.60 s |
| Multi-turn RL process | 262.75 s | 88.64 s |
| **Both processes** | **295.15 s** | **117.24 s** |
| Within RL, sampled steps | 129.0 s | 51.3 s |
| Within RL, greedy evaluations | 118.0 s | 20.3 s |
| Within RL, loop including saves | 248.59 s | 72.93 s |

The six-position greedy block uses SSA-renamed training templates and fills positions with a unique legal token using Rig's incremental grammar. Qwen checks every proposal. Sampling stays at one position. Of 2,257 guesses checked before the first disagreement in each row, 1,834 matched. The grammar changed 59 proposed positions, including unexamined suffixes. Proposals can still be wrong.

Both arms saw 1,761 supervised tokens, 42,096 prompt tokens and 8,348 completion tokens. Each ended SFT at validation loss 0.5925 and recorded five training repairs. Prompt strings and generated token IDs matched in all four trajectory digests. The saved adapter files differed. At the original 320-token cap neither arm compiled a held-out candidate. The process times include loading and saving but exclude building the environment, merging weights, generating fixtures and transferring files.

At 8× the two processes would have to finish in **36.89 s**. Subtracting all 62.59 s of measured generation from the faster run still leaves **54.65 s**. The next training experiment should share model loading and adapter state between SFT and RL, then measure the remaining optimizer and checkpoint costs separately.

### Additional RL runs

The [sweep](../results/rigtrain/mix/sweep/sweep.json) reused the fast SFT adapter. Each arm ran a new RL process without gradient checkpointing. These are RL-only timings. Multiple knobs changed together, so differences cannot be attributed to the grammar alone.

| Sample / greedy block | Proposal policy | RL process | Greedy evals | Matched trajectories |
| --- | --- | ---: | ---: | --- |
| 1 / 6 | Templates | 88.89 s | 20.3 s | Yes |
| 1 / 12 | Templates and grammar | 87.43 s | 19.8 s | Yes |
| 4 / 8 | Templates, grammar and parallel sampling | 83.32 s | 16.6 s | No |

The 12-position run peaked at 9.65 GiB allocated against 5.35 GiB for the paired six-position run with checkpointing. The 1.21 s saving leaves little reason to give up that memory on this fixture. The parallel sampler peaked at 11.73 GiB and logged a recoverable allocator warning. It generated 8,194 tokens, made six training repairs and had two active prompt groups on step one and zero on step two. That means one optimizer update. Exclude its timing from matched comparisons.

### Longer evaluation of both final adapters

We ran the same six-position greedy decoder on the [reference adapter](../results/rigtrain/mix/extended/ref/v73_rlvr_metrics.json) and the [RigTrain adapter](../results/rigtrain/mix/extended/fast/v73_rlvr_metrics.json) with zero additional training. This used all eight fixture tasks, a batch of eight and a full-body cap of 896 tokens. **Each compiled 3 of 16 candidates and solved 0 of 8 tasks.** The reference generated 5,307 tokens and the fast adapter generated 5,542. Their trajectory hashes differ. Matching on the short benchmark does not establish equivalent behavior on longer programs.

## Two-instruction repair

This is a finite search problem. The input supplies a contract, a real v7.1 CPU kernel with two hidden instructions, the two locations, result types, operation families and unordered operand pairs. A select also retains its condition. A model must recover each operation and the order of its inputs. This leaves 4, 14 or 49 possible programs. An exhaustive search is guaranteed to contain a canonical reference by construction. The informative quantities are rank, work, latency and how often the first passing solution agrees with the canonical reference.

We sampled 32 tasks per family using seed 20261228. We excluded 160 GPU programs, 234 bodies with fewer than two eligible sites and 50 duplicate masked bodies. The remaining 176 training, 88 development and 92 validation problems came from disjoint families. Development reserved cache causal attention, rotary pairs and layer variance. Validation held out fused two-row matrix-vector multiplication, log-sum-exp, top-two selection and mask compaction. No development or validation labels enter the draft index or head fitting. Variants from the same family have related program structures, so the counts overstate the number of independent algorithms.

### What varied

* **Representation.** A frozen Qwen2 prefill provides features at each site and at the end of the body. Tiny heads either predict opcode and operand order separately or score a complete instruction jointly. Each head uses three seeds with 60 full-batch AdamW updates each. We average logits for each architecture and also test an ensemble of all 12 heads.
* **Training targets.** Dense heads predict the masked and visible eligible instructions (747 labels). Decision-only heads predict the two holes in each training body (352 labels). Both still read the complete visible code. This changes supervision for the small heads only. The original LoRA objective remains intact.
* **Drafts.** The typed index ranks instructions using training counts by type, operand producer and first consumer, plus analogous visible statements. We test the neural ranking alone, a typed first guess followed by the neural ranking, an equal blend of standardized scores, and the typed index alone. A first guess consumes one verification slot. During live search, successful drafts avoid running Qwen on those problems.
* **Search.** Rank the Cartesian product of legal actions by summed scores and stop at the first program that passes the native driver. Test budgets of 1, 2, 4, 8 and 16. Removing duplicate first-guess-only settings leaves 75 combinations. The separate 49-candidate control permits exhaustive search. Shuffled controls permute the same legal programs.
* **Selection.** On development, maximize solved programs, then minimize compiler calls, then budget. Candidate outcomes are memoized only for the ranking comparison. Live measurements rerun tokenization, model inference when needed, lowering, compiler and executable checks without a result cache. They exclude one-time loading, index construction and training. Head preparation took 4.41 s to load Qwen and 22.97 s for the shared training features. The typed index took 0.012 s to build. These costs matter when amortizing across tasks.

### Finding a verifier bug

In the [initial sweep](../results/rigtrain/mix/ops/report.json), the development pick was joint, decision-only prediction with 16 attempts and no typed draft. The validation leader used joint dense prediction blended with the typed index. Its 92 passing answers included four wrong log-add-exp pivots. That finding prompted a correction and a separate confirmation run.

For a pair of finite numbers, shifting the exponentials by their sum can give the same answer as shifting by the maximum in exact arithmetic. The sum can make both exponentials underflow or overflow in float32. The original extreme pairs had opposite signs. On `norm_lse_pair_out_3` the unstable program passed 15/15 checks. Replacing two small pairs with (160, 159) and (−155, −156) reduced that to 13/15 while the reference still passed 15/15. The driver change applies to newly generated records. Historical JSONL banks retain their old inputs.

The [recheck](../results/rigtrain/mix/ops/confirmation.json) uses the frozen heads and updated native drivers. Both earlier picks were fixed before testing seed 20261229. We removed duplicate masked inputs and canonical bodies, then repeated the same 83 fresh tasks with permuted local SSA names. Function parameters and the contract stay visible. The fresh tasks are additional variants of the same four held-out families.

The fresh set exposed a second gap in masked log-sum-exp. A mask that keeps one dominant element can hide both a wrong pivot and a subtraction in place of the final addition. The driver now includes two equal logits of 160 with nonzero mask bytes 1 and 2. A separate [rescore](../results/rigtrain/mix/ops/rescore.json) uses both corrections and the same frozen heads. Use that file for quality comparisons. The earlier timings used the pair correction and predate the masked test.

The [CPU audit](../results/rigtrain/mix/ops/audit.json) enumerated every legal candidate on the original and fresh sets with both corrections and the same compiler binary. All 5,590 candidates compiled. Exactly 175 reference repairs passed and all 5,415 alternatives failed. This checks the finite substitution space only. The audit never supplies proposals or training labels.

### Search cost and generalization

Median wall time and compiler calls over three uncached runs of the 92 validation tasks, shuffled within each repetition, after the first verifier correction. Each method returned all 92 canonical repairs. The largest budget of 49 exhausts the legal choices if necessary. Most searches exit much earlier.

| Ranking | Attempt cap | Calls | Programs sent to Qwen | Seconds |
| --- | ---: | ---: | ---: | ---: |
| Typed index | 49 | 448 | 0 | **0.98** |
| Shuffled | 49 | 1,466 | 0 | 3.32 |
| Joint, holes only | 49 | 397 | 92 | 15.40 |
| Typed proposal first, then joint | 49 | 370 | 49 | 7.01 |
| Joint, dense plus typed scores | 16 | **264** | 92 | 14.91 |

The typed index was **3.38×** faster than shuffled enumeration and **15.7×** faster than the joint-only ranking on these bounded repairs. Use the index with cheap native checks. When tests are expensive, the blended ranking can justify its Qwen cost by saving attempts. In this experiment a Qwen prefill over all 92 bodies alone took about 14 seconds. The one-proposal shortcut avoided 43 of those prefills.

### Final quality with both driver corrections

Exact canonical repairs from the [frozen rescore](../results/rigtrain/mix/ops/rescore.json). The first row is a single guess. The other rows each allow up to 16 attempts.

| Ranking | Original 92 | Fresh 83 | Same 83 renamed |
| --- | ---: | ---: | ---: |
| Independent fields, dense, one guess | 20 | 29 | 9 |
| Typed index | 83 | 73 | 73 |
| Joint, holes only | 89 | 83 | **78** |
| Joint, dense plus typed scores | **92** | **83** | 77 |

Both learned finalists recovered every fresh program. The blend used 143 compiler calls against 203 for joint prediction alone. The decline after renaming is a reason to test SSA renaming augmentation before relying on either head outside this generator. No single setting won on latency, call count and robustness.

## Reproduce on Colab

Use the [model preparation and dependencies](RIGTRAIN.md#running-a-matched-pair). Set each output path to a fresh directory. On newer hardware omit the T4-only FP16 switch for the paired trainer. Keep the same VM and merged base throughout.

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts" OMP_NUM_THREADS=2
python scripts/replay_rigtrain.py --tokenizer /content/merged --write-templates /content/train.jsonl
python scripts/bench_rigtrain.py --base-model /content/merged --rigc-bin /content/build/rigc \
  --out-dir /content/bench --fp16-base --backward-tokens 2400 \
  --rig-drafts /content/train.jsonl --eval-draft-tokens 6 --compiler-drafts
python scripts/sweep_rigtrain_rl.py --pair /content/bench/pair-1 --out-dir /content/sweep
python scripts/sweep_rigtrain_rl.py --pair /content/bench/pair-1 --out-dir /content/extended --extended-eval
python scripts/bench_rigtrain_ops.py --base-model /content/merged --rigc-bin /content/build/rigc \
  --out-dir /content/op-results
python scripts/confirm_rigtrain_ops.py --base-model /content/merged --rigc-bin /content/build/rigc \
  --results /content/op-results
python scripts/confirm_rigtrain_ops.py --rigc-bin /content/build/rigc \
  --results /content/op-results --audit-only
# After any further changes to the verifier, rerun scoring with frozen heads.
python scripts/confirm_rigtrain_ops.py --base-model /content/merged --rigc-bin /content/build/rigc \
  --results /content/op-results --quality-only
```

New runs use the stronger verifier from the beginning. Keep the report, typed index and four head checkpoints together for confirmation. The compact [typed index](../results/rigtrain/mix/ops/typed.json) works without Torch. For an existing body with two known suspect lines, callers supply a verifier that checks the full candidate on their own task.

```python
from pathlib import Path
from rigai.rigtrain.operations import TypedDraft

draft = TypedDraft.load(Path("results/rigtrain/mix/ops/typed.json"))
candidate = draft.repair(body, contract, [i, j], verify, budget=49)
```

Here `i` and `j` are zero-based lines in the function body. The result is a passing body or `None` if the budget runs out. Unsupported sites raise `ValueError`. Only use a trusted or sandboxed native harness. Exact agreement is defined after canonicalizing equivalent comparisons and commutative operations, subject to the numeric behavior of the tested inputs.
