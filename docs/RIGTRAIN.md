# RigTrain

RigTrain is an opt-in execution path for the existing dense Qwen2 LoRA trainers on one Colab GPU. The research target is 8× less time for a complete SFT and multi-turn RLVR run at equivalent verified quality. That target remains open.

The [combination study](RIGTRAIN_COMBINATIONS.md) measured **2.52× end to end** on a T4 with matching prompt and completion hashes. It also compares typed instruction prediction, program search, and different loss masks on a separate kernel repair task.

[RigQuality](RIGQUALITY.md) tests program correctness, transfer to new wording and the effect of asking for examples. Its example budgets and native passes are separate from training throughput.

## Running a matched pair

Run from the checkout root on Colab with a local merged model and its tokenizer, the project's static rigc binary and adjacent std directory, and spirv-tools installed. The measured environment used PyTorch 2.14.1+cu130, Transformers 5.24.1 and PEFT 0.22.0. The decoder uses Transformers cache and generation internals. Recheck parity on other versions.

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts" OMP_NUM_THREADS=2
python scripts/bench_rigtrain.py --base-model /content/merged \
    --rigc-bin /content/tokenizer/rigc --out-dir /content/bench \
    --fp16-base --backward-tokens 2400
```

Omit `--fp16-base` on Ampere or newer GPUs. It is an experimental setting for the T4, applies to both arms, and stops on nonfinite gradient norms. BF16 is the default. Do not mix adapter fingerprints between precisions or base lineages. To prepare the measured 1.5B base, load Qwen/Qwen2.5-Coder-1.5B-Instruct as FP16, merge the archived 1.5B v5 and then v52 LoRA adapters in order via PEFT, and save the model and original tokenizer together. The measured backbone fingerprint is in each training summary. No weights are included here.

The driver creates a fresh destination, builds the small family-disjoint fixture and runs each trainer in its own process. Both arms use seed 20261205, the same base, four SFT steps at batch two, two RL steps with two prompts and three samples each, at most two turns, budgets of 320 full-body and 128 patch tokens, and greedy evaluation before and after training. The length cap leaves eight SFT training examples and six validation examples. The reference uses the existing HF rollout and scalar backward code. Each policy starts from its own final SFT adapter. `--isolate-rl` starts both from the reference SFT adapter for a controlled RL comparison.

* `--repeats 3` alternates which arm runs first. The harness writes per-process logs, adapters and metrics under each pair, plus input digests and timings in `benchmark.json`. Check disk space for repeated adapter copies.
* `--data-dir DIR` reads train.jsonl, val.jsonl and bank.jsonl. `--resume-adapter` resumes both SFT arms on the same base. The driver is a short integration workload. For the production schedule, keep the full trainer arguments, data, validation families and verifier settings fixed and add `--rigtrain` to each trainer.
* `process_ratio` includes both process launches, model loads, validation and checkpoint writes. It excludes environment setup, fixture creation, base preparation and file transfers. `phase_ratio` sums SFT train_elapsed_s with each RL step and evaluation elapsed_s. Those clocks omit some startup and saves. Never add nested generation and backward counters to those totals.
* Inspect `work_mismatches`, active updates, token counts, SFT final validation loss, held-out compiles, correctness and verified improvements. Timing ratios alone cannot establish equal quality. Zero compiles in both arms is inconclusive. The historical per-lineage `total_wall_s` is unpopulated in this training loop. Use measured process or phase clocks.

## What changes in the trainers

1. **SFT and policy gradients.** Gather assistant hidden states and project the frozen LM head in chunks of 256. Accumulate the gradient with respect to the hidden states, then backpropagate through the body once. Independent trajectories are right-padded in length buckets. The constrained policy gradient keeps the original per-turn advantage, denominator, illegal-target fallback and raw frozen-reference KL. `--backward-tokens` limits padded batch size. A single longer trajectory runs intact.
2. **Generation.** Prefill each distinct prompt once per call, copy its KV entries to the sample rows, and replay a CUDA graph for the resident policy. New calls recompute the prefix after optimizer updates. Incremental SSA analysis reuses completed lines. A bounded GPU mask cache supplies the same sets during generation and backward. `--hf-rollouts` keeps HF generation to isolate backward. `--max-gen-rows` caps concurrent decode rows. The fast path assumes a fixed-address single-device policy with SDPA and a frozen output head.
3. **Optional drafts.** `--draft-tokens K` checks up to K positions in one model call, including a target token. The default is one. `--eval-draft-tokens K` gives greedy evaluation a separate shape, with extra KV memory when it differs. A row may copy a suffix from the current prompt or answer. Greedy evaluation can also propose a previous answer to the same prompt. Every tentative position uses the current model, causal KV visibility and prefix-specific grammar. Keep the matching prefix and the target's first disagreement, then overwrite the rejected KV suffix. Sampling can consume random draws in a different order. Even greedy results may change near a low-precision tie.
4. **Rig-specific proposals.** `--rig-drafts PATH` indexes SFT training answers. It aligns recent Rig lexemes while preserving opcode/type spellings, binds matching SSA names one-to-one and substitutes those names into proposed instructions. Use only a disjoint training corpus. Tagged validation examples are rejected, and untagged SFT files are assumed to be training data. The proposer cannot promote a candidate, bypass the verifier or change a reward.

5. **Compiler and parallel drafts.** `--compiler-drafts` fills singleton grammar masks on a temporary branch. The current model checks every token. `--parallel-drafts` also samples tentative prefixes together. This changes random draw order and requires a sampled block size above one. The two switches are independent. Neither changes the default path.
6. **Matched work.** Each logged step or evaluation chains a SHA-256 digest over ordered prompt strings and completion token IDs for every turn. A differing digest disqualifies a pair from the aggregate speedup. Archived runs without hashes report `matched_trajectories=false`. Matching trajectories do not prove equal weights, gradients or functional correctness.

## Replay the proposal experiment

```bash
python scripts/replay_rigtrain.py --tokenizer /path/to/local/qwen-tokenizer \
    --write-templates /tmp/rig-train-only.jsonl
python scripts/bench_rigtrain.py --summarize --out-dir results/rigtrain/t4
```

[Replay results](../results/rigtrain/replay.json) use seven archived v7.4 single-turn model bodies re-encoded with the 7B tokenizer. The index contains 80 v7.1 training answers from disjoint families. Each prediction sees only the committed prefix. Evaluation declarations supply the grammar check. At block width 16, self-lookup averaged 1.406 committed tokens per target call after prefill. Adding SSA templates raised that to 2.538. Width 64 reached 2.609 with a longest match of 48. This measures prefix agreement on fixed outputs, excluding prompt lookup, GPU cost, batch imbalance and the time to construct proposals.

All 3,822 masks matched the reference, with 509 singleton decisions and 1,022 positions allowing up to eight choices. There were no out-of-mask tokens. The current grammar alone forces about 13% of these tokens. A separate experiment could have the policy choose typed operations and explicit operands, with Rig emitting boilerplate, labels and punctuation. Check round-trip equivalence and compilation first. Then compare time to verified repairs at matched held-out correctness. This changes the action space and requires a separately trained policy.

## Colab evidence

These earlier tests used Tesla T4s. The small 1.5B fixture exercises real compiler calls and optimizer steps. Each result below comes from one pair, reference first. Warm filesystem caches may benefit the second arm.

| Matched chained run | HF reference | RigTrain, single token |
| --- | ---: | ---: |
| SFT process | 31.78 s | 24.79 s |
| Multi-turn RLVR process | 256.79 s | 110.23 s |
| Combined process time | 288.57 s | 135.02 s |
| SFT logged training | 19.10 s | 17.21 s |
| RL steps | 127.0 s | 52.6 s |
| RL evaluations | 114.6 s | 41.3 s |
| RL peak allocated memory | 4.82 GiB | 5.23 GiB |

The [chained run](../results/rigtrain/chained/benchmark.json) measured **2.14×** across the two processes and **2.35×** on logged phases. Each arm saw 1,761 supervised tokens, 42,096 prompt tokens and 8,348 completion tokens. Both made two RL updates, recorded five training repairs and finished at SFT validation loss 0.5924. Both had zero held-out compiles. This validates execution and throughput on the fixture. The sample is too small to establish equal quality or a stable speedup.

The [earlier isolated run](../results/rigtrain/t4/) used the same reference SFT adapter for both RL arms. Logged phases fell from 260.73 s to 118.32 s (2.20×) at equal prompt and completion counts. It predates the process timer. [Six-token self-lookup](../results/rigtrain/t4/rl-draft/v73_rlvr_metrics.json) increased sampled step time from 56.3 s to 60.7 s while changing the sampled work.

The [Rig template test](../results/rigtrain/chained/rl-rig/v73_rlvr_metrics.json) reused the chained RigTrain SFT adapter. It used the replay script's training-only export with `--draft-tokens 4 --eval-draft-tokens 6 --rig-drafts /tmp/rig-train-only.jsonl`. Of 4,683 sample guesses checked, 3,262 matched. Greedy evaluation matched 1,832 of 2,250 checked guesses. These fractions exclude unexamined suffix slots after a disagreement. The loop took 71.52 s against 95.46 s for single-token RigTrain, with 8,137 versus 8,348 completions measured in tokens, 22 versus 23 training candidates, and three versus two active groups. Treat this as a different trajectory. Neither arm compiled a held-out candidate.

**The best matched RLVR result was evaluation-only drafting.** The [evaluation-only rerun](../results/rigtrain/chained/rl-eval/v73_rlvr_metrics.json) started from the same RigTrain SFT adapter with the same templates. It kept the sampled training block size at one and used six for greedy evaluations. All recorded step and eval metrics other than timings matched the [one-token run](../results/rigtrain/chained/pair-1/rl-fast/v73_rlvr_metrics.json). This checks counts and outcomes, without establishing identical token IDs. Peak RL allocation rose from 5.23 to 5.35 GiB.

| Same T4, same SFT adapter for both RigTrain runs | HF reference | RigTrain | RigTrain with greedy drafts |
| --- | ---: | ---: | ---: |
| Sampled training steps | 127.0 s | 52.6 s | 52.7 s |
| Greedy evaluations | 114.6 s | 41.3 s | 20.1 s |
| RL loop including saves | 242.96 s | 95.46 s | 74.08 s |

The reference used its own SFT adapter. The 5.70× evaluation ratio and 3.28× loop ratio are relative to that reference. The evaluation-only rerun has no process timer. Reproduce the draft setup using the replay export above and add `--eval-draft-tokens 6 --rig-drafts /tmp/rig-train-only.jsonl` to the paired benchmark. Keep the training draft size at one for this comparison.

## What 8× would require

On this small chained run, 8× would mean 36.07 s combined. RigTrain spent 84.73 s generating, leaving about 50.29 s in other work. Even eliminating generation would miss that target. The remaining work includes loading the same backbone in separate processes, saving adapters, SFT and the policy backward pass.

The historical **7B** run recorded [1,166.03 s SFT](../results/rsi/v74_wave3_colab_sft_summary.json) and [3,764.9 s training plus 1,849.1 s evaluation](../results/rsi/v74_wave3_colab_rlvr_metrics.json). Its logged phase target is 847.5 s. SFT alone exceeds that budget. No production 7B run was measured here. Rebuild the correct v5 + v52 lineage, require the recorded fingerprint, resume v73, restore the original corpus and bank, and match the production schedule and held-out verification before making a production claim.
