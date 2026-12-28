# RigAI Experimental Research Backlog

> **Principle:** Keep [DESIGN.md](DESIGN.md) lean, honest, and measurement-gated—and keep *this* file sharp with every high-leverage, niche, or experimental technique worth prototyping, benchmarking, and falsifying on the target workstation (**Ryzen 7 5800X + NVIDIA RTX 3070 8 GB GA104** + **`rigc`**).
>
> Nothing here is assumed to win until measured on end-to-end **time to a correct Rig patch** (and held-out pass rate). Being niche or experimental is a reason to test carefully, never a reason to ignore it.

---

## RigTrain on Colab

[Implementation, controlled measurements and replay protocol](RIGTRAIN.md) cover streamed frozen-head losses, batched GRPO, graph decoding, and SSA-renamed block proposals. The 8× full-run target remains open. Keep the one-token graph as the control for draft experiments. Compare verified outcomes per complete run before promoting a new policy representation.

The [combination study](RIGTRAIN_COMBINATIONS.md) compares full training with trajectory hashes and 75 rankings for a separate, bounded two-instruction repair task. Incorrect programs exposed missing tests for same-sign extremes and tied masked logits. Rebuild generated v7.1 validation records to pick up both corrected drivers.

## RigQuality

[Compiler-guided synthesis and new benchmarks](RIGQUALITY.md) measure what the model contributes when the compiler can enumerate full programs. One nine-row input separates 432 stream implementations. The fitted heads failed on rewritten requests, and a model-free decoder recovered every held-out composition with three selected examples. Next, measure family selection and false acceptance on independently authored contracts with a fixed verification budget.

## RigLoop

[Closed-loop synthesis, counterexamples and curriculum experiments](RIGLOOP.md) extend the stream grammar to four stages. Exhaustive behavioral search with a trusted teacher reached 214 of 216 on the new confirmation set. The learned solver remains vulnerable to wording changes, and targeting near misses did not beat random paired training. Preserve the random control. Next, test independently authored contracts and charge for teacher work, index construction and all failed attempts before promotion.

## RigPlan

[Typed plans, executable tests and adaptive inference](RIGPLAN.md) improved bounded search from 117 to 127 correct requests out of 216. With two examples the complete symbolic index reached 182, and neural tie-breaking reached 212. A third question alone reached 214. Explicit planning tied direct neural ranking. Keep these cases as regression tests.

## RigTomorrow and RigTransfer

[Overnight evaluation, transfer and native efficiency](RIG_TOMORROW.md) freeze the starting and practiced libraries before generating new challenges. Five measured practice cycles produced no promotion. On a separate 432-task test, preserving all short patterns raised coverage from 209 to 232. An untrained library solved 230. Keep the untrained controls and report cost and paired losses. Keep unfamiliar wording as a separate evaluation.

## RigState

[Learning how to remember events](RIG_STATE.md) let Rig solve 44 of 66 earlier frontier tasks and 40 of 60 fresh ones from an empty memory library. The earlier transfer solver abstained on all of them and used substantially fewer teacher calls.

[Checking when an old bank rule stops fitting](RIG_STATE.md#deciding-when-to-abandon-a-familiar-rule) raised coverage on 64 new balance formulas from 25 to 47. Working backward raised it to 62, with the same limits of 128 trials and 64 teacher calls per problem. The new solver with an empty archive solved 63. Across all 196 memory tasks, adaptive search solved 193 both with and without practice. Practice saved trials on familiar rules and lost one unfamiliar case. Measure how to allocate attempts between prior rules and new arithmetic under a fixed number of input rows on a new draw before changing the live practice service.

## RigBank

[Inventing new bank products](RIG_BANK.md) gave Rig practice in combining small balance calculations. Grading the accepted notebooks against the same 160 problems after the first scheduled round gave 21, 43, 62 and 80 solves. The last notebook kept all earlier answers. An equally large notebook sampled directly from the inventor's formulas scored 89. The advantage over random formulas was concentrated in related problems. Test lesson selection on more distant arithmetic before increasing the notebook limit.

[Learning how to choose lessons](RIG_CURRICULUM.md) gave the student 123 versus 118 correct programs in one 384-problem experiment and 101 versus 93 in another. Paired intervals include zero. Equal credit and counting frequent lesson ingredients were competitive.

[Managing a full notebook](RIG_MEMORY.md) let the service grow from 28 to 46 verified rules with 28 available per full search. On 192 fresh tasks the original notebook solved 23, replacing the oldest rules solved 38, and selective recall solved 54 with no losses against the original. Keeping the newest rules with the same recall mechanism solved 53. Most of the evidence supports retrieval. The learned ranking alone lost six earlier answers. Measure retrieval cost and compare with searching the entire vocabulary before attributing the result to better lesson selection.

[Learning reusable two-argument operations](RIG_LANGUAGE.md) let Rig define eight of twelve words in terms of earlier inventions. On 96 fresh compositions the original notebook solved zero, the four first-generation words solved 32 and the full dictionary solved 92. A new market gave zero correct on 32 tasks. After three practice rounds in that market, an isolated copy solved 30 of 32 fresh problems against zero for the frozen dictionary. Ordinary bank performance stayed at 14 of 32 in the original comparison. Test less structured practice sources and independent markets before extrapolating beyond these families.

## RigGrowth

[Expandable memory and learned interviews](RIG_GROWTH.md) move the 24-word bound to a per-request working set. Across 128 new laws in familiar markets, the archive solved 108 versus 101 for its first 24 words. A new register-machine learner can synthesize branching procedures from balances alone. Over six rounds its promoted interview solved 321 of 576 ordinary cases versus 254 with fixed questions. Matched random search starting from the same inherited policy solved 320. Gains appeared in round one, then stalled. The next comparison should isolate inherited knowledge from the value of the search procedure itself and test transfer across different types of registers.

## Rig discovery

[Black-box program discovery](RIG_DISCOVERY.md) replaces the fixed stage list with expression search, learned pair predicates, counterexamples and intervention experiments. On 79 diagnostic and synthetic tasks the active solver returned 74 programs that passed independent native checks and withheld five. Reusing verified predicates reduced teacher calls on transfer tasks. Measure independent specifications, verifier cost and execution time before promotion.

## Autonomous practice

[Autonomous Rig discovery](RIG_AUTONOMY.md) generates its own stream curriculum and promotes measured improvements to a persistent library. On 48 synthetic tasks the practiced bank solved 42, versus 41 with an empty bank, and reduced total solve time from 13.82 to 7.15 seconds. The production worker and neural weights are unchanged. Test a new workload before extending these results to general coding.

## Target Hardware Reference (GA104 + Zen 3)

Every experiment below attacks a specific physical limit of the target machine:

| Resource | Physical Spec | Practical Constraint |
| --- | --- | --- |
| **RTX 3070 VRAM** | 8 GB GDDR6, 256-bit, **448 GB/s** peak (~370–390 GB/s sustained) | Decode bottleneck at batch=1; shared with desktop + concurrent `rigvk` kernel tests |
| **RTX 3070 L2 Cache** | **4 MB** (~1.5–2 TB/s internal bandwidth) | ~4× faster than GDDR6; completely wasted (~0% reuse) by standard weight streaming |
| **RTX 3070 Tensor Cores** | 184 3rd-gen (46 SMs): **40.6 TFLOPS** FP16 (FP32 acc), **81.3 TFLOPS** FP16 (FP16 acc), **162.6 TOPS** INT8, **325.2 TOPS** INT4 (2× with 2:4 sparsity) | W4A16 decode ridge point is **~22–45 parallel tokens**; prefill does *not* have to sit at 40 TFLOPS |
| **PCIe 4.0 x16** | ~24–28 GB/s effective H2D | Fatal for reactive on-demand MoE expert fetches; viable for *deterministic async prefetch* |
| **Ryzen 7 5800X** | 8C/16T AVX2+FMA+BMI2, 32 MiB L3 | Runs `rigc` in **0.14–0.22 ms** (tiny) / **2.0 ms** (100k lines); massive headroom for CPU-side masking, suffix drafting, and RLVR verifiers |

The governing effective throughput equation:

$$\text{Effective tok/s} = \underbrace{\frac{\text{Sustained BW}}{\text{Bytes moved / step}}}_{\text{Steps/sec}} \times \underbrace{\text{Accepted tokens / step}}_{\text{Parallelism}} \times \underbrace{\text{Standard tokens / model token}}_{\text{Semantic + grammar density}}$$

---

## Track 1: RigC ↔ RigAI Language-Level Multipliers *(Highest Unfair Advantage)*

Because Rig is an agent-only typed-SSA language with zero ambiguity, no comments, and one canonical layout, CPU-side compiler structure can eliminate work the GPU never needed to do.

### 1.1 Incremental Rig SSA Token Masker & Zero-Compute Forced-Token Skipper
* **Status:** `measured (context-free GBNF falsified in Exp 001 & Exp 009e; stateful SSA masker still open)`
* **Idea:** Mirror `rigc`'s lexer, parser, and dominator table in a tiny C/Rust state machine running on the 5800X (<5–15 µs/step):
  1. **Forced-token skipping:** Whenever the Rig grammar leaves only one legal continuation (`  ` indentation, `: `, ` = `, `, `, `\n`, result type implied by `op.type`, closing delimiters), emit those bytes immediately and feed them as a batched prefill chunk on the next GPU step (or alongside speculative verification) rather than burning serial decode steps.
  2. **Type- & dominance-pruned `lm_head`:** On a 1.5B–3B model with a 50k–150k vocab, the final `lm_head` projection can account for **15–40% of decode memory bandwidth**. When predicting an op or SSA operand (e.g., `%x: i64 = add.i64 <OPND1>, <OPND2>`), restrict `lm_head` matvec to *only* legal ops or the ~5–30 currently-dominating `%vals` of matching type (plus `$CONST`s and literal prefixes).
* **Bonus:** Makes syntax errors, `bad_type`, `undef_value`, and `use_not_dominated` mathematically impossible (0% rate).
* **Deciding experiment:** Measure (a) tokens skipped per Rig function, (b) `lm_head` time before vs. after row-subset GEMV, (c) wall-clock latency including KV-state update cost of forced spans, and (d) held-out pass@1 on Rig edits.

### 1.2 Rig-Native Vocabulary Surgery / SuperBPE / Dynamic Byte Chunking
* **Status:** `untested`
* **Idea:**
  * **Near-term (`SuperBPE` / Rig op-token extension):** Standard BPE splits `  %n: f32x8 = fma.f32x8 ` into ~10+ fragments. Add single tokens for Rig ops (`add.i64`, `ptradd.ptr`, `fma.f32x8`, `load.f32x8`), common type/assignment patterns (`: i64 = `, `: bool = `), and frequent `std/` calls. Cross-whitespace **SuperBPE** merges cut sequence length ~25–35% on general text and potentially **40–50%+** on canonical typed SSA.
  * **Experimental (`H-Net` / `Byte Latent Transformer`):** Replace a fixed static tokenizer with a learned hierarchical byte chunker that dynamically compresses boilerplate SSA spans into single latent patches while zooming in on numbers/identifiers.
* **Deciding experiment:** Compare tokens/function, prefill+decode wall time, and held-out accuracy against base tokenizer at matched training compute.

### 1.3 Canonical SSA Naming Normalization (`--canon`)
* **Status:** `untested`
* **Idea:** Normalize synthetic training data to deterministic, low-entropy SSA value/label naming (or study compact sequential vs. short semantic names) so a tiny speculative drafter doesn't waste probability mass guessing arbitrary variable spellings.
* **Deciding experiment:** Measure speculative draft acceptance length ($\alpha$) and held-out pass rate on canonicalized vs. unnormalized training corpora.

### 1.4 Grammar-as-a-Drafter (`GaaD`) & Relational Factor-Graph Drafting (`FactorSpec`)
* **Status:** `untested` *(high priority — directly upgrades Track 1.1 after Exp 001!)*
* **Source:** *GaaD* ([arXiv:2611.28349](https://arxiv.org/abs/2611.28349)), *FactorSpec* ([arXiv:2611.02297](https://arxiv.org/abs/2611.02297)).
* **Idea:** Instead of passive masking, compile Rig's **typed SSA dominator + type-equality + block-arg arity rules** into an exact relational factor graph evaluated asynchronously on the 5800X. Whenever grammar/relational out-degree collapses (e.g., only 1–3 dominating `f32x8` values exist after `fma.f32x8`), proactively inject forced tokens straight into the speculative verification row (`FactorSpec` reports up to 10.5 accepted tokens/verify).
* **Deciding experiment:** Prototype a C/Rust Rig dominator+type factor drafter on the 5800X; target <50 µs p99 draft latency and measure accepted tokens/step vs. plain n-gram/DFlash drafting.

### 1.5 `Copy-as-Decode` (`CaD`) Parallel KV Splicing for Surgical Repairs
* **Status:** `untested`
* **Source:** *Copy-as-Decode* ([arXiv:2604.18170](https://arxiv.org/abs/2604.18170)).
* **Idea:** Recast code repair as two primitives—free generation and `COPY(line_a..line_b)`—so unchanged SSA lines in a patched function are spliced verbatim and prefilled in one parallel pass (at GA104's compute-bound prefill rate) instead of regenerated token-by-token.
* **Deciding experiment:** Compare output tokens, repair latency, and pass@1 of full-body regen vs. `CaD` on 200 Rig repair tasks.

### 1.6 Constrained-Decoding Trap Fixes: `TokDrift` & Future-Validity $\Phi$-Estimation (`GAD-ASAp`)
* **Status:** `untested` *(critical guardrail for Track 1.1)*
* **Source:** *Future Validity / $\Phi$-Estimation* ([arXiv:2605.07698](https://arxiv.org/abs/2605.07698)), *GAD-ASAp* ([arXiv:2405.21047](https://arxiv.org/abs/2405.21047)), *TokDrift* ([arXiv:2510.14972](https://arxiv.org/abs/2510.14972)).
* **Idea:** Two silent failure modes explain why naive constrained decoding degrades quality: (1) local token masking distorts the true grammar-conditional distribution when a locally legal token has near-zero future validity ($\Phi \approx 0$); (2) jumping forward with non-canonical BPE splits pushes the model into OOD embeddings (`TokDrift`). Enforce **canonical BPE-path alignment / token healing** on forced spans and apply lightweight $\Phi$-estimation / backtracking on high-branching SSA ops.
* **Deciding experiment:** Compare held-out Rig pass@1 across unconstrained, naive jump-forward, BPE-canonical jump-forward, and $\Phi$/`ASAp`-corrected decoding.

### 1.7 Dead-Vocabulary Pruning (`COMPACT` / `VocabTrim`) + `ZeTT` / `ALM` Vocab Transplant
* **Status:** `validated win (COMPACT-32k: +23% raw tok/s, -15-20% GGUF, drops ~850M dead params on 7B with exact 72/72 Rig fertility; 16k showed diminishing returns)`
* **Source:** *COMPACT* ([arXiv:2509.06836](https://arxiv.org/abs/2509.06836)), *VocabTrim* ([arXiv:2506.22694](https://arxiv.org/abs/2506.22694)), *ZeTT* (NeurIPS 2024), *ALM* ([arXiv:2503.20083](https://arxiv.org/abs/2503.20083)).
* **Idea:** Qwen2.5/3 carry a **151,936-token** multilingual vocabulary whose `embed_tokens` + `lm_head` consume **25–30% of a 1.5B model's weights & VRAM** (~350–700 MB!). Rai Nano only ever sees English work orders + ASCII Rig SSA:
  1. Prune ~120k dead multilingual/CJK/emoji rows down to ~24k–32k active tokens (always preserving all 256 byte-fallback tokens) → instant **4–5× smaller `lm_head` bandwidth** + **350–700 MB VRAM reclaimed**.
  2. Pair with ~2k–4k Rig-lexer-aligned op/type tokens initialized via **ZeTT** and distilled from a 32B teacher across mismatched tokenizers via **ALM** (Approximate Likelihood Matching).
* **Deciding experiment:** Prune Qwen2.5-Coder-1.5B vocab 152k → 32k; verify zero perplexity drift on English+Rig and measure real VRAM & batch-1 tok/s jump on the RTX 3070.

---

## Track 2: Sub-4-Bit Quantization, Sparsity & Custom Ampere Kernels

### 2.1 2-Bit & 1.58-Bit Ternary QAT with Register-Unpacked Ampere Kernels
* **Status:** `untested`
* **Idea:** Challenge the common assumption that ternary/2-bit models are slow on RTX 30-series GPUs because GA104 lacks native ternary Tensor Core instructions. At batch=1 decode, GA104 is >10× memory-bandwidth bound; unpacking 2-bit / packed-ternary weights (5 trits/byte) in registers via `LOP3`, `prmt`, and `dp4a` (following **ParetoQ**, **QTIP**, **BitBLAS**, **Marlin-2bit**, **TriRun**) hides ALU cost behind GDDR6 latency and cuts bytes/param from 0.50 B (4-bit) to **~0.22–0.28 B**.
* **Extra win on 8 GB VRAM:** A 3B–8B model at ~2.2 bits fits completely in 1–2.5 GB VRAM, leaving 5+ GB for RadixAttention prefix caches and concurrent `rigvk` tests.
* **Deciding experiment:** Benchmark real W2A16 / W2A8 / ternary kernels vs. W4A16 Marlin on the RTX 3070 at batch=1 and batch=8–16 (speculative verify), comparing both tok/s and held-out Rig pass rate after ParetoQ/QTIP recovery.

### 2.2 Activation Sparsity (`TEAL` + Native `ReLU²` / `TurboSparse`)
* **Status:** `untested`
* **Idea:** Even inside a dense model (or an active MoE expert), 40–80% of intermediate FFN activations are near-zero.
  * **Training-free (`TEAL`):** Threshold activations at 40–50% sparsity with sparse-activation GEMV kernels (skipping memory fetches for zeroed rows/columns of $W_{\text{down}}$ / $W_{\text{up}}$) — reported 1.5×–1.8× wall-clock CUDA decode speedup orthogonally to weight quantization.
  * **Trained (`ReLU²` / `ProSparse`):** Push FFN activation sparsity to 65–80% without the small-model capacity cliff of 2:4 weight pruning.
* **Deciding experiment:** Measure actual GDDR6 bytes read (via Nsight Compute) and decode tok/s on GA104 at 40%, 50%, and 70% activation sparsity vs. held-out Rig pass rate. Watch for sparse-gather memory coalescing overhead!

### 2.3 INT8 / INT4 Tensor Core Prefill (`QuaRot` / `SpinQuant`) & 2:4 Sparsity
* **Status:** `untested`
* **Idea:** Prefill on an 8k prompt is compute-bound, not memory-bound. Don't settle for 40.6 TFLOPS FP16 (FP32 acc) when GA104 has **162.6 TOPS INT8** and **325 TOPS INT4** (650 TOPS w/ 2:4 sparsity). Online Hadamard rotations (**QuaRot / SpinQuant**) suppress activation outliers so prefill GEMMs run cleanly in **W4A8** or **W4A4**.
* **Deciding experiment:** Measure cold 2k/8k prefill latency and accuracy drift of W4A8 / W4A4 vs. FP16/W4A16 prefill on the RTX 3070.

### 2.4 Entropy-Coded / Mixed-Bitwidth Weights (`DFloat11` / Layer Sensitivity / `Rig-imatrix IQ4_XS`)
* **Status:** `validated win on 1.5B (Rig-imatrix IQ4_XS: 793->707 MB, lossless 8/20, +16.8% tok/s to 736.6±8.1 tok/s, +29.1% verified/s to 0.8445±0.0086 over 3 runs); size-dependent on 0.5B/3B (Q4_K_M kept for 0.5B & 3B; 7B IQ4_XS testing)`
* **Idea:** Keep high-sensitivity layers (first/last layer, attention QKV, router) at 4-bit and FFN projections at 1.58–2-bit; also test GPU-parallel lossless entropy/bit-plane decompression in SRAM for high-precision sensitive tensors.
* **Deciding experiment:** Compare Pareto frontier of (average bits/weight, sustained decode tok/s, held-out Rig pass rate).

### 2.5 Conflict-Free Shared-Memory LUT GEMV (`FLUTE`) & Vector Quantization (`VPTQ` + `PV-Tuning`)
* **Status:** `untested`
* **Source:** *FLUTE* ([arXiv:2407.10960](https://arxiv.org/abs/2407.10960)), *VPTQ* ([arXiv:2409.16039](https://arxiv.org/abs/2409.16039)), *PV-Tuning* (NeurIPS 2024).
* **Idea:** Scalar 2-bit quantization can clip small 1.5B–3B coding models. **VPTQ** quantizes correlated weight sub-vectors to learned centroids (~2.2-bit), **PV-Tuning** replaces noisy STE with subspace coordinate descent over codebooks + assignments, and **FLUTE** replicates small LUTs across GA104's 100 KB/SM shared memory banks for bank-conflict-free small-batch GEMV (fitting a 3B model into ~0.85 GB!).
* **Deciding experiment:** Benchmark `FLUTE` 2–3 bit vs. Marlin-W4A16 on RTX 3070 across $B \in \{1, 4, 8, 16\}$ and compare PV-Tuned 2-bit 3B vs. 4-bit 1.5B (iso-bytes) on held-out Rig tasks.

### 2.6 Zero-Extra-VRAM Bit-Plane Self-Speculation (`QSpec` / `Any-Precision` / `AnyBCQ`)
* **Status:** `untested`
* **Source:** *QSpec* ([arXiv:2410.11305](https://arxiv.org/abs/2410.11305)), *Any-Precision LLM* ([arXiv:2402.10517](https://arxiv.org/abs/2402.10517)), *AnyBCQ*.
* **Idea:** Store weights once decomposed into binary bit-planes; draft by reading only the top 2–3 MSB bit-planes (~2× lower GDDR6 traffic), then verify in parallel at full 4-bit precision reusing the exact same weights and KV cache (**0 extra VRAM**, **0 separate draft model**, reported 1.64×–1.80× lossless speedup).
* **Deciding experiment:** Measure 2-bit/3-bit MSB draft agreement rate ($\alpha$) vs. 4-bit target on a Rig-tuned 1.5B–3B checkpoint.

### 2.7 Shallow-Wide Depth Pruning (`Minitron`) & Learnable 2:4 Sparsity (`MaskLLM`)
* **Status:** `untested`
* **Source:** *Minitron* (NeurIPS 2024), *MaskLLM* (NeurIPS 2024 Spotlight).
* **Idea:**
  1. **Minitron:** Structurally depth-prune a 7B/8B coding model down to a **shallower 14–18 layer 1.5B–2B** via logit distillation—directly cutting sequential layer-barrier latency by ~40–50% vs. 28–36 layer 1.5B backbones.
  2. **MaskLLM:** Learns 2:4 binary masks end-to-end via Gumbel-Softmax (avoiding one-shot pruning cliffs) to unlock GA104's 325 TOPS INT8 / 650 TOPS INT4 Sparse Tensor Cores for prefill and wide verify blocks.
* **Deciding experiment:** Depth-prune a 7B coder to 16 layers (~1.5B) via distillation on Rig+code; compare step latency and pass@1 vs. 28-layer 1.5B.

---

## Track 3: Parallel & Non-Autoregressive Decoding

GA104's W4A16 roofline gives ~22–45 tokens of near-free parallel verification headroom. Standard sequential draft models (and 4-token MTP) under-utilize it.

### 3.1 `DFlash` (Block Diffusion Speculative Decoding)
* **Status:** `untested`
* **Idea:** Train a tiny **block-diffusion drafter** (~50M–150M params) conditioned on target model hidden features that generates an entire **8–16 token candidate block in a single $O(1)$ forward pass**, verified losslessly by the target model in one pass. On low-entropy canonical Rig SSA, acceptance rates should be substantially higher than on natural language.
* **Deciding experiment:** Compare accepted tokens/step, draft+verify wall latency, and net tok/s on Rig edits across: (a) vanilla AR, (b) CPU suffix-array lookup, (c) EAGLE-3 autoregressive head, and (d) DFlash block-diffusion drafter.

### 3.2 `TiDAR` ("Think in Diffusion, Talk in Autoregression") & `Fast-dLLM v2`
* **Status:** `untested` (experimental — Rai Nano 2+)
* **Idea:**
  * **TiDAR:** Single unified forward pass with a hybrid causal/bidirectional attention mask that drafts via parallel diffusion and verifies autoregressively at the same time—no separate draft model, exact KV caching (reported 4.7×–5.9× over AR).
  * **Fast-dLLM v2 / Block Diffusion:** Adapt a pretrained AR checkpoint into a block-diffusion model with approximate block KV caching, unmasking multiple high-confidence SSA tokens per denoising step.
* **Deciding experiment:** Fine-tune a small Rig checkpoint into TiDAR / Fast-dLLM v2 and measure net wall-clock latency + pass@1 vs. DFlash speculative decoding at identical parameter count.

### 3.3 Solving the MoE + Speculation Collision (`MoE-Spec` + `EcoSpec` + Coactivation Loss)
* **Status:** `untested` (required if we adopt MoE)
* **Problem:** Naively verifying an 8–16 token draft block on an MoE triggers the *union* of experts across all candidate tokens ("sparsity collapse"), blowing up VRAM reads from 1.5B to 4–6B+.
* **Idea:**
  1. Heavy **always-on shared expert** (~50% of active FLOPs, immune to expert explosion) + training-time **temporal coactivation / stickiness loss**.
  2. Runtime **MoE-Spec** (hard per-layer expert budget $B$ across the verification block) + **EcoSpec** (score draft branches by marginal expert-loading bandwidth cost, not just token probability).
* **Deciding experiment:** Measure unique experts loaded per 8-token and 16-token verification block on Rig outputs, and compare net tok/s vs. an iso-latency dense model.

### 3.4 Zero-VRAM CPU Suffix-Array / N-Gram Prompt Lookup (`ngram-simple,ngram-cache`)
* **Status:** `massive validated win (144 KB training-only static Rig lookup cache + prompt ngram-simple at n=4, m=16 gives 3.6-5.4x decode speedup at 0 extra VRAM: 0.5B 1,220 tok/s, 1.5B 737 tok/s, 3B 547-565 tok/s, 7B 301.5 tok/s; beats 0.5B GPU neural draft 1.9x on 7B)`
* **Idea:** Maintain a fast CPU suffix automaton over the work-order context (target file, neighboring functions, `--map` signatures, previous repair attempt). Draft repeated identifiers and unchanged SSA blocks in <5 µs with zero VRAM cost; compose with DFlash when no exact match exists.
* **Deciding experiment:** Measure hit rate and accepted tokens/step on Rig repair & edit tasks.

### 3.5 Heterogeneous CPU-L3 + GPU Zero-Wait Speculation (`DuoDecoding` + `PEARL` + `HeteroSpec`)
* **Status:** `falsified for 0.5B (267 MB spills 5800X 32 MiB L3 into DDR4 -> 57.1 tok/s, 3.5x slower in Exp 007c); requires <=25 MB L3-resident draft`
* **Source:** *DuoDecoding* ([arXiv:2503.00784](https://arxiv.org/abs/2503.00784)), *PEARL* ([arXiv:2408.11850](https://arxiv.org/abs/2408.11850)), *HeteroSpec* ([arXiv:2505.13254](https://arxiv.org/abs/2505.13254)).
* **Idea:** The Ryzen 7 5800X has a **32 MiB unified L3 cache (~300–500 GB/s)** sitting 95% idle during GPU decode. Park a tiny 30M–50M 4-bit Rig drafter (~15–25 MB) **100% resident inside 5800X L3** drafting over AVX2 concurrently while the RTX 3070 verifies (`PEARL` post-verify overlap, **0 MB GPU VRAM**), paired with `HeteroSpec` zero-retraining entropy-adaptive verification lengths.
* **Deciding experiment:** Benchmark a 30M–50M Q4 model resident in 5800X L3 alongside RTX 3070 verify; check whether CPU draft throughput (>800 tok/s) and PCIe sync (<25 µs) outrun pure GPU drafting.

### 3.6 Bandwidth-Free Parallel SMC Steering (`genlm`) × Type-Inhabitation Prefix Automata
* **Status:** `untested` *(high-leverage pass@1 multiplier)*
* **Source:** *Type-Constrained Code Generation* (PLDI 2025, [arXiv:2504.09246](https://arxiv.org/abs/2504.09246)), *SMC Control / `genlm`* (ICLR 2025 Oral, [arXiv:2504.13139](https://arxiv.org/abs/2504.13139)).
* **Idea:** Because GA104 W4A16 decode is memory-bandwidth bound up to ~22–45 parallel tokens, decoding **$K=4\text{–}16$ parallel Sequential Monte Carlo (SMC) particles** reads the *exact same weights once per step* as batch=1 greedy! Score/resample particles mid-generation on the 5800X using **type-inhabitation checks** (verifying a well-typed completion of the return type is still reachable) + `rigc` (0.2 ms) compile/contract potentials—letting a 1.5B model punch far above its size at ~1× decode latency.
* **Deciding experiment:** Compare $K=1$ greedy vs. $K=8$ SMC particles with block-level type-inhabitation + `rigc` potentials on wall-clock time and pass@1 on the RTX 3070.

---

## Track 4: Memory Hierarchy, Long Context & Dynamic Depth

### 4.1 3:1 Hybrid Linear Attention (`Gated DeltaNet` / `Mamba-2`) + MLA
* **Status:** `untested`
* **Idea:** Make 75% of layers constant-state $O(1)$ recurrent layers (`Gated DeltaNet` / `Mamba-2`) interleaved with 25% MLA / sliding-window attention. Keeps decode speed flat from 1k to 64k+ context, shrinks KV footprint by ~75%+, and makes prefill near-linear.
* **Deciding experiment:** Compare cold/warm TTFT, decode tok/s at 2k vs. 32k context, VRAM footprint, and long-context multi-file Rig accuracy against standard GQA.

### 4.2 `Mixture of Recursions (MoR)` + GA104 4 MB L2 Cache Pinning
* **Status:** `untested` (highly experimental)
* **Idea:** Share transformer block weights across depth with per-token adaptive recursion depth (easy SSA tokens exit in 1–2 loops; tricky arithmetic/CFG tokens loop deeper). Combine with CUDA's **`cudaAccessPolicyWindow`** persisting L2 policy to pin a compact (~2–3 MB) shared recursive core or draft head inside GA104's **4 MB L2 cache (~1.5–2 TB/s)**—bypassing GDDR6 bandwidth entirely for repeated inner loops.
* **Deciding experiment:** Microbenchmark an L2-pinned 2 MB–3 MB recursive matvec loop on GA104 via Nsight Compute (verify L2 hit rate >90% and >1 TB/s effective bandwidth), then evaluate MoR quality/speed tradeoff on Rig.

### 4.3 `UltraMemV2` & `DeepSeek Engram` (Async-Prefetched DDR4 Conditional Memory)
* **Status:** `untested` (experimental — only if model knowledge outgrows 8 GB VRAM)
* **Idea:** Never offload hidden-state-routed MoE experts to DDR4 (reactive PCIe misses stall decode). Instead:
  * **UltraMemV2:** Ultra-sparse product-key memory rows inside VRAM (2×–6× lower batch-1 memory fetches than MoE FFN matrices).
  * **DeepSeek Engram:** Store static factual/stdlib/idiom lookup tables in DDR4 RAM indexed *deterministically by input token IDs*—so the runtime asynchronously prefetches the few KB of vectors over PCIe 4.0 while early layers compute (<3% throughput penalty).
* **Deciding experiment:** Benchmark async PCIe 4.0 prefetch overlap on the 5800X + RTX 3070 during a simulated 24-layer decode pass to measure actual stall overhead.

### 4.4 Non-Prefix Modular KV Stitching (`CacheBlend` / `EPIC` / `KVLink`)
* **Status:** `untested` *(upgrades prefix-locked RadixAttention)*
* **Source:** *CacheBlend* (EuroSys 2025 Best Paper, [arXiv:2405.16444](https://arxiv.org/abs/2405.16444)), *EPIC* (ICML 2025, [arXiv:2410.15332](https://arxiv.org/abs/2410.15332)), *KVLink* ([arXiv:2502.16002](https://arxiv.org/abs/2502.16002)).
* **Idea:** Work orders mix and match different `std/*.rig` modules and helper functions, breaking strict-prefix `RadixAttention`. Pre-compute KV chunks per module/function once (storing cold modules in DDR4 over PCIe 4.0), then stitch arbitrarily ordered modules on demand using `EPIC` LegoLink (attention-sink fix), `CacheBlend` (~15% selective recompute), or `KVLink` RoPE re-rotation.
* **Deciding experiment:** Measure TTFT and Rig pass@1 across 100 multi-helper work orders comparing full prefill vs. RadixAttention vs. `EPIC` / `CacheBlend`.

### 4.5 Versioned `RigC` Static-Spec KV `Cartridges` & `Doc-to-LoRA`
* **Status:** `untested` *(solves `rigc` co-evolution drift!)*
* **Source:** *Cartridges* ([arXiv:2506.06266](https://arxiv.org/abs/2506.06266)), *Doc-to-LoRA* ([arXiv:2602.15902](https://arxiv.org/abs/2602.15902)).
* **Idea:** Compile each pinned `rigc` revision's `CLAUDE.md` + `SKILL.md` + `std/*.rig` via offline self-study into a tiny **~256-virtual-token KV Cartridge (<2 MB VRAM; ~38× smaller than full-doc KV)**. Whenever `rigc` adds ops or changes semantics, re-cook `rigc-<rev>.cartridge` in minutes on Colab instead of retraining the whole model; compose additively with a repo-specific cartridge.
* **Deciding experiment:** Train a 256-token self-study Cartridge over `rigc` `f51bb95` docs + `std/`; compare TTFT, VRAM, and Rig pass@1 vs. stuffing full docs into context.

### 4.6 Zero-Calibration Sub-4-Bit KV Compression (`TurboQuant` / `PolarQuant`) & `YOCO++`
* **Status:** `untested`
* **Source:** *TurboQuant* (ICLR 2026, [arXiv:2504.19874](https://arxiv.org/abs/2504.19874)), *PolarQuant* ([arXiv:2502.00527](https://arxiv.org/abs/2502.00527)), *YOCO++* ([arXiv:2604.13556](https://arxiv.org/abs/2604.13556)).
* **Idea:** **TurboQuant** applies random orthogonal rotation + Lloyd-Max quantization + 1-bit `QJL` residual correction for **~6× KV compression (~3.5 bits/ch, zero calibration, unbiased attention inner product)**—unlocking $K=8$ SMC particles and large modular KV pools inside 8 GB VRAM. **YOCO++** adds weighted residual links to a single shared KV cache as a clean Rai Nano 2 architecture candidate.
* **Deciding experiment:** Benchmark 3.5-bit / 2.5-bit `TurboQuant` KV vs. FP16/FP8 KV on RTX 3070 at 2k/8k/32k Rig contexts for latency and exact `%reg` identifier copy fidelity.

---

## Track 5: Kernel Fusion & Workstation Execution

### 5.1 Persistent Megakernels (`Mirage MPK`-Style) & CUDA Graphs
* **Status:** `untested`
* **Idea:** Once active bytes/step drop below ~0.4 GB (<1 ms per forward pass), launching 300+ separate CUDA kernels wastes 15–30% of wall time on dispatch gaps and global-memory activation round-trips. Compile the decode step into a single **persistent SM-level task-graph megakernel** (keeping intermediate activations in registers/SRAM/L2).
* **Note on the new latency floor:** Above ~1,500–2,000 steps/sec, sequential layer count (SM barrier syncs) becomes the hard wall—favoring shallower/wider architectures and wider parallel speculation blocks.
* **Deciding experiment:** Profile baseline CUDA-Graph vs. fused/persistent megakernel latency per step on a 1.5B–3B model on the RTX 3070 with Nsight Systems.

### 5.2 `RadixAttention` Prefix Caching + `rigvk` VRAM Coexistence
* **Status:** `untested` (Phase 2)
* **Idea:** Persist KV/state prefixes for `rigc` docs, `std/*.rig` signatures, and active repo `--map` headers across Orchestrator bursts for <50 ms warm TTFT. Coordinate VRAM ceilings with `rigvk`'s GPU slot reservations (`RIGVK_GPU_SLOTS`) so Rai Nano 1 and Vulkan `kernel fn` verification runs never OOM each other on the single 8 GB card.

### 5.3 GA104 46-SM Wave-Quantization Elimination (`Stream-K` + `FastGEMV` + `FP6-LLM` + FP16-Acc Check)
* **Status:** `untested` *(hardware-specific RTX 3070 kernel win)*
* **Source:** *Stream-K* (CUTLASS), *FlashDecoding++ / `FastGEMV`* ([arXiv:2311.01282](https://arxiv.org/abs/2311.01282)), *FP6-LLM* ([arXiv:2401.14112](https://arxiv.org/abs/2401.14112)).
* **Idea:** GA104 has **46 SMs** (awkward non-power-of-two): standard 48/64-CTA grids tuned for A100/H100 spill into an underfilled 2nd wave (**~1.8× tail penalty**!). Use **Stream-K** sub-tile K-partitioning across exactly 46 SMs, CUDA-core **FastGEMV** (`LDG.E.128` + warp shuffles, avoiding 94% padded MAC waste of `m16n8k16` Tensor Cores at $B=1\text{–}4$), **FP6-LLM** (2+4-bit split) for ultra-sensitive layers, and verify actual `mma.f16.f16` vs `mma.f16.f32` throughput & numerical stability directly on this RTX 3070.
* **Deciding experiment:** Nsight Compute comparison of default Marlin/vLLM tile grids vs. 46-SM-tuned `Stream-K` / `FastGEMV` on 1.5B–3B linear shapes at $B=1, 8, 16$.

---

## Track 6: Cheap Full-Weight RLVR & Quantized Training (`PocketRL`)

### 6.1 `PocketRL` (`ActGRA` + BF16/4-bit Remainder) & On-Policy Dr. GRPO for Rig RLVR
* **Status:** `validated win (on-policy Dr. GRPO with real rigc --stack-guard + native ELF oracle + conciseness shaping lifted 3B SFT 8/20 -> 10/20, 4/4 clarify 0 FP, +35% verified/s 0.581 -> 0.785 in Exp 013a/013c; 3B/7B RLVR-v2 active)`
* **Reference:** [arXiv:2611.37942](https://arxiv.org/abs/2611.37942) — 84% persistent training memory reduction (113 GiB → 18 GiB at 7B; ~$1–$5/run on 1× rented RTX 5090), full-weight updates with zero LoRA inference tax.
* **Rig-specific synergy:** `rigc`'s **0.14–0.22 ms** compile speed + `--stack-guard` + `require`/`ensure` contracts + `cpu_dispatch` + `--profile-json` enable a tiered, high-throughput verifiable reward ladder:
  1. Lex/parse + canonical layout valid
  2. Type + SSA dominance + `effects` check valid
  3. Compiles + passes `--stack-guard` & contracts (+ `cpu_dispatch` for kernels)
  4. Passes independent semantic oracle
  5. *Among passing solutions only:* token conciseness + `--profile-json` cycles/IPC bonus
* **Open question to test:** ActGRA's per-layer QR basis fitting on MoE experts (fewer tokens per expert per batch) vs. dense models.

### 6.2 Experimental Extension: Quantized-Remainder QAT-RLVR *(Local 8 GB Training?)*
* **Status:** `untested` (high-risk / high-reward)
* **Idea:** Generalize PocketRL Section 2.2 (`BF16 weights + 4-bit stochastic remainder` = 2.5 B/param) down to **INT4 or 2-bit inference weights + 4–8-bit stochastic rounding remainder** (~1.0–1.5 B/param) paired with ActGRA.
* **Why it's exciting:**
  1. Zero train/inference quantization mismatch (RL optimizes the exact quantized weights deployed on the 3070).
  2. Persistent training memory for a 1.5B model drops to **~1.5–2.3 GB**, making **local RLVR / compression-recovery runs directly inside the RTX 3070's 8 GB VRAM** (with small rollouts and gradient checkpointing) worth testing.
* **Deciding experiment:** Prototype INT4 + 8-bit stochastic remainder + ActGRA on a 0.5B–1.5B toy Rig RLVR loop; verify gradient convergence (no update stalling), peak VRAM (<7.5 GB), and quality vs. BF16 PocketRL.

### 6.3 Zero-Data Compiler Self-Play (`AZR`) + Multi-Turn Repair RL (`RLEF`) + Cycle RL (`RLPF`)
* **Status:** `untested` *(solves the zero-corpus problem for a brand-new language!)*
* **Source:** *Absolute Zero Reasoner (`AZR`)* ([arXiv:2505.03335](https://arxiv.org/abs/2505.03335)), *RLEF* (ICML 2025), *RLPF* (2025).
* **Idea:** Use one model as both **Proposer** (inventing valid Rig programs + inputs across deduction, abduction, and induction at the ~20–80% learnability sweet spot) and **Solver**, verified deterministically by `rigc` (0.14–0.22 ms = **thousands of verifications/sec** on CPU or Colab VM!) with zero human data. Layer **`RLEF`** (multi-turn RL over real `generate → JSON diagnostic → patch` trajectories) and **`RLPF`** (`--profile-json` cycle-count rewards) plus optional **e-graph equality-saturation rewrites** over pure Rig SSA to synthesize provably equivalent optimization pairs.
* **Deciding experiment:** Run a 24h `AZR` self-play loop on Colab A100 with uploaded static `rigc` binary seeded with `std/` + Milestone 1 fixtures; measure held-out pass@1 delta.

### 6.4 SSA Def-Use Token-Level Credit Assignment (`EGCA` / `SRPO`)
* **Status:** `untested`
* **Source:** *EGCA* ([arXiv:2603.16158](https://arxiv.org/abs/2603.16158)), *SRPO* (2026).
* **Idea:** Standard GRPO smears one binary pass/fail reward across every token in a function. Because Rig is flat immutable typed SSA, `rigc`'s exact error span + backward SSA def-use slice (or earliest diverging `%val` in an instrumented trace) pinpoints the *exact guilty SSA instruction(s)*—concentrating negative advantage strictly on the causal tokens with zero extra critic VRAM (`SRPO` resets rollouts directly to the error point for counterfactual suffix credit).
* **Deciding experiment:** Compare RL steps to target held-out Rig pass@1 of vanilla GRPO vs. `rigc`-span + backward-def-use masked GRPO (`EGCA`-style).

### 6.5 On-Policy Self-Distillation (`OPSD` / `OG-OPSD`)
* **Status:** `untested`
* **Source:** *OPSD* (ICML 2026), *OG-OPSD* ([arXiv:2610.05070](https://arxiv.org/abs/2610.05070)).
* **Idea:** Use the *same* 1.5B–3B model as Student (prompted with only the work order) and Self-Teacher (prompted with privileged verified Rig solution / `rigc` diagnostic explanation), minimizing token-level reverse KL along the student's *own* rollouts, gated by verifiable pass/fail outcome (`OG-OPSD`). Delivers dense per-token supervision on a single GPU without hosting a 32B/70B teacher or fighting tokenizer mismatch.
* **Deciding experiment:** After light Rig SFT on 1.5B, compare 5k steps of SFT vs. GRPO vs. `OG-OPSD` on held-out Rig pass@1 and convergence wall-time.

### 6.6 Matrix-Orthogonalized & SGD-Memory Optimizers (`Muon` + `APOLLO-Mini`)
* **Status:** `measured (partial)` *(Full-weight Muon beat Full-weight AdamW 5/20 vs 3/20 in Exp 005b/005c, but both full-weight SFT runs suffered catastrophic forgetting of clarify/generalization compared to LoRA.)*
* **Source:** *Muon* ([arXiv:2502.16982](https://arxiv.org/abs/2502.16982)), *APOLLO* (MLSys 2025, [arXiv:2412.05270](https://arxiv.org/abs/2412.05270)).
* **Idea:** Apply **Muon** (5-step Newton-Schulz orthogonalized momentum: 50% less optimizer memory, ~2× sample efficiency vs. AdamW) to 2D hidden matrices and **APOLLO-Mini** (rank-1 random projection channel scaling, SGD-level memory, zero SVD cost) to embeddings/`lm_head`—stacking cleanly with PocketRL for fast Colab runs and local 8 GB experiments.
* **Deciding experiment:** Compare peak VRAM, step time, and held-out Rig loss of AdamW vs. `Muon` (2D) + `APOLLO-Mini` (1D/embed/`lm_head`) on 1.5B SFT/RLVR.

---

## Track 7 — Weight-Space Programming (WSP), Causal Activation Patching & Surgical Weight Editing

* **Status:** `validated win (Exp 011a-011d)`
  * **§7.1 Causal Module Grafting (`exp011a`):** Grafting ONLY 5 causally localized `(layer, component)` modules (`4.10%` of weights: `L23/17/22/04.self_attn` + `L02.mlp`) from `SFT-v1` into `LoRA-v4` strictly beat BOTH parents and naive 50/50 Model Soup (`exp009a`, `7/20`), reaching **`8/20` pass@1 with ZERO regressions**.
  * **§7.3 Surgical <0.05% MLP Column Editing (`exp011b`):** Editing ONLY **57,344 / 494,032,768 parameters (`0.01161%` of weights)** across 64 selective columns of `L23.mlp.down_proj` (localized strictly on synthetic practice probes!) recovered **100% of lost ambiguity detection (`0/4 → 4/4` clarify, `0 FP` across 3/3 repeats!)** on ultra-fast `0.5B-v32k` (`1,220 tok/s`, `260–278 ms` median latency), decisively outperforming coarse layer-swap grafting (`exp011c`, `7.9%` weights, `0/4` clarify).
* **Source:** *Sparks of Weight-Space Programming: LLMs can natively read & write neural network weights* (Takehi, Teoh, Zhang, Khattab, MIT CSAIL, Nov 2026 — `https://rikiyat.github.io/blog/weight-space-programming/`).
* **Core insight:** Treat neural network weights as an editable program rather than a black box changed only by global gradient descent or uniform weight averaging. Using a small budget of forward passes on **strictly synthetic practice prompts** (never eval tasks), an analyst/LLM inspects activations, attention patterns, and weight deltas, performs **causal activation patching** to localize exact layers/heads/MLP directions behind a failure or capability delta, and applies **surgical weight edits** (often modifying <0.1% of parameters, e.g., subtracting a failure direction from targeted `mlp.down_proj` columns or grafting only specific `(layer, submodule)` weight blocks).
* **Empirical scope boundary (from Takehi et al. Exp 8):** Surgical editing excels at **removing obstacles that hide an existing ability** (e.g., Qwen3.5-0.8B reasoning loops: editing 0.016% of weights lifted MATH-500 `7.9% → 48.1%` and IFEval `21% → 62%`), **recovering capabilities lost to catastrophic forgetting**, and **grafting complementary circuits between checkpoints** — whereas it does *not* invent brand-new language knowledge from scratch (that stays SFT/RLVR's job).
* **Concrete RigAI hypotheses to test:**
  1. **§7.1 Causal Layer/Module Grafting (`SFT-v1` ⊕ `LoRA-v4`):** Naive 50/50 linear Model Soup (`exp009a`) stayed at `7/20` despite the two 1.5B checkpoints having a `10/20` union on `eval_dev_v2`. Localize via causal activation patching on synthetic practice tasks (arithmetic, loops, stdlib, repairs, clarify) which layers/submodules (`attn` vs `mlp`) carry each checkpoint's advantage, and graft selectively per `(layer, component)` rather than averaging globally.
  2. **§7.2 Surgical Capability Recovery (`0.5B LoRA-v4` & `1.5B Full-Muon`):** Recover lost ambiguity/clarification detection (`0/4 → 3–4/4`) in ultra-fast `0.5B LoRA-v4` (`965 tok/s`, `267 MB`) and `1.5B Full-Muon` (`4/6` repair, `0/4` clarify) by localizing the exact middle/late attention/MLP layers where `Base`/`LoRA` diverges on synthetic ambiguous vs. unambiguous contracts and transplanting/steering ONLY those causal directions/layers.
  3. **§7.3 Surgical Failure-Direction Ablation (`mlp.down_proj` / `o_proj`):** Contrast activations on synthetic Rig practice rollouts that fail with recurring errors (false clarify on clear repairs, `redefined_value`/`type_mismatch`, dead blocks) vs. compiling passes; verify causal improvement via activation patching first, then permanently project out the offending direction from the top-contributing `mlp.down_proj` columns (<0.1% weights touched).
* **Deciding experiments:** Implement `scripts/wsp_probe_and_edit.py` (strictly synthetic practice probes, 0% eval overlap), export edited checkpoints through `COMPACT-32k` + `Q4_K_M`, and benchmark end-to-end on RTX 3070 against unedited checkpoints and naive Model Soup (`exp009a`).

---

## Track 8 — Cross-System Synthesis, Symbolic Amplifiers & Next-Gen Moonshots

> **Architectural premise:** Tracks 1–7 optimize individual subsystems. **Track 8** captures multiplicative **cross-system fusions** and **brand-new vertical-stack primitives** that only exist because RigAI owns the entire stack (`Rig / Rig-Wire ↔ rigc / rigvk ↔ Deterministic Oracles & RigSolver ↔ RigInfer ↔ Rai Nano / Puny`) on a single **Ryzen 7 5800X + RTX 3070 8 GB (GA104)** workstation.
>
> Approved in three execution tiers: **Tier 1 (Phase 3.5 First-Strike Wave, ready on today's codebase)**, **Tier 2 (Rai Nano 3.x & `RigInfer` Stage 2/3)**, and **Tier 3 (Deferred — Phase 4+)** — every item gated by a `<1 hr` falsification test before full implementation.

### Tier 1 — Immediate First-Strike Wave *(Phase 3.5, ready on today's codebase)*

#### 8.1 `RigMutant`: Inverted `RigSolver` Mutation-Score Auditor & Oracle Hardener *(Priority 0 — Critical Safety Gate)*
* **Status:** `implemented & verified (exp205, 73/73 pytest green)`
* **Implementation:** [src/rigai/rig_mutant.py](src/rigai/rig_mutant.py), [scripts/audit_rigmutant.py](scripts/audit_rigmutant.py), [tests/test_rig_mutant.py](tests/test_rig_mutant.py).
* **Systems combined:** `RigSolver` (`src/rigai/rig_solver.py` mutation engine, inverted + dropped guard/bounds-check mutants) × `Puny` outer & sub-node oracles (`src/rigai/riginfer_suite.py`) × `rigc` ~1 ms native scalar + pointer/buffer differential fuzzing.
* **Verified Audit Results (`exp205_rigmutant_audit_before/after.json`, 38 oracle audits / 1,164 compiled mutants in `~4.8 s` on 5800X):**
  * **BEFORE hardening — `RigMutant` immediately caught 4 real high-severity Weak Oracle Trap blind spots:**
    1. **Off-by-one buffer over-read/under-read (`lt→le`, `0→-1`, `%i2→%i`)** survived on `riginfer_vec_dot_f32` (`83.3%`), `riginfer_rms_inv_scale` (`84.8%`), and `d3_rs_wrong_stride_f32` (`82.9%`) because read-only input buffers in `make_f32_buf_oracle` lacked flanking non-zero poison sentinels.
    2. **Masked `+ %eps` bug (`op_flip: add→sub` on `mean + eps`)** survived on `riginfer_rms_inv_scale` (`84.8%`) because `eps=1e-5` was swamped by `mean=7.5` vs `tol=1e-4`.
    3. **Missing `n=1` and `n=-1` boundary cases** allowed `const_pm1: 0→1` and `cmp_sign: le→ule` / `signed↔unsigned` mutants to survive across 7 of 9 `RigInfer` unit oracles (`5/9 PASS`, `90.96%` true kill rate, 30 real non-equivalent survivors).
    4. **Square-matrix blind spot in Outer E2E Oracle:** `coupled:swap_params:%rows<->%cols` in `riginfer_q8_gemv_mat` **survived the Outer E2E Oracle** (`71.4%`) because `W_gate`/`W_up` were square `8×8`!
  * **AFTER hardening** (32B-aligned 8-float leading/trailing poison sentinels in `oracles_v3.py:make_f32_buf_oracle`, `n=1`/`n=-1` + zero-vector `eps=0.25` in all 9 `RigInfer` unit oracles, rectangular `dim=8, hidden=12` `W_gate/W_up/W_down` + poison flanks in `RigInfer` Outer E2E Oracle):
    * **`RigInfer` Unit Oracles (9/9):** `5/9 →` **`9/9 PASS`** (`90.96% →` **`99.15%` true kill rate**, `350/353`, **7 of 9 at `100.0%`**, `1.21 s` total = `~135 ms/oracle`).
    * **`RigInfer` Outer E2E Oracle:** Killed both `swap_params:%rows<->%cols` on `riginfer_q8_gemv_mat` and `op_flip:add->sub` (`+eps`) on `riginfer_rms_inv_scale` (`riginfer_rms_inv_scale` outer kill rate `79.3% → 86.2%`; remaining outer survivors are purely `n<=0`/`n=1` guards already killed `100%` by the complementary unit oracles!).
    * **Stratified 20-task `eval_dev_v3` sample:** `17/20 →` **`19/20 PASS`** (`94.84% →` **`95.59%` true kill rate**, `499/522`; `d3_rs_wrong_stride_f32` jumped `82.9% → 91.4%`; only `d3_arr_argmax_i64` remains at `87.1%`, documented honestly without modifying `eval_dev_v3` test cases).

#### 8.2 `RigSketch`: Logit-Lattice Single-ELF Parameterized Sketch Collapse
* **Status:** `implemented & verified — NEW PROJECT RECORD 132/144 (91.7%, 0 FP) on eval_dev_v3 (exp206, exp207a/b/c, 77/77 pytest green)`
* **Implementation:** [src/rigai/rig_sketch.py](src/rigai/rig_sketch.py), `top_logprobs=5` capture in [src/rigai/workers.py](src/rigai/workers.py) & [src/rigai/protocol.py](src/rigai/protocol.py), harness integration in [src/rigai/harness.py](src/rigai/harness.py), [scripts/falsify_rigsketch.py](scripts/falsify_rigsketch.py), [tests/test_rig_sketch.py](tests/test_rig_sketch.py).
* **Falsification Gate (`exp206_rigsketch_falsification.json` — PASSED DECISIVELY):**
  * **5800X Single-ELF 4-Hole Native Sweep Micro-Benchmark (`8^4 = 4,096` scalar loop-gas + `4,096` bounds-clamped `mem_ptr` = `8,192` evals):**
    * **`0.82 ms`** single-ELF `rigc` compile + **`1.823 ms`** native sweep (**`3.08 ms`** total end-to-end including `prlimit` sandbox), **`0 SIGSEGV`**, **`0` hangs**, **`IPC = 2.83–3.14`**.
    * **`4,492,972 evals/sec`** native (**`2,663,207 evals/sec`** end-to-end) — **`1,512×` faster** than subprocess `RigSolver` (`2,971 cands/s`).
  * **Failure-Distribution & Top-5 Logprob Audit (`exp206`):** `3/9 (33.3%)` of `Rai2-7B-v5.2` remaining semantic/runtime misses solvable in 1–3 local holes (vs `20%` kill gate), with **`3/3 (100%)`** localized inside the model's top-6 lowest-margin logprob tokens (`d3_median3_i64`, `d3_collatz_steps`, `d3_tri_number_inv`); `8/19 (42.1%)` of `Rai2-1.5B-v5.2` misses within `<=4` line edits of reference.
* **Key Engineering Fixes Discovered During Build:**
  1. **Stack-slot loop-gas counter (`%__gas_slot: ptr = alloca 8:i64`)** instead of block-param gas passing — handles arbitrary multi-block & nested loops (`loop -> step -> loop` in Collatz/tri_number_inv), shrinking `4,096`-combo sweeps from `352 ms` timeout to **`0.82–1.29 ms`**.
  2. **Parallel 8-core Stage-2 verification** (`50 ms` per-candidate timeout) + Occam's razor minimal-Hamming sorting so one infinite-loop Stage-2 survivor never head-of-line blocks other survivors.
  3. **Mandatory bounds-clamped pointer wrappers** (`CLAMPED_MEMPTR_HELPERS`) + `div/rem` `/0` & `INT_MIN/-1` guards guarantee **`0 SIGSEGV` / `0 SIGFPE`**.
* **Controlled `eval_dev_v3` A/B Results (serialized RTX 3070, pinned `rigc @ f51bb95`, `pulse load == quiet`):**
  * **`exp207a` (`1.5B-v5.2 + RigSolver(50ms) + RigSketch(100ms)`):** `109/144 →` **`114/144 (79.2%, +5 tasks over RigSolver 50ms, +18 over raw 1.5B)`**, `pass@1 = 111/144`, `17` Attempt-1 rescues (`6` via `RigSketch`: `3` Single-ELF + `3` beam), **`float_simd 20/20`**, `1.730 ver/s`, `54,892` Stage-1 combos (`99.68%` rejection).
  * **`exp207b` (`7B-v5.2 + RigSolver(50ms) + RigSketch(100ms)`):** `125/144 →` **`126/144 (87.5%, 0 FP)`**, `10` rescues (`3` Single-ELF multi-hole rescues: `d3_median3_i64`, `d3_collatz_steps`, `d3_tri_number_inv`), `int_bit 21/24`, `cfg_loop 17/24`, only `2.28 s` total solver time across 160 tasks (`14 ms/task`). *(Honest hardware note: `logprobs=True` in `llama-server` adds ~8% decode overhead on 7B: `282.3 → 258.8 tok/s`.)*
  * **`exp207c` (`1.5B-RLVR → RigSolver + RigSketch → 7B-v5.2` Cascade):** `128/144 (88.9%) →` **`132/144 (91.7%, +2.8 pts, 0 FP — NEW PROJECT RECORD!)`**, `148/160 (92.5%)` all-tasks, **5 strata at 100%** (`float_simd 20/20`, `repair_compile 12/12`, `repair_semantic 12/12`, `gpu_kernel 12/12`, `clarify 16/16`), `int_bit 22/24`, `mem_ptr 22/24`, `cfg_loop 18/24`, `multi_std 14/16`, escalations `37 → 33` (`-32.7%` vs raw `49`), **`1.334 ver/s`**, `20` rescues (`5` Single-ELF + `1` beam via `RigSketch`, `24,073` Stage-1 evals, `99.61%` rejection).

#### 8.3 `Solver-Bridged RLVR`: Live In-Loop Zero-Group (`0/G`) Rescue & Minimal-Diff Token Contrast
* **Status:** `approved (Tier 1)`
* **Systems combined:** On-policy `Dr. GRPO` RLVR (`scripts/colab_rlvr_v5.py`) × live asynchronous CPU `RigSolver` / `RigSketch` × surgical 1–3-token minimal-diff contrast credit assignment.
* **Idea:** Hard algorithmic prompts (`cfg_loop`, `int_bit`, `mem_ptr`) frequently yield `0/G` passes during GRPO rollouts → exact `0` group advantage (wasting 20–40% of GPU compute on the hardest tasks). Run `RigSolver`/`RigSketch` **asynchronously on CPU cores during the GPU backward pass** on every `0/G` failed group; whenever a near-miss student rollout $y$ is rescued into a verified 1–3-token minimal-diff fix $y^*$, inject $(y, y^*)$ directly into the active training step:
  * **KL-stability requirement:** Apply a **clipped DPO / OPSD-style auxiliary contrast loss** strictly masked to the 1–3 diverging tokens of $(y, y^*)$ (`0` weight on all shared prefix/suffix tokens) rather than raw unbounded GRPO importance ratios $\pi_\theta / \pi_{\text{old}}$, guaranteeing rock-solid KL stability while staying 95%+ on-policy with zero critic VRAM.
* **Hardware / physics math:** GPU backward + optimizer takes `500–2,000 ms` while asynchronous CPU `RigSolver`/`RigSketch` completes in `10–50 ms` → **`0%` wall-clock slowdown**, converting `~30–50%` of otherwise dead `0/G` hard groups into the highest-SNR token-level gradients in the run.
* **Falsification test (<1 hr):** Replay logged `0/G` RLVR rollouts from `1.5B-v5.2` to verify rescue yield (`1–3` token diffs) and check KL / gradient-norm stability over 50 micro-steps of clipped DPO/OPSD contrast loss vs. vanilla Dr. GRPO.

#### 8.4 `Puny-Pipe` + `RigSession`: Zero-Idle Asymmetric 5800X↔3070 DAG Pipelining & Living Episodic Compiler Memory
* **Status:** `Puny-Pipe implemented & verified (exp209, 81/81 pytest green); RigSession strictly gated OFF on benchmarks & queued for interactive engineering sessions`
* **Implementation:** Asymmetric `C=1` producer-consumer DAG pipeline + Linux per-thread `os.sched_setaffinity` core pinning + async `RigMutant` integration in [src/rigai/puny.py](src/rigai/puny.py), [scripts/bench_puny_pipe.py](scripts/bench_puny_pipe.py), [tests/test_rigbuild_puny.py](tests/test_rigbuild_puny.py).
* **Critical Hardware Findings Discovered & Fixed (`exp209_puny_pipe_ab.json`, 9-node `RigInfer` DAG, `pulse load == quiet`, `RigVault`/`RigSession` OFF):**
  1. **2C/6C vs 1C/7C Core Pinning:** Pinning `llama-server` to only 1 physical core (`taskset -c 0,8`) starved its CPU-side `ngram-simple,ngram-cache` speculative lookup threads (`-2.30%` decode `tok/s`). Giving `llama-server` **2 physical cores (`taskset -c 0,1,8,9`)** and pinning the async CPU verifier/solver/mutant pool to the remaining **6 physical cores (`2-7,10-15`, 12 logical cores)** cut GPU decode impact in half to **`-1.28%` (strictly `<2%` PASS!)**.
  2. **KV-Hot Tier-Batched Escalation Scheduling:** Interleaving Attempt 2/3 across Layer-0 nodes evicted `7B`'s single-slot KV prefix cache (`+618 ms`). Switching to **Wave-1 Fast-Tier (`1.5B`) overlapped sweep** (zero KV thrash) followed by **node-consecutive Strong-Tier (`7B`) Attempt 2→3** (100% KV prefix reuse) + overlapped async `RigMutant` eliminated the KV regression completely!
* **Controlled A/B/C Results (`exp209_puny_pipe_ab.json`, cold start with `§8.1 RigMutant` oracle gate active):**
  * **Arm A (Sequential Unpinned + `50ms` `RigSolver` + `RigMutant`):** `19,689 ms` wall (`gpu=18,863 ms`, `cpu=706 ms`, `overlap=0 ms`, `407.24 tok/s`, `5/9` local autonomous, hardened Outer E2E PASS).
  * **Arm B (`Puny-Pipe` KV-Hot 2C/6C + `50ms` `RigSolver` + `RigMutant`):** `19,694 ms` wall (`cpu=899 ms`, **`overlap=554.5 ms`**, `401.95 tok/s`, **`-1.30%`** `<2%`).
  * **Arm C (`Puny-Pipe` KV-Hot 2C/6C + `3×` deeper `150ms` `RigSolver + 150ms RigSketch` + `RigMutant`):** **`19,593 ms` wall (`-95.9 ms` faster than Sequential Arm A despite `+51.6%` / `+364 ms` MORE CPU search & auditing work!)**, **`overlap = 738.0 ms` (`69.0%` of all CPU work hidden behind GPU decode)**, `402.04 tok/s` (**`-1.28%`** `<2%`), `5/9` local autonomous (the 4 escalated `RigInfer` nodes are structural/compile misses requiring Nano 3 FP32/quantized kernel training rather than deeper search), hardened Outer E2E PASS.

#### 8.5 `RigTwin`: Dual-Backend Native Self-Oracle & Autonomous AVX2 / Vulkan Kernel Arena
* **Status:** `implemented & verified — FALSIFICATION GATE CRUSHED (exp210: 13.48x & 6.67x AVX2 speedups, 0.30–0.59 ms 10,000-input fuzz, 84/84 pytest green)`
* **Implementation:** [src/rigai/rig_twin.py](src/rigai/rig_twin.py), [scripts/eval_rigtwin.py](scripts/eval_rigtwin.py), [tests/test_rig_twin.py](tests/test_rig_twin.py).
* **Verified Falsification & 5800X Hardware Profile Results (`exp210_rigtwin_avx2.json`, `pulse load == quiet`, `rigc @ f51bb95 --profile-json`):**
  * **`riginfer_vec_dot_f32_avx2` (2×-unrolled dual-accumulator AVX2 `f32x8` FMA + arbitrary tail):**
    * Single-binary `rigc` compile: **`0.78 ms`**.
    * **10,000-input native differential fuzz** (all non-multiple-of-8 tails `0..63`, `n <= 0`, subnormals, negatives, extremes, `tol = 1e-4`): **`0.304 ms`** (`33×` faster than `<10 ms` gate!), `0` mismatches.
    * **5800X `--profile-json` speedup (`n = 2048 × 20,000` iters):** `1.7114 µs →` **`0.1269 µs/call` (`13.48×` wall speedup, `16.33×` cycle reduction `162.3M → 9.94M`, `IPC 1.265 → 2.550`, `32.27 GFLOP/s` single-core!)** — `4.5×` above the `>3×` gate.
  * **`riginfer_relu2_gate_f32_avx2` (2×-unrolled AVX2 `f32x8` + arbitrary tail + flanking sentinel guards):**
    * Single-binary `rigc` compile: **`0.65 ms`**.
    * **10,000-input native differential fuzz (with flanking buffer sentinels):** **`0.587 ms`** (`17×` faster than `<10 ms` gate!), `0` mismatches.
    * **5800X `--profile-json` speedup (`n = 2048 × 20,000` iters):** `0.6879 µs →` **`0.1032 µs/call` (`6.67×` wall speedup, `14.5×` cycle reduction `63.16M → 4.36M`, `59.56 GFLOP/s` single-core!)**.
  * **Negative Controls (Self-Oracle Integrity):** Dropping the non-multiple-of-8 scalar cleanup tail in either `vec_dot` or `relu2_gate` was caught in **`0.136 ms`** (`exit=42`).
  * **GPU Kernel `cpu_dispatch` Self-Oracle (`riginfer_k_residual_add_f32`):** Verified `128` arbitrary lengths (`n = 0..127` including non-multiple-of-64 workgroup tails & sentinel guards) in **`0.417 ms`** (`0.89 ms` compile). *(Note: `rigvk` is present at `rigc/build/rigvk` as `rigc`'s SHM Vulkan runtime helper; live GA104 Vulkan dispatch cross-checking via `std/gpu.rig` is queued for Stage 2 `RigInfer-JIT`.)*

#### 8.6a `RigTrace`: Concrete Runtime Value-Trace Repair *(Fast-Tracked into Tier 1)*
* **Status:** `implemented & A/B evaluated (exp208; +1 zero-shot win on 7B with 0 regressions; opt-in via HarnessConfig.enable_rig_trace & ready for Nano 3 RLEF trace logging)`
* **Implementation:** [src/rigai/rig_trace.py](src/rigai/rig_trace.py), tail formatting in [src/rigai/repair_slice.py](src/rigai/repair_slice.py), opt-in harness hook (`HarnessConfig.enable_rig_trace`) in [src/rigai/harness.py](src/rigai/harness.py), [scripts/eval_rigtrace_ab.py](scripts/eval_rigtrace_ab.py), [tests/test_rig_trace.py](tests/test_rig_trace.py).
* **Controlled Zero-Shot A/B Results (`exp208_rigtrace_ab.json`, `eval_dev_v3` scalar Attempt-1 semantic/runtime misses across `int_bit`, `cfg_loop`, `float_simd`, `repair_semantic`, `RigSolver` OFF):**
  * **`Rai2-7B-v5.2 Q4_K_M` (`11` traced Attempt-1 semantic misses):**
    * Control A (standard tail): `0/11 (0.0%)` rescued.
    * Treatment B (`+ RigTrace` concrete value table): **`1/11 (9.1%, +1 net win on `d3_rotr32`, `0` regressions)`**, mean trace capture **`0.328 ms`**, `+121.1` tail tokens, **100% KV prefix preserved** (`cache B >= cache A` on every task).
  * **`Rai2-1.5B-v5.2 IQ4_XS` (`21` traced Attempt-1 semantic misses):**
    * Control A: `1/21 (4.8%)` vs Treatment B: `1/21 (4.8%)` (`+0` net, `0` regressions, `0.232 ms` capture, `+95.2` tail tokens).
* **Verdict:** Strictly non-negative zero-shot (`+1` on 7B, `0` regressions across 32 misses, sub-millisecond capture, zero KV prefix invalidation), while confirming that models **untrained** on concrete execution traces only partially exploit them zero-shot (`9.1%` vs `0.0%`). Kept opt-in (`enable_rig_trace=False` default) for zero-overhead baselines and ready as the concrete-trace logger for **Nano 3 Stage-2 RLEF training**, where trace-conditioned multi-turn repair will be trained in-distribution.

---

### Tier 2 — Rai Nano 3.x & `RigInfer` Stage 2/3 Roadmap

#### 8.6b `ObsEq-SMC`: Lockstep Concrete Observational-Equivalence Beam Deduplication
* **Status:** `approved (Tier 2 — queued behind FactorSpec / RigInfer)`
* **Systems combined:** `RigInfer` / `cpp/rigai_factorspec_server.cpp` parallel GPU decode × `<1 µs/block` embedded 5800X C++ concrete Rig SSA interpreter.
* **Idea:** Directly cures why `Adaptive-K4` failed (`exp009f`/`010e`/`012d`/`013d`): low-entropy SFT/RLVR models burn all $K$ parallel slots on cosmetic syntactic spellings (`%t1` vs `%x1`, commuted ops) of the exact same buggy computation. Trigger $K=4\text{–}8$ branching *only* on high-entropy / low-ngram-hit regions (respecting `Exp 017`), while an embedded 5800X SSA interpreter executes all $K$ partial beams in lockstep on 4–8 probe/example inputs (`~20–50 ns/op`):
  1. **Semantic Deduplication:** Whenever two beams produce identical concrete value vectors across probes at a block boundary, kill the duplicate and re-fork at the highest-entropy unvisited logit—guaranteeing all $K$ slots on GA104's compute ridge explore distinct algorithms.
  2. **DOA Early Pruning:** Kill any beam immediately (`<1 µs`) upon `ret` mismatch on known examples, div-by-0, NaN, OOB offset, or loop-gas expiry without wasting tail decode tokens.
* **Falsification test (<1 hr):** Replay `K=8` sampled completions of `Rai2-1.5B-v5.2` on 24 hard `eval_dev_v3` tasks through a prototype concrete probe evaluator to measure exact semantic duplicate rate and DOA token savings.

#### 8.7 `Rig-Pointer`: Dominator-Masked Typed Pointer-Network Operand Head + L2-Pinned ~256-Token `Rig-Wire` Split Head
* **Status:** `approved (Tier 2 — Nano 3.2+)`
* **Systems combined:** `Rig-Wire` (`src/rigai/rig_wire.py`, `exp204`) × `FactorSpec` dominator/type table × GA104 4 MiB Persisting L2 (`5,448.6 GB/s`) × Pointer-Network operand attention.
* **Idea:** Even in `Rig-Wire`, static `v0..v63` tokens have arbitrary function-dependent meanings, forcing models to track register indices in working memory. Exploit `Rig-Wire`'s strict deterministic phase alternation (`[OP.TYPE]` → `[ARG1]` → `[ARG2]`) and single-assignment def positions $i_v$:
  1. **Opcode Phase → L2-Pinned ~256-Token Split Head:** Pin the entire ~256-token `Rig-Wire` opcode/control/constant head (`1.83 MB` FP16 / `0.92 MB` INT8 on `7B`) permanently inside GA104's `2.75 MiB` persisting L2 window (`5,448.6 GB/s` → **`0.3 µs`**, `~600×` faster than 32k GDDR6 `lm_head`), reclaiming `65–235 MB` of untied `lm_head` VRAM on `7B`/`14B`.
  2. **Operand Phase → Typed, Dominator-Masked Pointer Head:** Replace static `v0..v63` logits with $q_t \cdot k_v = (W_q h_t) \cdot (W_k h_{i_v})$ (`r=128`, `1.8 MB` params on `7B`) evaluated strictly over the **2–20 currently-dominating SSA defs matching `expected_operand_type(op, arg_idx)`**—making `undef_value`, `use_not_dominated`, and `type_mismatch` structurally impossible while scaling cleanly to `v100+` functions.
* **Falsification test (<1 hr):** Run a **15-minute frozen-hidden-state linear `(W_q, W_k)` (`r=128`) operand pointer probe** on `Rai2-1.5B-v5.2` over 500 `Rig-Wire` functions and compare top-1 held-out operand prediction accuracy against static `v0..v63` `lm_head` logits before committing to full adapter training.

#### 8.8 `RigInfer-JIT` + Subgroup-Native `.rwt` Packing + Branching Tree-N-Gram Speculation
* **Status:** `approved (Tier 2 — RigInfer Stage 2/3)`
* **Systems combined:** `RigInfer` × `rigc`/`rigvk` (`<5 ms` JIT compilation) × GA104 32-thread subgroups × `Rig-Wire` + `RigSession` rolling suffix automaton.
* **Idea:** Rather than building another dynamic GGUF interpreter like `llama.cpp`, make `RigInfer` a **Static-Shape Model Compiler ("Model-as-a-Rig-Program")** co-designed with GA104 silicon:
  1. **`RigInfer-JIT`:** For each pinned `Rai Nano` checkpoint, emit model-specific Rig + `rigvk` SPIR-V source with every dim, stride, 46-SM `Stream-K` partition, mixed-bitwidth layer schedule, and KV offset baked in as compile-time constants (`<5 ms` compile via `rigc` on load), plus an automated `objdump`/`spirv-dis` roofline-diff feedback loop generating compiler optimization work orders for `rigc` itself (Level 3/4 RSI).
  2. **Subgroup-Native `.rwt` Weight Format:** Replace CPU-centric 256-element GGUF super-blocks (which broke `0.5B` `hidden=896` in `Exp 014`) with **32-/64-weight Vulkan-subgroup-aligned tiles** (`4.25 BPW` = 64 4-bit weights + inline FP16 scale) pre-swizzled for 100% coalesced `LDG.E.128` loads with zero scale bit-unpacking and offline physical compaction of pruned/`WSP`-dead FFN channels.
  3. **Branching Tree-N-Gram Speculation inside GA104's ~22-Token Compute Ridge:** Fuse `RigInfer-JIT` + `Rig-Wire` + `RigSession`'s rolling suffix automaton using custom tree attention masks so a **22-token *branching* draft tree** (covering multiple legal next op/operand continuations simultaneously, not just `llama.cpp`'s single linear chain) verifies inside ONE GDDR6 weight read — targeting **`+35–80%` effective `tok/s`** over linear `ngram-cache`!
* **Falsification test (<1 hr):** (a) Compile ONE shape-baked `rigvk` `.rwt` `[3584×3584]` Q4 GEMV shader on RTX 3070 and verify `≥250 GB/s` (vs `350.8 GB/s` GDDR6 peak and `llama.cpp` `Q4_K_M`); (b) simulate branching 22-token tree-n-gram acceptance vs. linear `m=16` chain on logged `eval_dev_v3` `Rig-Wire` traces.

#### 8.9 Unified Behavioral-Fingerprint Substrate (`SemHash-Vault` / `Diff-Vault` + `RigSynth` AVX2 OE-CEGIS)
* **Status:** `approved (Tier 2 — merged single substrate)`
* **Systems combined:** `RigVault` (`src/rigai/rig_build.py`) × 5800X AVX2 + 32 MiB L3 × `RigSketch`/`RigSolver` × `Puny` Layer-0 leaves × optional `0.5B` op/const prior.
* **Idea:** Unify semantic vault retrieval and zero-GPU leaf synthesis around **one shared 16-input canonical AVX2 concrete probe basis (`4 × 256-bit` regs = `128 B` behavioral signature)** with safe per-signature probe generators (respecting pointer/length coupling so probes never segfault):
  1. **`SemHash-Vault` (`O(1)` Semantic Retrieval):** Replace `RigVault`'s linear `fn_name`/contract scan with syntax-, name-, SSA-renaming-, and small-arg-permutation-invariant behavioral hashing (`144 B/entry` → `100,000` functions fit in `14.4 MB` inside 5800X's 32 MiB L3; `<1 µs` exact hash, `<15 µs` AVX2 nearest-neighbor scan).
  2. **`Diff-Vault` (Zero-GPU Near-Hit Adaptation):** Route behavioral near-hits (matching e.g. 12/16 probes or differing by sign/constant/stride) directly to `RigSketch`/`RigSolver` (`0` GPU tokens!) or inject them as the #1 dynamic `neighbor_function` to trigger `5×` `ngram-simple` prompt-copy decode.
  3. **`RigSynth` (Nano-Biased AVX2 OE-CEGIS Leaf Synthesizer):** Bottom-up observational-equivalence enumerative synthesis collapsing semantically identical pure scalar/bit Rig SSA DAGs inside 5800X's 32 MiB L3 (`~200M–400M` exprs/s across 8 AVX2 cores; `~200k` unique equivalence classes DDR4-free). Runs in 3 modes: (a) `15 ms` zero-GPU fast-path for pure `int_bit`/index leaves, (b) `0.5B`-prior-biased A* grammar (`40^k → 8^k`, reaching 8–10 ops in `<30 ms`), and (c) sub-expression hole synthesis inside loops (`<5 ms`).
  * *Integrity guardrail:* Vault components remain strictly disabled by `eval_guard` on generalization/sealed benchmarks; `RigSynth` is benchmarked transparently as a deterministic CPU solver.
* **Falsification test (<1 hr):** Build a 150-line C++/AVX2 prototype of the shared 16-input probe basis; test (a) `RigSynth` solve rate on `eval_dev_v3`'s 24 `int_bit` tasks within `20 ms` (kill leaf synthesis if `<30%`), and (b) `SemHash-Vault` + `Diff-Vault → RigSolver` zero-GPU hit rate on 30 paraphrased / arg-permuted / off-by-one variants of 200 non-eval `Corpus v5` functions.

#### 8.10 `L2-WSP`: Live Quantized 7B/14B Brain-Surgery & Syntax-Phase-Gated Micro-Skill Patches
* **Status:** `approved (Tier 2 — supersedes heavy Multi-LoRA Arena for micro-skills)`
* **Systems combined:** Track 7 `WSP §7.3` (`<0.05%` MLP columns) × `RigInfer` quantized forward pass × GA104 4 MiB Persisting L2 (`5,448.6 GB/s`) × `FactorSpec` syntactic phase state.
* **Idea:** PyTorch `wsp_probe_and_edit.py` requires FP16 weights (`14 GB` for `7B`, `28 GB` for `14B`), blocking local 8 GB RTX 3070 Brain-Surgery on our strongest checkpoints—even though `WSP §7.3` is **100% forward-pass-only** (no backprop, no optimizer state!). Meanwhile, `10–30 MB` Multi-LoRA adapters burn VRAM and add `x @ A @ B` latency at every layer. Because editing 64 columns $S$ of `mlp.down_proj` is algebraically identical to a **zero-copy sparse additive residual** $y = W_{q4} x + \Delta W_{:,S} \, x_S$:
  1. **Live Local 7B/14B Brain-Surgery inside 8 GB VRAM:** Collect forward activation contrasts over ~40 synthetic practice probes directly on resident quantized `7B` (`3.9 GB`) or `14B` (`5.3 GB`) inside `RigInfer` in **`<3 seconds`**, emitting a `<250 KB` sparse patch hot-applied without dequantizing or reloading.
  2. **Syntax-Phase-Gated Dynamic Skill Switching (Within ONE Generation):** Gate different L2-pinned `<250 KB` patches per token based on the CPU Rig SSA parser's live phase (`CLARIFY` decision tokens `0..3` vs `loop` headers/back-edges vs `ptradd`/`load` strides vs `kernel fn` bounds checks) — **superseding heavy Multi-LoRA Arena for micro-skill routing** (`100×` smaller, `0` weight copies, composable additively).
* **Hardware / physics math:** On `7B` (`d=3584`), 64 edited columns = `458 KB` FP16 (**`229 KB` INT8**); even **10 composable patches = `2.2 MB` INT8** pinned inside GA104 persisting L2 (`5,448.6 GB/s`) → **`0.04 µs/token`** (~0.00% overhead!).
* **Falsification test (<1 hr):** On `Rai2-1.5B-v5.2` (fits in 8 GB FP16 PyTorch), run forward-only contrast probes on synthetic `mem_ptr` stride-bug vs. clean-stride pairs and test whether applying a sparse 64–128 column $\Delta W_{:,S} x_S$ residual *only on `ptradd`/`load` tokens* cuts stride errors with zero regression on other strata.

---

### Tier 3 — Deferred *(Phase 4+ Only)*

#### 8.11 `NeuroCompile`: Neural-to-Rig Symbolic Distillation of Orchestrator & `Puny` Micro-Calls
* **Status:** `deferred (Phase 4+ — explicitly gated on >=1,000 diverse multi-module Puny trajectories)`
* **Systems combined:** `Puny` / Orchestrator trajectory logs × `Rai Nano` / Frontier × `rigc` (`<1 µs` native ELF).
* **Idea:** Compile high-frequency deterministic `Puny` micro-decisions (tier routing `0.5B`/`1.5B`/`7B`/`RigSynth`, ABI contract expansion, diagnostic clustering, ambiguity pre-screening) from logged `(features, neural_decision, ground_truth_outcome)` traces into verified `<1 µs` native Rig decision binaries (`>150,000×` faster than a `150–400 ms` GPU call, `0` VRAM), retaining an OOD confidence margin that falls back to neural only on unseen patterns.
* **Explicit gate:** Do **not** deploy until **`≥1,000` diverse multi-module `Puny` trajectories** have been logged across multiple distinct codebases, preventing overfitting to the initial 9-function `RigInfer` module.
* **Falsification test (<1 hr, when ready):** Cross-validate a 30-line pure-Rig cascade pre-router distilled from `eval_dev_v3` telemetry logs against `make_cascade_pre_router("heavy")` (`src/rigai/workers.py`) on `verified/s`.

---

## Prioritized Experimental Hit List *(Highest ROI First)*

### Core Single-Subsystem Hit List *(Tracks 1–7)*

| Rank | Technique | Primary Multiplier | Effort | Why It's Uniquely Unfair on Rig + RTX 3070 |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **§1.7 `COMPACT` / `VocabTrim`** (152k → 32k vocab) | **−350–700 MB VRAM**, **~4–5× faster `lm_head`** | Very Low | Dead multilingual tokens eat ~25–30% of a 1.5B model; directly attacks Exp 001's 180 tok/s wall. *(VALIDATED)* |
| **2** | **§1.4 `GaaD`/`FactorSpec`** + **§1.6 `TokDrift`/$\Phi$** | 0% SSA compile errs + higher $\alpha$ | Low–Med | Fixes Exp 001's context-free GBNF limits using Rig's exact typed-SSA dominator constraints. |
| **3** | **§4.6 `TurboQuant` (3.5-bit KV)** + **§4.4 `CacheBlend`/`EPIC`** | **~6× smaller KV**, **2–8× warm TTFT** | Low–Med | Modular per-`std/*.rig` KV stitching + VRAM headroom for `rigvk` & SMC. |
| **4** | **§3.6 Batch-Free SMC ($K=8$)** × **`rigc` 0.2 ms** | Pass@1 jump at ~1× latency | Med | Exploits GA104's free W4A16 batch-16 compute ridge + 0.2 ms verifier. |
| **5** | **§6.3 `AZR` Self-Play** + **§6.4 `EGCA` SSA Credit** + **§6.5 `OG-OPSD`** | Solves zero-corpus Rig training | Med | Turns static `rigc` on Colab A100/H100 (or 5800X) into an infinite, noiseless RLVR flywheel. |
| **6** | **§3.5 `DuoDecoding` (5800X 32 MiB L3)** + **§1.5 `CaD`** | 2.5–4× decode/edit speed, 0 GPU draft VRAM | Med–High | Uses idle 32 MiB CPU L3 cache for neural drafting + parallel `COPY` splicing for repairs. |
| **7** | **§2.6 `QSpec`/`AnyBCQ`** + **§2.5 `FLUTE`/`PV-Tuning`** + **§5.3 46-SM `Stream-K`** | Max tok/s from GA104 silicon | High | Eliminates 46-SM tail waves and unlocks 2-bit VQ or 0-VRAM bit-plane self-speculation. |
| **8** | **§4.5 `Cartridges`** (`rigc-<rev>.cartridge`) | **~38× smaller static doc KV** | Med | Hot-swappable <2 MB KV cartridge per `rigc` revision—adapts in minutes as `rigc` evolves. |

### Approved Track 8 Cross-System Execution Queue *(Phase 3.5 → Phase 4+)*

| Tier / Wave | Technique | Primary Multiplier | Effort | Key Guardrail / Prerequisite |
| :--- | :--- | :--- | :--- | :--- |
| **T1 · P0** | **§8.1 `RigMutant`** *(Oracle Auditor)* | Mechanizes Weak Oracle Trap gate (`<20 ms`, 16× Frontier fix compression) | Very Low | Run immediately on `riginfer_suite.py` + `eval_dev_v3`; 1 ms fuzz filters equivalent mutants. |
| **T1 · W1** | **§8.2 `RigSketch`** *(Single-ELF Collapse)* | **300×–1,500×** `RigSolver` sweep (`1M+` evals/s); unlocks 2–4-op bugs at `K=1` | Low–Med | Mandatory loop-gas counter + **bounds-clamped `mem_ptr` wrappers** (0 `SIGSEGV`). |
| **T1 · W1** | **§8.3 `Solver-Bridged RLVR`** | Rescues dead `0/G` hard GRPO groups at `0%` wall-time tax | Low–Med | **Clipped DPO/OPSD auxiliary contrast loss** on 1–3-token diffs (never unbounded GRPO ratios). |
| **T1 · W1** | **§8.4 `Puny-Pipe` + `RigSession`** | Free `150–300 ms` overlapped CPU search (`C=1` GPU) + live session memory | Low–Med | Dedicated **CPU core pinning** (`llama-server` vs `RigSolver`) + `eval_guard` OFF on evals. |
| **T1 · W1** | **§8.5 `RigTwin`** *(Dual-Backend Self-Oracle)* | Zero-human-oracle AVX2/`rigvk` kernel evolution (`10,000×` faster fuzzing) | Med | Strict relative/ULP tolerances + `cpu_dispatch`-vs-Vulkan silicon race check. |
| **T1 · W1** | **§8.6a `RigTrace`** *(Concrete Value Traces)* | Cures `cfg_loop`/`int_bit` mental-simulation deficit (`<5 ms` tail prefill) | Low | Strictly appended to Attempt-2 tail (100% KV prefix preserved); zero-shot A/B first. |
| **T2 · 3.x** | **§8.7 `Rig-Pointer`** *(Typed Pointer-Net + L2 Head)* | 0% SSA type/dom errs + `0.3 µs` L2 opcode head (`-65–235 MB` VRAM on 7B+) | Med–High | Gate on 15-min frozen-hidden-state linear `(W_q, W_k)` probe on `1.5B` first. |
| **T2 · `RigInfer`** | **§8.8 `RigInfer-JIT` + `.rwt` + Tree-N-Gram** | Static-shape `<5 ms` compile + subgroup `.rwt` + **`+35–80%` branching tree** | Med–High | Gate on single `[3584×3584]` `rigvk` `.rwt` GEMV achieving `≥250 GB/s` on RTX 3070. |
| **T2 · 3.x** | **§8.9 Unified `SemHash`/`Diff-Vault` + `RigSynth`** | `<1 µs` semantic vault + `0`-GPU `<20 ms` AVX2 `int_bit` synthesis | Med | Shared 16-input (`128 B`) safe AVX2 probe basis; vault disabled on evals via `eval_guard`. |
| **T2 · 3.x** | **§8.10 `L2-WSP`** *(Live 7B/14B Brain-Surgery)* | `<3 s` quantized 7B/14B WSP in 8 GB + `0.04 µs` syntax-gated L2 micro-patches | Med | Supersedes heavy Multi-LoRA Arena for micro-skill routing; test `mem_ptr` probe on `1.5B` first. |
| **T2 · 3.x** | **§8.6b `ObsEq-SMC`** *(Lockstep Beam Dedup)* | Fixes `Exp 009f`/`013d` `Adaptive-K4` duplicate beams + `<1 µs` DOA pruning | Med | Queued behind `FactorSpec`/`RigInfer`; trigger only on low-ngram high-entropy spans. |
| **T3 · P4+** | **§8.11 `NeuroCompile`** *(Neural→Rig Distill)* | Replaces `200 ms` `Puny` micro-calls with `<1 µs` Rig binaries (`0` VRAM) | Low–Med | **Deferred** until `≥1,000` diverse multi-module `Puny` trajectories logged. |

---

## Measured Experiment Log

### Exp 001 — Unmodified 1.5B & 3B Q4_K_M Baselines × Context-Free Rig GBNF (`2026-11-30`)
* **Hardware:** Ryzen 7 5800X + RTX 3070 8 GB (`pulse load`: quiet), `llama-server` (`ggml-cuda`, `-ngl 99 -c 4096 --cache-reuse 64 -fa on`), `rigc` `f51bb95`.
* **Suite:** 12 Milestone 1 pure-CPU tasks (`6 implement`, `4 repair`, `2 clarify`), budget `max_attempts=2`, `max_tokens=384`, `temp=0.0`. Full reports saved in `results/milestone1_baseline/`.

| Model & Mode | VRAM *(incl. desktop)* | Code Pass@1 | Code Pass@2 | Clarify | False Clarify | Syntax Errs | Semantic Compile Errs | Mean Decode tok/s | Median TTFT | Median Task ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Qwen2.5-Coder-1.5B` Q4_K_M (`none`) | 3,297 / 8,192 MiB | 0/10 | 0/10 | 2/2 | 1 | 4 tasks | 5 tasks | **180.1 tok/s** | 36.7 ms | 1,841 ms |
| `Qwen2.5-Coder-1.5B` Q4_K_M (`body-or-clarify`) | 3,297 / 8,192 MiB | 0/10 | 0/10 | 2/2 | 1 | **0** | 8 tasks | **175.6 tok/s** | 35.9 ms | 1,761 ms |
| `Qwen2.5-Coder-3B` Q4_K_M (`none`) | 4,321 / 8,192 MiB | **1/10** | **1/10** | 1/2 | 0 | 5 tasks | 1 task | **108.9 tok/s** | 63.6 ms | 1,830 ms |
| `Qwen2.5-Coder-3B` Q4_K_M (`body-or-clarify`) | 4,321 / 8,192 MiB | 0/10 | 0/10 | 2/2 | 1 | **0** | 7 tasks | **97.6 tok/s** | 66.2 ms | 5,498 ms |

* **Key findings:**
  1. **Context-free GBNF killed 100% of `syntax` errors** (9 syntax-failing tasks → **0**) at low tok/s cost (-2.5% on 1.5B, -10.4% on 3B), **but did NOT raise pass rate**—it shifted failures cleanly to context-sensitive SSA errors (`redefined_value`, `type_mismatch`, `undef_value`, `use_not_dominated`, `redefined_block`) and let off-distribution models generate dead trailing blocks after `ret`.
  2. **Implication for Track 1.1:** Context-free GBNF is falsified as a standalone fix; the next experiment must be a **stateful incremental Rig SSA masker** (tracking defined names, dominating typed values, reachable labels, and stopping after all reachable blocks terminate) paired with **SFT + PocketRL RLVR** so the model actually knows Rig SSA semantics.
  3. **Bandwidth reality check:** 1.5B Q4_K_M decoded at **180 tok/s** and 3B at **109 tok/s** (with `rigc` + native oracle taking only **~3.5 ms** per attempt)—meaning >99% of wall-clock latency is GPU inference, and Qwen's 152k-vocab `lm_head` + GGUF overhead consume a major share of GDDR6 bandwidth.

### Exp 004 / 004b / 004c / GA104 Microbench — First Specialization + `COMPACT-32k` + Parallel `K=4` (`2026-12-01`)
* **GA104 Hardware Microbenchmark (`kernels/bench_ga104.cu`, RTX 3070 46 SMs, 4 MiB L2, warmed P0 clocks):**
  * **Sustained GDDR6 read (64 MiB):** **`350.8 GB/s`** (78.3% of 448 GB/s peak).
  * **Persisting L2 (`cudaLimitPersistingL2CacheSize = 2.75 MiB`, 2.06 MiB window):** **`5,448.6 GB/s` (15.5× GDDR6)** — validates the physical basis of §4.2 (L2-pinned tiny routers/draft cores).
  * **`lm_head` W4A16 GEMV (`K=1536`):** `151,936` vocab = **`0.428 ms`** (273 GB/s) → `32,768` vocab = **`0.067 ms` (6.4× faster, 375 GB/s)** → `16,384` vocab = **`0.035 ms` (12.2× faster, 360 GB/s)**.
  * **Naive scalar shift-unpack W2A16 vs W4A16:** **`0.73×` (slower!)** on `[8960 × 1536]` — falsifies naive scalar 2-bit unpacking; sub-4-bit requires vectorized/LUT MMQ kernels (`IQ2_XS`/`Q2_K`).
* **End-to-End `eval_dev_v2` (24 tasks) on RTX 3070:**
  * **Exp 004 (`Rai-Nano-1.5B SFT-v1`, local QLoRA r=32, 2.85 GiB peak VRAM, `nano` prompt):** jumped `1.5B` from **`1/20` → `7/20`** (`4/14` impl, `3/6` repair, `4/4` clarify), beating unmodified `7B` (`6/20`, `0.057 verified/s`) by **4.08× (`0.2303 verified/s`)** at half the VRAM (`3,192` vs `6,281 MiB`).
  * **Exp 004c (§1.7 `COMPACT-32k` exact BPE-closure pruning, `151,665 → 32,768`):** GGUF shrank `941 → 793 MiB`, decode jumped **`159.7 → 196.5 tok/s` (+23.0%)** (`199.1 tok/s` with repair-ctx fix), pass rate stayed **`7/20`** (`4/4` clarify, exact `72/72` Rig token fertility), lifting **`verified_code_orders_per_sec` `0.230 → 0.263` (+14.1% end-to-end!)**. Status: **VALIDATED WIN**.
  * **Exp 004b (§3.6 `ParallelRigVerifiedWorker`, `K=4`):** aggregate decode hit **`425.1 tok/s`** (2.66× batching) and pass rate jumped **`7/20 → 8/20`** (`pass@1` `6/20 → 7/20`), but running `K=4` on all attempts raised median latency `955 → 1,423 ms` (`0.164 verified/s`). **Next lead:** Adaptive `K` (`K=1` on attempt 1, `K=4` only on attempt-2 repair).
  * **Exp 005a/005b (§6.6 Aggressive Full-Weight `Muon` at `lr=1e-4`–`1.5e-4`):** Full-weight Muon with `lr=1e-4` over 1.5 epochs caused catastrophic forgetting of instruction-following & ambiguity reasoning (`0/4` clarify, `1/14` impl on 1.5B vs `4/4` clarify, `4/14` impl on LoRA!). **Implication:** Preserve pretrained reasoning subspace via **BF16 LoRA** or gentle low-LR full-weight updates.

---

### Exp 006–018 — Corpus v4, Static Rig N-Gram Cache, Weight-Space Programming (WSP), Rig-imatrix `IQ4_XS`, On-Policy RLVR, Compiler-Verified Cascading & Sealed Holdout (`2026-12-01`)

* **Hardware:** Ryzen 7 5800X + RTX 3070 8 GB (GA104) with live KDE desktop (~0.9–1.9 GiB desktop VRAM); `rigc` `f51bb95`. All latency runs serialized under `pulse load == quiet`. Cloud BF16 LoRA & RLVR ran on Colab `G4` (NVIDIA RTX PRO 6000 Blackwell 96 GB; ~17 CU total spent).
* **Zero-leakage discipline:** Training corpus (`data/rig_sft_v4_complete.jsonl`, 6,940 `rigc`-verified examples), static n-gram lookup cache (`data/rig_ngram_v32k.bin`, 144 KB built strictly from 6,700 training bodies), Rig-domain `llama-imatrix` calibration text, RLVR v1/v2 native ELF oracle suites, and WSP synthetic practice probes (`seed=9001`) all assert `FORBIDDEN_EVAL_NAMES` with **0% overlap** against `eval_dev_v2` (24 tasks) and sealed `eval_holdout_v2` (16 tasks incl. 2 SPIR-V GPU `kernel fn`s).

#### 1. Final `eval_dev_v2` Pareto Frontier (24 tasks: 14 impl, 6 repair, 4 clarify; 3× repeatability mean ± std)

| Exp | Model / Configuration | Weight Size | VRAM *(incl. desktop)* | Pass@1 → Pass@B | Clarify (FP) | Decode tok/s | Med Task | **Verified/s** | vs Unmod 7B |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp003a` | Unmodified `Qwen2.5-Coder-1.5B` Q4_K_M (`v2`) | 941 MB | 3,003 MiB | 1/20 → 1/20 | 4/4 (0) | 173.6 | 1,501 ms | **0.028** | 0.5× |
| `exp003d` | Unmodified `Qwen2.5-Coder-7B` Q4_K_M (`v2`, q8_0 KV) | 4.7 GB | 6,281 MiB | 6/20 → 6/20 | 4/4 (0) | 56.0 | 3,977 ms | **0.057** | 1.0× |
| `exp011b` | **WSP §7.3 Surgical-MLP64 `0.5B-v32k`** Q4_K_M + `ngram-cache` *(0.0116% wts edited!)* | **267 MB** | **~2,550 MiB** | 4.3/20 *(3-run)* | **4/4 (0)** *(3/3)* | **1,220 ± 58** | **268 ms** | **0.662 ± 0.065** | **11.6×** |
| `exp014a` | **WSP-1.5B-v32k Rig-imatrix `IQ4_XS`** + `ngram-cache` *(Single Speed Champ)* | **707 MB** | **3,101 MiB** | **8/20** *(3/3)* | 4/4 (1) | **737 ± 8** | **345 ms** | **0.845 ± 0.009** | **14.8×** |
| `exp013a` | **Rai-Nano-3B RLVR Dr. GRPO** Q4_K_M + `ngram-cache` *(Single 0-FP Champ)* | 1.7 GB | 4,075 MiB | **10/20** *(3/3)* | **4/4 (0)** *(3/3)* | **533 ± 13** | 528 ms | **0.768 ± 0.017** | **13.5×** |
| `exp015a` | **Rai-7B-Compact** Q4_K_M (`cached ISA prompt-v2`) + `ngram-cache` | 3.9 GB | 6,223 MiB | **12/20** *(5/6 rep)* | **4/4 (0)** | 281.9 | 819 ms | **0.546** | **9.6×** |
| **`exp016f`** | **Clean-Cascade: `0.5B-WSP` → `rigc` → `3B-RLVR`** *(OVERALL `verified/s` CHAMP)* | 1.95 GB | **4,357 MiB** | 5/20 → **12/20** *(3/3)* | **4/4 (0)** *(3/3)* | **798 ± 2** | **401 ms** | **1.084 ± 0.007** | **19.0×** |
| **`exp016c`** | **Clean-Cascade: `3B-RLVR` → `rigc` → `7B-IQ4XS` (`v2`)** *(DEV ACCURACY CHAMP)* | 5.16 GB | 7,556 MiB | 9/20 → **14/20 (70%)** *(3/3)* | **4/4 (0)** *(3/3)* | 323 ± 2 | 708 ms | **0.611 ± 0.003** | **10.7×** |

#### 2. One-Shot Sealed Holdout Verification (`eval_holdout_v2`, 16 completely unseen tasks: 10 impl incl. 2 SPIR-V GPU `kernel fn`s, 4 repair, 2 clarify)

| Exp | Model / Configuration | Holdout Code Pass | Unseen `impl` | GPU `kernel fn` | `repair` | `clarify` (FP) | Decode tok/s | Med Latency | **Holdout `verified/s`** | vs Unmod 7B | VRAM *(incl. desktop)* |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp018_00` | Unmodified `Qwen2.5-Coder-1.5B` Q4_K_M (`v2`) | 3/14 (21%) | **0/10** | 0/2 | 3/4 | 2/2 (0) | 186.9 | 1,728 ms | **0.125** | 2.3× | 2,943 MiB |
| `exp018_01` | Unmodified `Qwen2.5-Coder-7B` Q4_K_M (`v2`) | 4/14 (29%) | **0/10** | 0/2 | 4/4 | 2/2 (0) | 61.1 | 4,497 ms | **0.055** | 1.0× | 6,310 MiB |
| `exp018_02` | `WSP §7.3 Surgical-MLP64 0.5B-v32k` Q4_K_M | 3/14 (21%) | 1/10 | 0/2 | 2/4 | **2/2 (0)** | **1,177.7** | **271 ms** | **0.627** | **11.5×** | **2,175 MiB** |
| **`exp018_03`** | **`WSP-1.5B-v32k Rig-imatrix IQ4_XS`** *(Holdout Speed Champ)* | 6/14 (43%) | 2/10 | **1/2** (`relu_f32`) | **4/4** | **2/2 (0)** | **718.5** | **335 ms** | **0.947** | **17.3×** | **2,756 MiB** |
| **`exp018_04`** | **`Rai-Nano-3B RLVR Dr. GRPO Q4_K_M`** *(Holdout Balanced Champ)* | **8/14 (57%)** | 4/10 | **1/2** (`relu_f32`) | **4/4** | 1/2 (0) | **534.8** | **479 ms** | **0.878** | **16.1×** | **3,695 MiB** |
| **`exp018_05`** | **`Rai-7B-Compact Q4_K_M` (`prompt-v2`)** *(Holdout Impl & GPU Champ)* | **8/14 (57%)** | **5/10** | **2/2 (100%!)** | 3/4 | **2/2 (0)** | 284.6 | 862 ms | **0.402** | **7.3×** | 5,934 MiB |
| **`exp018_06`** | **`Clean-Cascade: 0.5B-WSP → 3B-RLVR`** *(Holdout 10/16 All-Order Champ)* | **8/14 (57%)** | 4/10 | **1/2** (`relu_f32`) | **4/4** | **2/2 (0)** | **563.3** | 554 ms | **0.773** | **14.1×** | **4,152 MiB** |
| `exp018_07` | `Clean-Cascade: 3B-RLVR → 7B-IQ4XS (v2)` | **8/14 (57%)** | 4/10 | **1/2** (`relu_f32`) | **4/4** | 1/2 (0) | 276.3 | 532 ms | **0.413** | **7.5×** | 7,328 MiB |

#### 3. Key Mechanistic, Systems & Roofline Discoveries
1. **Zero-VRAM Static Rig N-Gram Cache (`ngram-simple,ngram-cache`, `n=4, m=16`, 144 KB):** Multiplied decode speed **3.6–5.4×** across all 4 sizes (`0.5B → 1,220 tok/s`, `1.5B → 737 tok/s`, `3B → 547 tok/s`, `7B → 301 tok/s`) and beat a matched 267 MB neural GPU draft (`draft-simple`) by **1.90×** on 7B (`301.5` vs `158.7 tok/s`) with 0 extra VRAM. Inverted-U sweep at `m ∈ {12, 16, 24}` peaked sharply at `m=16` (matching GA104's Tensor Core tile width).
2. **Track 7 Weight-Space Programming (`scripts/wsp_probe_and_edit.py`):**
   * **§7.3 Surgical <0.05% MLP Column Editing (`exp011b`):** Modifying only **57,344 / 494,032,768 parameters (0.01161%)** across 64 selective columns of `L23.mlp.down_proj` (localized purely on synthetic practice probes) recovered **100% of lost ambiguity detection** (`0/4 → 4/4` clarify on dev across 3/3 repeats AND **`2/2` clarify, `0 FP` on sealed holdout!**), strictly beating coarse layer grafting (`exp011c`, 7.9% weights, `0/4` clarify).
   * **§7.1 Causal Module Grafting (`exp011a`):** Grafting only 5 causally localized modules (`4.10%` of weights) beat BOTH parents and naive 50/50 Model Soup (`exp009a`, `7/20 → 8/20`, zero regressions).
3. **Rig-Domain `llama-imatrix` `IQ4_XS` Size Scaling (`exp014a`–`014e`):** Lossless and **+29.1% `verified/s`** on `1.5B` (`hidden=1536`, `0.845 ± 0.009` on dev, **`0.947` on sealed holdout**), saved 374 MiB VRAM on `7B` (`311 tok/s`), but degraded `0.5B` (non-256-aligned `hidden=896`) and outlier-sensitive `3B` (`10/20 → 7/20`), where `Q4_K_M` remained superior.
4. **GA104 Concurrent Roofline Proof (`Exp 017`, `scripts/bench_concurrent.py`):** Because `C=1` with `ngram-simple,ngram-cache` (`m=16`) **already saturates GA104's ~22-token W4A16 compute ridge**, raising `-np` concurrent slots to `C=2/4/8` *decreased* aggregate `verified/s` (`0.845 → 0.680` on `1.5B`, `1.084 → 0.785` on `0.5B→3B`) by fragmenting prefix cache and overshooting the compute ridge. Spend 8 GB VRAM on a **`C=1` Compiler-Verified 2-Tier Cascade** (and `rigvk` headroom via `uv run rigai capacity`) rather than multi-slot batching.
5. **Cleanly Falsified Hypotheses (Do Not Repeat):** Context-free GBNF on fenced SFT models (`exp009e` `TokDrift`, 20/20 false clarifies); unrotated `q4_0` KV cache (`exp008g`, `0/20` collapse); uncalibrated `Q2_K`/`Q3_K_M` on small Qwen2.5 models (`exp008d`/`exp010d`); aggressive full-weight SFT (`exp005b`/`005c` catastrophic forgetting); 267 MB CPU DuoDecoding (`exp007c`, spills 32 MiB L3 → 57 tok/s); `Adaptive-K4` on low-entropy SFT/RLVR models (`exp009f`/`010e`/`012d`/`013d`); mid-task system-prompt switching (`exp015c`, breaks KV prefix cache).

---

## Rai Nano 3.x Roadmap *(Modular Sub-Release Architecture)*

> **Release philosophy:** Rai Nano 3 is **not** a single monolithic jump—it ships as a sequence of major, self-contained **sub-releases (`3.1`, `3.2`, `3.3`, …)**, each adding one transformative compiler, architectural, training, or silicon-level capability and gated by strict end-to-end `verified_code_orders_per_sec` + sealed holdout accuracy measurements on the **Ryzen 7 5800X + RTX 3070 8 GB (GA104)** workstation.
>
> Unlike general-purpose coding models locked into human-centric Python/Rust/CUDA, RigAI controls **the language & compiler (`rigc`)**, **the GPU runtime (`rigvk`)**, **the inference kernels**, and **the weights**—allowing full-stack co-design across every sub-release.

### Summary of Planned Sub-Releases

| Sub-Release | Codename / Focus | Primary Lever | Expected Impact | Status |
| :--- | :--- | :--- | :--- | :---: |
| **Rai Nano 3.1** | **`rigc` ↔ `RigAI` Language & Compiler Co-Evolution** | Telemetry-driven 4-op Wave 2 Pareto core (`elem_ptr`, `min/max`, `clamp`, `abs`) + compiler-synthesized structured repair hints in `rigc` JSON errors | Cuts boilerplate tokens **15–30%**, deletes `181` measured `bad_op_type`/`type_mismatch`/`undef_value`/stride failures, boosts Attempt-2 repair recovery | **`WAVE 1 DONE · WAVE 2 SCOPED`** *(`exp204`)* |
| **Rai Nano 3.2** | **`Rig-Wire` Neural-Native IR + §8.7 `Rig-Pointer`** | Lossless 3-tok/op canonical wire format (`[OP.TYPE] [vA] [vB]`, implicit SSA IDs + inferred types) + L2-pinned ~256-tok opcode head & dominator-masked typed Pointer-Net (§8.7) | **-44.6% BPE / -80.6% native tok** (`exp204`), structurally zero syntax/`redefined_value`/`type_mismatch` errors, targeting **3.5–15+ verified/s** on RTX 3070 | **`CODEC DONE`** *(`exp204`)* |
| **Rai Nano 3.3** | **Local "Brain-Surgeon CI" (`WSP` + §8.10 `L2-WSP`)** | Automated local RTX 3070 `<3 s–2 min` forward-only surgical editing (`<0.05%` `mlp.down_proj` columns) + live quantized `7B`/`14B` L2-pinned syntax-gated micro-patches (§8.10) | Hot-fixes recurring blind spots locally inside 8 GB VRAM even on `7B`/`14B` without cloud retraining or heavy LoRA overhead | `planned` |
| **Rai Nano 3.4** | **Hardware-Timed Self-Play (`AZR` + §8.3 `Solver-Bridged RLVR` + §8.5 `RigTwin`)** | Live CPU `0/G` GRPO rescue with clipped DPO/OPSD contrast (§8.3) + dual-backend scalar→AVX2/SPIR-V native self-oracle arena timed on 5800X `--profile-json` & RTX 3070 `rigvk` (§8.5) | Breaks GRPO's `0/G` cliff on `cfg_loop`/`int_bit` and evolves AVX2 SIMD & Vulkan `RigInfer` kernels with zero hand-written Python oracles | `planned` |
| **Rai Nano 3.5** | **Bandwidth-Free "Parallel Universe" Compilation (§8.2 `RigSketch` + §8.6 `RigTrace`/`ObsEq-SMC`)** | Single-ELF logit-lattice multi-hole collapse (`1M+` evals/s at `K=1`, §8.2) + concrete value-trace Attempt-2 repair (§8.6a) + lockstep observational-equivalence beam dedup (§8.6b) | Solves joint 2–4-op bugs in ~2–4 ms on CPU and cures `Adaptive-K4`'s semantic-duplicate wall on hard strata | `planned` |
| **Rai Nano 3.6** | **`AlphaEvolve` GA104 PTX/CUDA + §8.8 `RigInfer-JIT` & `.rwt` Sprint** | Static-shape `<5 ms` `rigc`-compiled model engine + 32-thread subgroup `.rwt` packing + 22-tok branching Tree-N-Gram (§8.8) + 46-SM `Stream-K` / `QSpec` / `TEAL` / `Mirage MPK` | Breaks past `llama.cpp`'s generic CUDA floor across `1.5B`/`7B`/`14B` on 46-SM GA104 silicon (`+35–80%` effective tok/s via tree verify) | `planned` |
| **Rai Nano 3.7** | **5.4 TB/s 3-Tier Silicon Hierarchy (L2 Coprocessor + 5800X L3 Drafter)** | Lock a ~2.5 MB `DFlash` / `Mixture-of-Recursions` drafter + L2-WSP patches (§8.10) inside GA104's persisting 4 MiB L2 (`5,448.6 GB/s`) + 20 MB AVX2 drafter & `SemHash`/`RigSynth` (§8.9) in 5800X L3 | Parallel neural drafting on novel algorithms where `ngram-cache` misses + zero-GPU symbolic leaf synthesis | `planned` |

---

### Detailed Sub-Release Specifications

#### Rai Nano 3.1 — `rigc` ↔ `RigAI` Language & Compiler Co-Evolution (`IN PROGRESS`)
* **Motivation (grounded in real `eval_dev_v3` telemetry across 4 Phase-1 champions, 311 failed task-runs):**
  * Top `rigc` compile failures were `syntax` (60), `undef_value` (34), `bad_op_type` (30), `type_mismatch` (23), `missing_terminator` (18), `redefined_value` (13), `unknown_type` (6), `kernel_cfg` (4), `block_args` (3).
  * Small models repeatedly burn extra tokens and trigger `bad_op_type` / stride bugs because Rig currently lacks direct scalar integer `min`/`max`/`umin`/`umax`/`abs`/`neg`/`clamp`, boolean `not.bool`, and typed scaled element indexing (`elem_ptr.T %base, %idx`), AND because `rigc`'s JSON error lines emit generic `expected` strings instead of compiler-synthesized live repair hints.
* **Wave 1 (`rigc` compiler side, isolated worktree branched from `f51bb95` so active Nano 2 pinned evals stay untouched):**
  1. **Canonical zero-overhead lowered ops (CPU x86-64 + SPIR-V GPU kernels + `cpu_dispatch` + Rule-0 `objdump` oracles):**
     * Scalar integer `min.{i64,i32}`, `max.{i64,i32}`, `umin.{i64,i32}`, `umax.{i64,i32}` (`cmp + cmov*` on x86-64; `GLSL.std.450` `SMin`/`SMax`/`UMin`/`UMax` in SPIR-V).
     * Scalar unary `abs.{i64,i32}`, `neg.{i64,i32,f32,f64}`, `not.bool` (`xor 1` on x86-64; `OpLogicalNot` in SPIR-V).
     * Branchless `clamp.{i64,i32,f32,f64} %x, %lo, %hi` (and `uclamp.{i64,i32}`), plus typed scaled pointer indexing `elem_ptr.{i64,i32,f32,f64,f32x4,f32x8} %base, %idx` lowering straight to `lea [base + idx*scale]` (eliminating manual `mul %i, 4|8` + `ptradd.ptr` stride errors).
  2. **Compiler-synthesized structured repair hints in `rigc` JSON diagnostics** (100% additive optional fields; zero overhead on passing compiles; all existing `tests/err/*.rig` stay green):
     * `type_mismatch`: emit `"got_type"` + `"hint"` listing live dominating `%vals` of the expected type and/or exact cast op (`sext.i64`, `zext.i64`, `trunc.i32`, `sitofp.f32`).
     * `undef_value`: emit closest live `%val` names + types in scope (`"hint":"live: %a:i64, ..."`).
     * `bad_op_type`: emit valid types for that op or canonical alternative (`rem.i64` for `mod.i64`, etc.).
     * `redefined_value` & `block_args`: emit first-definition line or exact expected target block parameter signature.
* **Wave 2 (`rigai` model side — after `rigc` Wave 1 passes `make test` & `make bench` and pins new rev):**
  * Update `Corpus v6` / `v4_coevo` ISA prompt, re-run `RFT` / `RLEF` / `COMPACT-32k` / `ngram-cache` / `WSP`, and measure direct A/B delta on token count/function, compile-error rate, Attempt-2 rescue rate, and `verified_code_orders_per_sec` vs. pinned `f51bb95`.

#### Rai Nano 3.2 — `Rig-Wire` Neural-Native Binary/Token IR
* **Core idea:** Co-design a compact canonical token stream for `rigc` where humans never touch raw wire syntax—every SSA instruction takes **~3 tokens** (`[OP.TYPE] [%slot_a] [%slot_b]`) with implicit sequential SSA result IDs, implicit result types from `OP.TYPE`, and deterministic block/branch markers.
* **Tooling:** Add `rigc --from-wire` / `rigc --to-wire` (0.05 ms deterministic bijective translator to/from `.rig` source) and initialize wire op/slot tokens via `ZeTT` + `ALM` (§1.7) so a pretrained coder model adapts rapidly.
* **Deciding experiment:** Compare tokens/function, wall-clock ms, `verified_code_orders_per_sec`, **`verified Rig SSA instructions/sec`** (representation-independent throughput metric across ASCII `.rig` and `Rig-Wire`), and sealed holdout pass@1 of ASCII `.rig` vs. `Rig-Wire` at identical model size (`1.5B` / `3B`) on RTX 3070.

#### Rai Nano 3.3 — Automated Local "Brain-Surgeon CI" (Continuous `WSP`)
* **Core idea:** Productionize Track 7 (`scripts/wsp_probe_and_edit.py`) into an autonomous local hot-patcher triggered whenever the Orchestrator logs a recurring failure pattern:
  1. Cluster real-world failure diagnostics (strictly out-of-eval) and synthesize ~20 minimal contrast probes isolating the bad behavior.
  2. Run causal activation patching locally on the RTX 3070 (`<60 s`), isolate the top 32–128 guilty `mlp.down_proj` / `o_proj` columns (`<0.05%` of weights), and project out / steer the offending direction.
  3. Gate automatically through the full regression suite + clarify 0-FP check before hot-swapping the GGUF.
* **Deciding experiment:** Measure bug-closure rate, zero-regression rate across 10 consecutive local hot-patches, and total wall time per patch (<2 min target on 8 GB RTX 3070).

#### Rai Nano 3.4 — Infinite Hardware-Timed Self-Play (`AZR` + `RLPF` + E-Graph Superoptimization)
* **Core idea:** Combine §6.3 (`AZR` Proposer/Solver self-play) with real physical hardware timing on this workstation:
  * **CPU track:** Reward verified passing candidates by actual 5800X cycles & IPC from `rigc --profile-json` (plus e-graph equality saturation to discover provably equivalent branchless/SIMD/bit-hack rewrites).
  * **GPU track:** Reward verified `kernel fn`s by actual warmed RTX 3070 dispatch latency via `rigvk` (under `pulse load == quiet` with VRAM budget guards).
* **Deciding experiment:** Track speedup over baseline human/SFT Rig implementations on a held-out suite of AVX2 loops and SPIR-V compute kernels (strictly gated on bit-exact or ULP-bounded oracle correctness).

#### Rai Nano 3.5 — Bandwidth-Free "Parallel Universe" Compilation (`SMC` + Copy-on-Write KV)
* **Core idea:** Upgrade §3.6 (`genlm` SMC) with **entropy-triggered forking** (stay at $K=1$ + `ngram-cache` on confident boilerplate; fork to $K=8$ copy-on-write KV particles only at high-entropy algorithmic branch points) and **block-boundary `rigc`/type-inhabitation pruning** on the 5800X (<0.2 ms), assassinating invalid particles mid-function and cloning healthy ones.
* **Deciding experiment:** Measure pass@1 and `verified_code_orders_per_sec` vs. $K=1$ greedy and 2-tier cascades on hard `cfg_loop`, `mem_ptr`, and `gpu_kernel` strata.

#### Rai Nano 3.6 — `AlphaEvolve` GA104 PTX/CUDA Kernel & Persistent Megakernel Sprint
* **Core idea:** Run an autonomous evolutionary kernel-search agent directly on the RTX 3070 (46 SMs, 4 MiB L2, 100 KB/SM shared memory), gating every mutated PTX/CUDA candidate on exact numerical equivalence (`max_abs_err < 1e-3`) + warmed `cudaEvent` latency under `pulse load == quiet`:
  1. **46-SM `Stream-K` + `FastGEMV`** (§5.3) eliminating 46-SM wave-quantization tails.
  2. **`QSpec` / `Any-Precision` zero-VRAM bit-plane self-speculation** (§2.6) for **1.5–1.8×** lossless speedup on novel tokens where `ngram-cache` misses (`7B` / `14B`).
  3. **Fused `TEAL` sparse-FFN** (§2.2) skipping 40–50% zeroed activation columns per token in VRAM.
  4. **Single-launch persistent decode megakernel** (`Mirage MPK`, §5.1) eliminating per-layer CUDA dispatch gaps on `0.5B`–`3B`.

#### Rai Nano 3.7 — The 5.4 TB/s 3-Tier Silicon Hierarchy (GA104 Persisting L2 + 5800X L3)
* **Core idea:** Exploit all three memory tiers of the workstation simultaneously:
  1. **GA104 Persisting L2 (`5,448.6 GB/s` measured, `2.75 MiB` window, §4.2):** Pin a ~2.5 MB quantized `DFlash` block-diffusion drafter (§3.1) or `Mixture-of-Recursions` shared core via `cudaAccessPolicyWindow` inside a persistent kernel to draft 16 novel tokens in `<0.15 ms`.
  2. **Ryzen 5800X Unified L3 (`32 MiB`, §3.5):** Run an overlapping ~20 MB AVX2 drafter (`PEARL` / `HeteroSpec`) strictly L3-resident (avoiding `exp007c`'s 267 MB DDR4 spill!).
  3. **GA104 GDDR6 (`350.8 GB/s`):** Run full `3B`/`7B`/`14B` parallel verification over the drafted blocks.
* **Deciding experiment:** Compare novel-algorithm (non-copy) decode tok/s and `verified_code_orders_per_sec` against `ngram-cache`-only verification on `eval_dev_v3` and `eval_holdout_v3`.

---

## Ecosystem Architecture: Rai Puny, `RigInfer`, and Measurable RSI

> **Core insight (Amdahl's Law of local delegation):** Even if Rai Nano reaches 95%+ function-level correctness at `2+ verified/s`, delegating saves little if a Frontier LLM must burn hundreds of tokens hand-writing individual function work orders. **Nano determines how cheaply you can execute a work order; Puny determines how much of a real engineering workload can be executed that cheaply.**

### Generational Focus Across the Rai Stack

| Generation | Primary Achievement | Core Lever | Primary Metric |
| :--- | :--- | :--- | :--- |
| **Rai Nano 1** | Make inference dramatically faster | `COMPACT-32k`, `IQ4_XS`, `ngram-cache`, KV prefix reuse | Raw decode `tok/s` & `verified/s` (note: `Exp 017` showed naive `C>1` concurrency regresses alongside speculative decoding) |
| **Rai Nano 2** | Make each inference substantially more useful | `Corpus v5/v5.2`, `v5_hard`, Student RLEF, `AZR Dr. GRPO + EGCA + OG-OPSD`, `14B-IQ3_XS`, Upgrade-1/2 | Verified coding accuracy (`53% → 85–90%+`), Attempt-2 rescues, `100%` clarify / GPU kernels |
| **Rai Nano 3** | Reduce *how much* inference is necessary & break the GDDR6 floor | `Rig-Wire` (3 tok/op), `rigc` Co-Evolution, GA104 PTX/`QSpec`/`Mirage` megakernels, L2/L3 drafters | **`verified Rig SSA instructions/sec`** & `verified_code_orders_per_sec` |
| **Rai Puny** | Reduce *how much* Frontier intelligence is necessary | Local neural task compiler + `rigc --map` static graphs + Frontier outer oracles | **Frontier tokens consumed per verified feature / verified RigAI improvement** |

### 1. The Five-Pillar RigAI Ecosystem

| Pillar | Role | Owns |
| :--- | :--- | :--- |
| **Frontier LLM** | Creative, architectural & outer-oracle intelligence | User intent, aesthetics/UX/game feel, system architecture, novel algorithm design, top-level feature contracts & end-to-end acceptance oracles |
| **Rai Puny** | Local delegation & coordination intelligence ("neural task compiler") | Turning a Frontier feature spec + static repo map into a typed DAG of verifiable Rig work orders, per-node Nano tier routing, retry/re-decomposition, and escalation back to Frontier |
| **Rai Nano** | Specialized local implementation intelligence (`0.5B` / `1.5B` / `7B–14B`) | Implementing and repairing deterministic Rig functions, SIMD routines, parsers, physics, data structures, and Vulkan compute kernels |
| **`rigc`** | Language, compiler & structural verifier | Fast compilation, `--map` symbol/effect/dependency extraction, scope checks, and co-evolving diagnostics/ISA |
| **`RigInfer`** | Hardware-specialized neural execution engine *(written in Rig)* | RTX 3070 (GA104) & Ryzen 7 5800X quantized inference kernels, KV cache, and speculative execution — built *by* RigAI *for* RigAI |
| **`RigAI`** | Training, verification & autonomous hillclimbing infrastructure | Corpora, on-policy RFT/RLEF/RLVR, WSP surgery, sealed holdout gates, hardware timing oracles, and automated rollback |

### 2. Delegation Boundary & Guarding Against the "Weak Oracle Trap"

* **Deterministic infrastructure vs. creative judgment:**
  * **Human + Frontier:** UI/UX aesthetics, game feel and balancing, architecture, novel algorithm design, and **outer feature acceptance invariants**.
  * **Puny + deterministic `rigc` tooling:** Dependency resolution and symbol slicing (`rigc --map` + static call graph — never ask a neural model to guess what a 1 ms compiler query knows exactly), feature-to-DAG decomposition, per-function contracts, Nano tier routing (`0.5B` / `1.5B` / `7B+`), and escalation policy.
  * **Nano + mechanical oracles:** Serialization, data structures, numerical & physics kernels, parsers/file formats, AVX2 SIMD loops, Vulkan GPU compute kernels, and hardware-timed performance optimizations.
* **Anti-circularity rule (Weak Oracle Trap):** Puny must **never** be the sole author of its own success criteria — otherwise RL/distillation can optimize a "ticket manager" that writes shallow tests rubber-stamping broken Nano code. Frontier owns the concise outer behavioral contract & end-to-end oracle; Puny's internal DAG and sub-contracts are graded against that outer oracle plus `rigc` structural verification, **mechanically enforced by §8.1 `RigMutant`** (a `<20 ms` inverted-`RigSolver` mutation-score gate rejecting weak sub-oracles with `<90%` non-equivalent mutant kill rate and escalating single concrete counterexample probes to Frontier at ~25 tokens).

### 3. System-Level Delegation Benchmark (System A vs. B vs. C)

To prove real-world engineering value beyond single-function benchmarks, evaluate three end-to-end configurations on identical repositories, multi-function feature requests, and independent acceptance tests:

| System | Pipeline | What It Measures |
| :--- | :--- | :--- |
| **System A (Control)** | `Frontier → Code` | Baseline Frontier token consumption, elapsed time, and feature correctness |
| **System B (Direct Delegation)** | `Frontier → Nano → Code` | Whether Frontier hand-writing individual work orders actually saves tokens/time |
| **System C (Full Hierarchy)** | `Frontier → Puny (+ rigc tools) → Nano → Code` | Net Frontier token savings (compression ratio), wall-clock speedup, local resource usage, and Frontier intervention rate at matched feature quality |

### 4. Development Sequence for **Rai Puny 1**

1. **Reference Harness First (No Model Yet):** Build a deterministic Puny orchestrator backed by `rigc --map` static analysis, strict work-order schemas, DAG scheduling, and escalation policies, initially driven by a Frontier model.
2. **Trajectory Harvesting:** Log every `(feature_spec, repo_map, DAG, routing_decision, Nano_outcomes, failed_delegations, unnecessary_escalations, recoveries)` trace on real multi-function Rig features.
3. **Specialization (SFT + RLVR):** Distill and RLVR-train a small local **Rai Puny 1** model directly against **end-to-end feature pass rate per Frontier token spent**, learning the empirical capability profile of each Nano checkpoint.

### 5. `RigInfer` as RigAI's Graduation Exam & Measurable RSI

Rather than relying solely on synthetic benchmarks, RigAI's flagship real-world engineering target is **building `RigInfer` — a hardware-specialized inference engine written in Rig itself** (covering quantized GEMV/dequant, RMSNorm, RoPE, KV-cache attention, and speculative verification across RTX 3070 Vulkan/CUDA compute and 5800X AVX2):

* **Why `RigInfer` is ideal:** Every kernel is 100% deterministic math + memory layout with an **exact numerical FP32 reference oracle** and a **physical hardware latency oracle** — producing a real product, a non-synthetic System A/B/C benchmark, and authentic training trajectories in one loop. Stage 2/3 evolves `RigInfer` into **§8.8 `RigInfer-JIT` + `.rwt` Subgroup Packing + 22-Token Branching Tree-N-Gram Speculation**, bootstrapped via **§8.5 `RigTwin`** (dual-backend scalar→AVX2/SPIR-V native self-oracle arena).
* **Closed-loop flywheel:** `Frontier proposes kernel/compiler optimization` → `Puny compiles hypothesis into typed Rig DAG` → `Nano swarm implements & hillclimbs kernels` → `rigc + numerical + hardware oracles verify` → `faster RigInfer & sharper rigc make the next RLEF/RLVR/training cycle cheaper`.

#### Recursive Self-Improvement (RSI) Capability Ladder

| Level | Capability | RigAI Status |
| :---: | :--- | :--- |
| **0** | Frontier models improve RigAI manually | Complete (Phase 1 bootstrap) |
| **1** | Autonomous experimentation & hillclimbing | Active (Phase 2 Nano 2) |
| **2** | Models/telemetry improve their own training & compiler environment | Active (`rigc` Co-Evolution Wave 1 + on-policy RLEF) |
| **3** | Rai (`Puny` + `Nano`) implements verified improvements to its own infrastructure (`rigc` / `RigInfer`) | Planned (`Rai Puny 1` + `RigInfer`) |
| **4** | Improved Rai becomes measurably better at engineering further improvements | Target milestone |
| **5** | Sustained recursive improvement with decreasing Frontier intervention | Long-term horizon |

* **North-Star RSI Metric:** **`Frontier tokens consumed per verified improvement to RigAI itself`**, tracked across generations under mandatory guardrails (**sealed holdout suites, independent numerical/hardware oracles, sandboxed execution, and automatic rollback** to prevent proxy reward-hacking).

### 6. Eliminating Unnecessary Neural Inference (*"The Fastest Model Is the One You Didn't Run"*)

Beyond making Nano faster (`Nano 1`), smarter (`Nano 2`), and denser (`Nano 3` / `Rig-Wire`), five complementary system layers systematically shift work off the GPU onto deterministic CPU/compiler infrastructure:

| Layer | Role | Practical Design & RTX 3070 / Integrity Refinements |
| :--- | :--- | :--- |
| **`RigBuild`** | Content-addressed incremental build graph (*Ninja for AI engineering*) | Reuses the receipt fields already in `WorkOrder` (`repo_revision`, `compiler_revision`, `source_digest`, `scope`, `contract`, `checks_run`). Only invalidated nodes trigger new inference; pairs directly with `toolforge` (`prism` + `glint` + `seek` + `splice` + `crux` + `recap`) for **Puny v0** and upgrades via **§8.4 `Puny-Pipe` + `RigSession`** (core-pinned zero-idle asymmetric `C=1` GPU + 7C CPU pipeline & episodic session memory). |
| **`RigVault`** | Permanent registry of canonicalized, oracle-verified Rig functions | Matches compatible signatures/effects/contracts and **re-verifies against the new independent oracle** (0 neural tokens on cache hits). Upgrades via **§8.9 Unified Behavioral-Fingerprint Substrate (`SemHash-Vault` / `Diff-Vault` + `RigSynth` AVX2 OE-CEGIS)** around a shared 16-input (`128 B`) safe probe basis for `<1 µs` semantic retrieval, zero-GPU near-hit adaptation, and `<20 ms` `int_bit` leaf synthesis. *Guardrail:* vault strictly disabled on generalization benchmarks / sealed holdouts. |
| **`RigSolver`** | Sub-millisecond deterministic SSA mutation repair **+ minimal-diff RLEF/EGCA teacher** *(validated `exp200`–`202`)* | Our `Rai2-7B-v5.2` telemetry shows **65% of remaining misses (`17/26`) already compile cleanly** and fail by 1 comparison (`lt`↔`le`, `ult`↔`lt`), signedness (`shr`↔`sar`, `sext`↔`zext`), swapped `select`, stride (`4`↔`8`), or off-by-one constant. Using **2-stage filtering** (re-run the single failing counterexample first to reject ~95% of mutations cheaply across 8 physical 5800X cores, then run the full multi-case oracle only on survivors) avoids full-oracle overhead while keeping strict multi-case verification. Upgrades in Phase 3.5 via **§8.1 `RigMutant`** (inverted oracle auditor), **§8.2 `RigSketch`** (bounds-clamped + gas-guarded single-ELF multi-hole collapse at `1M+` evals/s), and **§8.3 `Solver-Bridged RLVR`** (live `0/G` rescue with clipped DPO/OPSD contrast loss). |
| **Empirical `rigc` ISA Evolution** | Telemetry-driven primitive discovery (extends Nano 3.1 + 3.2) | Instrument Nano outputs for frequent multi-op idioms & failure modes (already surfaced the 4-op Wave 2 Pareto core `elem_ptr`, `min/max`, `clamp`, `abs` in `exp204`). *Guardrail:* enforce a strict **ISA simplicity/Pareto budget** so `rigc` stays small and never bloats into niche one-off ops. |
| **`Rai Arena`** | Telemetry-driven specialist routing (*adapted for 8 GB VRAM*) | Keeping 6 separate `7B` specialists resident does **not** fit in 8 GB VRAM (disk swapping kills latency), and `Rai2-14B-v5` already hits `100%` on `float_simd`, `multi_std`, `gpu_kernel`, and `repair`. On RTX 3070, **§8.10 `L2-WSP`** (`<250 KB` INT8 zero-copy sparse additive column patches pinned inside GA104 L2 at `0.04 µs/tok`, dynamically gated per syntactic phase) **supersedes heavy `10–30 MB` Multi-LoRA Arena** for micro-skill routing while unlocking live `<3 s` Brain-Surgery on quantized `7B`/`14B` inside 8 GB VRAM (with Multi-LoRA reserved only for broad domain shifts and **§8.11 `NeuroCompile`** deferred to Phase 4+ once `≥1,000` multi-module `Puny` trajectories exist). |

---

## Phase 2 Sealed Postmortem (`eval_holdout_v3`) & Phase 3 Launch Vector

On **2026-12-01**, Phase 2 (**Rai Nano 2**) was sealed with a **one-shot evaluation of `eval_holdout_v3`** (160 completely disjoint unseen tasks on pinned `rigc @ f51bb95`, zero post-hoc tuning) alongside 3× `eval_dev_v3` repeatability (`pulse load == quiet`).

### Sealed `eval_holdout_v3` vs `eval_dev_v3` Summary

| System | `dev_v3` Code | `dev_v3` `ver/s` | **Sealed `holdout_v3` Code** | **Sealed Impl** | **Sealed Repair** | **Sealed GPU** | **Sealed Clarify (FP)** | **Sealed `ver/s`** | **Generalization Gap** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *P1* `WSP-1.5B IQ4_XS` | 60/144 (41.7%) | 0.800 | **47/144 (32.6%)** | 31/120 | 16/24 | 0/12 | 16/16 (2) | 0.699 | `-9.0 pts` |
| *P1* `Rai-3B-RLVR Q4_K_M` | 63/144 (43.8%) | 0.576 | **53/144 (36.8%)** | 37/120 | 16/24 | 1/12 | 16/16 (0) | 0.543 | `-7.0 pts` |
| *P1* `Rai-7B-Compact Q4_K_M` | 77/144 (53.5%) | 0.441 | **73/144 (50.7%)** | 52/120 | 21/24 | 6/12 | 16/16 (0) | 0.501 | `-2.8 pts` |
| *P2* `WSP-Rai2-0.5B-v5.2 IQ4_XS` | 72/144 (50.0%) | 1.463 | **67/144 (46.5%)** | 53/120 | 14/24 | **12/12** | 13/16 (2) | **1.514** | `-3.5 pts` |
| *P2* `Rai2-1.5B-v5.2 IQ4_XS` | 96/144 (66.7%) | **1.658 ± 0.008** | **78/144 (54.2%)** | 62/120 | 16/24 | 11/12 | 16/16 (1) | **1.138** | `-12.5 pts` |
| *P2* `1.5B-RLVR → 7B-v5.2` Cascade | **123/144 (85.4%)** | **1.159 ± 0.025** | **103/144 (71.5%)** | 82/120 | 21/24 | **12/12** | **16/16 (0)** | **0.773** | `-13.9 pts` |
| *P2* `Rai2-14B-v5 IQ3_XS` | 122/144 (84.7%) | 0.375 | **106/144 (73.6%)** | 84/120 | 22/24 | **12/12** | 16/16 (2) | 0.356 | `-11.1 pts` |
| *P2* **`Rai2-7B-v5.2 Q4_K_M`** | 118/144 (81.9%) | 0.700 | **108/144 (75.0%)** | **85/120** | **23/24** | **12/12** | **16/16 (0)** | **0.702** | **`-6.9 pts`** |

### Key Takeaways Carrying Directly Into Phase 3
1. **4-bit Stage-2 `Rai2-7B-v5.2` (`108/144 = 75.0%`, `0 FP`, `23/24` repair, `12/12` GPU kernels, `0.702 ver/s`) won sealed holdout over 3-bit `14B-v5` (`106/144`, `2 FP`, `0.356 ver/s`)** — especially on unseen `mem_ptr` (`17/24` vs `11/24`), proving that high-signal Stage-2 RLEF data + clean `Q4_K_M` (4.89 BPW) generalizes better inside an 8 GB VRAM ceiling than squeezing `14B` down to `3.31 BPW` (`IQ3_XS`).
2. **Why the cascade (`103/144`) trailed `7B-v5.2` alone (`108/144`) by 5 tasks on sealed holdout:** On harder unseen tasks, `1.5B` consumed Attempt 1 (`77/144` pass@1), leaving `7B` only 1 attempt on the 67 escalated tasks, whereas `7B-v5.2` alone got `101 → 108` via Attempt-2 self-repair. However, the cascade cut median latency **`-42%`** (`447 ms` vs `771 ms`) with **`0 FP`**. Giving Tier-2 a 2nd repair attempt (or inserting **deterministic `RigSolver`** before escalating!) directly removes that gap.
3. **Exact anatomy of `Rai2-7B-v5.2`'s 36 remaining sealed-holdout misses (`cfg_loop 11/24` + `int_bit 15/24` = 22 of 36 misses):**
   * **`14/36` (`39%`) compiled cleanly and failed only on semantic/oracle logic** — exact target of **Phase 3A (`RigSolver`: 2-stage counterexample-first bounded SSA mutation search + minimal-diff RLEF/EGCA teacher)**.
   * **`19/36` (`53%`) failed compilation on pinned `rigc @ f51bb95`** — exact target of **Co-Evolution Wave 1 `rigc @ 562dc91` rich diagnostics (`got_type` + `Hint:`)** + **Phase 3C/D (`Rig-Wire` + `rigc` Wave 2 ISA primitives)**.
4. **Approved Phase 3 Execution Order (Fresh Thread):**
   * **A.** `RigSolver` (2-stage counterexample-first deterministic SSA repair engine on 8 physical 5800X cores + empirical wall-clock budget + minimal-diff RLEF/EGCA teacher loop) — **DONE & VALIDATED (`exp200a`–`exp202b`, see below!)**
   * **B.** `Puny v0 + RigBuild + Toolforge` (`prism v0.10.0`, `glint v0.12.1`, `seek v0.5.3`, `splice v0.2.1`, `recap v0.4.4`, `crux v0.8.0`, `pack v0.1.1`) driving our first real multi-function `RigInfer` module (`System A vs B` Frontier-token compression benchmark) — **DONE & VALIDATED (`exp203a`–`exp203e`, see below!)**
   * **C+D.** `Rig-Wire` (3-token/op neural IR) + `rigc` Co-Evolution Wave 2 (`min`/`max`/`neg`/`abs`/`clamp`/`global_id.i64`) — **DONE & VALIDATED (`exp204`, see below!)**

---

## Phase 3 Experimental Architecture Log

### Exp 200–202 — Phase 3A: `RigSolver` 2-Stage SSA Repair Engine (`eval_dev_v3`, `2026-12-01`)
* **Hardware:** Ryzen 7 5800X (8C/16T, `/tmp` tmpfs) + NVIDIA RTX 3070 8 GB (`pulse load == quiet`, `q8_0` KV, static Rig n-gram cache `m=16`). Zero extra GPU VRAM, zero model retraining, strictly `eval_dev_v3` (`eval_holdout_v3` untouched).
* **5800X Empirical Microbenchmark (before setting repair budget):**
  * Single `rigc --stack-guard` compile: **`0.51 ms`** clean / **`0.45 ms`** error.
  * Compile + single-case native ELF exec via thread-safe `prlimit` (`posix_spawn`): **`1.13 ms`** (27% faster than `fork` + `preexec_fn`'s `1.55 ms`, zero fork-in-threads hazard).
  * 64 single-case candidates across `ThreadPoolExecutor + prlimit`: `1W = 76.9 ms (832/s)` → `4W = 24.3 ms (2,633/s)` → **`8W = 21.5 ms (2,971 cands/s, 0.337 ms/cand)`** (exact physical-core knee; `12W/16W` flat at `22 ms`).
  * Full multi-case oracle latency across all 7 strata (`int_bit` through `gpu_kernel` `cpu_dispatch`): **`2.21–2.73 ms`**.
* **Key Systems Engineering Win (Sliding-Window Non-Blocking 8-Core Executor):**
  * Initial synchronous wave barriers (`exp200a`/`200b`, `stage1_timeout_s = 60 ms`) suffered head-of-line blocking when 1 infinite-loop mutation stalled a wave of 8 for `60 ms`.
  * Replacing synchronous barriers with a **non-blocking sliding-window 8-core queue** + `stage1_timeout_s = 20 ms` (`33×` safety margin over valid ELF exec) + single-case exit-code `0/1` Stage-1 drivers lifted 50 ms search throughput **`+78%`** (`747 → 1,328` Stage-1 evals) and cut semantic rescue latencies **4.8–6.8×** (`d3_arr_find_first`: `78.5 → 11.5 ms`, `d3_gray_decode`: `142.4 → 26.3 ms`).
  * Also fixed an upstream `file_line_to_body_line` offset bug in `src/rigai/repair_slice.py` on functions with `require { ... }` / `ensure { ... }` contract blocks.

#### Controlled `eval_dev_v3` A/B Results (`RigSolver` vs Phase 2 Baselines)

| Exp | Configuration | Compiler | `pass@1` | **`pass@B` Code** | `impl` | `repair` | GPU | `clarify` (FP) | Med ms | **`verified/s`** | Rescues (`att1/att2`) | Stage-1 Rej |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *P2 Base* `exp118a` | `Rai2-1.5B-v5.2 IQ4_XS` | `f51bb95` | 92/144 | 96/144 (66.7%) | 76/120 | 20/24 | 11/12 | 16/16 (1) | 303.3 | `1.658 ± 0.008` | 0 | — |
| `exp200a` | `1.5B-v5.2` + `RigSolver(25ms)` | `f51bb95` | 101/144 | 106/144 (73.6%) | 86/120 | 20/24 | 11/12 | 16/16 (1) | 287.6 | `1.7114` | 7 (`7/0`) | 89.8% |
| `exp200b` | `1.5B-v5.2` + `RigSolver(50ms)` | `f51bb95` | 101/144 | 106/144 (73.6%) | 86/120 | 20/24 | 11/12 | 16/16 (1) | 286.6 | `1.7063` | 7 (`7/0`) | 89.7% |
| **`exp200d`** | `1.5B-v5.2` + `RigSolver(50ms-sw)` | `f51bb95` | 105/144 | **109/144 (75.7%)** | **89/120** | 20/24 | 11/12 | 16/16 (1) | 294.8 | **`1.7425`** | 11 (`11/0`) | 88.5% |
| **`exp200c`** | `1.5B-v5.2` + `RigSolver(150ms)` | `f51bb95` | **106/144** | **110/144 (76.4%, +9.7 pts)** | **89/120** | **21/24** | 11/12 | 16/16 (1) | **291.0** | **`1.7531` (+5.7%)** | **12 (`12/0`)** | 88.2% |
| *P2 Base* `exp111a` | `Rai2-7B-v5.2 Q4_K_M` | `f51bb95` | 117/144 | 118/144 (81.9%) | 94/120 | 24/24 | 12/12 | 16/16 (0) | 805.4 | `0.6999` | 0 | — |
| **`exp201a`** | **`7B-v5.2` + `RigSolver(50ms)`** | `f51bb95` | 123/144 | **125/144 (86.8%, +4.9 pts)** | **101/120** | **24/24** | **12/12** | **16/16 (0)** | **645.0** | **`0.9447` (+35.0%!)** | 6 (`5/1`) | 88.3% |
| `exp201b` | `7B-v5.2` + `Wave1` + `RigSolver(50ms)` | `562dc91` | **124/144** | 124/144 (86.1%) | 100/120 | **24/24** | **12/12** | **16/16 (0)** | **625.8** | **`0.9502`** | 6 (`6/0`) | 88.2% |
| *P2 Base* `exp119d` | `1.5B-RLVR → 7B-v5.2` Cascade | `f51bb95` | 95/144 | 123/144 (85.4%) | 99/120 | 24/24 | 12/12 | 16/16 (0) | 373.8 | `1.159 ± 0.025` | 0 *(esc=49)* | — |
| **`exp202a`** | **`1.5B-RLVR → RigSolver(50ms) → 7B-v5.2`** | `f51bb95` | **107/144** | **128/144 (88.9%, +3.5 pts!)** | **104/120** | **24/24** | **12/12** | **16/16 (0)** | 379.1 | **`1.3784` (+18.9%!)** | **14 (`12/2`, esc=37)** | **90.6%** |
| **`exp202b`** | **`1.5B-RLVR → RigSolver(50ms) → 7B-v5.2 + Wave1`** | `562dc91` | **107/144** | **128/144 (88.9%!)** | **104/120** | **24/24** | **12/12** | **16/16 (0)** | **376.0** | **`1.3872` (+19.7%!)** | **14 (`12/2`, esc=37)** | **90.6%** |

* **Headline Takeaways:**
  1. **Simultaneous Accuracy AND Speed Win Across Every Tier:** `1.5B` jumped **`+13–14` tasks (`66.7% → 76.4%`)** AND `+5.7%` `verified/s`; `7B` jumped **`+7` tasks (`81.9% → 86.8%`, beating Phase 2 `14B` `122/144`!)** AND **`+35.0%` `verified/s`** (`0.700 → 0.945`, `-20%` median latency, spending only `1.01 s` total in `RigSolver` across 160 tasks!); and the **3-Stage Hybrid Cascade** hit a new all-time record of **`128/144 (88.9%, 0 FP)`** at **`1.3872 verified/s`** (`-24.5%` 7B escalations: `49 → 37`).
  2. **2-Stage Counterexample Filtering Works As Designed:** Stage 1 rejected **`88.2%–90.6%`** of invalid mutations cheaply on single counterexamples before Stage 2 full multi-case verification, with zero overfitting.
  3. **Minimal-Diff RLEF/EGCA Self-Teaching Harvester (`export_rlef_egca_records`):** Every rescued task emits exact `(original_body, counterexample/diagnostic, guilty_lines, minimal_patch_diff, verified_body)` with `eval_guard` automatically blocking any dev/holdout leakage when exporting training sets.

### Exp 203 — Phase 3B: `Puny v0 + RigBuild + RigVault + Toolforge` on Real 9-Function `RigInfer` Module (`System A vs B vs C`, `2026-12-01`)
* **Target Module (`fixtures/riginfer/riginfer_block.rig`, `src/rigai/riginfer_suite.py`):** First real 9-function quantized transformer micro-engine in pure Rig forming a **3-level static call-graph DAG** (`0%` overlap with `FORBIDDEN_EVAL_NAMES_V3`):
  * **Layer 0 (6 leaf ops):** `riginfer_dequant_q8_vec` (Q8_0 signed int8→f32), `riginfer_vec_dot_f32` (FP32 FMA dot), `riginfer_rms_inv_scale`, `riginfer_rope_apply_pair` (in-place RoPE), `riginfer_relu2_gate_f32` (ReLU² gated FFN), `riginfer_k_residual_add_f32` (SPIR-V GPU `kernel fn`).
  * **Layer 1 (2 composed ops):** `riginfer_rmsnorm_f32` → `riginfer_rms_inv_scale`; `riginfer_q8_gemv_row` → `riginfer_dequant_q8_vec` + `riginfer_vec_dot_f32`.
  * **Layer 2 (1 matrix op):** `riginfer_q8_gemv_mat` → `riginfer_q8_gemv_row`.
  * **Independent Verification:** 9 exact FP32 numerical unit oracles + **Frontier-owned End-to-End Composed Outer Acceptance Oracle** (`RMSNorm → RoPE → Q8_0 GEMV gate/up → ReLU² Gate → GPU Residual Add`, `max_abs_err = 4.29e-6`) + **5800X Hardware Timing Oracle (`rigc --profile-json`, 20,000 composed steps)**.
* **Infrastructure Built (`src/rigai/rig_build.py`, `src/rigai/puny.py`, `68/68` tests green):**
  * **`RigBuildCache`:** Merkle content-addressed incremental build manifest keyed on `(compiler_rev, fn_header, scope, contract, check_name, upstream_merkle_hashes)`.
  * **`RigVault`:** Oracle-reverified canonical function registry strictly gated by `eval_guard`.
  * **`ToolforgeBridge`:** Native `.rig` integration with `glint -A`, `seek -d`, `crux rigc`, `recap`.
  * **`PunyOrchestrator` (`Puny v0`):** Compiles a concise `584`-token Frontier outer spec into topological `WorkOrder`s, routes through `RigBuild → RigVault → 1.5B-RLVR → RigSolver(50ms) → 7B-v5.2` (plus fixed `CascadedWorker` Attempt-3 strong self-repair!), and logs Puny DAG trajectories (`data/puny_trajectories_riginfer.jsonl`).

#### Measured `System A vs System B vs System C` on RTX 3070 + 5800X (`exp203e`, exact BPE tokens via `llama-tokenize`, `pulse load == quiet`)

| System | Pipeline | Local Verified | Frontier Out Tokens | **Compression vs A** | Local Wall Time | Outer E2E Oracle | 5800X `rigc --profile-json` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **System A (Control)** | `Frontier → Rig` directly *(0-retry lower bound)* | 0/9 | `2,442 tok` *(3,901 total)* | `1.00×` | — | **PASS (`4.29e-6`)** | `0.94–0.99 µs/step`, `IPC 2.59–2.63` |
| **System B (Direct Nano)** | `Frontier writes 9 WorkOrders → Nano 2 + RigSolver` | `4/9` *(6/9 in 203b/c)* | `3,303–3,888 tok` | **`0.63×–0.74×`** *(loses to A!)* | `19.0–19.2 s` | **PASS** | — |
| **System C-Cold (`Puny v0`)** | `584-tok Frontier spec → Puny v0 + RigBuild + Toolforge → Nano 2 + RigSolver` | **`5/9` autonomous** | **`1,855 tok`** (`584` spec + `1,271` esc) | **`1.32×` (`-24.0%`!)** | **`15.3 s`** | **PASS (`4.29e-6`)** | **`0.967 µs/step` (`1.03M steps/s`, `IPC = 2.661`)** |
| **System C-Partial (1-leaf edit)** | `1-line Frontier edit → RigBuild Merkle DAG (6/9 cache, 3/9 rebuilt)` | `6/9` cache + `1/3` local | **`577 tok`** | **`4.23×` (`-76.4%`!)** | **`5.4 s`** | **PASS** | — |
| **System C-Warm (no-op)** | `RigBuild manifest (9/9 cache hits, 0 GPU tokens)` | **`9/9` cached** | **`0 tok`** | **`∞` (`-100%`)** | **`31.1 ms`** | **PASS** | — |

* **Key Empirical Findings:**
  1. **Amdahl's Law of Local Delegation Confirmed Live:** System B (`Frontier → Nano` directly) lost to System A (`0.63×–0.74×`) because writing 9 verbose individual work orders cost `2,332` Frontier tokens up front. System C (`Puny v0`) compressed the Frontier spec to **`584` tokens (`4.18×` ceiling)** and beat System A immediately (**`1.32×` cold**, **`4.23×` on a 1-leaf edit**, **`31 ms` / `0` tokens warm**) even with `Rai Nano 2` completely zero-shot on unseen transformer kernels (`5/9` autonomous).
  2. **Prompt Distribution Sensitivity (`exp203c` vs `exp203e`):** Removing non-training `"Module goal:"` boilerplate and unrelated Layer-0 sibling neighbors lifted System C's local verification from `4/9 → 5/9` (`2,121 → 1,855` Frontier tokens, `1.15× → 1.32×`).
  3. **Real Hardware Throughput:** The locally assembled 9-function Rig transformer forward step ran natively on the 5800X at **`0.967 µs/step` (`1.034M steps/s`, `IPC = 2.661`)** with `max_abs_err = 4.29e-6` against Python FP32.

### Exp 204 — Phase 3C+D: `Rig-Wire` Lossless 3-Tok/Op Codec & `rigc` Wave 2 Empirical ISA Pareto Study (`2026-12-01`)
* **Artifacts:** `src/rigai/rig_wire.py`, `src/rigai/wave2_isa.py`, `scripts/eval_wave_cd_pareto.py`, `tests/test_rig_wire_and_wave2.py` (`71/71` tests green), `results/wave_cd/exp204_rigwire_wave2_pareto.json`.
* **Corpus:** `2,009` verified Rig functions (`9` `RigInfer` + `2,000` uniformly stride-sampled `v5_hard`, `22,149` SSA instructions total), tokenized with exact `/usr/bin/llama-tokenize` on `COMPACT-32k` (`rai2-7b-v52-v32k-q4_k_m.gguf`), plus `526` real out-of-eval student RLEF failures + `31` verified `RigSolver` repairs.

#### 1. Wave C (`Rig-Wire` Lossless Bidirectional Codec)
* **Round-trip fidelity & speed:** **`2,009 / 2,009 (100.00%)`** lossless & idempotent (`Rig → Rig-Wire → Rig`); **`97 / 97 (100%)`** standalone sampled functions compiled cleanly with `rigc --stack-guard`; **`9 / 9`** `RigInfer` functions passed all unit + outer E2E FP32 oracles; pure-Python codec speed **`352.9 µs/fn` (`2,833 fns/sec` on 5800X)**.
* **Structural error elimination:** Sequential implicit SSA slot numbering (`v0..vN`) makes `redefined_value` structurally impossible (`0%`).

| Representation Stage (`2,009` functions, `22,149` baseline SSA ops) | SSA Ops | Total Tokens | Tokens / Orig Op | **Reduction vs ASCII** |
| :--- | :---: | :---: | :---: | :---: |
| **1. ASCII `.rig` (`f51bb95`, `COMPACT-32k` BPE)** | 22,149 | 443,926 | 20.04 | `0.0%` |
| **2. ASCII `.rig` + Wave 2 Core (`elem_ptr, min/max, clamp, abs, neg`)** | 20,291 (`-8.4%`) | 403,643 | 18.22 | **`-9.1%`** |
| **3a. `Rig-Wire` (`f51bb95`, unmodified `COMPACT-32k` BPE)** | 22,149 | 245,946 | 11.10 | **`-44.6%`** *(`-52.9%` bytes)* |
| **3b. `Rig-Wire` (`f51bb95`, native wire vocabulary)** | 22,149 | 86,196 | **3.89** | **`-80.6%`** |
| **4a. `Rig-Wire` + Wave 2 Core (unmodified `COMPACT-32k` BPE)** | 20,291 | 225,913 | 10.20 | **`-49.1%`** |
| **4b. `Rig-Wire` + Wave 2 Core (native wire vocabulary)** | 20,291 | 79,775 | **3.60** | **`-82.0%` (`5.56×` fewer tok!)** |

* **Amdahl-Exact `verified Rig SSA instructions/sec` (fixing measured TTFT + `rigc` + oracle + `RigSolver` overhead):**
  * `WSP-Rai2-0.5B-v5.2`: `9.3 ops/s (1.463 ver/s)` → Wire-BPE **`12.9 ops/s (2.037 ver/s)`** → Wire-Native **`18.9 ops/s (2.982 ver/s, 2.04×)`**
  * `Rai2-1.5B-v5.2 + RigSolver(50ms)`: `12.2 ops/s (1.742 ver/s)` → Wire-BPE **`17.9 ops/s (2.549 ver/s)`** → Wire-Native **`28.5 ops/s (4.070 ver/s, 2.34×)`**
  * `Rai2-7B-v5.2 + RigSolver(50ms)`: `6.6 ops/s (0.945 ver/s)` → Wire-BPE **`9.9 ops/s (1.403 ver/s)`** → Wire-Native **`16.2 ops/s (2.307 ver/s, 2.44×)`**
  * **`1.5B-RLVR → RigSolver → 7B-v5.2` (`88.9%`):** `10.0 ops/s (1.387 ver/s)` → Wire-BPE **`14.9 ops/s (2.081 ver/s)`** → Wire-Native **`25.1 ops/s (3.490 ver/s, 2.52×)`**

#### 2. Wave D (`rigc` Co-Evolution Wave 2 Empirical ISA Pareto Frontier)

| Primitive | Corpus Hits (`% fns`) | SSA Ops Saved | BPE Tok Saved | Real Student Fails Eliminated (`comp/sem`) | Est. `rigc` LOC | **Pareto ROI** | **Verdict (Strict ISA Budget)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`elem_ptr.{i32,f32,i64,f64,f32x4,f32x8}`** | 724 (`21.3%`) | **`3.10%`** | `3.02%` | **`117`** (`51c / 66s`) | ~55 | **`30.59`** | **ACCEPT (#1 Wave 2)** |
| **`min/max/umin/umax.{i64,i32}`** | 650 (`20.9%`) | `2.93%` | **`3.76%`** | **`34`** (`12c / 22s`) | ~65 | **`14.18`** | **ACCEPT (#2 Wave 2)** |
| **`clamp/uclamp.{i64,i32,f32,f64}`** | 268 (`13.3%`) | `2.46%` | `3.01%` | **`22`** (`0c / 22s`) | ~75 | **`8.75`** | **ACCEPT (#3 Wave 2)** |
| **`abs.{i64,i32}`** | 127 (`4.4%`) | `1.15%` | `1.32%` | **`8`** (`8c / 0s`) | ~35 | **`6.55`** | **ACCEPT (#4 Wave 2)** |
| `inc/dec.{i64,i32}` *(control)* | 1,204 (`42.3%`) | `0.00%` | `1.63%` | `0` (`0c / 0s`) | ~35 | `2.17` | **REJECT (ISA bloat control)** |
| `neg.{i64,i32,f32,f64}` | 137 (`4.9%`) | `0.00%` | `0.19%` | `1` (`1c / 0s`) | ~40 | `0.65` | **OPTIONAL (#5, low ROI)** |
| `not.bool` / `global_id.i64` | 0–1 | `0.00%` | `0.00%` | `0` | ~12–20 | `0.00` | **REJECT (keep ISA lean)** |

* **Actionable Wave 2 Compiler Decision:** Implement ONLY the **4-op high-ROI core (`elem_ptr`, `min/max`, `clamp`, `abs` — ~230 LOC total)** which eliminates **`181` measured real student compile + semantic failures** and cuts **`-9.1%` ASCII BPE tokens** (`-49.1%` BPE / `-82.0%` native wire combined with `Rig-Wire`), while strictly rejecting syntactic sugar bloat (`inc/dec`, low-frequency aliases).











---

## Phase 4 — Rai Nano 3 (`Rig-Wire`, `rigc` Wave 2 Core, `Solver-Bridged RLVR`, `RigTrace` RLEF & `Rig-Pointer` Probe)

### Exp 300a — Milestone 0A: Strictly Sealed `eval_holdout_v4` (`176` Tasks) + `§8.1 RigMutant` Hardening (`2026-12-01`)
* **Artifacts:** `src/rigai/tasks_v4_holdout{,_a,_b,_c}.py`, `fixtures/v4_holdout/` (`176` `.rig` fixtures), `src/rigai/eval_guard.py` (`FORBIDDEN_EVAL_NAMES_V4` + `h4_` prefix guard), `tests/test_eval_v4.py`, `results/phase4/exp300a_holdout_v4_rigmutant.json`.
* **Composition (`176` unseen tasks = `160` code + `16` clarify, 10 strata):**
  * `int_bit` (`24`), `cfg_loop` (`24`), `mem_ptr` (`24`), `float_simd` (`20`), `multi_std` (`16`), **NEW `num_quant` (`16`: FP32/quantized affine & nibble unpack, 2-pass norms, softmax/dot kernels — 100% disjoint from `riginfer_block.rig`)**, `repair_compile` (`12`), `repair_semantic` (`12`), `gpu_kernel` (`12`), `clarify` (`16`).
* **Anti-leakage & Verification Gate:**
  * `tests/test_eval_v4.py`: **100% disjoint** from `v2`, `eval_dev_v3`, `eval_holdout_v3`, `riginfer_block.rig`, and all `v5`/`v6` training corpora; **`160/160` reference passes + `16/16` clarify + `0 FP` + `160/160` unmodified stubs fail** on BOTH pinned `rigc @ f51bb95` and unified Wave 2 `rigc @ 7af3215` (`RIGC_VERSION=6`); **`160/160` lossless `Rig-Wire` round-trip**.
* **`§8.1 RigMutant` Oracle Strength Audit (Post-Hardening of 11 Caught Gaps):**
  * **`4,980` compiled mutants** tested in `12.58 s` → **`4,339` killed**, `559` equivalent, `58` non-equivalent, `24` unclassified → **`98.15%` true kill rate** (`155/160` pass `>=90%` gate; all 5 remaining flags have `neq=0`, purely commutative/guard symmetries such as `dot3(a,b)` / `lt` vs `le` at `0` for `abs`).
* **Sealing Protocol:** Sealed immediately upon verification; zero model or prompt tuning against `eval_holdout_v4` prior to the Milestone 3 one-shot final evaluation.

### Exp 300b — Milestone 0B: `§8.7 Rig-Pointer` Linear Falsification Probe (`2026-12-01`)
* **Artifacts:** `scripts/probe_rig_pointer.py`, `results/phase4/exp300b_rig_pointer_probe.json`.
* **Setup:** Frozen `Rai2-1.5B-v5.2` BF16 hidden states (`Qwen2.5-Coder-1.5B-Instruct` + chained `v5` & `v5.2` adapters, never trained on `Rig-Wire`), `830` non-eval `Rig-Wire` functions across `415` distinct template groups, strict causal token-boundary assertion (`offs[prev_idx][1] <= q.query_char_start`), comparing a tiny linear bilinear pointer head `(W_q, W_k)` (`r=128`, `393K` params, dominator- and type-masked) against a static `W_static` linear classifier over `v0..v63` (`98K` params) under **Split 1 (Strict Family-Disjoint Unseen Templates)** and **Split 2 (OOD Slot Extrapolation: train `max_slot <= 14` → eval `v15+`)**.

| Probe (`Rai2-1.5B-v5.2` frozen hidden states) | Split 1 All (`3,285`) | **Split 1 Non-Triv (`2,869`)** | Split 1 `v15+` (`94`) | Split 2 All (`626`) | **Split 2 Non-Triv (`560`)** | **Split 2 OOD `v15+` (`94`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Random legal slot (dom+type) | — | 26.2% | — | — | 20.9% | — |
| Zero-shot `lm_head` (masked) | — | 35.7% | — | — | 26.8% | — |
| Static `W_static` (unmasked) | 69.1% | 66.3% | 17.0% | 20.1% | 13.6% | **0.0%** |
| Static `W_static` (eval dom+type masked) | 80.6% | 77.8% | 36.2% | 35.0% | 27.3% | **0.0%** |
| Static `W_static` (train+eval dom+type masked) | 86.5% | 84.5% | 72.3% | 49.7% | 43.8% | **25.5%** |
| `Rig-Pointer (W_q, W_k)` `r=128` (dom-only) | 89.4% | 88.2% | 70.2% | 69.2% | 65.9% | **63.8%** |
| **`Rig-Pointer (W_q, W_k)` `r=128` (dom+type)** | **90.1%** | **88.7% (+4.2 pp)** | **78.7%** | 72.0% | 68.8% | **72.3% (+46.8 pp!)** |
| **`Rig-Pointer (W_q, W_k)` `r=128` + rel-age (dom+type)** | **90.2%** | **88.7% (+4.2 pp)** | 71.3% | **74.8%** | **71.8% (+28.0 pp!)** | **74.5% (+49.0 pp!)** |

* **Honest Verdict — GO (for Nano 3.2+):** Even on a *frozen* backbone never trained on `Rig-Wire`, a tiny `393K`-param bilinear pointer head beats the strongest train+eval dom+type-masked static head by **`+4.2 pp`** on strictly unseen template families and **`+49.0 pp`** on unseen OOD `v15+` SSA slots (`74.5%` vs `25.5%` chance; `0.0%` for eval-masked static). Because `Rig-Pointer` requires a custom pointer-head GGUF/runtime op outside stock `llama.cpp`, Rai Nano 3.0 ships on standard `llama.cpp` GGUF and unlocks `Rig-Pointer` as the headline architectural upgrade for **Nano 3.2+**.

### Exp 301–304 — Milestone 1: `Corpus v6`, Controlled `1.5B` Tokenizer A/B (`WireBPE` vs `WireNative`), & Warm-Start Ablation (`2026-12-01` – `2026-12-02`)
* **`Corpus v6` (`data/rig_sft_v6.jsonl`, `scripts/build_corpus_v6.py`):** `38,228` Wave-2-verified `Rig-Wire` + `RigTrace` RLEF + Wave 1+2 diag records (`mean=616` toks, `99.4% <= 1536`, `0%` V4 leakage via `FORBIDDEN_EVAL_NAMES_V4`), `data/rig_imatrix_v6.txt` (`2,400` chunks), and training-only static `Rig-Wire` n-gram cache `data/rig_wire_ngram_v32k_v6.bin` (`35,708` verified completions).
* **Controlled `1.5B` Tokenizer A/B (`COMPACT-32k`, identical `1,200` BF16 LoRA steps `r=32, alpha=64, lr=3e-4, eff_batch=16`, unified Wave 2 `rigc @ 7af3215`, `eval_dev_v3` `pulse load == quiet`):**

| Track | Vocab Design | Val Loss | `pass@1` | `pass@B` | Repair | Clarify (FP) | `tok/s` | Med lat | **`verified/s`** | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Track A (`WireBPE`, `exp301e`)** | Unmodified `COMPACT-32k` BPE + `ngram-cache` | **`0.0158`** | **`99/144`** | **`100/144` (`69.4%`)** | **`24/24`** | **`16/16` (`0`)** | **`516.5`** | `234.8 ms` | **`2.0110`** | **DECISIVE WINNER** |
| Track B (`WireNative`, `exp301f`) | 258 atomic wire tokens (`embed_tokens` trained) | `0.0375` | `79/144` | `82/144` (`56.9%`) | `19/24` | `0/16` (`0`) | `386.9` | `182.9 ms` | `1.9246` | **REJECTED** |

* **Root Cause of Track B's Loss (Verified Directly in BF16 & Safetensors):** Replacing `add.i64` and `v12` with 258 opaque atomic wire tokens destroys Qwen2.5-Coder's pretrained compositional arithmetic/decimal prior (doubling compile errors `104` vs `54`), while updating tied `embed_tokens` across `93%` code biased logits toward ` ```rigwire ` and suppressed `CLARIFY:` (`0/16`). Track A (`WireBPE`) kept `16/16` clarify (`0 FP`), `24/24` repair, `+18` code tasks, and higher `verified/s`.
* **Critical Speculative-Decoding Finding (`exp301a–d` vs `exp301e`):** Passing bare `--spec-type ngram-simple` silently ignores `--lookup-cache-static` (`343.5 tok/s`, `1.295 ver/s`); passing **`--spec-type ngram-simple,ngram-cache`** immediately unlocks `516.5–611.1 tok/s` (`2.01–2.56 ver/s`).
* **Warm-Start Negative Format Transfer (`exp304a–b`):** Continual fine-tuning from `Rai2-1.5B-v5.2` (`v3_compact`) onto `Corpus v6` (`v4_wire`) dropped to `96/144 @ 1.59 ver/s` (`21/24` repair, `15/16` clarify) vs cold Track A's `100/144 @ 2.01 ver/s` (`24/24` repair, `16/16` clarify) because deeply etched `%lhs: type =` priors actively fought implicit `v0/v1/...` indexing. Consequently, both flagship Nano 3 models (`1.5B` and `7B`) were trained cold from `COMPACT-32k` Qwen2.5-Coder bases.

### Exp 302–307 — Milestone 2: `§8.3 Solver-Bridged RLVR` Falsification Gate, Flagship `Rai3-1.5B-v6-RLVR` & `Rai3-7B-v6-RLVR` (`2026-12-02`)
* **Fresh Non-Saturating Hard Executable RLVR Bank (`scripts/build_rlvr_bank_v6.py` → `data/rig_rlvr_bank_v6.jsonl`):** `423/423` Wave-2-verified unseen executable problems across 10 hard families (`cfg_digits`, `cfg_numloop`, `cfg_euclid`, `int_bit`, `mem_read`, `mem_write`, `float_simd`, `num_quant`, `multi_dag`, `gpu_kernel`, `0%` V4 leakage), calibrated in the `30–56%` AZR learning sweet spot (replacing saturated `v5` bank).
* **60-Step `§8.3 Solver-Bridged RLVR` Falsification Gate (`seed=2026`, `G=6`, `lr=1.5e-5`, `kl_beta=0.02`, `kl_cap=0.25`, RTX 3070 + 5800X):**
  * Vanilla Dr. GRPO (`checkpoints/rlvr_gate_vanilla`): `349.2 s`, `grpo=23`, `0/G=33`, `mean_kl=0.0029`, `first_20=36.67% → final_20=30.83%`.
  * **Solver-Bridged RLVR (`checkpoints/rlvr_gate_solver_v2`):** **`348.5 s` (`0` GPU stall!)**, `grpo=24`, `0/G=30`, **`6/30` (`20.0%`) async CPU `RigSolver+RigSketch` rescues** (`4` applied, `2` safely gated by KL guard), `mean_kl=0.0092`, `max_kl=0.1595 < 0.25`, **`first_20=35.00% → final_20=39.17% (+8.34 pp over vanilla)` → CLEAR GO!**
* **Flagship `Rai3-1.5B-v6-RLVR` (`300` steps Solver-Bridged RLVR, `checkpoints/rai3_1.5b_v6_rlvr`, `first_20=34.2% → final_20=53.3%`, `mean_kl=0.0161`):**
  * Raw `IQ4_XS` (`exp303a`): **`98/144`**, `24/24` repair, `16/16` clarify (`0 FP`), **`611.1 tok/s`, `210.7 ms` med, `2.5634 ver/s` (+48% over Phase 3.5 `1.73 ver/s`, matching Phase 3.5 Amdahl prediction `2.549 ver/s` within `0.5%`!)**.
  * `+RigSolver(50ms)+RigSketch` (`exp303c`): **`102/144 (70.8%)`**, `24/24` repair, `16/16` clarify (`0 FP`), **`2.4091 ver/s`** (`562.3 tok/s`, `227.6 ms` med). (`Q4_K_M` `exp303d`: `103/144 @ 1.833 ver/s` → `IQ4_XS` remains Pareto winner; `RigTrace` ablation `exp303b` vs `exp303c`: neutral `+0` tasks on `1.5B`, `-0.25 ver/s` overhead.)
* **Flagship `Rai3-7B-v6-RLVR` (`500` steps local `COMPACT-32k` `QLoRA-4bit r=16/alpha=32` `val_loss=0.0214` + `100` steps `--qlora-4bit` Solver-Bridged RLVR, `3,897 MiB Q4_K_M`):**
  * SFT `RigTrace` ablation (`exp305b` vs `exp305c`): **`109/144` vs `108/144` (`+1` `cfg_loop` rescue on Attempt 2 via concrete trace!)**.
  * Post-RLVR (`exp307a`): **`pass@1=107/144 (+2)`, `pass@B=110/144 (76.4%)`, `1.1452 ver/s` (`+24.7%` faster than `Rai2-7B-v5.2` `0.918 ver/s`, `-35%` lower median latency `522 ms`), `16/16` clarify (`0 FP`), `11` RigSolver rescues (`9` semantic + `2` RigSketch Single-ELF)**.

### Exp 308–310 — Milestone 3: `RigInfer` Puny Fix (`6/9`, `1.53×` Record), 3× Repeatability & ONE-SHOT SEALED `eval_holdout_v4` (`2026-12-02`)
* **3× Repeatability on `eval_dev_v3` (Wave 2 `rigc @ 7af3215`, `pulse load == quiet`, `0.00%` accuracy variance across all 9 runs):**
  * `Rai3-1.5B-v6-RLVR IQ4_XS + RigSolver+RigSketch` (`exp309a`): **`102/144 (70.83% ± 0.00%)`**, `24/24` repair, `16/16` clarify (`0 FP`), **`2.326 ± 0.032 ver/s`** (`med 235.0 ms`, `2,528 MiB` VRAM).
  * `Rai3 Pure-Wire RLVR Cascade` (`1.5B-v6-RLVR → 7B-v6-RLVR`, `exp309b`): **`118/144 (81.94% ± 0.00%)`**, `24/24` repair, `12/12` GPU kernels, `16/16` clarify (`0 FP`), **`1.604 ± 0.037 ver/s`** (`med 282.1 ms`, `6,597 MiB` VRAM).
  * `Rai3 Cross-Protocol Cascade` (`Rai3-1.5B-v6-RLVR [v4_wire] → RigSolver+RigSketch → Rai2-7B-v5.2 [v3_compact]`, `exp309c`): **`129/144 (89.58% ± 0.00%)`**, `24/24` repair, `12/12` GPU kernels, `16/16` clarify (`0 FP`), **`1.304 ± 0.012 ver/s`** (`med 298.7 ms`, `6,620 MiB` VRAM).
* **`RigInfer` `System A/B/C` + Puny Contract Compiler Root-Cause Fix (`exp308` → `exp308b` → `exp308c`):**
  * Initial `exp308` exposed System C (`2/9` local) trailing System B (`4/9`) due to three bugs in `PunyOrchestrator.compile_contract_for_node` (`src/rigai/puny.py`) & `bench_riginfer_puny.py`: (1) missing `sitofp.f32` int→float ABI hint, (2) blindly injecting `mul.i64 %i, 4:i64` loop stride + `v3_compact` syntax into 2-line helper wrappers (`riginfer_q8_gemv_row`), and (3) missing `capture_logprobs=True` for `--use-rig-sketch`.
  * After fixing `compile_contract_for_node` (wrapper-aware, `sitofp.f32` hint, protocol-neutral Wave 2 `elem_ptr.f32`) + enabling `capture_logprobs`:
    * `exp308b` (Pure-Wire RLVR Cascade): System C-Cold improved `2/9 → 3/9` (`1.12×` cold Frontier compression, `39.2 ms` warm, `3.84×` 1-leaf edit).
    * **`exp308c` (Cross-Protocol Cascade):** System C-Cold jumped to **`6/9` autonomous local (NEW ALL-TIME `RigInfer` RECORD**, beating System B's `4/9` AND Phase 3.5's `5/9`!), achieving **`1.53×` cold Frontier compression (`2,442 → 1,596` tokens)**, **`4.23×` on a 1-leaf edit (`577` tokens, `6/9` cache hits)**, **`42.3 ms` warm no-op (`9/9` hits)**, and `max_abs_err = 4.87e-06`!
* **ONE-SHOT SEALED `eval_holdout_v4` (`176` strictly unseen tasks = `160` code incl. `16` novel `num_quant` + `16` clarify; unified Wave 2 `rigc @ 7af3215`, `pulse load == quiet`, ZERO post-hoc tuning):**

| Model / Cascade (`eval_holdout_v4`, `176` tasks) | Protocol | `pass@1` | **`pass@B`** | `cfg_loop` | `num_quant` | Repair | Clarify (FP) | Med lat | **`verified/s`** | VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *P3.5:* `Rai2-1.5B-v5.2-RLVR` (`exp310a`) | `v3_compact` | `79/160` | `85/160` (`53.1%`) | `6/24` | `4/16` | `21/24` | `16/16` (`1`) | `464.3 ms` | `0.7454` | `2,546 MiB` |
| *P3.5:* `Rai2-7B-v5.2` (`exp310b`) | `v3_compact` | `105/160` | `108/160` (`67.5%`) | `7/24` | `6/16` | `23/24` | `16/16` (`0`) | `893.8 ms` | `0.4859` | `5,852 MiB` |
| *P3.5:* `Rai2 Cascade` (`exp310c`) | `v3_compact` | `79/160` | `111/160` (`69.4%`) | `7/24` | `7/16` | `23/24` | `16/16` (`0`) | `667.8 ms` | `0.5031` | `6,641 MiB` |
| **`Rai3-1.5B-v6-RLVR`** (`exp310d`) | `v4_wire` | `72/160` | `75/160` (`46.9%`) | `7/24` | `4/16` | `21/24` | **`16/16` (`0`)** | **`341.7 ms`** | **`1.0055` (`+34.9%`)** | `2,671 MiB` |
| **`Rai3-7B-v6-RLVR`** (`exp310e`) | `v4_wire` | `82/160` | `87/160` (`54.4%`) | `7/24` | `4/16` | `22/24` | `16/16` (`0`) | `748.0 ms` | `0.5097` (`+4.9%`) | `6,071 MiB` |
| **`Rai3 Pure-Wire RLVR Cascade`** (`exp310f`) | `v4_wire` | `72/160` | `99/160` (`61.9%`) | `8/24` | `6/16` | `22/24` | `16/16` (`0`) | **`569.8 ms`** | **`0.6535` (`+29.9%`)** | `6,657 MiB` |
| 🏆 **`Rai3 Cross-Protocol Cascade`** (`exp310g`) | `v4_wire → v3_compact` | `72/160` | 🏆 **`114/160` (`71.3%`, `+3`)** | 🏆 **`9/24`** | 🏆 **`9/16`** | **`23/24`** | **`16/16` (`0`)** | `664.7 ms` | 🏆 **`0.5852` (`+16.3%`)** | `6,662 MiB` |

* **Phase 4 Scientific Conclusion:**
  1. **`Rig-Wire` (`v4_wire`) on unmodified `COMPACT-32k` BPE** delivers massive verified throughput gains (`+35%` to `+48%` on `1.5B` up to `2.56 ver/s` dev / `1.01 ver/s` sealed H4; `+30%` on Pure-Wire Cascade) with `0` false clarifications and `12/12` compile-repair mastery, while exposing the exact long-horizon implicit `v12+` SSA index trade-off predicted by our `§8.7 Rig-Pointer` probe (`+49.0 pp` on OOD `v15+` slots → headline target for **Nano 3.2+**).
  2. **Cross-Protocol Cascading (`Rai3-1.5B-v6-RLVR [v4_wire] → RigSolver+RigSketch → Rai2-7B-v5.2 [v3_compact]`)** exploits representation diversity to **Pareto-dominate Phase 3.5 on BOTH unseen accuracy (`114/160` vs `111/160`, `+2` `cfg_loop`, `+2` `num_quant`) AND throughput (`0.585` vs `0.503 ver/s`, `+16.3%`) on strictly sealed `eval_holdout_v4`**, while setting a new **`6/9` (`1.53×` cold Frontier compression)** record on `RigInfer`.

---

## Phase 4.1 — Non-English Formal Agent Protocol (`RigSpec` IR + Zero-English Worker Framing A/B, `exp401`–`exp402`)

* **Research Question:** Should `Frontier ↔ Puny ↔ Nano` replace English prose with a **non-English formal, machine-parseable, executable specification protocol (`RigSpec`)** rendered in standard `COMPACT-32k` BPE code/math tokens (no custom vocabulary)?
* **Artifacts Built:**
  * `src/rigai/rig_spec.py`: Typed `RigSpec` parser (standalone `@fn`/`@kernel` AND compact header-delta `@<name> [i8*:...]` bound against existing `.rig` skeletons), lossless canonical serializer, **safe Python AST reference interpreter (`eval_rig_spec` / `eval_rig_spec_kernel`)** verified against all 9 `RigInfer` unit oracles + full composed Outer E2E transformer forward step (`max_abs_err < 1e-5`), and deterministic AST-driven ABI compilers (`compile_rig_spec_to_abi_contract`, `compile_rig_spec_to_formal_ir`) replacing English substring heuristics in `PunyOrchestrator`.
  * `src/rigai/puny.py`: `FeatureSpec.from_rig_spec_module(...)` (auto-extracts call-graph DAG from AST with zero English goal or manual `deps`) + `spec_compile_mode` (`auto | english | rigspec_compiled | rigspec_formal`).
  * `src/rigai/workers.py` & `src/rigai/repair_slice.py`: Opt-in zero-English formal prompt modes (`v3_compact_formal`, `v4_wire_formal`, `-40.4%` to `-44.3%` system-prompt BPE tokens: `277 → 165 tok` and `860 → 479 tok`), `@fail/@slice/@ce/@prev/@fix` formal repair tail, and structured `CLARIFY[tag]: ...` parsing.
  * `tests/test_rig_spec.py`: 6 new test suites (`97/97` total pytest green).

### Exact `COMPACT-32k` BPE Token Density (`llama-tokenize`)
* **Naive full-signature `RigSpec`** (repeating scalar params already in `riginfer_block.rig`): `725 tok` (`695 tok` after `**2` cleanup) — *worse* than English `584 tok` because duplicating signatures wastes `~225` BPE tokens!
* **Header-Delta `RigSpec` (`@ptr f32*` + `@<fn> [i8*:...]` bound to `.rig` skeleton):** **`472 tok`** (`469 tok` final) vs **`584 tok`** English (**`-19.7%` Frontier spec tokens**, zero English prose, 100% AST-executable & self-verifiable against oracles).

### Controlled RTX 3070 + 5800X Hardware A/B (`Wave 2 rigc @ 7af3215`, `pulse load == quiet`)

#### 1. `RigInfer` `System A/B/C` (`Rai3-1.5B-v6-RLVR → Rai2-7B-v5.2` Cross-Protocol Cascade + `RigSolver(50ms) + RigSketch`)

| Exp | System C Spec / Prompt Mode | Frontier Spec Tok | Local Verified | Frontier Total Out | **Compression vs A** | System B Local | Wall ms | Warm ms | Outer E2E |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Anchor* `exp308c` | `english` (`v4_wire → v3_compact`) | `584` | **`6/9`** | **`1,596`** | **`1.53×`** | `4/9` (`0.63×`) | `17,022` | `42.3` | PASS (`4.87e-6`) |
| `exp401a` | `rigspec_compiled` v1 (raw canonical + ABI) | **`472`** (`-19.2%`) | `5/9` *(won `rms_inv_scale` via RS!)* | `1,702` | `1.43×` | `4/9` (`0.63×`) | `17,438` | `46.6` | PASS (`4.87e-6`) |
| `exp401b` | `rigspec_formal` (`v4_wire_formal → v3_compact_formal`, zero-shot) | **`472`** | `2/9` *(conflicting `i8*` + OOD `@abi`)* | `2,467` | `0.99×` | **`5/9` (`0.71×`)** | `24,966` | `43.4` | PASS (`4.87e-6`) |
| `exp401c` | `rigspec_compiled` v2 *(caught line-join bug)* | **`472`** | `4/9` | `2,009` | `1.22×` | `4/9` (`0.63×`) | `18,376` | `45.3` | PASS (`4.87e-6`) |
| `exp401d` | `rigspec_compiled` v3 (AST-lowered clauses, no `i8*` leak) | **`472`** (`469` final) | `5/9` *(fixed `dequant_q8_vec`!)* | `1,750` | `1.40×` | `4/9` (`0.63×`) | `22,324` | **`41.2`** | PASS (`4.87e-6`) |

#### 2. `eval_dev_v3` (`160` Tasks) Zero-Shot Non-English Prompt Framing A/B (`Rai3-1.5B-v6-RLVR IQ4_XS + RigSolver+RigSketch`)

| Exp | Prompt Framing | Sys Tok | `pass@1` | **`pass@B` Code** | Repair | `clarify` (FP) | Decode tok/s | Med lat | **`verified/s`** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Anchor* `exp309a` | `v4_wire` (trained English framing) | `277` | `98/144` | **`102/144` (`70.8%`)** | **`24/24`** | **`16/16` (`0`)** | **`562.3`** | **`235.0 ms`** | **`2.326`** |
| `exp402b` | `v4_wire_formal` (zero-English `@role/@fn/@spec` zero-shot) | **`165`** (`-40.4%`) | `91/144` | `94/144` (`65.3%`, `-8`) | `22/24` | `0/16` (`0`) | `419.3` | `349.4 ms` | `1.474` (`-36.6%`) |

* **Honest Scientific Verdict (`Exp 401–402`):**
  1. **Frontier → Puny boundary (`RigSpec` header-delta IR) — GO:** Cuts Frontier spec tokens **`-19.7%`** (`584 → 469 tok`), eliminates English prose & manual `deps` lists, and makes the Frontier spec **directly executable & oracle-verifiable (`eval_rig_spec`)** before touching the GPU. Lowering via Puny's deterministic AST compiler (`rigspec_compiled`) immediately reaches `5/9` local (`1.40–1.43×` cold compression, `41.2 ms` warm) on zero-shot English-trained checkpoints — even solving `riginfer_rms_inv_scale` (which English missed) in `exp401a`.
  2. **Puny → Nano zero-shot prompt framing (`v4_wire_formal` / `rigspec_formal`) — DO NOT ENABLE ZERO-SHOT on existing checkpoints:** On `eval_dev_v3`, swapping the trained prompt framing zero-shot dropped `1.5B` by `-8` code tasks, collapsed `clarify` (`16/16 → 0/16`), and cut `verified/s` by `-36.6%` (`2.326 → 1.474`). Keep `v4_wire_formal` / `v3_compact_formal` strictly opt-in until **Nano 3.2+ SFT/RLVR corpus alignment** trains directly on `@fn/@sig/@spec` + `CLARIFY[tag]:`.
