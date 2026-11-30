# RigAI Experimental Research Backlog

> **Principle:** Keep [DESIGN.md](DESIGN.md) lean, honest, and measurement-gated—and keep *this* file sharp with every high-leverage, niche, or experimental technique worth prototyping, benchmarking, and falsifying on the target workstation (**Ryzen 7 5800X + NVIDIA RTX 3070 8 GB GA104** + **`rigc`**).
>
> Nothing here is assumed to win until measured on end-to-end **time to a correct Rig patch** (and held-out pass rate). Being niche or experimental is a reason to test carefully, never a reason to ignore it.

---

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
* **Status:** `untested` (candidate for Phase 1–2)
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
* **Status:** `untested` *(Priority #1 low-effort speedup — directly explains Exp 001's 180 tok/s ceiling!)*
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

### 2.4 Entropy-Coded / Mixed-Bitwidth Weights (`DFloat11` / Layer Sensitivity)
* **Status:** `untested`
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

### 3.4 Zero-VRAM CPU Suffix-Array / N-Gram Prompt Lookup
* **Status:** `untested` (easy Milestone 1–2 win)
* **Idea:** Maintain a fast CPU suffix automaton over the work-order context (target file, neighboring functions, `--map` signatures, previous repair attempt). Draft repeated identifiers and unchanged SSA blocks in <5 µs with zero VRAM cost; compose with DFlash when no exact match exists.
* **Deciding experiment:** Measure hit rate and accepted tokens/step on Rig repair & edit tasks.

### 3.5 Heterogeneous CPU-L3 + GPU Zero-Wait Speculation (`DuoDecoding` + `PEARL` + `HeteroSpec`)
* **Status:** `untested` *(unique 5800X + RTX 3070 synergy)*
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

### 6.1 `PocketRL` (`ActGRA` + BF16/4-bit Remainder) for Rig RLVR
* **Status:** `untested` (Phase 1)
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
* **Status:** `untested`
* **Source:** *Muon* ([arXiv:2502.16982](https://arxiv.org/abs/2502.16982)), *APOLLO* (MLSys 2025, [arXiv:2412.05270](https://arxiv.org/abs/2412.05270)).
* **Idea:** Apply **Muon** (5-step Newton-Schulz orthogonalized momentum: 50% less optimizer memory, ~2× sample efficiency vs. AdamW) to 2D hidden matrices and **APOLLO-Mini** (rank-1 random projection channel scaling, SGD-level memory, zero SVD cost) to embeddings/`lm_head`—stacking cleanly with PocketRL for fast Colab runs and local 8 GB experiments.
* **Deciding experiment:** Compare peak VRAM, step time, and held-out Rig loss of AdamW vs. `Muon` (2D) + `APOLLO-Mini` (1D/embed/`lm_head`) on 1.5B SFT/RLVR.

---

## Prioritized Experimental Hit List *(Highest ROI First)*

| Rank | Technique | Primary Multiplier | Effort | Why It's Uniquely Unfair on Rig + RTX 3070 |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **§1.7 `COMPACT` / `VocabTrim`** (152k → 32k vocab) | **−350–700 MB VRAM**, **~4–5× faster `lm_head`** | Very Low | Dead multilingual tokens eat ~25–30% of a 1.5B model; directly attacks Exp 001's 180 tok/s wall. |
| **2** | **§1.4 `GaaD`/`FactorSpec`** + **§1.6 `TokDrift`/$\Phi$** | 0% SSA compile errs + higher $\alpha$ | Low–Med | Fixes Exp 001's context-free GBNF limits using Rig's exact typed-SSA dominator constraints. |
| **3** | **§4.6 `TurboQuant` (3.5-bit KV)** + **§4.4 `CacheBlend`/`EPIC`** | **~6× smaller KV**, **2–8× warm TTFT** | Low–Med | Modular per-`std/*.rig` KV stitching + VRAM headroom for `rigvk` & SMC. |
| **4** | **§3.6 Batch-Free SMC ($K=8$)** × **`rigc` 0.2 ms** | Pass@1 jump at ~1× latency | Med | Exploits GA104's free W4A16 batch-16 compute ridge + 0.2 ms verifier. |
| **5** | **§6.3 `AZR` Self-Play** + **§6.4 `EGCA` SSA Credit** + **§6.5 `OG-OPSD`** | Solves zero-corpus Rig training | Med | Turns static `rigc` on Colab A100/H100 (or 5800X) into an infinite, noiseless RLVR flywheel. |
| **6** | **§3.5 `DuoDecoding` (5800X 32 MiB L3)** + **§1.5 `CaD`** | 2.5–4× decode/edit speed, 0 GPU draft VRAM | Med–High | Uses idle 32 MiB CPU L3 cache for neural drafting + parallel `COPY` splicing for repairs. |
| **7** | **§2.6 `QSpec`/`AnyBCQ`** + **§2.5 `FLUTE`/`PV-Tuning`** + **§5.3 46-SM `Stream-K`** | Max tok/s from GA104 silicon | High | Eliminates 46-SM tail waves and unlocks 2-bit VQ or 0-VRAM bit-plane self-speculation. |
| **8** | **§4.5 `Cartridges`** (`rigc-<rev>.cartridge`) | **~38× smaller static doc KV** | Med | Hot-swappable <2 MB KV cartridge per `rigc` revision—adapts in minutes as `rigc` evolves. |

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


