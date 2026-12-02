<img src="assets/icon.svg" width="64" height="64" alt="">

# RigAI — Rai Nano 3

**Rai Nano 3** (building on Rai Nano 2 + Phase 3.5 Track 8) is a specialized local [Rig](https://github.com/Vaspyyy/rigc) typed-SSA worker family engineered to maximize independently verified Rig work orders per second on consumer workstation hardware (**AMD Ryzen 7 5800X + NVIDIA RTX 3070 8 GB GA104**). An orchestrating LLM supplies a bounded work order (`WorkOrder`), function interface, and acceptance spec; the local harness patches strictly inside the target function body, compiles with `rigc --stack-guard` (`~0.10–0.24 ms`, unified Wave 2 ISA), executes an independent sandboxed native ELF / SPIR-V oracle (+ `RigSolver` / `RigSketch` / `RigTrace`), and returns verified evidence—or escalates/clarifies.

[Co-design & evaluation plan](docs/DESIGN.md) · [Experimental research log](docs/RESEARCH.md) · [Experiment ledger](docs/LEDGER.md) · [Colab workflow](docs/COLAB.md) · [Rig compiler](https://github.com/Vaspyyy/rigc)

---

## Phase 4 — Rai Nano 3 Measured RTX 3070 8 GB Pareto Frontier (Sealed `eval_holdout_v4`)

All Phase 4 runs use unified **Wave 2 `rigc @ 7af3215`** (`elem_ptr`, `min/max`, `clamp`, `abs`, Wave 1+2 JSON diagnostics), `q8_0` KV cache, static training-only n-gram speculative decoding (`ngram-simple,ngram-cache`, `m=16`), and `RigSolver(50ms) + RigSketch` under `pulse load == quiet`.

### One-Shot Sealed Holdout (`eval_holdout_v4`: 176 strictly unseen tasks — 136 `impl` incl. 16 brand-new `num_quant` + 12 SPIR-V GPU `kernel fn`s, 24 repair, 16 clarify; `98.15%` `RigMutant` true kill rate; ZERO post-hoc tuning)

| Tier / Model | Protocol | Weights | VRAM *(incl. desktop)* | Holdout Code | `cfg_loop` | `num_quant` | Repair | `clarify` (FP) | Med Latency | **Verified/s** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *P3.5 Anchor:* `Rai2-1.5B-v5.2-RLVR IQ4_XS` | `v3_compact` | 707 MB | 2,546 MiB | 85/160 (53.1%) | 6/24 | 4/16 | 21/24 | 16/16 (1) | 464 ms | 0.745 |
| *P3.5 Anchor:* `Rai2-7B-v5.2 Q4_K_M` | `v3_compact` | 3.9 GB | 5,852 MiB | 108/160 (67.5%) | 7/24 | 6/16 | 23/24 | 16/16 (0) | 894 ms | 0.486 |
| *P3.5 Anchor:* `Rai2 Cascade` (`1.5B-RLVR → 7B`) | `v3_compact` | 4.6 GB | 6,641 MiB | 111/160 (69.4%) | 7/24 | 7/16 | 23/24 | 16/16 (0) | 668 ms | 0.503 |
| **Speed Champion:** **`Rai3-1.5B-v6-RLVR IQ4_XS`** | `v4_wire` | **707 MB** | **2,671 MiB** | 75/160 (46.9%) | 7/24 | 4/16 | 21/24 | **16/16 (0)** | **342 ms** | **1.006 (+35%)** |
| **Pure-Wire 7B:** `Rai3-7B-v6-RLVR Q4_K_M` | `v4_wire` | 3.8 GB | 6,071 MiB | 87/160 (54.4%) | 7/24 | 4/16 | 22/24 | **16/16 (0)** | 748 ms | 0.510 (+5%) |
| **Fastest Cascade:** `Rai3 Pure-Wire RLVR Cascade` | `v4_wire` | 4.5 GB | 6,657 MiB | 99/160 (61.9%) | 8/24 | 6/16 | 22/24 | **16/16 (0)** | **570 ms** | **0.654 (+30%)** |
| **Sealed H4 Champion:** **`Rai3 Cross-Protocol Cascade`** (`Rai3-1.5B-v6-RLVR → Rai2-7B-v5.2`) | `v4_wire → v3_compact` | **4.6 GB** | **6,662 MiB** | **114/160 (71.3%)** | **9/24** | **9/16** | **23/24** | **16/16 (0)** | 665 ms | **0.585 (+16%)** |

* **Phase 4 Headline Wins:**
  * **Cross-Protocol Pareto Dominance on Sealed `eval_holdout_v4`:** Pairing `Rai3-1.5B-v6-RLVR` (`v4_wire`) on Tier 1 with `Rai2-7B-v5.2` (`v3_compact`) on Tier 2 beats Phase 3.5 Cascade on **BOTH accuracy (`114/160` vs `111/160`, `+2` `cfg_loop`, `+2` `num_quant`) AND throughput (`0.585` vs `0.503 ver/s`, `+16.3%`)** at `0` false clarifications inside 8 GB VRAM.
  * **All-Time Single-Model Speed (`eval_dev_v3` 3× Repeatability):** `Rai3-1.5B-v6-RLVR IQ4_XS` hits **`2.563 ver/s` raw / `2.326 ± 0.032 ver/s` (`2.409` peak) with solver (`102/144 ± 0`, `24/24` repair, `16/16` clarify `0 FP`, `235 ms` med, `562–611 tok/s`)** — matching Phase 3.5's Amdahl prediction (`2.549 ver/s`) within `0.5%`. Pure-Wire RLVR Cascade hits **`118/144 ± 0 @ 1.604 ± 0.037 ver/s`** (`24/24` repair, `12/12` GPU kernels); Cross-Protocol Cascade hits **`129/144 ± 0 @ 1.304 ± 0.012 ver/s`**.
  * **`RigInfer` `System A/B/C` All-Time Record (`exp308c`):** Fixing `PunyOrchestrator.compile_contract_for_node` (wrapper-aware hints + `sitofp.f32` ABI rule + Wave 2 `elem_ptr.f32`) + `RigSketch` logprobs pushed Cross-Protocol System C-Cold to **`6/9` autonomous local (`1.53×` cold Frontier compression, `2,442 → 1,596` tok; `4.23×` on 1-leaf edit; `42.3 ms` warm no-op)**, beating System B (`4/9`) and Phase 3.5 (`5/9`, `1.32×`).
  * **Controlled Research Verdicts:** Track A (`WireBPE` unmodified `COMPACT-32k`) decisively beat Track B (`WireNative` 258 atomic wire tokens) (`100/144 @ 2.01 ver/s, 16/16 clarify` vs `82/144 @ 1.92 ver/s, 0/16 clarify`); **`§8.3 Solver-Bridged RLVR`** passed its 60-step falsification gate (`+8.34 pp` over vanilla Dr. GRPO at `0` GPU stall, `20%` `0/G` rescue yield); and **`§8.7 Rig-Pointer`** scored **`GO` for Nano 3.2+** (`+4.2 pp` family-disjoint, **`+49.0 pp`** OOD `v15+` slot extrapolation on frozen hidden states).

---

## Historical Phase 2 Measured RTX 3070 8 GB Pareto Frontier (`eval_holdout_v3` Sealed)

All metrics include live KDE desktop VRAM, preprocessing, `rigc --stack-guard` (`f51bb95`) compilation, native sandboxed ELF / SPIR-V execution, failed attempts, and repairs under `pulse load == quiet` with `q8_0` KV cache and static Rig n-gram speculative decoding (`ngram-simple,ngram-cache`, `m=16`).

### One-Shot Sealed Holdout (`eval_holdout_v3`: 160 unseen tasks — 120 novel `impl` incl. 12 SPIR-V GPU `kernel fn`s, 24 repair, 16 clarify; ZERO post-hoc tuning)

| Tier / Model | Weights | VRAM *(incl. desktop)* | Holdout Code | Unseen `impl` | Repair | GPU `kernel fn` | `clarify` (FP) | Decode tok/s | Med Latency | **Verified/s** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *P1 Anchor:* `WSP-1.5B IQ4_XS` (`nano`) | 707 MB | 2,739 MiB | 47/144 (32.6%) | 31/120 | 16/24 | 0/12 | 16/16 (2) | 873.1 | 338 ms | 0.699 |
| *P1 Anchor:* `Rai-3B-RLVR Q4_K_M` (`nano`) | 1.7 GB | 3,702 MiB | 53/144 (36.8%) | 37/120 | 16/24 | 1/12 | 16/16 (0) | 647.0 | 497 ms | 0.543 |
| *P1 Anchor:* `Rai-7B-Compact Q4_K_M` (`v2`) | 3.9 GB | 5,970 MiB | 73/144 (50.7%) | 52/120 | 21/24 | 6/12 | 16/16 (0) | 374.8 | 729 ms | 0.501 |
| **Ultra-Tiny Edge:** `WSP-Rai2-0.5B-v5.2 IQ4_XS` | **221 MB** | **2,176 MiB** | 67/144 (46.5%) | 53/120 | 14/24 | **12/12** | 13/16 (2) | **1,166.9** | **223 ms** | **1.514** |
| **Single-Model Speed:** `Rai2-1.5B-v5.2 IQ4_XS` | **707 MB** | **2,747 MiB** | 78/144 (54.2%) | 62/120 | 16/24 | 11/12 | 16/16 (1) | **735.1** | **340 ms** | **1.138** |
| **Resident 8 GB Cascade:** `1.5B-v5.2-RLVR → 7B-v5.2` | 4.6 GB | 6,856 MiB | 103/144 (71.5%) | 82/120 | 21/24 | **12/12** | **16/16 (0)** | 415.3 | **447 ms** | **0.773** |
| **14B 3-Bit Monolith:** `Rai2-14B-v5 IQ3_XS` | 5.3 GB | 7,613 MiB | 106/144 (73.6%) | 84/120 | 22/24 | **12/12** | 16/16 (2) | 146.5 | 1,491 ms | 0.356 |
| **Holdout Accuracy Winner:** **`Rai2-7B-v5.2 Q4_K_M`** | **3.9 GB** | **5,991 MiB** | **108/144 (75.0%)** | **85/120** | **23/24** | **12/12** | **16/16 (0)** | 323.0 | 771 ms | **0.702** |

* **Phase 1 → Phase 2 leap at identical weight budgets on completely unseen `eval_holdout_v3`:**
  * `1.5B`: **`32.6% → 54.2%`** (`+21.5 pts`, `2.0×` novel implementations, `0/12 → 11/12` GPU kernels, `+63%` `verified/s`).
  * `7B`: **`50.7% → 75.0%`** (`+24.3 pts`, `mem_ptr 3/24 → 17/24` = `5.7×`, `6/12 → 12/12` GPU kernels, `23/24` repair, `16/16` clarify `0 FP`, `+40%` `verified/s`).
  * Even **`221 MB` `0.5B`** (`WSP-Rai2-0.5B-v5.2`) beat Phase 1 `1.5B`, `3B-RLVR`, and matched/beat Phase 1 `7B` on unseen `impl` (`53/120` vs `52/120`) with `12/12` GPU kernels at **`1.514 ver/s` (`1,167 tok/s`)**!
* **On `eval_dev_v3` (160 tasks, 3× repeatability):**
  * **Resident Cascade (`1.5B-v5.2-RLVR IQ4_XS → 7B-v5.2 Q4_K_M`, `exp119d`):** **`123/144 (85.42% ± 0.00%)`**, `99/120` impl, `24/24` repair, `12/12` GPU kernels, `16/16` clarify (`0 FP`), **`1.159 ± 0.025 ver/s`** (`1.184` peak, `374 ms` med).
  * **Single-Model Speed (`Rai2-1.5B-v5.2 IQ4_XS`, `exp118a`):** **`96/144 (66.67% ± 0.00%)`**, **`1.658 ± 0.008 ver/s`** (`681 tok/s`, `25.4 ms` TTFT).
  * **Single-Model 7B (`Rai2-7B-v5.2 Q4_K_M`, `exp111a`):** **`118/144 (81.9%)`**, `24/24` repair, `12/12` GPU kernels, `16/16` clarify (`0 FP`), `0.700 ver/s`.
  * **Single-Model 14B (`Rai2-14B-v5 IQ3_XS`, `exp110a`):** **`122/144 (84.7%)`**, 6 perfect `100%` strata, `16/16` clarify (`0 FP`), `0.375 ver/s`.
* *(Phase 1 `eval_holdout_v2` historical anchors remain in [docs/LEDGER.md](docs/LEDGER.md).)*

### Key Winning Techniques (Phase 1 + Phase 2)
1. **Two-Stage Verified Corpus (`v5` + `v5.2` `29,721` records):** 100%-`rigc`-verified synthetic curriculum (`v5_hard` covering `int_bit`, `cfg_loop`, `mem_ptr`, `float_simd`, `multi_std`, `gpu_kernel`) + **On-Policy Student RLEF** (`526×4` real student failures repaired with exact `rigc`/oracle diagnostics) gave a consistent **`+10` to `+11` tasks** across every `lora-bf16` tier (`0.5B`, `1.5B`, `7B`).
2. **AZR-Style Dr. GRPO RLVR + EGCA + OG-OPSD (`scripts/colab_rlvr_v5.py`):** On-policy compiler/oracle reinforcement learning on `1.5B-v5.2` improved cascade `pass@1` (`92 → 95/144`) and pushed the resident 8 GB cascade past `85%` on `eval_dev_v3` (`123/144`, `1.184 ver/s`, `0 FP`).
3. **`COMPACT-32k` Exact BPE-Closure Vocabulary Pruning** (`151,665 → 32,768`, exact Rig token fertility, +23% decode speed, strips ~850M dead params on 7B) + **60 KB Static Rig Training-Only N-Gram Cache (`data/rig_ngram_v32k_v5_aligned.bin`)**.
4. **Size-Matched Quantization Law (`q8_0` KV Mandatory):** `Rig-imatrix IQ4_XS` dominates `Q4_K_M` on `0.5B` & `1.5B` (`+37.5%` `verified/s` at identical accuracy on `1.5B`); `Q4_K_M` dominates `IQ4_XS` on `7B` (`118/144` vs `110/144`); `Rig-imatrix IQ3_XS` fits `14B` (`5.3 GB`) inside 8 GB VRAM. Never use `q4_0` KV cache (`0.5B` collapses to `0/144`, `14B` drops `-8` tasks).
5. **Weight-Space Programming (`WSP §7.3 Surgical-MLP64`):** Editing `<0.05%` of weights localized purely on synthetic practice probes rescued `0.5B-v5.2` clarification from `2/16 → 14/16` (`13/16` sealed holdout) without hurting coding (`72/144` dev, `67/144` holdout).
6. **Compiler-Verified Two-Tier Cascading (`CascadedWorker` + `verify_tier1_clarify=True`):** Uses `rigc`'s 0.2 ms deterministic verification as a zero-error router and routes Tier-1 `CLARIFY` claims through resident Tier-2 to guarantee **`0 FP`** on clear tasks.
7. **RigC Co-Evolution Wave 1 & Rig-Native Toolforge:** Landed rich `rigc @ 562dc91` repair diagnostics (`got_type`, `Hint:`, `-17.1%` zero-shot compile errors) and native `.rig` support across `prism v0.10.0`, `glint v0.12.1`, `seek v0.5.3`, `splice v0.2.1`, `recap v0.4.4`, `crux v0.8.0`, and `pack v0.1.1`.

---

## Phase 3 — Experimental Architecture Milestones (`dev_v3` & `RigInfer`, `eval_holdout_v3` Sealed)

- **Wave A — `RigSolver` (`src/rigai/rig_solver.py`):** 2-stage counterexample-first deterministic SSA repair engine (non-blocking sliding-window 8-core executor on Ryzen 7 5800X via `prlimit`, `2,971 cands/s`, `88–91%` Stage-1 rejection, zero overfitting, minimal-diff RLEF/EGCA self-teaching harvester):
  - `Rai2-1.5B-v5.2 IQ4_XS` + `RigSolver`: `96/144 → 109/144 (50ms)` / **`110/144 (76.4%, +9.7 pts, 150ms)`** and **`1.658 → 1.753 ver/s`** (`291 ms` med).
  - `Rai2-7B-v5.2 Q4_K_M` + `RigSolver(50ms)`: `118/144 → 125/144 (86.8%, +4.9 pts, 0 FP)` and **`0.700 → 0.945 ver/s (+35.0%)`** (`645 ms` med, beating Phase 2 `14B` `122/144`).
  - **3-Stage Hybrid Cascade (`1.5B-RLVR → RigSolver(50ms) → 7B-v5.2`):** **`128/144 (88.9%, 0 FP)`** at **`1.387 ver/s (+19.7%)`** (`376 ms` med, `-24.5%` 7B escalations, `24/24` repair, `12/12` GPU kernels).
- **Wave B — `Puny v0 + RigBuild + RigVault + Toolforge` on First Real `RigInfer` Module (`fixtures/riginfer/riginfer_block.rig`, `src/rigai/puny.py`, `src/rigai/rig_build.py`):**
  - 9-function 3-level DAG quantized transformer micro-engine (Q8_0 dequant, FP32 FMA dot, RMSNorm, RoPE, ReLU² gate, Q8 GEMV row/matrix, SPIR-V GPU residual add) with 9 unit oracles + Frontier-owned End-to-End Outer Acceptance Oracle (`max_abs_err = 4.29e-6`) + 5800X `rigc --profile-json` hardware timing oracle (**`0.967 µs/step` = `1.03M steps/s`, `IPC = 2.661`**).
  - Honest **System A vs B vs C** (exact BPE tokens via `llama-tokenize`): Direct delegation (System B) lost (`0.63×–0.74×`); **System C (`Puny v0 + RigBuild + Toolforge`) achieved `1.32×` cold Frontier-token compression (`2,442 → 1,855 tok`), `4.23×` on a 1-leaf Merkle-DAG edit (`577 tok`, `6/9` cache hits), and `31 ms` / `0` tokens on warm rebuild (`9/9` cache hits)**.
- **Wave C+D — `Rig-Wire` 3-Tok/Op Neural IR (`src/rigai/rig_wire.py`) & `rigc` Wave 2 ISA Pareto Study (`src/rigai/wave2_isa.py`):**
  - **100.00% (`2,009/2,009`) lossless bidirectional round-trip** at `353 µs/fn` (`2,833 fns/s`), cutting **`-44.6%`** unmodified `COMPACT-32k` BPE tokens (`-49.1%` with Wave 2) and **`-80.6%` (`3.89 tok/op`) / `-82.0%` (`3.60 tok/op` with Wave 2)** under native wire vocab (`2.04–2.52×` Amdahl-exact `verified Rig SSA ops/sec` speedup).
  - Empirical Wave 2 ISA Pareto frontier strictly selects the **4-op high-ROI core (`elem_ptr` ROI `30.59`, `min/max` `14.18`, `clamp` `8.75`, `abs` `6.55`; `181` real student failures eliminated in ~230 LOC)** while rejecting syntax bloat (`inc/dec` control).

### Phase 3.5 — Track 8 First-Strike Falsification & Build Sprint (`exp205`–`exp210`, `eval_holdout_v3` Sealed)

- **Priority 0 — `§8.1 RigMutant` (`src/rigai/rig_mutant.py`, `exp205`):** Inverted 8-core mutation-score auditor + ~1 ms native scalar/pointer differential equivalent-mutant filter. Audited 38 oracles (`1,164` compiled mutants in `~4.8 s`), immediately catching 4 real Weak Oracle Trap blind spots (OOB over-reads on `make_f32_buf_oracle`, masked `+eps` sign bug on `riginfer_rms_inv_scale`, missing `n=1/-1` guards, and square `8×8` matrix blind spot on `riginfer_q8_gemv_mat` Outer E2E). Post-hardening: **`RigInfer` Unit Oracles `5/9 → 9/9 PASS` (`90.96% → 99.15%` true kill rate, 7/9 at `100%`)**; stratified 20-task `eval_dev_v3` sample `17/20 → 19/20 PASS` (`95.59%`).
- **Priority 1 — `§8.2 RigSketch` (`src/rigai/rig_sketch.py`, `exp206`–`exp207`):** Logit-lattice Single-ELF parameterized sketch collapse with compiled-in stack-slot loop-gas counters, `div/rem` zero guards, and bounds-clamped pointer wrappers (`0 SIGSEGV`). Micro-benchmark: **`0.82 ms` compile + `1.82 ms` sweep for `8,192` 4-hole evals = `4.49M evals/s` (`1,512×` faster than subprocess `RigSolver`)**. Controlled `eval_dev_v3` A/B (`f51bb95`, `quiet`):
  - `Rai2-1.5B-v5.2 + RigSolver + RigSketch`: `109/144 →` **`114/144 (79.2%, +12.5 pts over raw 1.5B)`**, `float_simd 20/20`, `1.730 ver/s`.
  - `Rai2-7B-v5.2 + RigSolver + RigSketch`: `125/144 →` **`126/144 (87.5%, 0 FP)`** (`3` Single-ELF multi-hole rescues: `d3_median3_i64`, `d3_collatz_steps`, `d3_tri_number_inv`).
  - **Resident 8 GB Cascade (`1.5B-RLVR → RigSolver + RigSketch → 7B-v5.2`):** **`132/144 (91.7%, 0 FP — NEW PROJECT RECORD!)`**, `148/160 (92.5%)` all-tasks, **5 strata at 100%** (`float_simd`, `repair_compile`, `repair_semantic`, `gpu_kernel`, `clarify`), `int_bit 22/24`, `mem_ptr 22/24`, `cfg_loop 18/24`, escalations `49 → 33 (-32.7%)`, **`1.334 ver/s`**.
- **Priority 2 — `§8.6a RigTrace` (`src/rigai/rig_trace.py`, `exp208`):** Sub-millisecond (`0.23–0.33 ms`) concrete Rig SSA runtime value-trace capture appended strictly at Attempt-2's tail (`100%` KV prefix reuse). Zero-shot A/B across 32 `eval_dev_v3` scalar misses: **`1/11` vs `0/11` on `7B-v5.2` (`+1` win on `d3_rotr32`, `0` regressions)**, `1/21` vs `1/21` on `1.5B-v5.2`; kept opt-in (`HarnessConfig.enable_rig_trace`) and ready for Nano 3 Stage-2 RLEF trace-conditioned training.
- **Priority 3 — `§8.4 Puny-Pipe` (`src/rigai/puny.py`, `exp209`):** KV-hot tier-batched `C=1` GPU↔CPU DAG pipelining with **2C/6C core pinning** (`taskset -c 0,1,8,9` for `llama-server`, CPUs `2-7,10-15` via `os.sched_setaffinity` for async CPU verify/`RigSolver`/`RigSketch`/`RigMutant`). Overlapped **`738 ms` (`69%` of CPU work)** behind GPU decode at only **`-1.28%` (`<2%`)** decode `tok/s` impact, beating Sequential wall time (`19,593 ms` vs `19,689 ms`) despite `+51.6%` (`+364 ms`) deeper CPU search & `RigMutant` auditing (`RigVault`/`RigSession` strictly OFF).
- **Priority 4 — `§8.5 RigTwin` (`src/rigai/rig_twin.py`, `exp210`):** Zero-human-oracle dual-backend native differential self-oracle & 5800X `--profile-json` speedups:
  - `riginfer_vec_dot_f32_avx2`: **10,000-input fuzz in `0.304 ms`** (`0.78 ms` compile) + **`13.48×` 5800X speedup** (`1.711 → 0.127 µs/call`, **`32.27 GFLOP/s`**, `16.3×` fewer cycles).
  - `riginfer_relu2_gate_f32_avx2`: **10,000-input fuzz in `0.587 ms`** (`0.65 ms` compile) + **`6.67×` 5800X speedup** (`0.688 → 0.103 µs/call`, **`59.56 GFLOP/s`**, `14.5×` fewer cycles).
  - Negative controls catch injected tail bugs in `0.136 ms`; `riginfer_k_residual_add_f32` `cpu_dispatch` verified across 128 arbitrary lengths in `0.417 ms`.

---

## Quickstart & Reproduction

```bash
uv sync
uv run pytest
uv run rigai check-env
uv run rigai demo

# Query live GPU VRAM / host RAM fleet plan & rigvk Vulkan headroom for orchestrators:
uv run rigai capacity --reserve-vram-mib 1200

# Benchmark Phase 2 sealed-holdout accuracy winner (Rai2-7B-v5.2 Q4_K_M) on eval_dev_v3:
uv run python scripts/eval_gguf.py \
  --exp-id demo_7b_v52 --label "Rai2-7B-v5.2 Q4_K_M" --hypothesis "Verify 7B-v5.2" \
  --suite dev_v3 --model-path checkpoints/rai2_7b_v52/gguf/rai2-7b-v52-v32k-q4_k_m.gguf \
  --prompt-version v3_compact --ctx 4096 --ctk q8_0 --ctv q8_0 \
  --spec-type ngram-simple,ngram-cache \
  --lookup-cache-static data/rig_ngram_v32k_v5_aligned.bin --draft-max 16

# Benchmark Phase 2 resident 8 GB cascade (1.5B-v5.2-RLVR IQ4_XS -> 7B-v5.2 Q4_K_M):
uv run python scripts/eval_cascade.py \
  --exp-id demo_cascade_v52 --label "1.5B-v5.2-RLVR -> 7B-v5.2" --hypothesis "Verify 8GB cascade" \
  --suite dev_v3 \
  --fast-model checkpoints/rai2_1.5b_v52_rlvr/gguf/rai2-1.5b-v52-rlvr-v32k-iq4_xs.gguf \
  --strong-model checkpoints/rai2_7b_v52/gguf/rai2-7b-v52-v32k-q4_k_m.gguf \
  --fast-prompt v3_compact --strong-prompt v3_compact \
  --spec-type ngram-simple,ngram-cache \
  --lookup-cache-static data/rig_ngram_v32k_v5_aligned.bin --draft-max 16 \
  --fast-ctx 3072 --strong-ctx 3072 --kv-type q8_0 \
  --fast-port 18081 --strong-port 18082
```
