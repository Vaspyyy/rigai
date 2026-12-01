<img src="assets/icon.svg" width="64" height="64" alt="">

# RigAI — Rai Nano 2

**Rai Nano 2** is a specialized local [Rig](https://github.com/Vaspyyy/rigc) typed-SSA worker family engineered to maximize independently verified Rig work orders per second on consumer workstation hardware (**AMD Ryzen 7 5800X + NVIDIA RTX 3070 8 GB GA104**). An orchestrating LLM supplies a bounded work order (`WorkOrder`), function interface, and acceptance spec; the local harness patches strictly inside the target function body, compiles with `rigc --stack-guard` (~0.14–0.98 ms), executes an independent sandboxed native ELF / SPIR-V oracle, and returns verified evidence—or escalates/clarifies.

[Co-design & evaluation plan](docs/DESIGN.md) · [Experimental research log](docs/RESEARCH.md) · [Experiment ledger](docs/LEDGER.md) · [Colab workflow](docs/COLAB.md) · [Rig compiler](https://github.com/Vaspyyy/rigc)

---

## Measured RTX 3070 8 GB Pareto Frontier (Phase 2 Sealed)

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
7. **RigC Co-Evolution Wave 1 & Rig-Native Toolforge:** Landed rich `rigc @ 562dc91` repair diagnostics (`got_type`, `Hint:`, `-17.1%` zero-shot compile errors) and native `.rig` support across `prism v0.10.0`, `glint v0.12.1`, `seek v0.5.3`, `splice v0.2.1`, `recap v0.4.4`, `crux v0.8.0`, and `pack v0.1.1` for Phase 3 (`RigSolver`, `Puny v0 + RigBuild`, `RigInfer`, `Rig-Wire`).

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
