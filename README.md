<img src="assets/icon.svg" width="64" height="64" alt="">

# RigAI — Rai Nano 1

**Rai Nano 1** is a specialized local [Rig](https://github.com/Vaspyyy/rigc) typed-SSA worker family engineered to maximize independently verified Rig work orders per second on consumer workstation hardware (**AMD Ryzen 7 5800X + NVIDIA RTX 3070 8 GB GA104**). An orchestrating LLM supplies a bounded work order (`WorkOrder`), function interface, and acceptance spec; the local harness patches strictly inside the target function body, compiles with `rigc --stack-guard` (~0.14–0.98 ms), executes an independent sandboxed native ELF / SPIR-V oracle, and returns verified evidence—or escalates/clarifies.

[Co-design & evaluation plan](docs/DESIGN.md) · [Experimental research log](docs/RESEARCH.md) · [Experiment ledger](docs/LEDGER.md) · [Colab workflow](docs/COLAB.md) · [Rig compiler](https://github.com/Vaspyyy/rigc)

---

## Measured RTX 3070 8 GB Pareto Frontier

All metrics include live KDE desktop VRAM, preprocessing, `rigc --stack-guard` compilation, native sandboxed execution, failed attempts, and repairs under `pulse load == quiet`.

### Sealed Holdout (`eval_holdout_v2`: 16 unseen tasks — 10 impl incl. 2 SPIR-V GPU `kernel fn`s, 4 repair, 2 clarify)

| Tier / Model | Weight Size | VRAM *(incl. desktop)* | Holdout Code | Unseen `impl` | GPU `kernel fn` | `clarify` (FP) | Decode tok/s | Med Latency | **Verified/s** | Speedup vs 7B |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Unmodified `Qwen2.5-Coder-7B` Q4_K_M (`v2`) | 4.7 GB | 6,310 MiB | 4/14 (29%) | 0/10 | 0/2 | 2/2 (0) | 61.1 | 4,497 ms | **0.055** | 1.0× |
| Unmodified `Qwen2.5-Coder-1.5B` Q4_K_M (`v2`) | 941 MB | 2,943 MiB | 3/14 (21%) | 0/10 | 0/2 | 2/2 (0) | 186.9 | 1,728 ms | **0.125** | 2.3× |
| **Ultra-Fast:** `WSP §7.3 Surgical-MLP64 0.5B-v32k` *(0.0116% wts edited)* | **267 MB** | **2,175 MiB** | 3/14 (21%) | 1/10 | 0/2 | **2/2 (0)** | **1,177.7** | **271 ms** | **0.627** | **11.5×** |
| **Holdout Speed Champ:** `WSP-1.5B-v32k Rig-imatrix IQ4_XS` | **707 MB** | **2,756 MiB** | 6/14 (43%) | 2/10 | **1/2** | **2/2 (0)** | **718.5** | **335 ms** | **0.947** | **17.3×** |
| **Balanced Single:** `Rai-Nano-3B RLVR Dr. GRPO Q4_K_M` | 1.7 GB | 3,695 MiB | **8/14 (57%)** | 4/10 | **1/2** | 1/2 (0) | **534.8** | **479 ms** | **0.878** | **16.1×** |
| **Cascade Default:** `WSP-0.5B-MLP64 → rigc → Rai-3B-RLVR` | 1.95 GB | 4,152 MiB | **8/14 (57%)** | 4/10 | **1/2** | **2/2 (0)** | **563.3** | 554 ms | **0.773** | **14.1×** |
| **GPU Kernel / Impl Champ:** `Rai-7B-Compact Q4_K_M (prompt-v2)` | 3.9 GB | 5,934 MiB | **8/14 (57%)** | **5/10** | **2/2 (100%)** | **2/2 (0)** | 284.6 | 862 ms | **0.402** | **7.3×** |

*(On `eval_dev_v2` [24 tasks, 3× repeatability]: `Clean-Cascade 0.5B-WSP → 3B-RLVR` reaches **`1.084 ± 0.007 verified/s`** [19.0× over unmod 7B, `12/20`, `4/4` clarify `0 FP`, `798 tok/s`], `WSP-1.5B-IQ4XS` reaches **`0.845 ± 0.009 verified/s`** [`8/20`, `737 tok/s`], and `Clean-Cascade 3B-RLVR → 7B-IQ4XS (v2)` reaches **`14/20` [70%], `5/6` repair, `4/4` clarify `0 FP`** in `7,556 MiB` VRAM.)*

### Key Winning Techniques
1. **Verified Synthetic Rig Corpus v4** (`6,940` 100%-`rigc`-verified examples) + **BF16-LoRA `r=32`** (preserves pretrained reasoning & clarification unlike full-weight SFT).
2. **`COMPACT-32k` Exact BPE-Closure Vocabulary Pruning** (`151,665 → 32,768`, exact 72/72 Rig fertility, +23% raw decode tok/s, strips ~850M dead params on 7B).
3. **144 KB Zero-VRAM Static Rig Training-Only N-Gram Cache (`ngram-simple,ngram-cache`, `n=4, m=16`)** — 3.6–5.4× decode speedup across all sizes, 1.9× faster than a 0.5B neural GPU draft on 7B.
4. **Weight-Space Programming (`scripts/wsp_probe_and_edit.py`):** §7.3 editing **only 0.0116% of weights** (64 selective `L23.mlp.down_proj` columns localized purely on synthetic practice probes) restored `0/4 → 4/4` clarify on dev & `2/2 (0 FP)` on sealed holdout; §7.1 causal module grafting beat naive Model Soup with zero regressions.
5. **Rig-Domain `llama-imatrix` `IQ4_XS`** (+29.1% `verified/s` on `1.5B` with lossless accuracy) + **On-Policy Dr. GRPO RLVR** (+35% `verified/s` and `8/20 → 10/20` on `3B`).
6. **Compiler-Verified Two-Tier Cascading (`CascadedWorker`):** uses `rigc`'s 0.2 ms deterministic verification as a zero-error router between two models resident simultaneously under 8 GB VRAM.

---

## Quickstart & Reproduction

```bash
uv sync
uv run pytest
uv run rigai check-env
uv run rigai demo

# Query live GPU VRAM / host RAM fleet plan & rigvk Vulkan headroom for orchestrators:
uv run rigai capacity --reserve-vram-mib 1500

# Benchmark a single COMPACT-32k GGUF with static Rig n-gram cache on eval_dev_v2:
uv run python scripts/eval_gguf.py \
  --exp-id demo_3b --label "Rai-Nano-3B RLVR" --hypothesis "Verify local 3B RLVR" \
  --suite dev --model-path checkpoints/colab_gguf/rai-3b-rlvr-drgrpo-v32k-q4_k_m.gguf \
  --prompt-version nano --ctx 4096 --spec-type ngram-simple,ngram-cache \
  --lookup-cache-static data/rig_ngram_v32k.bin --draft-max 16

# Benchmark a compiler-verified 2-tier cascade resident simultaneously under 8 GB VRAM:
uv run python scripts/eval_cascade.py \
  --exp-id demo_cascade --label "0.5B-WSP -> 3B-RLVR" --hypothesis "Verify 2-tier cascade" \
  --suite dev \
  --fast-model checkpoints/wsp_0.5b_surgical_mlp64/gguf/wsp-0.5b-mlp64-v32k-q4_k_m.gguf \
  --strong-model checkpoints/colab_gguf/rai-3b-rlvr-drgrpo-v32k-q4_k_m.gguf \
  --fast-prompt nano --strong-prompt nano --fast-port 18081 --strong-port 18082
```
