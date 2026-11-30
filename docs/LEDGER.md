# RigAI Experiment Ledger

Persistent record of every experiment, hypothesis, hardware state, measurement, verdict, and follow-up lead.
Primary objective: **`verified_code_orders_per_sec`** (correctness is prerequisite; all retries, compile, and oracle wall-clock time counted).

| Exp | Suite | Model / Variant | VRAM | Pass@1 | Pass@B | Clarify (FP) | **Verified/s** | Decode tok/s | Med TTFT | Med Task | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `exp001_1` | `milestone1` | `qwen2.5-coder-1.5b-q4km[grammar=none]` | 3297 MiB, 8192 MiB | 0/10 | 0/10 | 2/2 (1) | **0.000** | 180.1 | 36.7 ms | 1841 ms | **baseline** |
| `exp001_2` | `milestone1` | `qwen2.5-coder-1.5b-q4km[grammar=body-or-clarify]` | 3297 MiB, 8192 MiB | 0/10 | 0/10 | 2/2 (1) | **0.000** | 175.6 | 35.9 ms | 1761 ms | **reject** |
| `exp001_3` | `milestone1` | `qwen2.5-coder-3b-q4km[grammar=none]` | 4321 MiB, 8192 MiB | 1/10 | 1/10 | 1/2 (0) | **0.044** | 108.9 | 63.6 ms | 1830 ms | **baseline** |
| `exp001_4` | `milestone1` | `qwen2.5-coder-3b-q4km[grammar=body-or-clarify]` | 4321 MiB, 8192 MiB | 0/10 | 0/10 | 2/2 (1) | **0.000** | 97.6 | 66.2 ms | 5498 ms | **reject** |
| `exp002_qwen25_1.5b_v1` | `dev` | `Qwen2.5-Coder-1.5B Q4_K_M (v1)` | 2962 MiB, 8192 MiB | 1/20 | 1/20 | 4/4 (3) | **0.037** | 182.0 | 35.0 ms | 1100 ms | **baseline** |
| `exp003a_qwen25_1.5b_v2` | `dev` | `Qwen2.5-Coder-1.5B Q4_K_M (v2)` | 3003 MiB, 8192 MiB | 1/20 | 1/20 | 4/4 (0) | **0.028** | 173.6 | 35.0 ms | 1501 ms | **measured** |
| `exp003b_qwen25_0.5b_v2` | `dev` | `Qwen2.5-Coder-0.5B Q4_K_M (v2)` | 2387 MiB, 8192 MiB | 0/20 | 0/20 | 4/4 (20) | **0.000** | 169.0 | 27.8 ms | 247 ms | **baseline** |
| `exp003c_qwen25_3b_v2` | `dev` | `Qwen2.5-Coder-3B Q4_K_M (v2)` | 3944 MiB, 8192 MiB | 3/20 | 3/20 | 0/4 (0) | **0.051** | 109.8 | 63.4 ms | 2621 ms | **baseline** |
| `exp003d_qwen25_7b_v2` | `dev` | `Qwen2.5-Coder-7B Q4_K_M (v2, q8_0 KV)` | 6281 MiB, 8192 MiB | 6/20 | 6/20 | 4/4 (0) | **0.057** | 56.0 | 131.9 ms | 3977 ms | **baseline** |
| `exp004_rai_nano_1.5b_sft_v1` | `dev` | `Rai-Nano-1.5B SFT-v1 Q4_K_M (nano)` | 3192 MiB, 8192 MiB | 6/20 | 7/20 | 4/4 (1) | **0.230** | 159.7 | 38.9 ms | 955 ms | **measured** |
| `exp004b_rai_nano_1.5b_sft_v1_k4` | `dev` | `Rai-Nano-1.5B SFT-v1 Q4_K_M (nano, K=4 parallel)` | 3306 MiB, 8192 MiB | 7/20 | 8/20 | 4/4 (1) | **0.164** | 425.1 | 131.2 ms | 1423 ms | **measured** |
| `exp005a_rai_0.5b_muon_v3` | `dev` | `Rai-Nano-0.5B Full-Muon v3 Q4_K_M (nano)` | 2554 MiB, 8192 MiB | 1/20 | 1/20 | 0/4 (0) | **0.045** | 270.3 | 17.8 ms | 927 ms | **measured** |
| `exp004c_rai_nano_1.5b_sft_v1_v32k` | `dev` | `Rai-Nano-1.5B SFT-v1 COMPACT-32k Q4_K_M (nano)` | 3302 MiB, 8192 MiB | 5/20 | 7/20 | 4/4 (1) | **0.262** | 196.5 | 34.9 ms | 1162 ms | **measured** |
| `exp005b_rai_1.5b_muon_v3` | `dev` | `Rai-Nano-1.5B Full-Muon v3 Q4_K_M (nano)` | 3166 MiB, 8192 MiB | 5/20 | 5/20 | 0/4 (0) | **0.138** | 170.9 | 35.0 ms | 1286 ms | **measured** |
| `exp004d_rai_1.5b_v32k_repairfix` | `dev` | `Rai-Nano-1.5B SFT-v1 COMPACT-32k + repair-ctx-fix Q4_K_M` | 3032 MiB, 8192 MiB | 5/20 | 7/20 | 4/4 (1) | **0.263** | 199.1 | 43.3 ms | 1225 ms | **measured** |
| `exp005c_rai_1.5b_adamw_v3` | `dev` | `Rai-Nano-1.5B Full-AdamW v3 Q4_K_M (nano)` | 3234 MiB, 8192 MiB | 3/20 | 3/20 | 0/4 (0) | **0.089** | 176.3 | 45.4 ms | 1401 ms | **measured** |

## Detailed Notes

### `exp001_1` — qwen2.5-coder-1.5b-q4km[grammar=none] (`milestone1`, `baseline`)
- **Timestamp:** `2026-11-30T22:29:36Z` | **Commit:** `0c82aca` | **rigc:** `f51bb95` | **Load:** `quiet (1.4/16 cores, 36-40W GPU)`
- **Hypothesis:** Unmodified small coding baseline on RTX 3070 (with vs without context-free Rig GBNF).
- **Config:** `{"quant": "Q4_K_M", "ctx": 4096, "fa": true, "cache_reuse": 64, "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/milestone1_baseline/qwen2.5-coder-1.5b-q4km__grammar_none.json`
- **Analysis:** Unmodified model cannot write Rig SSA reliably (0-10% pass); >99% of latency is GPU decode.
- **Next lead:** Test richer Rig language cheat-sheet prompt + larger/newer baselines, then SFT + RLVR on verified synthetic Rig corpus.

### `exp001_2` — qwen2.5-coder-1.5b-q4km[grammar=body-or-clarify] (`milestone1`, `reject`)
- **Timestamp:** `2026-11-30T22:29:36Z` | **Commit:** `0c82aca` | **rigc:** `f51bb95` | **Load:** `quiet (1.4/16 cores, 36-40W GPU)`
- **Hypothesis:** Unmodified small coding baseline on RTX 3070 (with vs without context-free Rig GBNF).
- **Config:** `{"quant": "Q4_K_M", "ctx": 4096, "fa": true, "cache_reuse": 64, "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/milestone1_baseline/qwen2.5-coder-1.5b-q4km__grammar_body-or-clarify.json`
- **Analysis:** Context-free GBNF eliminated 100% of syntax errors but shifted failures to semantic SSA errors (redefined_value, type_mismatch, undef_value) and dead trailing blocks.
- **Next lead:** Test richer Rig language cheat-sheet prompt + larger/newer baselines, then SFT + RLVR on verified synthetic Rig corpus.

### `exp001_3` — qwen2.5-coder-3b-q4km[grammar=none] (`milestone1`, `baseline`)
- **Timestamp:** `2026-11-30T22:29:36Z` | **Commit:** `0c82aca` | **rigc:** `f51bb95` | **Load:** `quiet (1.4/16 cores, 36-40W GPU)`
- **Hypothesis:** Unmodified small coding baseline on RTX 3070 (with vs without context-free Rig GBNF).
- **Config:** `{"quant": "Q4_K_M", "ctx": 4096, "fa": true, "cache_reuse": 64, "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/milestone1_baseline/qwen2.5-coder-3b-q4km__grammar_none.json`
- **Analysis:** Unmodified model cannot write Rig SSA reliably (0-10% pass); >99% of latency is GPU decode.
- **Next lead:** Test richer Rig language cheat-sheet prompt + larger/newer baselines, then SFT + RLVR on verified synthetic Rig corpus.

### `exp001_4` — qwen2.5-coder-3b-q4km[grammar=body-or-clarify] (`milestone1`, `reject`)
- **Timestamp:** `2026-11-30T22:29:36Z` | **Commit:** `0c82aca` | **rigc:** `f51bb95` | **Load:** `quiet (1.4/16 cores, 36-40W GPU)`
- **Hypothesis:** Unmodified small coding baseline on RTX 3070 (with vs without context-free Rig GBNF).
- **Config:** `{"quant": "Q4_K_M", "ctx": 4096, "fa": true, "cache_reuse": 64, "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/milestone1_baseline/qwen2.5-coder-3b-q4km__grammar_body-or-clarify.json`
- **Analysis:** Context-free GBNF eliminated 100% of syntax errors but shifted failures to semantic SSA errors (redefined_value, type_mismatch, undef_value) and dead trailing blocks.
- **Next lead:** Test richer Rig language cheat-sheet prompt + larger/newer baselines, then SFT + RLVR on verified synthetic Rig corpus.

### `exp002_qwen25_1.5b_v1` — Qwen2.5-Coder-1.5B Q4_K_M (v1) (`dev`, `baseline`)
- **Timestamp:** `2026-11-30T22:54:14Z` | **Commit:** `7dede57` | **rigc:** `f51bb95` | **Load:** `busy: cpu at 9.0 of 16 cores, most from t3code agents ×3 (4.0 cores)`
- **Hypothesis:** Unmodified 1.5B baseline on 24-task eval_dev_v2 with v1 prompt.
- **Config:** `{"hf": "Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF:Q4_K_M", "model_path": null, "draft_model": null, "spec_type": "none", "ctx": 4096, "kv": "f16/f16", "prompt": "v1", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp002_qwen25_1.5b_v1.json`
- **Analysis:** compile_errs=24, oracle_errs=7, scope_errs=1, runtime_errs=0.
- **Next lead:** 

### `exp003a_qwen25_1.5b_v2` — Qwen2.5-Coder-1.5B Q4_K_M (v2) (`dev`, `measured`)
- **Timestamp:** `2026-11-30T22:54:52Z` | **Commit:** `7dede57` | **rigc:** `f51bb95` | **Load:** `busy: gpu draws 128 of 240 W, most from t3code ×12 (48%)`
- **Hypothesis:** High-density Rig reference cheat sheet (prompt v2, zero eval leakage) raises unmodified 1.5B pass rate.
- **Config:** `{"hf": "Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF:Q4_K_M", "model_path": null, "draft_model": null, "spec_type": "none", "ctx": 4096, "kv": "f16/f16", "prompt": "v2", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp003a_qwen25_1.5b_v2.json`
- **Analysis:** compile_errs=23, oracle_errs=10, scope_errs=5, runtime_errs=0.
- **Next lead:** 

### `exp003b_qwen25_0.5b_v2` — Qwen2.5-Coder-0.5B Q4_K_M (v2) (`dev`, `baseline`)
- **Timestamp:** `2026-11-30T22:55:13Z` | **Commit:** `7dede57` | **rigc:** `f51bb95` | **Load:** `busy: gpu draws 139 of 240 W, most from kwin_wayland (62%)`
- **Hypothesis:** Establish ultra-fast 0.5B speed & accuracy baseline on eval_dev_v2.
- **Config:** `{"hf": "Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF:Q4_K_M", "model_path": null, "draft_model": null, "spec_type": "none", "ctx": 4096, "kv": "f16/f16", "prompt": "v2", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp003b_qwen25_0.5b_v2.json`
- **Analysis:** compile_errs=0, oracle_errs=0, scope_errs=0, runtime_errs=0.
- **Next lead:** 

### `exp003c_qwen25_3b_v2` — Qwen2.5-Coder-3B Q4_K_M (v2) (`dev`, `baseline`)
- **Timestamp:** `2026-11-30T22:56:59Z` | **Commit:** `7dede57` | **rigc:** `f51bb95` | **Load:** `busy: cpu at 14.8 of 16 cores, most from t3code agents ×3 (5.3 cores)`
- **Hypothesis:** Establish unmodified 3B baseline on eval_dev_v2 with Rig reference prompt v2.
- **Config:** `{"hf": "Qwen/Qwen2.5-Coder-3B-Instruct-GGUF:Q4_K_M", "model_path": null, "draft_model": null, "spec_type": "none", "ctx": 4096, "kv": "f16/f16", "prompt": "v2", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp003c_qwen25_3b_v2.json`
- **Analysis:** compile_errs=28, oracle_errs=8, scope_errs=2, runtime_errs=0.
- **Next lead:** 

### `exp003d_qwen25_7b_v2` — Qwen2.5-Coder-7B Q4_K_M (v2, q8_0 KV) (`dev`, `baseline`)
- **Timestamp:** `2026-11-30T22:59:36Z` | **Commit:** `7dede57` | **rigc:** `f51bb95` | **Load:** `busy: gpu draws 157 of 240 W, most from kwin_wayland (48%)`
- **Hypothesis:** Upper-bound unmodified 7B baseline fitting in 8 GB RTX 3070 with q8_0 KV cache.
- **Config:** `{"hf": "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF:Q4_K_M", "model_path": null, "draft_model": null, "spec_type": "none", "ctx": 3072, "kv": "q8_0/q8_0", "prompt": "v2", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp003d_qwen25_7b_v2.json`
- **Analysis:** compile_errs=25, oracle_errs=3, scope_errs=0, runtime_errs=0.
- **Next lead:** 

### `exp004_rai_nano_1.5b_sft_v1` — Rai-Nano-1.5B SFT-v1 Q4_K_M (nano) (`dev`, `measured`)
- **Timestamp:** `2026-11-30T23:26:12Z` | **Commit:** `6529e16` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 2.2 of 16 cores, gpu draws 45 of 240 W, no game, no memory pressure`
- **Hypothesis:** QLoRA SFT (r=32, 300 steps, assistant-only logits_to_keep) on 2,600 compiler-verified Rig examples using compact nano prompt lifts 1.5B pass rate & verified/s dramatically over unmodified 1.5B (1/20) and 7B (6/20).
- **Config:** `{"hf": null, "model_path": "checkpoints/rai_nano_1.5b_sft_v1/gguf/rai-nano-1.5b-sft-v1-q4_k_m.gguf", "draft_model": null, "spec_type": "none", "ctx": 4096, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp004_rai_nano_1.5b_sft_v1.json`
- **Analysis:** compile_errs=19, oracle_errs=5, scope_errs=1, runtime_errs=0.
- **Next lead:** 

### `exp004b_rai_nano_1.5b_sft_v1_k4` — Rai-Nano-1.5B SFT-v1 Q4_K_M (nano, K=4 parallel) (`dev`, `measured`)
- **Timestamp:** `2026-11-30T23:30:02Z` | **Commit:** `6529e16` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.0 of 16 cores, gpu draws 62 of 240 W, no game, no memory pressure`
- **Hypothesis:** RESEARCH.md §3.6 ParallelRigVerifiedWorker (K=4 continuous-batched candidates filtered by 0.2ms rigc) eliminates stochastic SSA/syntax failures and increases both pass rate and verified/s.
- **Config:** `{"hf": null, "model_path": "checkpoints/rai_nano_1.5b_sft_v1/gguf/rai-nano-1.5b-sft-v1-q4_k_m.gguf", "draft_model": null, "spec_type": "none", "ctx": 8192, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp004b_rai_nano_1.5b_sft_v1_k4.json`
- **Analysis:** compile_errs=17, oracle_errs=6, scope_errs=0, runtime_errs=0.
- **Next lead:** 

### `exp005a_rai_0.5b_muon_v3` — Rai-Nano-0.5B Full-Muon v3 Q4_K_M (nano) (`dev`, `measured`)
- **Timestamp:** `2026-11-30T23:30:28Z` | **Commit:** `6529e16` | **rigc:** `f51bb95` | **Load:** `busy: gpu draws 143 of 240 W, most from t3code ×12 (49%)`
- **Hypothesis:** Full-weight BF16 Muon SFT on 4,870 diverse verified examples transforms 0.5B from 0/20 unmodified into a viable ultra-fast local worker and Rig draft model.
- **Config:** `{"hf": null, "model_path": "checkpoints/colab_gguf/rai-0.5b-muon-v3-q4_k_m.gguf", "draft_model": null, "spec_type": "none", "ctx": 4096, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp005a_rai_0.5b_muon_v3.json`
- **Analysis:** compile_errs=25, oracle_errs=16, scope_errs=1, runtime_errs=0.
- **Next lead:** 

### `exp004c_rai_nano_1.5b_sft_v1_v32k` — Rai-Nano-1.5B SFT-v1 COMPACT-32k Q4_K_M (nano) (`dev`, `measured`)
- **Timestamp:** `2026-11-30T23:34:49Z` | **Commit:** `6529e16` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 2.6 of 16 cores, gpu draws 42 of 240 W, no game, no memory pressure`
- **Hypothesis:** RESEARCH.md §1.7 COMPACT exact BPE-closure dead-vocab pruning (151,936 -> 32,768) slashes lm_head/embed VRAM and latency with zero accuracy regression on eval_dev_v2.
- **Config:** `{"hf": null, "model_path": "checkpoints/rai_nano_1.5b_sft_v1_v32k/gguf/rai-nano-1.5b-sft-v1-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "none", "ctx": 4096, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp004c_rai_nano_1.5b_sft_v1_v32k.json`
- **Analysis:** compile_errs=15, oracle_errs=7, scope_errs=4, runtime_errs=0.
- **Next lead:** 

### `exp005b_rai_1.5b_muon_v3` — Rai-Nano-1.5B Full-Muon v3 Q4_K_M (nano) (`dev`, `measured`)
- **Timestamp:** `2026-11-30T23:35:32Z` | **Commit:** `6529e16` | **rigc:** `f51bb95` | **Load:** `busy: gpu draws 137 of 240 W, most from t3code ×12 (63%)`
- **Hypothesis:** Full-weight BF16 Muon on 4,870 diverse verified Rig examples vs local QLoRA SFT-v1 (exp004).
- **Config:** `{"hf": null, "model_path": "checkpoints/colab_gguf/rai-1.5b-muon-v3-q4_k_m.gguf", "draft_model": null, "spec_type": "none", "ctx": 4096, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp005b_rai_1.5b_muon_v3.json`
- **Analysis:** compile_errs=19, oracle_errs=14, scope_errs=0, runtime_errs=0.
- **Next lead:** 

### `exp004d_rai_1.5b_v32k_repairfix` — Rai-Nano-1.5B SFT-v1 COMPACT-32k + repair-ctx-fix Q4_K_M (`dev`, `measured`)
- **Timestamp:** `2026-11-30T23:36:43Z` | **Commit:** `6529e16` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.3 of 16 cores, gpu draws 36 of 240 W, no game, no memory pressure`
- **Hypothesis:** Passing attempt-1's actual failing candidate body (instead of the original stub) into attempt-2 repair context raises pass@2 and verified/s cleanly.
- **Config:** `{"hf": null, "model_path": "checkpoints/rai_nano_1.5b_sft_v1_v32k/gguf/rai-nano-1.5b-sft-v1-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "none", "ctx": 4096, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp004d_rai_1.5b_v32k_repairfix.json`
- **Analysis:** compile_errs=16, oracle_errs=7, scope_errs=3, runtime_errs=0.
- **Next lead:** 

### `exp005c_rai_1.5b_adamw_v3` — Rai-Nano-1.5B Full-AdamW v3 Q4_K_M (nano) (`dev`, `measured`)
- **Timestamp:** `2026-11-30T23:38:08Z` | **Commit:** `6529e16` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 3.4 of 16 cores, gpu draws 37 of 240 W, no game, no memory pressure`
- **Hypothesis:** Matched-budget A/B: Full-weight BF16 AdamW (lr=4e-5) vs Full-weight BF16 Muon (lr=1e-4, exp005b) on v3_diverse (4,870 examples).
- **Config:** `{"hf": null, "model_path": "checkpoints/colab_gguf/rai-1.5b-adamw-v3-q4_k_m.gguf", "draft_model": null, "spec_type": "none", "ctx": 4096, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp005c_rai_1.5b_adamw_v3.json`
- **Analysis:** compile_errs=24, oracle_errs=13, scope_errs=1, runtime_errs=0.
- **Next lead:** 
