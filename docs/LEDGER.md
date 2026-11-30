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
