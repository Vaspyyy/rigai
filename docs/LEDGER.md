# RigAI Experiment Ledger

Persistent record of every experiment, hypothesis, hardware state, measurement, verdict, and follow-up lead.
Primary objective: **`verified_code_orders_per_sec`** (correctness is prerequisite; all retries, compile, and oracle wall-clock time counted).

| Exp | Suite | Model / Variant | VRAM | Pass@1 | Pass@B | Clarify (FP) | **Verified/s** | Decode tok/s | Med TTFT | Med Task | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `exp001_1` | `milestone1` | `qwen2.5-coder-1.5b-q4km[grammar=none]` | 3297 MiB, 8192 MiB | 0/10 | 0/10 | 2/2 (1) | **0.000** | 180.1 | 36.7 ms | 1841 ms | **baseline** |
| `exp001_2` | `milestone1` | `qwen2.5-coder-1.5b-q4km[grammar=body-or-clarify]` | 3297 MiB, 8192 MiB | 0/10 | 0/10 | 2/2 (1) | **0.000** | 175.6 | 35.9 ms | 1761 ms | **reject** |
| `exp001_3` | `milestone1` | `qwen2.5-coder-3b-q4km[grammar=none]` | 4321 MiB, 8192 MiB | 1/10 | 1/10 | 1/2 (0) | **0.044** | 108.9 | 63.6 ms | 1830 ms | **baseline** |
| `exp001_4` | `milestone1` | `qwen2.5-coder-3b-q4km[grammar=body-or-clarify]` | 4321 MiB, 8192 MiB | 0/10 | 0/10 | 2/2 (1) | **0.000** | 97.6 | 66.2 ms | 5498 ms | **reject** |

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
