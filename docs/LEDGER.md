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
| `exp006a_rai_1.5b_v32k_adaptive_k4` | `dev` | `Rai-Nano-1.5B COMPACT-32k Adaptive-K4 Q4_K_M` | 3143 MiB, 8192 MiB | 5/20 | 8/20 | 4/4 (1) | **0.230** | 325.8 | 47.4 ms | 1409 ms | **measured** |
| `exp006b_rai_1.5b_v32k_ngram_simple` | `dev` | `Rai-Nano-1.5B COMPACT-32k + ngram-simple Q4_K_M` | 3029 MiB, 8192 MiB | 5/20 | 7/20 | 4/4 (1) | **0.423** | 424.0 | 38.7 ms | 502 ms | **measured** |
| `exp006c_rai_1.5b_v32k_ngram_mapk` | `dev` | `Rai-Nano-1.5B COMPACT-32k + ngram-map-k Q4_K_M` | 3051 MiB, 8192 MiB | 5/20 | 7/20 | 4/4 (1) | **0.270** | 206.3 | 42.8 ms | 1172 ms | **measured** |
| `exp006e_rai_1.5b_v32k_ngram_mod` | `dev` | `Rai-Nano-1.5B COMPACT-32k + ngram-mod Q4_K_M` | 3059 MiB, 8192 MiB | 5/20 | 7/20 | 4/4 (1) | **0.394** | 402.4 | 42.4 ms | 562 ms | **measured** |
| `exp006d_rai_1.5b_v16k` | `dev` | `Rai-Nano-1.5B SFT-v1 COMPACT-16k Q4_K_M` | 3092 MiB, 8192 MiB | 5/20 | 7/20 | 4/4 (1) | **0.258** | 196.7 | 45.1 ms | 1254 ms | **measured** |
| `exp007a_rai_0.5b_lora_v4_v32k` | `dev` | `Rai-Nano-0.5B LoRA-v4 COMPACT-32k + ngram-simple Q4_K_M` | 2477 MiB, 8192 MiB | 4/20 | 4/20 | 0/4 (0) | **0.425** | 965.3 | 22.6 ms | 394 ms | **measured** |
| `exp007b_spec_0.5b_to_1.5b_gpu` | `dev` | `Rai-Nano-1.5B-v32k + 0.5B-v32k GPU draft (draft-simple)` | 3418 MiB, 8192 MiB | 5/20 | 7/20 | 4/4 (1) | **0.263** | 203.4 | 48.0 ms | 1067 ms | **measured** |
| `exp007c_spec_0.5b_to_1.5b_cpu_duo` | `dev` | `Rai-Nano-1.5B-v32k + 0.5B-v32k CPU DuoDecoding (-ngld 0)` | 3010 MiB, 8192 MiB | 5/20 | 7/20 | 4/4 (1) | **0.073** | 57.1 | 122.2 ms | 3635 ms | **measured** |
| `exp007d_rai_1.5b_v32k_ngram_m24` | `dev` | `Rai-Nano-1.5B COMPACT-32k + ngram-simple (m=24)` | 3074 MiB, 8192 MiB | 5/20 | 7/20 | 4/4 (1) | **0.404** | 442.0 | 42.5 ms | 536 ms | **measured** |
| `exp008a_rai_1.5b_lora_v4_q4km` | `dev` | `Rai-Nano-1.5B LoRA-v4 COMPACT-32k Q4_K_M + ngram-simple` | 3080 MiB, 8192 MiB | 7/20 | 7/20 | 4/4 (1) | **0.495** | 476.5 | 42.5 ms | 471 ms | **measured** |
| `exp008b_rai_1.5b_lora_v4_ngram_cache` | `dev` | `Rai-Nano-1.5B LoRA-v4 COMPACT-32k Q4_K_M + ngram-simple,ngram-cache` | 3087 MiB, 8192 MiB | 7/20 | 7/20 | 4/4 (1) | **0.671** | 633.8 | 43.6 ms | 367 ms | **measured** |
| `exp008c_rai_1.5b_lora_v4_q3km` | `dev` | `Rai-Nano-1.5B LoRA-v4 COMPACT-32k Q3_K_M + ngram-simple` | 2894 MiB, 8192 MiB | 7/20 | 7/20 | 4/4 (1) | **0.572** | 478.1 | 50.6 ms | 450 ms | **measured** |
| `exp008d_rai_1.5b_lora_v4_q2k` | `dev` | `Rai-Nano-1.5B LoRA-v4 COMPACT-32k Q2_K + ngram-simple` | 2805 MiB, 8192 MiB | 0/20 | 1/20 | 4/4 (1) | **0.075** | 481.2 | 60.2 ms | 574 ms | **measured** |
| `exp008e_rai_1.5b_v4_q3km_ngram_cache` | `dev` | `Rai-Nano-1.5B LoRA-v4 COMPACT-32k Q3_K_M + ngram-simple,ngram-cache` | 2996 MiB, 8192 MiB | 6/20 | 6/20 | 4/4 (1) | **0.515** | 637.8 | 51.9 ms | 377 ms | **measured** |
| `exp008f_rai_1.5b_v4_q3km_adaptive_k4_cache` | `dev` | `Rai-Nano-1.5B LoRA-v4 COMPACT-32k Q3_K_M + Adaptive-K4 + ngram-cache` | 3176 MiB, 8192 MiB | 6/20 | 6/20 | 4/4 (1) | **0.324** | 804.3 | 56.3 ms | 662 ms | **measured** |
| `exp008g_rai_1.5b_v4_q3km_kvq4_cache` | `dev` | `Rai-Nano-1.5B LoRA-v4 COMPACT-32k Q3_K_M + KV-q4_0 + ngram-cache` | 3021 MiB, 8192 MiB | 0/20 | 0/20 | 0/4 (0) | **0.000** | 463.6 | 39.8 ms | 1296 ms | **measured** |
| `exp008h_rai_1.5b_v4_q3km_ngram_n3_m24` | `dev` | `Rai-Nano-1.5B LoRA-v4 COMPACT-32k Q3_K_M + ngram-cache (n=3,m=24)` | 3023 MiB, 8192 MiB | 6/20 | 6/20 | 4/4 (1) | **0.537** | 626.3 | 51.0 ms | 344 ms | **measured** |
| `exp009a_rai_1.5b_soup_v1v4_q4km` | `dev` | `Rai-Nano-1.5B Soup(0.5 v1 + 0.5 v4) COMPACT-32k Q4_K_M + ngram-cache` | 3278 MiB, 8192 MiB | 6/20 | 7/20 | 4/4 (1) | **0.609** | 626.3 | 47.3 ms | 442 ms | **measured** |
| `exp009b_rai_1.5b_wise_v4_065_q4km` | `dev` | `Rai-Nano-1.5B WiSE-FT(0.65 v4) COMPACT-32k Q4_K_M + ngram-cache` | 3268 MiB, 8192 MiB | 4/20 | 5/20 | 4/4 (1) | **0.398** | 653.7 | 44.3 ms | 430 ms | **measured** |
| `exp009c_rai_1.5b_soup_v1v4_q8_0` | `dev` | `Rai-Nano-1.5B Soup(0.5 v1 + 0.5 v4) COMPACT-32k Q8_0 + ngram-cache` | 3858 MiB, 8192 MiB | 5/20 | 5/20 | 4/4 (1) | **0.413** | 588.6 | 40.9 ms | 411 ms | **measured** |
| `exp009d_rai_1.5b_v4_q4km_n3_m24` | `dev` | `Rai-Nano-1.5B LoRA-v4 COMPACT-32k Q4_K_M + ngram-cache (n=3,m=24)` | 3204 MiB, 8192 MiB | 7/20 | 7/20 | 4/4 (1) | **0.664** | 621.6 | 43.3 ms | 380 ms | **measured** |
| `exp009e_rai_1.5b_v4_q4km_gbnf` | `dev` | `Rai-Nano-1.5B LoRA-v4 COMPACT-32k Q4_K_M + GBNF + ngram-cache` | 3200 MiB, 8192 MiB | 0/20 | 0/20 | 4/4 (20) | **0.000** | 212.3 | 43.1 ms | 268 ms | **measured** |
| `exp009f_rai_1.5b_v4_q4km_ak4_t075` | `dev` | `Rai-Nano-1.5B LoRA-v4 COMPACT-32k Q4_K_M + Adaptive-K4 (t=0.75) + ngram-cache` | 3367 MiB, 8192 MiB | 7/20 | 7/20 | 4/4 (1) | **0.386** | 733.8 | 47.2 ms | 615 ms | **measured** |
| `exp010a_rai_3b_lora_v4_q4km_base` | `dev` | `Rai-Nano-3B LoRA-v4 COMPACT-32k Q4_K_M` | 3943 MiB, 8192 MiB | 8/20 | 8/20 | 4/4 (0) | **0.185** | 125.1 | 80.9 ms | 1367 ms | **measured** |
| `exp010b_rai_3b_lora_v4_q4km_ngram_cache` | `dev` | `Rai-Nano-3B LoRA-v4 COMPACT-32k Q4_K_M + ngram-simple,ngram-cache` | 3946 MiB, 8192 MiB | 8/20 | 8/20 | 4/4 (0) | **0.581** | 518.3 | 80.5 ms | 512 ms | **measured** |
| `exp010c_rai_3b_lora_v4_q4km_spec05b` | `dev` | `Rai-Nano-3B-v32k Q4_K_M + 0.5B-v32k GPU draft + ngram-simple` | 4331 MiB, 8192 MiB | 10/20 | 10/20 | 4/4 (0) | **0.474** | 261.0 | 82.8 ms | 833 ms | **measured** |
| `exp010d_rai_3b_lora_v4_q3km_ngram_cache` | `dev` | `Rai-Nano-3B LoRA-v4 COMPACT-32k Q3_K_M + ngram-simple,ngram-cache` | 3625 MiB, 8192 MiB | 0/20 | 0/20 | 0/4 (0) | **0.000** | 367.2 | 59.6 ms | 376 ms | **measured** |
| `exp010e_rai_3b_lora_v4_q4km_ak4_cache` | `dev` | `Rai-Nano-3B LoRA-v4 COMPACT-32k Q4_K_M + Adaptive-K4 + ngram-cache` | 4119 MiB, 8192 MiB | 8/20 | 8/20 | 4/4 (0) | **0.357** | 630.0 | 82.4 ms | 801 ms | **measured** |
| `exp011a_wsp_1.5b_causal_graft` | `dev` | `WSP §7.1 Causal-Graft(SFT-v1 -> LoRA-v4) 1.5B COMPACT-32k Q4_K_M + ngram-cache` | 3051 MiB, 8192 MiB | 8/20 | 8/20 | 4/4 (1) | **0.645** | 617.4 | 41.9 ms | 355 ms | **measured** |
| `exp011b_wsp_0.5b_surgical_mlp64` | `dev` | `WSP §7.3 Surgical-MLP64 (<0.05% weights) 0.5B-v32k Q4_K_M + ngram-cache` | 2447 MiB, 8192 MiB | 5/20 | 5/20 | 4/4 (0) | **0.752** | 1145.0 | 21.3 ms | 278 ms | **measured** |
| `exp011c_wsp_0.5b_causal_recover_clarify` | `dev` | `WSP §7.2 Causal-Graft(Base->0.5B-v4) COMPACT-32k Q4_K_M + ngram-cache` | 2450 MiB, 8192 MiB | 5/20 | 5/20 | 0/4 (0) | **0.806** | 1225.5 | 21.1 ms | 257 ms | **measured** |
| `exp011d_wsp_1.5b_base_graft` | `dev` | `WSP §7.2 Causal-Graft(Base->WSP-1.5B) COMPACT-32k Q4_K_M + ngram-cache` | 3075 MiB, 8192 MiB | 8/20 | 8/20 | 4/4 (1) | **0.654** | 630.6 | 42.8 ms | 349 ms | **measured** |
| `exp012a_rai_7b_lora_v4_v32k_ngram_cache` | `dev` | `Rai-7B-Compact LoRA-v4 COMPACT-32k Q4_K_M + ngram-cache` | 6259 MiB, 8192 MiB | 11/20 | 12/20 | 4/4 (0) | **0.523** | 301.5 | 142.7 ms | 848 ms | **measured** |
| `exp012b_rai_7b_v32k_draft_0.5b_wsp` | `dev` | `Rai-7B-Compact Q4_K_M + matched WSP-0.5B-MLP64-v32k GPU draft (draft-simple)` | 6623 MiB, 8192 MiB | 12/20 | 13/20 | 4/4 (0) | **0.386** | 158.7 | 168.7 ms | 1246 ms | **measured** |
| `exp012c_rai_7b_v32k_ngram_plus_draft05b` | `dev` | `Rai-7B-Compact Q4_K_M + chained ngram-simple,ngram-cache,draft-simple (WSP-0.5B)` | 6606 MiB, 8192 MiB | 11/20 | 12/20 | 4/4 (0) | **0.472** | 258.8 | 149.3 ms | 992 ms | **measured** |
| `exp012e_rai_7b_v32k_ngram_n3_m24` | `dev` | `Rai-7B-Compact Q4_K_M + ngram-cache (n=3, m=24)` | 6314 MiB, 8192 MiB | 11/20 | 12/20 | 4/4 (0) | **0.462** | 239.0 | 144.1 ms | 996 ms | **measured** |
| `exp012d_rai_7b_v32k_adaptive_k4_cache` | `dev` | `Rai-7B-Compact Q4_K_M + Adaptive-K4 (t=0.7) + ngram-cache` | 6330 MiB, 8192 MiB | 11/20 | 12/20 | 4/4 (0) | **0.356** | 360.1 | 169.3 ms | 981 ms | **measured** |
| `exp013a_rai_3b_rlvr_v1_drgrpo` | `dev` | `Rai-Nano-3B RLVR-v1 (easy scalar pool, 11/120 active updates) + ngram-cache` | 4074 MiB, 8192 MiB | 10/20 | 10/20 | 4/4 (0) | **0.785** | 546.8 | 79.1 ms | 524 ms | **measured** |
| `exp013a2_rai_3b_rlvr_v1_n4_m24` | `dev` | `Rai-Nano-3B RLVR-v1 + ngram-cache (n=4, m=24)` | 4083 MiB, 8192 MiB | 9/20 | 9/20 | 4/4 (0) | **0.661** | 498.6 | 80.4 ms | 529 ms | **measured** |
| `exp013a3_rai_3b_rlvr_v1_n4_m12` | `dev` | `Rai-Nano-3B RLVR-v1 + ngram-cache (n=4, m=12)` | 4056 MiB, 8192 MiB | 10/20 | 10/20 | 4/4 (0) | **0.703** | 431.9 | 80.4 ms | 546 ms | **measured** |
| `exp013b_rai_3b_rlvr_v1_egca` | `dev` | `Rai-Nano-3B RLVR-v1 EGCA (SSA-line credit, 10/120 active updates) + ngram-cache` | 4142 MiB, 8192 MiB | 9/20 | 9/20 | 4/4 (0) | **0.689** | 565.2 | 82.0 ms | 515 ms | **measured** |
| `exp014a_wsp_1.5b_imatrix_iq4xs` | `dev` | `WSP-1.5B-v32k Rig-imatrix IQ4_XS (707 MB) + ngram-cache` | 3091 MiB, 8192 MiB | 8/20 | 8/20 | 4/4 (1) | **0.856** | 747.2 | 40.0 ms | 339 ms | **measured** |
| `exp014b_wsp_1.5b_imatrix_iq3m` | `dev` | `WSP-1.5B-v32k Rig-imatrix IQ3_M (593 MB, 3.65 bpw) + ngram-cache` | 2890 MiB, 8192 MiB | 7/20 | 7/20 | 3/4 (0) | **0.720** | 696.9 | 49.2 ms | 357 ms | **measured** |
| `exp014c_wsp_0.5b_imatrix_iq4xs` | `dev` | `WSP §7.3 Surgical-MLP64 0.5B-v32k Rig-imatrix IQ4_XS (221 MB) + ngram-cache` | 2594 MiB, 8192 MiB | 3/20 | 3/20 | 4/4 (1) | **0.590** | 1224.8 | 20.3 ms | 201 ms | **measured** |
| `exp013c_rai_3b_rlv2_drgrpo` | `dev` | `Rai-Nano-3B RLVR-v2 Dr. GRPO (11 hard mem/f32/bool/repair ELF oracles, 19 updates) + ngram-cache` | 4143 MiB, 8192 MiB | 10/20 | 10/20 | 4/4 (0) | **0.768** | 562.9 | 81.7 ms | 528 ms | **measured** |
| `exp014d_rai_3b_rlvr_imatrix_iq4xs` | `dev` | `Rai-Nano-3B RLVR-v1 Rig-imatrix IQ4_XS (1.5 GB) + ngram-cache` | 3933 MiB, 8192 MiB | 7/20 | 7/20 | 4/4 (0) | **0.481** | 618.7 | 74.2 ms | 549 ms | **measured** |
| `exp014e_rai_7b_compact_imatrix_iq4xs` | `dev` | `Rai-7B-Compact Rig-imatrix IQ4_XS (3.4 GB) + ngram-cache` | 5885 MiB, 8192 MiB | 11/20 | 11/20 | 4/4 (0) | **0.478** | 310.9 | 139.6 ms | 880 ms | **measured** |
| `exp013d_rai_3b_rlvr_v1_adaptive_k4` | `dev` | `Rai-Nano-3B RLVR-v1 Q4_K_M + Adaptive-K4 (t=0.75) + ngram-cache` | 4274 MiB, 8192 MiB | 10/20 | 10/20 | 4/4 (0) | **0.455** | 597.4 | 88.5 ms | 632 ms | **measured** |
| `exp013e_rai_3b_rlv2_egca` | `dev` | `Rai-Nano-3B RLVR-v2 EGCA (SSA-line credit, 11 hard mem/f32/bool/repair ELF oracles, 21 updates) + ngram-cache` | 4084 MiB, 8192 MiB | 10/20 | 10/20 | 4/4 (0) | **0.752** | 543.4 | 84.3 ms | 544 ms | **measured** |
| `exp015a_rai_7b_compact_prompt_v2` | `dev` | `Rai-7B-Compact Q4_K_M + cached ISA prompt-v2 + ngram-cache` | 6223 MiB, 8192 MiB | 12/20 | 12/20 | 4/4 (0) | **0.546** | 281.9 | 145.3 ms | 819 ms | **measured** |
| `exp015b_rai_3b_rlvr_prompt_v2` | `dev` | `Rai-Nano-3B RLVR-v1 Q4_K_M + cached ISA prompt-v2 + ngram-cache` | 4026 MiB, 8192 MiB | 8/20 | 8/20 | 2/4 (0) | **0.568** | 547.8 | 84.5 ms | 499 ms | **measured** |
| `exp015c_rai_7b_compact_escalate_nano_v2` | `dev` | `Rai-7B-Compact Q4_K_M + progressive prompt escalation (nano->v2 on repair) + ngram-cache` | 6293 MiB, 8192 MiB | 11/20 | 12/20 | 4/4 (0) | **0.438** | 278.1 | 178.5 ms | 982 ms | **measured** |
| `exp013f_rai_7b_rlv2_egca_nano` | `dev` | `Rai-7B-Compact EGCA RLVR-v2 (29 updates on hard mem/f32/bool/repair ELF oracles) + nano + ngram-cache` | 6258 MiB, 8192 MiB | 11/20 | 12/20 | 4/4 (0) | **0.468** | 276.6 | 170.3 ms | 876 ms | **measured** |
| `exp013g_rai_7b_rlv2_egca_prompt_v2` | `dev` | `Rai-7B-Compact EGCA RLVR-v2 + cached ISA prompt-v2 + ngram-cache` | 6226 MiB, 8192 MiB | 12/20 | 12/20 | 4/4 (0) | **0.490** | 264.1 | 157.6 ms | 865 ms | **measured** |
| `exp016c_clean_cascade_3b_rlvr_to_7b_iq4xs_v2` | `dev` | `Clean-Cascade: Rai-3B-RLVR Q4_K_M (nano) -> rigc -> Rai-7B-Compact IQ4_XS (v2) + ngram-cache` | 7619 MiB, 8192 MiB | 9/20 | 14/20 | 4/4 (0) | **0.608** | 321.3 | 92.4 ms | 712 ms | **measured** |
| `exp016e_clean_cascade_0.5b_wsp_to_7b_q4km_v2` | `dev` | `Clean-Cascade: WSP-0.5B-MLP64 (nano) -> rigc -> Rai-7B-Compact Q4_K_M (v2) + ngram-cache` | 6549 MiB, 8192 MiB | 5/20 | 12/20 | 4/4 (0) | **0.640** | 638.3 | 32.2 ms | 609 ms | **measured** |
| `exp016f_clean_cascade_0.5b_wsp_to_3b_rlvr` | `dev` | `Clean-Cascade: WSP-0.5B-MLP64 (nano) -> rigc -> Rai-3B-RLVR Q4_K_M (nano) + ngram-cache` | 4369 MiB, 8192 MiB | 5/20 | 12/20 | 4/4 (0) | **1.077** | 796.3 | 30.5 ms | 403 ms | **measured** |
| `exp016g_clean_cascade_1.5b_iq4xs_to_3b_rlvr` | `dev` | `Clean-Cascade: WSP-1.5B-IQ4XS (nano) -> rigc -> Rai-3B-RLVR Q4_K_M (nano) + ngram-cache` | 4836 MiB, 8192 MiB | 8/20 | 12/20 | 4/4 (1) | **0.892** | 503.8 | 51.5 ms | 431 ms | **measured** |
| `exp016h_clean_cascade_0.5b_wsp_to_1.5b_iq4xs` | `dev` | `Clean-Cascade: WSP-0.5B-MLP64 (nano) -> rigc -> WSP-1.5B-IQ4XS (nano) + ngram-cache` | 3403 MiB, 8192 MiB | 5/20 | 10/20 | 4/4 (1) | **1.052** | 866.9 | 29.4 ms | 301 ms | **measured** |
| `exp018_holdout_00_unmod_1.5b` | `holdout` | `SEALED HOLDOUT Anchor: Unmodified Qwen2.5-Coder-1.5B Q4_K_M (v2)` | 2943 MiB, 8192 MiB | 3/14 | 3/14 | 2/2 (0) | **0.125** | 186.9 | 33.6 ms | 1728 ms | **measured** |
| `exp018_holdout_01_unmod_7b` | `holdout` | `SEALED HOLDOUT Anchor: Unmodified Qwen2.5-Coder-7B Q4_K_M (v2)` | 6310 MiB, 8192 MiB | 4/14 | 4/14 | 2/2 (0) | **0.055** | 61.1 | 119.3 ms | 4497 ms | **measured** |
| `exp018_holdout_02_wsp_0.5b` | `holdout` | `SEALED HOLDOUT Ultra-Fast: WSP §7.3 Surgical-MLP64 0.5B-v32k Q4_K_M + ngram-cache` | 2175 MiB, 8192 MiB | 3/14 | 3/14 | 2/2 (0) | **0.627** | 1177.7 | 15.8 ms | 271 ms | **measured** |
| `exp018_holdout_03_wsp_1.5b_iq4xs` | `holdout` | `SEALED HOLDOUT Fast Single: WSP-1.5B-v32k Rig-imatrix IQ4_XS + ngram-cache` | 2756 MiB, 8192 MiB | 6/14 | 6/14 | 2/2 (0) | **0.947** | 718.5 | 27.6 ms | 335 ms | **measured** |
| `exp018_holdout_04_rai_3b_rlvr` | `holdout` | `SEALED HOLDOUT Balanced Single: Rai-Nano-3B RLVR Dr. GRPO Q4_K_M + ngram-cache` | 3695 MiB, 8192 MiB | 8/14 | 8/14 | 1/2 (0) | **0.878** | 534.8 | 51.1 ms | 479 ms | **measured** |
| `exp018_holdout_05_rai_7b_compact_v2` | `holdout` | `SEALED HOLDOUT Strong Single: Rai-7B-Compact Q4_K_M (cached ISA prompt-v2) + ngram-cache` | 5934 MiB, 8192 MiB | 7/14 | 8/14 | 2/2 (0) | **0.402** | 284.6 | 93.1 ms | 862 ms | **measured** |
| `exp018_holdout_06_cascade_0.5b_to_3b` | `holdout` | `SEALED HOLDOUT Speed Champ: Clean-Cascade WSP-0.5B-MLP64 -> rigc -> Rai-3B-RLVR` | 4152 MiB, 8192 MiB | 3/14 | 8/14 | 2/2 (0) | **0.773** | 563.2 | 22.7 ms | 554 ms | **measured** |
| `exp018_holdout_07_cascade_3b_to_7b` | `holdout` | `SEALED HOLDOUT Accuracy Champ: Clean-Cascade Rai-3B-RLVR -> rigc -> Rai-7B-Compact IQ4_XS (v2)` | 7328 MiB, 8192 MiB | 8/14 | 8/14 | 1/2 (0) | **0.413** | 276.3 | 64.1 ms | 532 ms | **measured** |
| `exp100a_v3_unmod_1.5b` | `dev_v3` | `Phase2 Anchor: Unmodified Qwen2.5-Coder-1.5B Q4_K_M (v3_compact)` | 3019 MiB, 8192 MiB | 1/144 | 1/144 | 16/16 (142) | **0.041** | 160.6 | 32.1 ms | 159 ms | **baseline** |
| `exp100b_v3_unmod_7b` | `dev_v3` | `Phase2 Anchor: Unmodified Qwen2.5-Coder-7B Q4_K_M (v3_compact)` | 6321 MiB, 8192 MiB | 3/144 | 18/144 | 16/16 (0) | **0.027** | 56.2 | 77.7 ms | 3574 ms | **baseline** |
| `exp100c_v3_p1_wsp_1.5b` | `dev_v3` | `Phase1 Champ on v3: WSP-1.5B-v32k Rig-imatrix IQ4_XS + ngram-cache` | 2889 MiB, 8192 MiB | 59/144 | 60/144 | 16/16 (0) | **0.799** | 647.1 | 30.7 ms | 388 ms | **baseline** |
| `exp100d_v3_p1_rai_3b_rlvr` | `dev_v3` | `Phase1 Champ on v3: Rai-Nano-3B RLVR Dr. GRPO Q4_K_M + ngram-cache` | 3780 MiB, 8192 MiB | 63/144 | 63/144 | 16/16 (0) | **0.576** | 477.4 | 54.7 ms | 531 ms | **baseline** |
| `exp100e_v3_p1_rai_7b_v2` | `dev_v3` | `Phase1 Champ on v3: Rai-7B-Compact Q4_K_M (v2) + ngram-cache` | 6125 MiB, 8192 MiB | 72/144 | 77/144 | 16/16 (1) | **0.441** | 275.6 | 103.5 ms | 889 ms | **baseline** |
| `exp100f_v3_p1_cascade_0.5b_3b` | `dev_v3` | `Phase1 Champ on v3: Clean-Cascade WSP-0.5B-MLP64 -> rigc -> Rai-3B-RLVR` | 4189 MiB, 8192 MiB | 39/144 | 65/144 | 16/16 (5) | **0.647** | 543.7 | 21.7 ms | 477 ms | **measured** |
| `exp101a_factorspec_3b_off` | `dev_v3` | `MilestoneD A/B Base: Rai-3B-RLVR FactorSpec-Server (spec=on, mask=off, fs=off)` | 3675 MiB, 8192 MiB | 65/144 | 65/144 | 16/16 (0) | **0.498** | 356.1 | 13.3 ms | 582 ms | **measured** |
| `exp101b_factorspec_3b_on` | `dev_v3` | `MilestoneD A/B Full: Rai-3B-RLVR FactorSpec-Server (spec=on, mask=on, fs=on)` | 3601 MiB, 8192 MiB | 67/144 | 67/144 | 16/16 (0) | **0.331** | 355.1 | 13.3 ms | 530 ms | **measured** |
| `exp101c_factorspec_3b_v2_on` | `dev_v3` | `MilestoneD A/B v2: Rai-3B-RLVR FactorSpec-Server v2 (circuit-breaker + dyn-ngram + mask + fs)` | 3752 MiB, 8192 MiB | 66/144 | 66/144 | 16/16 (0) | **0.377** | 352.9 | 13.6 ms | 546 ms | **measured** |
| `exp101d_factorspec_3b_fsonly` | `dev_v3` | `MilestoneD A/B FS-Only: Rai-3B-RLVR FactorSpec-Server (spec=on, mask=off, fs=on, zero-copy)` | 3710 MiB, 8192 MiB | 65/144 | 65/144 | 16/16 (0) | **0.508** | 377.5 | 13.6 ms | 558 ms | **measured** |
| `exp102_none_0.5b_7b` | `dev_v3` | `Upgrade2 A/B (none): WSP-0.5B-MLP64 -> rigc -> Rai-7B-Compact (v2)` | 6351 MiB, 8192 MiB | 39/144 | 72/144 | 16/16 (6) | **0.437** | 433.4 | 25.9 ms | 994 ms | **measured** |
| `exp102_kernel_0.5b_7b` | `dev_v3` | `Upgrade2 A/B (kernel): WSP-0.5B-MLP64 -> rigc -> Rai-7B-Compact (v2)` | 6305 MiB, 8192 MiB | 41/144 | 73/144 | 16/16 (6) | **0.432** | 414.6 | 28.2 ms | 970 ms | **measured** |
| `exp102_heavy_0.5b_7b` | `dev_v3` | `Upgrade2 A/B (heavy): WSP-0.5B-MLP64 -> rigc -> Rai-7B-Compact (v2)` | 6319 MiB, 8192 MiB | 46/144 | 70/144 | 16/16 (6) | **0.411** | 414.8 | 35.2 ms | 950 ms | **measured** |
| `exp103_rai2_0.5b_v5` | `dev_v3` | `Rai2-0.5B-v5-v32k Q4_K_M (v3_compact + ngram_v5)` | 2194 MiB, 8192 MiB | 62/144 | 62/144 | 7/16 (0) | **0.921** | 921.9 | 19.3 ms | 264 ms | **measured** |
| `exp104a_rai2_1.5b_v5_q4km` | `dev_v3` | `Rai2-1.5B-v5-v32k Q4_K_M (v3_compact + ngram_v5)` | 2906 MiB, 8192 MiB | 81/144 | 81/144 | 16/16 (1) | **0.905** | 521.9 | 39.1 ms | 472 ms | **measured** |
| `exp104b_rai2_1.5b_v5_q4km_aligned` | `dev_v3` | `Rai2-1.5B-v5-v32k Q4_K_M (aligned ngram_v5)` | 2975 MiB, 8192 MiB | 81/144 | 81/144 | 16/16 (1) | **0.862** | 513.8 | 39.4 ms | 498 ms | **measured** |
| `exp104c_rai2_1.5b_v5_iq4xs` | `dev_v3` | `Rai2-1.5B-v5-v32k Rig-imatrix IQ4_XS (aligned ngram_v5)` | 2747 MiB, 8192 MiB | 85/144 | 85/144 | 16/16 (1) | **1.029** | 544.3 | 36.1 ms | 432 ms | **measured** |
| `exp105_off_1.5b_v5` | `dev_v3` | `Milestone D v2 (off): Rai2-1.5B-v5 IQ4_XS + Chained FactorSpec` | 2779 MiB, 8192 MiB | 83/144 | 84/144 | 16/16 (1) | **0.880** | 460.4 | 5.5 ms | 456 ms | **measured** |
| `exp105_fsonly_1.5b_v5` | `dev_v3` | `Milestone D v2 (fsonly): Rai2-1.5B-v5 IQ4_XS + Chained FactorSpec` | 2675 MiB, 8192 MiB | 82/144 | 82/144 | 16/16 (1) | **0.895** | 473.7 | 5.4 ms | 444 ms | **measured** |
| `exp105_on_1.5b_v5` | `dev_v3` | `Milestone D v2 (on): Rai2-1.5B-v5 IQ4_XS + Chained FactorSpec` | 2694 MiB, 8192 MiB | 82/144 | 82/144 | 16/16 (1) | **0.885** | 469.6 | 5.9 ms | 475 ms | **measured** |
| `exp106_rai2_7b_v5_q4km` | `dev_v3` | `Rai2-7B-v5-v32k Q4_K_M (v3_compact + aligned ngram_v5)` | 5960 MiB, 8192 MiB | 104/144 | 106/144 | 16/16 (0) | **0.603** | 219.4 | 115.7 ms | 992 ms | **measured** |
| `exp107_rai2_qwen3_8b_v5_q4km` | `dev_v3` | `Rai2-Qwen3-8B-v5 (COMPACT-32k, Q4_K_M, no-think, Upgrade-1, q8_0 KV, ngram-cache)` | 5952 MiB, 8192 MiB | 100/144 | 103/144 | 16/16 (0) | **0.553** | 232.3 | 113.9 ms | 981 ms | **measured** |
| `exp108a_coevo_ab_pinned_f51bb95` | `dev_v3` | `Rai2-7B-v5 (A/B Control: pinned rigc@f51bb95 + expected/got repair_slice)` | 5499 MiB, 8192 MiB | 104/144 | 107/144 | 16/16 (0) | **0.729** | 259.2 | 95.6 ms | 815 ms | **measured** |
| `exp108b_coevo_ab_wave1_562dc91` | `dev_v3` | `Rai2-7B-v5 (Co-Evolution Wave 1: rigc@562dc91 got_type+hint diagnostics)` | 5551 MiB, 8192 MiB | 104/144 | 107/144 | 16/16 (0) | **0.677** | 254.9 | 96.0 ms | 826 ms | **measured** |
| `exp109a_rai2_0.5b_v52_q4km` | `dev_v3` | `Rai2-0.5B-v5.2 (COMPACT-32k, Q4_K_M, Stage-2 RLEF+v5_hard, Upgrade-1, q8_0 KV, ngram-cache)` | 2082 MiB, 8192 MiB | 68/144 | 70/144 | 2/16 (0) | **1.239** | 970.2 | 16.9 ms | 263 ms | **measured** |
| `exp109b_rai2_0.5b_v52_iq4xs` | `dev_v3` | `Rai2-0.5B-v5.2 (COMPACT-32k, Rig-imatrix IQ4_XS, Stage-2 RLEF+v5_hard, Upgrade-1)` | 1997 MiB, 8192 MiB | 68/144 | 71/144 | 2/16 (0) | **1.433** | 997.4 | 16.1 ms | 230 ms | **measured** |
| `exp110a_rai2_14b_v5_iq3_xs` | `dev_v3` | `Rai2-14B-v5 (COMPACT-32k, Rig-imatrix IQ3_XS 5.3GB, Upgrade-1, q8_0 KV, ngram-cache)` | 7541 MiB, 8192 MiB | 116/144 | 122/144 | 16/16 (0) | **0.375** | 111.5 | 209.5 ms | 1675 ms | **measured** |
| `exp110b_rai2_14b_v5_iq3_xxs` | `dev_v3` | `Rai2-14B-v5 (COMPACT-32k, Rig-imatrix IQ3_XXS 4.9GB, Upgrade-1, q8_0 KV, ngram-cache)` | 7164 MiB, 8192 MiB | 105/144 | 112/144 | 16/16 (0) | **0.332** | 110.6 | 210.9 ms | 1721 ms | **measured** |
| `exp111a_rai2_7b_v52_q4km` | `dev_v3` | `Rai2-7B-v5.2 (COMPACT-32k, Q4_K_M, Stage-2 RLEF+v5_hard, Upgrade-1, q8_0 KV, ngram-cache)` | 5853 MiB, 8192 MiB | 117/144 | 118/144 | 16/16 (0) | **0.700** | 239.0 | 98.5 ms | 805 ms | **measured** |
| `exp111b_rai2_7b_v52_coevo_wave1` | `dev_v3` | `Rai2-7B-v5.2 (Co-Evolution Wave 1: rigc@562dc91 got_type+hint diagnostics)` | 6003 MiB, 8192 MiB | 117/144 | 117/144 | 16/16 (0) | **0.690** | 237.6 | 100.1 ms | 799 ms | **measured** |
| `exp111c_rai2_7b_v52_iq4xs` | `dev_v3` | `Rai2-7B-v5.2 (COMPACT-32k, Rig-imatrix IQ4_XS, Stage-2 RLEF+v5_hard, Upgrade-1)` | 5569 MiB, 8192 MiB | 110/144 | 110/144 | 16/16 (0) | **0.702** | 252.4 | 88.4 ms | 787 ms | **measured** |
| `exp112_rai2_qwen3_8b_v52_q4km` | `dev_v3` | `Rai2-Qwen3-8B-v5.2 (COMPACT-32k, Q4_K_M, no-think, Stage-2 RLEF+v5_hard, Upgrade-1)` | 6276 MiB, 8192 MiB | 102/144 | 106/144 | 16/16 (1) | **0.605** | 227.2 | 110.4 ms | 942 ms | **measured** |
| `exp113_rai2_0.5b_v52_wsp_iq4xs` | `dev_v3` | `WSP-Rai2-0.5B-v5.2 (Surgical-MLP64, COMPACT-32k, Rig-imatrix IQ4_XS 221MB)` | 2041 MiB, 8192 MiB | 70/144 | 72/144 | 14/16 (4) | **1.463** | 963.6 | 15.6 ms | 217 ms | **measured** |
| `exp114_none_0.5b_v52_7b_v52` | `dev_v3` | `Phase2 Cascade (pre=none): WSP-0.5B-v5.2 IQ4_XS -> Rai2-7B-v5.2 Q4_K_M` | 6182 MiB, 8192 MiB | 69/144 | 111/144 | 14/16 (4) | **0.929** | 537.9 | 18.6 ms | 328 ms | **measured** |
| `exp114_kernel_0.5b_v52_7b_v52` | `dev_v3` | `Phase2 Cascade (pre=kernel): WSP-0.5B-v5.2 IQ4_XS -> Rai2-7B-v5.2 Q4_K_M` | 6176 MiB, 8192 MiB | 71/144 | 111/144 | 15/16 (4) | **0.874** | 512.6 | 21.7 ms | 421 ms | **measured** |
| `exp114_heavy_0.5b_v52_7b_v52` | `dev_v3` | `Phase2 Cascade (pre=heavy): WSP-0.5B-v5.2 IQ4_XS -> Rai2-7B-v5.2 Q4_K_M` | 6221 MiB, 8192 MiB | 75/144 | 111/144 | 16/16 (4) | **0.839** | 482.8 | 24.1 ms | 521 ms | **measured** |
| `exp115_heavy_1.5b_v5_7b_v52` | `dev_v3` | `Phase2 Cascade (pre=heavy): Rai2-1.5B-v5 IQ4_XS -> Rai2-7B-v5.2 Q4_K_M` | 6712 MiB, 8192 MiB | 92/144 | 116/144 | 16/16 (1) | **0.778** | 319.2 | 41.2 ms | 518 ms | **measured** |
| `exp115_none_1.5b_v5_7b_v52` | `dev_v3` | `Phase2 Cascade (pre=none): Rai2-1.5B-v5 IQ4_XS -> Rai2-7B-v5.2 Q4_K_M` | 6791 MiB, 8192 MiB | 85/144 | 116/144 | 16/16 (1) | **0.813** | 350.1 | 32.6 ms | 431 ms | **measured** |
| `exp116_none_0.5b_v52_14b_v5` | `dev_v3` | `Phase2 Ultra-Cascade (pre=none): WSP-0.5B-v5.2 IQ4_XS -> Rai2-14B-v5 IQ3_XS` | 7719 MiB, 8192 MiB | 0/144 | 114/144 | 0/16 (1) | **0.201** | 218.1 | 45.3 ms | 3286 ms | **measured** |
| `exp116c_hetero_cpu0.5b_gpu14b` | `dev_v3` | `Hetero Workstation Cascade: 5800X-CPU WSP-0.5B-v5.2 IQ4_XS -> RTX3070-GPU Rai2-14B-v5 IQ3_XS` | 7615 MiB, 8192 MiB | 68/144 | 116/144 | 14/16 (4) | **0.417** | 140.7 | 63.4 ms | 1197 ms | **measured** |
| `exp117_rai2_qwen3_8b_v52_rlvr_q4km` | `dev_v3` | `Rai2-Qwen3-8B-v5.2-RLVR (AZR Dr.GRPO+EGCA+OG-OPSD, COMPACT-32k, Q4_K_M, no-think)` | 6133 MiB, 8192 MiB | 100/144 | 105/144 | 16/16 (1) | **0.691** | 275.9 | 91.5 ms | 792 ms | **measured** |
| `exp118a_rai2_1.5b_v52_iq4xs` | `dev_v3` | `Rai2-1.5B-v5.2 (COMPACT-32k, Rig-imatrix IQ4_XS 707MB, Stage-2 RLEF+v5_hard, Upgrade-1)` | 2603 MiB, 8192 MiB | 92/144 | 96/144 | 16/16 (1) | **1.651** | 678.4 | 25.3 ms | 303 ms | **measured** |
| `exp118b_cascade_1.5b_v52_7b_v52` | `dev_v3` | `Phase2 Stage-2 Cascade (pre=none): Rai2-1.5B-v5.2 IQ4_XS -> Rai2-7B-v5.2 Q4_K_M` | 6591 MiB, 8192 MiB | 91/144 | 121/144 | 16/16 (1) | **1.092** | 421.6 | 27.1 ms | 371 ms | **measured** |
| `exp118d_rai2_1.5b_v52_q4km` | `dev_v3` | `Rai2-1.5B-v5.2 (COMPACT-32k, Q4_K_M 793MB, Stage-2 RLEF+v5_hard, Upgrade-1)` | 2592 MiB, 8192 MiB | 91/144 | 96/144 | 16/16 (1) | **1.201** | 625.5 | 26.6 ms | 330 ms | **measured** |
| `exp118c_kernel_1.5b_v52_7b_v52` | `dev_v3` | `Phase2 Stage-2 Cascade (pre=kernel): Rai2-1.5B-v5.2 IQ4_XS -> Rai2-7B-v5.2 Q4_K_M` | 6658 MiB, 8192 MiB | 93/144 | 121/144 | 16/16 (1) | **1.048** | 394.0 | 29.8 ms | 401 ms | **measured** |
| `exp118e_vclar_1.5b_v52_7b_v52` | `dev_v3` | `Phase2 Stage-2 Champion Cascade (verify_clarify): Rai2-1.5B-v5.2 IQ4_XS -> Rai2-7B-v5.2 Q4_K_M` | 6607 MiB, 8192 MiB | 92/144 | 122/144 | 16/16 (0) | **1.081** | 410.8 | 33.3 ms | 409 ms | **measured** |
| `exp119a_rai2_1.5b_v52_rlvr_iq4xs` | `dev_v3` | `Rai2-1.5B-v5.2-RLVR (COMPACT-32k, Rig-imatrix IQ4_XS 707MB, Stage-3 AZR Dr. GRPO+EGCA+OPSD)` | 2523 MiB, 8192 MiB | 92/144 | 96/144 | 16/16 (1) | **1.351** | 609.5 | 26.2 ms | 357 ms | **measured** |
| `exp119b_vclar_1.5b_rlvr_7b_v52` | `dev_v3` | `Phase2 Stage-3 Cascade (verify_clarify): Rai2-1.5B-v5.2-RLVR IQ4_XS -> Rai2-7B-v5.2 Q4_K_M` | 6672 MiB, 8192 MiB | 93/144 | 123/144 | 16/16 (0) | **1.173** | 424.5 | 31.7 ms | 379 ms | **measured** |
| `exp119c_rai2_1.5b_v52_rlvr_iq4xs_ngram` | `dev_v3` | `Rai2-1.5B-v5.2-RLVR IQ4_XS + Rig static n-gram cache (v32k_v5_aligned)` | 2556 MiB, 8192 MiB | 92/144 | 96/144 | 16/16 (1) | **1.377** | 603.4 | 28.6 ms | 345 ms | **measured** |
| `exp119d_vclar_1.5b_rlvr_7b_v52_ngram` | `dev_v3` | `Phase2 Champion Cascade (+Rig n-gram cache): Rai2-1.5B-v5.2-RLVR IQ4_XS -> Rai2-7B-v5.2 Q4_K_M` | 6660 MiB, 8192 MiB | 95/144 | 123/144 | 16/16 (0) | **1.184** | 433.4 | 31.6 ms | 374 ms | **measured** |
| `exp119e_rai2_1.5b_v52_rlvr_iq4xs_dm8` | `dev_v3` | `Rai2-1.5B-v5.2-RLVR IQ4_XS (draft-max=8 + Rig n-gram cache)` | 2849 MiB, 8192 MiB | 92/144 | 95/144 | 16/16 (1) | **1.293** | 467.1 | 25.9 ms | 370 ms | **measured** |
| `exp120_rai2_14b_v52_iq3_xs` | `dev_v3` | `Rai2-14B-v5.2 (COMPACT-32k, Rig-imatrix IQ3_XS 5.3GB, Stage-2 RLEF+v5_hard, q8_0 KV, ctx=2048, ngram-cache)` | 7758 MiB, 8192 MiB | 118/144 | 120/144 | 16/16 (3) | **0.452** | 133.0 | 166.7 ms | 1337 ms | **measured** |
| `exp120b_rai2_14b_wise50_iq3_xs` | `dev_v3` | `Rai2-14B-WiSE50 (0.50*v5 + 0.50*v5.2, COMPACT-32k, Rig-imatrix IQ3_XS 5.3GB, q8_0 KV, ctx=3072, ngram-cache)` | 7632 MiB, 8192 MiB | 115/144 | 120/144 | 16/16 (1) | **0.478** | 140.3 | 165.0 ms | 1311 ms | **measured** |
| `holdout_p1_wsp_1.5b_iq4xs` | `holdout_v3` | `SEALED HOLDOUT P1 Anchor: WSP-1.5B-v32k Rig-imatrix IQ4_XS (nano)` | 2739 MiB, 8192 MiB | 43/144 | 47/144 | 16/16 (2) | **0.699** | 873.1 | 23.3 ms | 338 ms | **measured** |
| `holdout_p1_rai_3b_rlvr_q4km` | `holdout_v3` | `SEALED HOLDOUT P1 Anchor: Rai-Nano-3B RLVR Dr. GRPO Q4_K_M (nano)` | 3702 MiB, 8192 MiB | 52/144 | 53/144 | 16/16 (0) | **0.543** | 647.0 | 41.8 ms | 497 ms | **measured** |
| `holdout_p1_rai_7b_compact_q4km` | `holdout_v3` | `SEALED HOLDOUT P1 Anchor: Rai-7B-Compact Q4_K_M (v2)` | 5970 MiB, 8192 MiB | 70/144 | 73/144 | 16/16 (0) | **0.500** | 374.8 | 78.6 ms | 729 ms | **measured** |
| `holdout_p2_wsp_0.5b_v52_iq4xs` | `holdout_v3` | `SEALED HOLDOUT P2 Edge: WSP-Rai2-0.5B-v5.2 Surgical-MLP64 IQ4_XS (221MB)` | 2176 MiB, 8192 MiB | 63/144 | 67/144 | 13/16 (2) | **1.514** | 1166.9 | 13.5 ms | 223 ms | **measured** |
| `holdout_p2_rai2_1.5b_v52_iq4xs` | `holdout_v3` | `SEALED HOLDOUT P2 Speed Champ: Rai2-1.5B-v5.2 Rig-imatrix IQ4_XS (707MB)` | 2747 MiB, 8192 MiB | 76/144 | 78/144 | 16/16 (1) | **1.138** | 735.1 | 24.7 ms | 340 ms | **measured** |
| `holdout_p2_rai2_7b_v52_q4km` | `holdout_v3` | `SEALED HOLDOUT P2 7B Champ: Rai2-7B-v5.2 COMPACT-32k Q4_K_M (3.9GB)` | 5991 MiB, 8192 MiB | 101/144 | 108/144 | 16/16 (0) | **0.702** | 323.0 | 77.9 ms | 771 ms | **measured** |
| `holdout_p2_cascade_1.5b_rlvr_7b_v52` | `holdout_v3` | `SEALED HOLDOUT P2 DEFAULT CHAMPION: Rai2-1.5B-v5.2-RLVR IQ4_XS -> Rai2-7B-v5.2 Q4_K_M` | 6856 MiB, 8192 MiB | 77/144 | 103/144 | 16/16 (0) | **0.773** | 415.3 | 33.3 ms | 447 ms | **measured** |
| `holdout_p2_rai2_14b_v5_iq3xs` | `holdout_v3` | `SEALED HOLDOUT P2 14B Flagship: Rai2-14B-v5 COMPACT-32k Rig-imatrix IQ3_XS (5.3GB)` | 7613 MiB, 8192 MiB | 101/144 | 106/144 | 16/16 (2) | **0.356** | 146.5 | 166.0 ms | 1491 ms | **measured** |
| `exp200a` | `dev_v3` | `Rai2-1.5B-v5.2 IQ4_XS + RigSolver(25ms)` | 2741 MiB, 8192 MiB | 101/144 | 106/144 | 16/16 (1) | **1.711** | 651.5 | 24.9 ms | 288 ms | **measured** |
| `exp200b` | `dev_v3` | `Rai2-1.5B-v5.2 IQ4_XS + RigSolver(50ms)` | 2736 MiB, 8192 MiB | 101/144 | 106/144 | 16/16 (1) | **1.706** | 650.1 | 24.8 ms | 287 ms | **measured** |
| `exp200c` | `dev_v3` | `Rai2-1.5B-v5.2 IQ4_XS + RigSolver(150ms)` | 2698 MiB, 8192 MiB | 106/144 | 110/144 | 16/16 (1) | **1.753** | 639.6 | 24.5 ms | 291 ms | **measured** |
| `exp200d` | `dev_v3` | `Rai2-1.5B-v5.2 IQ4_XS + RigSolver(50ms-sw)` | 2847 MiB, 8192 MiB | 105/144 | 109/144 | 16/16 (1) | **1.742** | 627.0 | 25.0 ms | 295 ms | **measured** |
| `exp201a` | `dev_v3` | `Rai2-7B-v5.2 Q4_K_M + RigSolver(50ms)` | 6124 MiB, 8192 MiB | 123/144 | 125/144 | 16/16 (0) | **0.945** | 282.3 | 77.3 ms | 645 ms | **measured** |
| `exp201b` | `dev_v3` | `Rai2-7B-v5.2 Q4_K_M + Wave1(562dc91) + RigSolver(50ms)` | 6144 MiB, 8192 MiB | 124/144 | 124/144 | 16/16 (0) | **0.950** | 280.2 | 77.0 ms | 626 ms | **measured** |
| `exp202a` | `dev_v3` | `1.5B-RLVR -> RigSolver(50ms) -> 7B-v5.2` | 6983 MiB, 8192 MiB | 107/144 | 128/144 | 16/16 (0) | **1.378** | 438.5 | 30.6 ms | 379 ms | **measured** |
| `exp202b` | `dev_v3` | `1.5B-RLVR -> RigSolver(50ms) -> 7B-v5.2 + Wave1(562dc91)` | 6963 MiB, 8192 MiB | 107/144 | 128/144 | 16/16 (0) | **1.387** | 439.1 | 28.9 ms | 376 ms | **measured** |
| `exp207a` | `dev_v3` | `Rai2-1.5B-v5.2 IQ4_XS + RigSolver(50ms) + RigSketch(100ms)` | 2864 MiB, 8192 MiB | 111/144 | 114/144 | 16/16 (1) | **1.730** | 559.6 | 24.9 ms | 300 ms | **measured** |
| `exp207b` | `dev_v3` | `Rai2-7B-v5.2 Q4_K_M + RigSolver(50ms) + RigSketch(100ms)` | 6118 MiB, 8192 MiB | 124/144 | 126/144 | 16/16 (0) | **0.918** | 258.8 | 80.5 ms | 702 ms | **measured** |
| `exp207c` | `dev_v3` | `1.5B-RLVR -> RigSolver+RigSketch -> 7B-v5.2` | 6872 MiB, 8192 MiB | 111/144 | 132/144 | 16/16 (0) | **1.334** | 412.1 | 30.0 ms | 393 ms | **measured** |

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

### `exp006a_rai_1.5b_v32k_adaptive_k4` — Rai-Nano-1.5B COMPACT-32k Adaptive-K4 Q4_K_M (`dev`, `measured`)
- **Timestamp:** `2026-11-30T23:42:05Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.3 of 16 cores, gpu draws 36 of 240 W, no game, no memory pressure`
- **Hypothesis:** Adaptive K (K=1 on attempt 1, K=4 parallel filtered by rigc on attempt 2) captures K=4 pass-rate lift without slowing attempt-1 passes.
- **Config:** `{"hf": null, "model_path": "checkpoints/rai_nano_1.5b_sft_v1_v32k/gguf/rai-nano-1.5b-sft-v1-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "none", "ctx": 8192, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp006a_rai_1.5b_v32k_adaptive_k4.json`
- **Analysis:** compile_errs=14, oracle_errs=7, scope_errs=4, runtime_errs=0.
- **Next lead:** 

### `exp006b_rai_1.5b_v32k_ngram_simple` — Rai-Nano-1.5B COMPACT-32k + ngram-simple Q4_K_M (`dev`, `measured`)
- **Timestamp:** `2026-11-30T23:43:13Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.8 of 16 cores, gpu draws 35 of 240 W, no game, no memory pressure`
- **Hypothesis:** RESEARCH.md §3.1 prompt/output n-gram self-speculation exploits Rig SSA repetition with 0 extra VRAM to boost decode tok/s and verified/s.
- **Config:** `{"hf": null, "model_path": "checkpoints/rai_nano_1.5b_sft_v1_v32k/gguf/rai-nano-1.5b-sft-v1-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple", "ctx": 4096, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp006b_rai_1.5b_v32k_ngram_simple.json`
- **Analysis:** compile_errs=15, oracle_errs=7, scope_errs=4, runtime_errs=0.
- **Next lead:** 

### `exp006c_rai_1.5b_v32k_ngram_mapk` — Rai-Nano-1.5B COMPACT-32k + ngram-map-k Q4_K_M (`dev`, `measured`)
- **Timestamp:** `2026-11-30T23:43:44Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.5 of 16 cores, gpu draws 42 of 240 W, no game, no memory pressure`
- **Hypothesis:** RESEARCH.md §3.1 ngram-map-k dynamic Rig pattern lookup accelerates SSA decoding with 0 extra VRAM.
- **Config:** `{"hf": null, "model_path": "checkpoints/rai_nano_1.5b_sft_v1_v32k/gguf/rai-nano-1.5b-sft-v1-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-map-k", "ctx": 4096, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp006c_rai_1.5b_v32k_ngram_mapk.json`
- **Analysis:** compile_errs=16, oracle_errs=7, scope_errs=3, runtime_errs=0.
- **Next lead:** 

### `exp006e_rai_1.5b_v32k_ngram_mod` — Rai-Nano-1.5B COMPACT-32k + ngram-mod Q4_K_M (`dev`, `measured`)
- **Timestamp:** `2026-11-30T23:44:06Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.2 of 16 cores, gpu draws 44 of 240 W, no game, no memory pressure`
- **Hypothesis:** RESEARCH.md §3.1 ngram-mod speculative decoding accelerates Rig SSA tokens with 0 extra VRAM.
- **Config:** `{"hf": null, "model_path": "checkpoints/rai_nano_1.5b_sft_v1_v32k/gguf/rai-nano-1.5b-sft-v1-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-mod", "ctx": 4096, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp006e_rai_1.5b_v32k_ngram_mod.json`
- **Analysis:** compile_errs=15, oracle_errs=7, scope_errs=4, runtime_errs=0.
- **Next lead:** 

### `exp006d_rai_1.5b_v16k` — Rai-Nano-1.5B SFT-v1 COMPACT-16k Q4_K_M (`dev`, `measured`)
- **Timestamp:** `2026-11-30T23:45:03Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 2.2 of 16 cores, gpu draws 37 of 240 W, no game, no memory pressure`
- **Hypothesis:** RESEARCH.md §1.7 aggressive 16,384 vocab pruning pushes lm_head speedup further over COMPACT-32k (199 tok/s) without breaking English/Rig tokenization.
- **Config:** `{"hf": null, "model_path": "checkpoints/rai_nano_1.5b_sft_v1_v16k/gguf/rai-nano-1.5b-sft-v1-v16k-q4_k_m.gguf", "draft_model": null, "spec_type": "none", "ctx": 4096, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp006d_rai_1.5b_v16k.json`
- **Analysis:** compile_errs=17, oracle_errs=7, scope_errs=2, runtime_errs=0.
- **Next lead:** 

### `exp007a_rai_0.5b_lora_v4_v32k` — Rai-Nano-0.5B LoRA-v4 COMPACT-32k + ngram-simple Q4_K_M (`dev`, `measured`)
- **Timestamp:** `2026-11-30T23:46:02Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.8 of 16 cores, gpu draws 36 of 240 W, no game, no memory pressure`
- **Hypothesis:** BF16-LoRA on Corpus v4 (6,940 examples) preserves general reasoning on 0.5B (vs Full-Muon 1/20) at ultra-fast 279 MB COMPACT-32k + ngram-simple speed.
- **Config:** `{"hf": null, "model_path": "checkpoints/colab_gguf/rai-0.5b-lora-v4-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple", "ctx": 4096, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp007a_rai_0.5b_lora_v4_v32k.json`
- **Analysis:** compile_errs=19, oracle_errs=17, scope_errs=0, runtime_errs=0.
- **Next lead:** 

### `exp007b_spec_0.5b_to_1.5b_gpu` — Rai-Nano-1.5B-v32k + 0.5B-v32k GPU draft (draft-simple) (`dev`, `measured`)
- **Timestamp:** `2026-11-30T23:46:34Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.1 of 16 cores, gpu draws 42 of 240 W, no game, no memory pressure`
- **Hypothesis:** Exact-vocab COMPACT-32k 0.5B Rig draft model on GPU accelerates 1.5B-v32k lossless decoding.
- **Config:** `{"hf": null, "model_path": "checkpoints/rai_nano_1.5b_sft_v1_v32k/gguf/rai-nano-1.5b-sft-v1-v32k-q4_k_m.gguf", "draft_model": "checkpoints/colab_gguf/rai-0.5b-lora-v4-v32k-q4_k_m.gguf", "spec_type": "draft-simple", "ctx": 4096, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp007b_spec_0.5b_to_1.5b_gpu.json`
- **Analysis:** compile_errs=18, oracle_errs=7, scope_errs=1, runtime_errs=0.
- **Next lead:** 

### `exp007c_spec_0.5b_to_1.5b_cpu_duo` — Rai-Nano-1.5B-v32k + 0.5B-v32k CPU DuoDecoding (-ngld 0) (`dev`, `measured`)
- **Timestamp:** `2026-11-30T23:48:18Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.4 of 16 cores, gpu draws 44 of 240 W, no game, no memory pressure`
- **Hypothesis:** RESEARCH.md §3.5 DuoDecoding: offload 0.5B-v32k draft to Ryzen 7 5800X CPU (-ngld 0) for 0 extra GPU VRAM while drafting for 1.5B GPU target.
- **Config:** `{"hf": null, "model_path": "checkpoints/rai_nano_1.5b_sft_v1_v32k/gguf/rai-nano-1.5b-sft-v1-v32k-q4_k_m.gguf", "draft_model": "checkpoints/colab_gguf/rai-0.5b-lora-v4-v32k-q4_k_m.gguf", "spec_type": "draft-simple", "ctx": 4096, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp007c_spec_0.5b_to_1.5b_cpu_duo.json`
- **Analysis:** compile_errs=18, oracle_errs=7, scope_errs=1, runtime_errs=0.
- **Next lead:** 

### `exp007d_rai_1.5b_v32k_ngram_m24` — Rai-Nano-1.5B COMPACT-32k + ngram-simple (m=24) (`dev`, `measured`)
- **Timestamp:** `2026-11-30T23:48:40Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.4 of 16 cores, gpu draws 38 of 240 W, no game, no memory pressure`
- **Hypothesis:** Larger ngram-simple draft length m=24 captures multi-line Rig SSA copy blocks for even higher tok/s and verified/s.
- **Config:** `{"hf": null, "model_path": "checkpoints/rai_nano_1.5b_sft_v1_v32k/gguf/rai-nano-1.5b-sft-v1-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple", "ctx": 4096, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp007d_rai_1.5b_v32k_ngram_m24.json`
- **Analysis:** compile_errs=15, oracle_errs=7, scope_errs=4, runtime_errs=0.
- **Next lead:** 

### `exp008a_rai_1.5b_lora_v4_q4km` — Rai-Nano-1.5B LoRA-v4 COMPACT-32k Q4_K_M + ngram-simple (`dev`, `measured`)
- **Timestamp:** `2026-11-30T23:50:51Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.0 of 16 cores, gpu draws 36 of 240 W, no game, no memory pressure`
- **Hypothesis:** BF16-LoRA r=32 on 6,940-example Corpus v4 (full Rig ISA + stdlib + casts + loops + repairs) + COMPACT-32k + ngram-simple pushes 1.5B accuracy and verified/s dramatically past exp006b (7/20, 0.423).
- **Config:** `{"hf": null, "model_path": "checkpoints/colab_gguf/rai-1.5b-lora-v4-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple", "ctx": 4096, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp008a_rai_1.5b_lora_v4_q4km.json`
- **Analysis:** compile_errs=15, oracle_errs=6, scope_errs=1, runtime_errs=2.
- **Next lead:** 

### `exp008b_rai_1.5b_lora_v4_ngram_cache` — Rai-Nano-1.5B LoRA-v4 COMPACT-32k Q4_K_M + ngram-simple,ngram-cache (`dev`, `measured`)
- **Timestamp:** `2026-11-30T23:51:07Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 2.9 of 16 cores, gpu draws 45 of 240 W, no game, no memory pressure`
- **Hypothesis:** Chaining static Rig training-corpus ngram-cache behind ngram-simple drafts Rig idioms even on greenfield implement tasks with 0 extra VRAM.
- **Config:** `{"hf": null, "model_path": "checkpoints/colab_gguf/rai-1.5b-lora-v4-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp008b_rai_1.5b_lora_v4_ngram_cache.json`
- **Analysis:** compile_errs=16, oracle_errs=6, scope_errs=0, runtime_errs=2.
- **Next lead:** 

### `exp008c_rai_1.5b_lora_v4_q3km` — Rai-Nano-1.5B LoRA-v4 COMPACT-32k Q3_K_M + ngram-simple (`dev`, `measured`)
- **Timestamp:** `2026-11-30T23:51:24Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.8 of 16 cores, gpu draws 42 of 240 W, no game, no memory pressure`
- **Hypothesis:** 3-bit Q3_K_M (669 MB) cuts GDDR6 traffic further while testing whether Rig SSA accuracy survives 3-bit quantization.
- **Config:** `{"hf": null, "model_path": "checkpoints/colab_gguf/rai-1.5b-lora-v4-v32k-q3_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple", "ctx": 4096, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp008c_rai_1.5b_lora_v4_q3km.json`
- **Analysis:** compile_errs=19, oracle_errs=3, scope_errs=0, runtime_errs=2.
- **Next lead:** 

### `exp008d_rai_1.5b_lora_v4_q2k` — Rai-Nano-1.5B LoRA-v4 COMPACT-32k Q2_K + ngram-simple (`dev`, `measured`)
- **Timestamp:** `2026-11-30T23:51:42Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.9 of 16 cores, gpu draws 47 of 240 W, no game, no memory pressure`
- **Hypothesis:** 2-bit Q2_K (521 MB) tests the sub-3-bit Pareto cliff on specialized Rig SSA.
- **Config:** `{"hf": null, "model_path": "checkpoints/colab_gguf/rai-1.5b-lora-v4-v32k-q2_k.gguf", "draft_model": null, "spec_type": "ngram-simple", "ctx": 4096, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp008d_rai_1.5b_lora_v4_q2k.json`
- **Analysis:** compile_errs=24, oracle_errs=6, scope_errs=7, runtime_errs=0.
- **Next lead:** 

### `exp008e_rai_1.5b_v4_q3km_ngram_cache` — Rai-Nano-1.5B LoRA-v4 COMPACT-32k Q3_K_M + ngram-simple,ngram-cache (`dev`, `measured`)
- **Timestamp:** `2026-11-30T23:52:39Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.4 of 16 cores, gpu draws 36 of 240 W, no game, no memory pressure`
- **Hypothesis:** Composing lossless Q3_K_M (2.9 GiB VRAM) with 144KB static Rig ngram-cache pushes tok/s >650 and verified/s >0.70.
- **Config:** `{"hf": null, "model_path": "checkpoints/colab_gguf/rai-1.5b-lora-v4-v32k-q3_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp008e_rai_1.5b_v4_q3km_ngram_cache.json`
- **Analysis:** compile_errs=17, oracle_errs=7, scope_errs=0, runtime_errs=2.
- **Next lead:** 

### `exp008f_rai_1.5b_v4_q3km_adaptive_k4_cache` — Rai-Nano-1.5B LoRA-v4 COMPACT-32k Q3_K_M + Adaptive-K4 + ngram-cache (`dev`, `measured`)
- **Timestamp:** `2026-11-30T23:53:03Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.1 of 16 cores, gpu draws 51 of 240 W, no game, no memory pressure`
- **Hypothesis:** Adaptive-K4 (K=1 attempt 1 at ~650 tok/s, K=4 rigc-filtered parallel repair on attempt 2) converts attempt-2 compile errors into passes while preserving sub-second speed.
- **Config:** `{"hf": null, "model_path": "checkpoints/colab_gguf/rai-1.5b-lora-v4-v32k-q3_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 8192, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp008f_rai_1.5b_v4_q3km_adaptive_k4_cache.json`
- **Analysis:** compile_errs=17, oracle_errs=7, scope_errs=0, runtime_errs=2.
- **Next lead:** 

### `exp008g_rai_1.5b_v4_q3km_kvq4_cache` — Rai-Nano-1.5B LoRA-v4 COMPACT-32k Q3_K_M + KV-q4_0 + ngram-cache (`dev`, `measured`)
- **Timestamp:** `2026-11-30T23:53:42Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 2.3 of 16 cores, gpu draws 47 of 240 W, no game, no memory pressure`
- **Hypothesis:** RESEARCH.md §4.6 quantized KV cache (q4_0) slashes VRAM footprint while preserving 7/20 pass rate and >600 tok/s.
- **Config:** `{"hf": null, "model_path": "checkpoints/colab_gguf/rai-1.5b-lora-v4-v32k-q3_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "q4_0/q4_0", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp008g_rai_1.5b_v4_q3km_kvq4_cache.json`
- **Analysis:** compile_errs=0, oracle_errs=0, scope_errs=44, runtime_errs=0.
- **Next lead:** 

### `exp008h_rai_1.5b_v4_q3km_ngram_n3_m24` — Rai-Nano-1.5B LoRA-v4 COMPACT-32k Q3_K_M + ngram-cache (n=3,m=24) (`dev`, `measured`)
- **Timestamp:** `2026-11-30T23:53:58Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.7 of 16 cores, gpu draws 45 of 240 W, no game, no memory pressure`
- **Hypothesis:** Shorter 3-token trigger (n=3) and longer 24-token draft (m=24) further accelerate Rig SSA token acceptance.
- **Config:** `{"hf": null, "model_path": "checkpoints/colab_gguf/rai-1.5b-lora-v4-v32k-q3_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp008h_rai_1.5b_v4_q3km_ngram_n3_m24.json`
- **Analysis:** compile_errs=17, oracle_errs=7, scope_errs=0, runtime_errs=2.
- **Next lead:** 

### `exp009a_rai_1.5b_soup_v1v4_q4km` — Rai-Nano-1.5B Soup(0.5 v1 + 0.5 v4) COMPACT-32k Q4_K_M + ngram-cache (`dev`, `measured`)
- **Timestamp:** `2026-11-30T23:55:22Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.9 of 16 cores, gpu draws 40 of 240 W, no game, no memory pressure`
- **Hypothesis:** Model Soup of SFT-v1 (7/20) + LoRA-v4 (7/20, union 10/20) recovers both sets of solved tasks and lifts pass rate + verified/s cleanly.
- **Config:** `{"hf": null, "model_path": "checkpoints/rai_1.5b_soup_v1v4/gguf/rai-1.5b-soup-v1v4-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp009a_rai_1.5b_soup_v1v4_q4km.json`
- **Analysis:** compile_errs=18, oracle_errs=7, scope_errs=0, runtime_errs=0.
- **Next lead:** 

### `exp009b_rai_1.5b_wise_v4_065_q4km` — Rai-Nano-1.5B WiSE-FT(0.65 v4) COMPACT-32k Q4_K_M + ngram-cache (`dev`, `measured`)
- **Timestamp:** `2026-11-30T23:56:15Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.7 of 16 cores, gpu draws 36 of 240 W, no game, no memory pressure`
- **Hypothesis:** WiSE-FT adapter scaling (0.65x) reduces SFT overfitting (val=0.0081) and restores pretrained algorithmic generalization + attempt-2 repair diversity.
- **Config:** `{"hf": null, "model_path": "checkpoints/rai_1.5b_wise_v4_065/gguf/rai-1.5b-wise-v4-065-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp009b_rai_1.5b_wise_v4_065_q4km.json`
- **Analysis:** compile_errs=24, oracle_errs=5, scope_errs=0, runtime_errs=0.
- **Next lead:** 

### `exp009c_rai_1.5b_soup_v1v4_q8_0` — Rai-Nano-1.5B Soup(0.5 v1 + 0.5 v4) COMPACT-32k Q8_0 + ngram-cache (`dev`, `measured`)
- **Timestamp:** `2026-11-30T23:56:32Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.1 of 16 cores, gpu draws 44 of 240 W, no game, no memory pressure`
- **Hypothesis:** Under batch-24 speculative verification, Q8_0 eliminates 4-bit precision loss on Rig SSA while maintaining high verified/s in ~3.5 GiB VRAM.
- **Config:** `{"hf": null, "model_path": "checkpoints/rai_1.5b_soup_v1v4/gguf/rai-1.5b-soup-v1v4-v32k-q8_0.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp009c_rai_1.5b_soup_v1v4_q8_0.json`
- **Analysis:** compile_errs=19, oracle_errs=9, scope_errs=0, runtime_errs=0.
- **Next lead:** 

### `exp009d_rai_1.5b_v4_q4km_n3_m24` — Rai-Nano-1.5B LoRA-v4 COMPACT-32k Q4_K_M + ngram-cache (n=3,m=24) (`dev`, `measured`)
- **Timestamp:** `2026-11-30T23:57:22Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 2.9 of 16 cores, gpu draws 36 of 240 W, no game, no memory pressure`
- **Hypothesis:** Tuning ngram-simple,ngram-cache to n=3, m=24 on Q4_K_M champion pushes verified/s past 0.70 while keeping lossless 7/20.
- **Config:** `{"hf": null, "model_path": "checkpoints/colab_gguf/rai-1.5b-lora-v4-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp009d_rai_1.5b_v4_q4km_n3_m24.json`
- **Analysis:** compile_errs=16, oracle_errs=6, scope_errs=0, runtime_errs=2.
- **Next lead:** 

### `exp009e_rai_1.5b_v4_q4km_gbnf` — Rai-Nano-1.5B LoRA-v4 COMPACT-32k Q4_K_M + GBNF + ngram-cache (`dev`, `measured`)
- **Timestamp:** `2026-11-30T23:57:33Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.2 of 16 cores, gpu draws 51 of 240 W, no game, no memory pressure`
- **Hypothesis:** RESEARCH.md §1.1: While GBNF failed on unmodified models (Exp 001), pairing GBNF with a Rig-trained specialist eliminates syntax/missing_terminator errors on eval_dev_v2.
- **Config:** `{"hf": null, "model_path": "checkpoints/colab_gguf/rai-1.5b-lora-v4-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "f16/f16", "prompt": "nano", "grammar": "body-or-clarify", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp009e_rai_1.5b_v4_q4km_gbnf.json`
- **Analysis:** compile_errs=0, oracle_errs=0, scope_errs=0, runtime_errs=0.
- **Next lead:** 

### `exp009f_rai_1.5b_v4_q4km_ak4_t075` — Rai-Nano-1.5B LoRA-v4 COMPACT-32k Q4_K_M + Adaptive-K4 (t=0.75) + ngram-cache (`dev`, `measured`)
- **Timestamp:** `2026-11-30T23:57:57Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.9 of 16 cores, gpu draws 45 of 240 W, no game, no memory pressure`
- **Hypothesis:** Higher sampling temperature (0.75) overcomes SFT entropy collapse on attempt-2 Adaptive-K4 parallel repairs.
- **Config:** `{"hf": null, "model_path": "checkpoints/colab_gguf/rai-1.5b-lora-v4-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 8192, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp009f_rai_1.5b_v4_q4km_ak4_t075.json`
- **Analysis:** compile_errs=16, oracle_errs=6, scope_errs=0, runtime_errs=2.
- **Next lead:** 

### `exp010a_rai_3b_lora_v4_q4km_base` — Rai-Nano-3B LoRA-v4 COMPACT-32k Q4_K_M (`dev`, `measured`)
- **Timestamp:** `2026-12-01T00:02:52Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.2 of 16 cores, gpu draws 36 of 240 W, no game, no memory pressure`
- **Hypothesis:** 3B BF16-LoRA r=32 on 6,940-example Corpus v4 + COMPACT-32k breaks past 1.5B's 7/20 ceiling while staying fast in ~4 GiB VRAM.
- **Config:** `{"hf": null, "model_path": "checkpoints/colab_gguf/rai-3b-lora-v4-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "none", "ctx": 4096, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp010a_rai_3b_lora_v4_q4km_base.json`
- **Analysis:** compile_errs=14, oracle_errs=10, scope_errs=0, runtime_errs=0.
- **Next lead:** 

### `exp010b_rai_3b_lora_v4_q4km_ngram_cache` — Rai-Nano-3B LoRA-v4 COMPACT-32k Q4_K_M + ngram-simple,ngram-cache (`dev`, `measured`)
- **Timestamp:** `2026-12-01T00:03:11Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.8 of 16 cores, gpu draws 42 of 240 W, no game, no memory pressure`
- **Hypothesis:** Zero-VRAM 144KB static Rig ngram-cache + ngram-simple multiplies 3B decode speed ~3x with identical lossless accuracy.
- **Config:** `{"hf": null, "model_path": "checkpoints/colab_gguf/rai-3b-lora-v4-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp010b_rai_3b_lora_v4_q4km_ngram_cache.json`
- **Analysis:** compile_errs=14, oracle_errs=10, scope_errs=0, runtime_errs=0.
- **Next lead:** 

### `exp010c_rai_3b_lora_v4_q4km_spec05b` — Rai-Nano-3B-v32k Q4_K_M + 0.5B-v32k GPU draft + ngram-simple (`dev`, `measured`)
- **Timestamp:** `2026-12-01T00:03:38Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.8 of 16 cores, gpu draws 43 of 240 W, no game, no memory pressure`
- **Hypothesis:** Matched-distribution (both v4 COMPACT-32k, 6x size ratio) 0.5B draft + ngram-simple accelerates 3B even on novel non-repetitive Rig tokens.
- **Config:** `{"hf": null, "model_path": "checkpoints/colab_gguf/rai-3b-lora-v4-v32k-q4_k_m.gguf", "draft_model": "checkpoints/colab_gguf/rai-0.5b-lora-v4-v32k-q4_k_m.gguf", "spec_type": "ngram-simple,draft-simple", "ctx": 4096, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp010c_rai_3b_lora_v4_q4km_spec05b.json`
- **Analysis:** compile_errs=12, oracle_errs=8, scope_errs=0, runtime_errs=0.
- **Next lead:** 

### `exp010d_rai_3b_lora_v4_q3km_ngram_cache` — Rai-Nano-3B LoRA-v4 COMPACT-32k Q3_K_M + ngram-simple,ngram-cache (`dev`, `measured`)
- **Timestamp:** `2026-12-01T00:03:52Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.6 of 16 cores, gpu draws 45 of 240 W, no game, no memory pressure`
- **Hypothesis:** 3-bit Q3_K_M on 3B saves ~400 MiB VRAM while testing whether 3B tolerates Q3_K_M better than 1.5B.
- **Config:** `{"hf": null, "model_path": "checkpoints/colab_gguf/rai-3b-lora-v4-v32k-q3_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp010d_rai_3b_lora_v4_q3km_ngram_cache.json`
- **Analysis:** compile_errs=0, oracle_errs=0, scope_errs=44, runtime_errs=0.
- **Next lead:** 

### `exp010e_rai_3b_lora_v4_q4km_ak4_cache` — Rai-Nano-3B LoRA-v4 COMPACT-32k Q4_K_M + Adaptive-K4 + ngram-cache (`dev`, `measured`)
- **Timestamp:** `2026-12-01T00:05:06Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.9 of 16 cores, gpu draws 36 of 240 W, no game, no memory pressure`
- **Hypothesis:** Adaptive-K4 (K=1 attempt 1 at 518 tok/s, K=4 rigc-filtered parallel repair on attempt 2) converts 3B's remaining compile errors into passes.
- **Config:** `{"hf": null, "model_path": "checkpoints/colab_gguf/rai-3b-lora-v4-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 8192, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp010e_rai_3b_lora_v4_q4km_ak4_cache.json`
- **Analysis:** compile_errs=14, oracle_errs=10, scope_errs=0, runtime_errs=0.
- **Next lead:** 

### `exp011a_wsp_1.5b_causal_graft` — WSP §7.1 Causal-Graft(SFT-v1 -> LoRA-v4) 1.5B COMPACT-32k Q4_K_M + ngram-cache (`dev`, `measured`)
- **Timestamp:** `2026-12-01T00:07:48Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.8 of 16 cores, gpu draws 36 of 240 W, no game, no memory pressure`
- **Hypothesis:** Track 7 WSP §7.1: Causal activation patching localizes winning (layer, attn/mlp) modules of SFT-v1 and grafts them surgically into LoRA-v4, outperforming naive 50/50 Model Soup (exp009a: 7/20, 0.609).
- **Config:** `{"hf": null, "model_path": "checkpoints/wsp_1.5b_causal_graft_v1_to_v4/gguf/wsp-1.5b-graft-v1v4-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp011a_wsp_1.5b_causal_graft.json`
- **Analysis:** compile_errs=12, oracle_errs=6, scope_errs=0, runtime_errs=4.
- **Next lead:** 

### `exp011b_wsp_0.5b_surgical_mlp64` — WSP §7.3 Surgical-MLP64 (<0.05% weights) 0.5B-v32k Q4_K_M + ngram-cache (`dev`, `measured`)
- **Timestamp:** `2026-12-01T00:10:02Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.2 of 16 cores, gpu draws 36 of 240 W, no game, no memory pressure`
- **Hypothesis:** Track 7 WSP §7.3 (Takehi et al. Exp 8): editing only 64 selective mlp.down_proj columns (<0.05% weights) recovers lost clarify detection (0/4 -> 3-4/4) on 0.5B while preserving 4/20 code pass and ~950 tok/s.
- **Config:** `{"hf": null, "model_path": "checkpoints/wsp_0.5b_surgical_mlp64/gguf/wsp-0.5b-mlp64-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp011b_wsp_0.5b_surgical_mlp64.json`
- **Analysis:** compile_errs=18, oracle_errs=10, scope_errs=2, runtime_errs=0.
- **Next lead:** 

### `exp011c_wsp_0.5b_causal_recover_clarify` — WSP §7.2 Causal-Graft(Base->0.5B-v4) COMPACT-32k Q4_K_M + ngram-cache (`dev`, `measured`)
- **Timestamp:** `2026-12-01T00:11:07Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.7 of 16 cores, gpu draws 36 of 240 W, no game, no memory pressure`
- **Hypothesis:** Track 7 WSP §7.2: grafting only top-3 causal clarify modules from Base 0.5B into 0.5B LoRA-v4 recovers clarify detection while keeping Rig SSA mastery.
- **Config:** `{"hf": null, "model_path": "checkpoints/wsp_0.5b_recover_clarify/gguf/wsp-0.5b-recclar-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp011c_wsp_0.5b_causal_recover_clarify.json`
- **Analysis:** compile_errs=22, oracle_errs=12, scope_errs=0, runtime_errs=0.
- **Next lead:** 

### `exp011d_wsp_1.5b_base_graft` — WSP §7.2 Causal-Graft(Base->WSP-1.5B) COMPACT-32k Q4_K_M + ngram-cache (`dev`, `measured`)
- **Timestamp:** `2026-12-01T00:13:37Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.8 of 16 cores, gpu draws 36 of 240 W, no game, no memory pressure`
- **Hypothesis:** Restoring top-3 causal Base modules into WSP-1.5B (8/20) reduces SFT forgetting and improves unseen generalization.
- **Config:** `{"hf": null, "model_path": "checkpoints/wsp_1.5b_base_graft/gguf/wsp-1.5b-basegraft-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp011d_wsp_1.5b_base_graft.json`
- **Analysis:** compile_errs=11, oracle_errs=7, scope_errs=0, runtime_errs=4.
- **Next lead:** 

### `exp012a_rai_7b_lora_v4_v32k_ngram_cache` — Rai-7B-Compact LoRA-v4 COMPACT-32k Q4_K_M + ngram-cache (`dev`, `measured`)
- **Timestamp:** `2026-12-01T00:20:25Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.5 of 16 cores, gpu draws 36 of 240 W, no game, no memory pressure`
- **Hypothesis:** COMPACT-32k drops ~850M dead untied embed/lm_head params on 7B (4.7G->3.9G), fitting 7B LoRA-v4 + q8_0 KV + ngram-cache under 8 GB RTX 3070 with major accuracy and speed jumps over 3B and unmod 7B.
- **Config:** `{"hf": null, "model_path": "checkpoints/colab_gguf/rai-7b-lora-v4-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp012a_rai_7b_lora_v4_v32k_ngram_cache.json`
- **Analysis:** compile_errs=8, oracle_errs=9, scope_errs=0, runtime_errs=0.
- **Next lead:** 

### `exp012b_rai_7b_v32k_draft_0.5b_wsp` — Rai-7B-Compact Q4_K_M + matched WSP-0.5B-MLP64-v32k GPU draft (draft-simple) (`dev`, `measured`)
- **Timestamp:** `2026-12-01T00:21:21Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.9 of 16 cores, gpu draws 39 of 240 W, no game, no memory pressure`
- **Hypothesis:** 14x target:draft ratio (3.9G 7B + 267M WSP-0.5B-MLP64) with identical COMPACT-32k vocab, Corpus v4 training, and 4/4 clarify accelerates 7B decode and verified/s under 8 GB VRAM.
- **Config:** `{"hf": null, "model_path": "checkpoints/colab_gguf/rai-7b-lora-v4-v32k-q4_k_m.gguf", "draft_model": "checkpoints/wsp_0.5b_surgical_mlp64/gguf/wsp-0.5b-mlp64-v32k-q4_k_m.gguf", "spec_type": "draft-simple", "ctx": 3072, "kv": "q8_0/q8_0", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp012b_rai_7b_v32k_draft_0.5b_wsp.json`
- **Analysis:** compile_errs=9, oracle_errs=5, scope_errs=0, runtime_errs=1.
- **Next lead:** 

### `exp012c_rai_7b_v32k_ngram_plus_draft05b` — Rai-7B-Compact Q4_K_M + chained ngram-simple,ngram-cache,draft-simple (WSP-0.5B) (`dev`, `measured`)
- **Timestamp:** `2026-12-01T00:22:19Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 3.7 of 16 cores, gpu draws 37 of 240 W, no game, no memory pressure`
- **Hypothesis:** Chaining zero-cost CPU ngram-simple,ngram-cache ahead of matched WSP-0.5B GPU draft gets best of both: 300+ tok/s on Rig boilerplate plus neural drafting on novel arithmetic/control-flow spans.
- **Config:** `{"hf": null, "model_path": "checkpoints/colab_gguf/rai-7b-lora-v4-v32k-q4_k_m.gguf", "draft_model": "checkpoints/wsp_0.5b_surgical_mlp64/gguf/wsp-0.5b-mlp64-v32k-q4_k_m.gguf", "spec_type": "ngram-simple,ngram-cache,draft-simple", "ctx": 3072, "kv": "q8_0/q8_0", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp012c_rai_7b_v32k_ngram_plus_draft05b.json`
- **Analysis:** compile_errs=10, oracle_errs=7, scope_errs=0, runtime_errs=0.
- **Next lead:** 

### `exp012e_rai_7b_v32k_ngram_n3_m24` — Rai-7B-Compact Q4_K_M + ngram-cache (n=3, m=24) (`dev`, `measured`)
- **Timestamp:** `2026-12-01T00:23:06Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 2.7 of 16 cores, gpu draws 60 of 240 W, no game, no memory pressure`
- **Hypothesis:** Because 7B verify cost (~14ms) is 3.5x heavier than 1.5B, proposing up to m=24 tokens with n=3 from our 144KB Rig n-gram cache amortizes verify cost better and raises 7B tok/s and verified/s.
- **Config:** `{"hf": null, "model_path": "checkpoints/colab_gguf/rai-7b-lora-v4-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp012e_rai_7b_v32k_ngram_n3_m24.json`
- **Analysis:** compile_errs=10, oracle_errs=7, scope_errs=0, runtime_errs=0.
- **Next lead:** 

### `exp012d_rai_7b_v32k_adaptive_k4_cache` — Rai-7B-Compact Q4_K_M + Adaptive-K4 (t=0.7) + ngram-cache (`dev`, `measured`)
- **Timestamp:** `2026-12-01T00:23:58Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 2.0 of 16 cores, gpu draws 45 of 240 W, no game, no memory pressure`
- **Hypothesis:** Rai-7B-Compact has multiple near-miss failures (already lifted 11->12 on repair and 12->13 on batched verify); Adaptive-K4 (K=1 greedy attempt 1, K=4 batched t=0.7 only on failed attempt 2) lifts pass@B to 14+/20 while keeping high verified/s under 8 GB.
- **Config:** `{"hf": null, "model_path": "checkpoints/colab_gguf/rai-7b-lora-v4-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 6144, "kv": "q8_0/q8_0", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp012d_rai_7b_v32k_adaptive_k4_cache.json`
- **Analysis:** compile_errs=8, oracle_errs=9, scope_errs=0, runtime_errs=0.
- **Next lead:** 

### `exp013a_rai_3b_rlvr_v1_drgrpo` — Rai-Nano-3B RLVR-v1 (easy scalar pool, 11/120 active updates) + ngram-cache (`dev`, `measured`)
- **Timestamp:** `2026-12-01T00:30:40Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.3 of 16 cores, gpu draws 37 of 240 W, no game, no memory pressure`
- **Hypothesis:** RLVR-v1 on 12 scalar i64 tasks had 91% pass rate at start (only 11/120 non-zero variance steps); measure whether light on-policy Dr. GRPO lifts 3B above 8/20 or proves the need for harder AZR-calibrated RLVR-v2.
- **Config:** `{"hf": null, "model_path": "checkpoints/colab_gguf/rai-3b-rlvr-drgrpo-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp013a_rai_3b_rlvr_v1_drgrpo.json`
- **Analysis:** compile_errs=10, oracle_errs=9, scope_errs=1, runtime_errs=0.
- **Next lead:** 

### `exp013a2_rai_3b_rlvr_v1_n4_m24` — Rai-Nano-3B RLVR-v1 + ngram-cache (n=4, m=24) (`dev`, `measured`)
- **Timestamp:** `2026-12-01T00:31:46Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.5 of 16 cores, gpu draws 38 of 240 W, no game, no memory pressure`
- **Hypothesis:** Keeping precise n=4 matching while raising draft length m=16->24 lets the 144KB static Rig cache propose full 2-line SSA idioms per verify step, boosting tok/s and verified/s above 0.785.
- **Config:** `{"hf": null, "model_path": "checkpoints/colab_gguf/rai-3b-rlvr-drgrpo-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp013a2_rai_3b_rlvr_v1_n4_m24.json`
- **Analysis:** compile_errs=10, oracle_errs=11, scope_errs=1, runtime_errs=0.
- **Next lead:** 

### `exp013a3_rai_3b_rlvr_v1_n4_m12` — Rai-Nano-3B RLVR-v1 + ngram-cache (n=4, m=12) (`dev`, `measured`)
- **Timestamp:** `2026-12-01T00:32:21Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.8 of 16 cores, gpu draws 37 of 240 W, no game, no memory pressure`
- **Hypothesis:** Completing the m in {12, 16, 24} sweep at n=4 on GA104: shorter m=12 reduces wasted verify FLOPs on rejected tail tokens vs m=16.
- **Config:** `{"hf": null, "model_path": "checkpoints/colab_gguf/rai-3b-rlvr-drgrpo-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp013a3_rai_3b_rlvr_v1_n4_m12.json`
- **Analysis:** compile_errs=9, oracle_errs=10, scope_errs=1, runtime_errs=0.
- **Next lead:** 

### `exp013b_rai_3b_rlvr_v1_egca` — Rai-Nano-3B RLVR-v1 EGCA (SSA-line credit, 10/120 active updates) + ngram-cache (`dev`, `measured`)
- **Timestamp:** `2026-12-01T00:37:54Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.0 of 16 cores, gpu draws 37 of 240 W, no game, no memory pressure`
- **Hypothesis:** RESEARCH.md §6.4 controlled A/B against exp013a (identical seed=42, init=3B-LoRA-v4, lr=1.5e-5, G=6): concentrating negative advantage on exact rigc offending SSA lines outperforms uniform Dr. GRPO.
- **Config:** `{"hf": null, "model_path": "checkpoints/colab_gguf/rai-3b-rlvr-egca-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp013b_rai_3b_rlvr_v1_egca.json`
- **Analysis:** compile_errs=12, oracle_errs=10, scope_errs=0, runtime_errs=0.
- **Next lead:** 

### `exp014a_wsp_1.5b_imatrix_iq4xs` — WSP-1.5B-v32k Rig-imatrix IQ4_XS (707 MB) + ngram-cache (`dev`, `measured`)
- **Timestamp:** `2026-12-01T00:39:54Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.8 of 16 cores, gpu draws 37 of 240 W, no game, no memory pressure`
- **Hypothesis:** RESEARCH.md §2.4/2.5: Training-only Rig-domain imatrix IQ4_XS shrinks 1.5B-WSP from 793->707 MB while preserving 8/20 pass@1 and boosting tok/s and verified/s over Q4_K_M (0.654).
- **Config:** `{"hf": null, "model_path": "checkpoints/wsp_1.5b_imatrix/wsp-1.5b-v32k-iq4_xs.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp014a_wsp_1.5b_imatrix_iq4xs.json`
- **Analysis:** compile_errs=14, oracle_errs=8, scope_errs=0, runtime_errs=0.
- **Next lead:** 

### `exp014b_wsp_1.5b_imatrix_iq3m` — WSP-1.5B-v32k Rig-imatrix IQ3_M (593 MB, 3.65 bpw) + ngram-cache (`dev`, `measured`)
- **Timestamp:** `2026-12-01T00:40:20Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.6 of 16 cores, gpu draws 36 of 240 W, no game, no memory pressure`
- **Hypothesis:** Testing whether training-only Rig-domain imatrix rescues sub-4-bit IQ3_M (3.65 bpw, 593 MB) on 1.5B-WSP where uncalibrated Q3_K_M dropped accuracy, pushing verified/s past 0.856.
- **Config:** `{"hf": null, "model_path": "checkpoints/wsp_1.5b_imatrix/wsp-1.5b-v32k-iq3_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp014b_wsp_1.5b_imatrix_iq3m.json`
- **Analysis:** compile_errs=20, oracle_errs=7, scope_errs=0, runtime_errs=0.
- **Next lead:** 

### `exp014c_wsp_0.5b_imatrix_iq4xs` — WSP §7.3 Surgical-MLP64 0.5B-v32k Rig-imatrix IQ4_XS (221 MB) + ngram-cache (`dev`, `measured`)
- **Timestamp:** `2026-12-01T00:41:10Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.8 of 16 cores, gpu draws 54 of 240 W, no game, no memory pressure`
- **Hypothesis:** Training-only Rig-domain imatrix IQ4_XS shrinks WSP-0.5B-MLP64 from 267->221 MB while preserving 5/20 code + 4/4 clarify (0 FP) and pushing speed past 1,200 tok/s.
- **Config:** `{"hf": null, "model_path": "checkpoints/wsp_0.5b_imatrix/wsp-0.5b-v32k-iq4_xs.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp014c_wsp_0.5b_imatrix_iq4xs.json`
- **Analysis:** compile_errs=15, oracle_errs=15, scope_errs=2, runtime_errs=0.
- **Next lead:** 

### `exp013c_rai_3b_rlv2_drgrpo` — Rai-Nano-3B RLVR-v2 Dr. GRPO (11 hard mem/f32/bool/repair ELF oracles, 19 updates) + ngram-cache (`dev`, `measured`)
- **Timestamp:** `2026-12-01T00:43:04Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.1 of 16 cores, gpu draws 44 of 240 W, no game, no memory pressure`
- **Hypothesis:** AZR-difficulty-calibrated RLVR-v2 (51.9% initial pass rate, 19 active updates across mem/f32/bool/div/repair tasks) pushes 3B beyond 10/20 and lifts verified/s over RLVR-v1 (0.785).
- **Config:** `{"hf": null, "model_path": "checkpoints/colab_gguf/rai-3b-rlv2-drgrpo-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp013c_rai_3b_rlv2_drgrpo.json`
- **Analysis:** compile_errs=12, oracle_errs=8, scope_errs=0, runtime_errs=0.
- **Next lead:** 

### `exp014d_rai_3b_rlvr_imatrix_iq4xs` — Rai-Nano-3B RLVR-v1 Rig-imatrix IQ4_XS (1.5 GB) + ngram-cache (`dev`, `measured`)
- **Timestamp:** `2026-12-01T00:46:51Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.8 of 16 cores, gpu draws 36 of 240 W, no game, no memory pressure`
- **Hypothesis:** Training-only Rig-domain imatrix IQ4_XS shrinks 3B-RLVR from 1.7->1.5 GB while preserving 10/20 + 4/4 clarify (0 FP) and pushing 3B verified/s past 0.856 (new overall champ!).
- **Config:** `{"hf": null, "model_path": "checkpoints/colab_gguf/rai-3b-rlvr-drgrpo-v32k-iq4_xs.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp014d_rai_3b_rlvr_imatrix_iq4xs.json`
- **Analysis:** compile_errs=15, oracle_errs=11, scope_errs=0, runtime_errs=0.
- **Next lead:** 

### `exp014e_rai_7b_compact_imatrix_iq4xs` — Rai-7B-Compact Rig-imatrix IQ4_XS (3.4 GB) + ngram-cache (`dev`, `measured`)
- **Timestamp:** `2026-12-01T00:51:32Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 2.9 of 16 cores, gpu draws 39 of 240 W, no game, no memory pressure`
- **Hypothesis:** Training-only Rig-domain imatrix IQ4_XS shrinks Rai-7B-Compact from 3.9->3.4 GB (1.3 GB smaller than unmod 7B!), saving ~500 MiB VRAM and boosting 7B tok/s and verified/s while preserving 12/20 accuracy.
- **Config:** `{"hf": null, "model_path": "checkpoints/colab_gguf/rai-7b-lora-v4-v32k-iq4_xs.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp014e_rai_7b_compact_imatrix_iq4xs.json`
- **Analysis:** compile_errs=6, oracle_errs=12, scope_errs=0, runtime_errs=0.
- **Next lead:** 

### `exp013d_rai_3b_rlvr_v1_adaptive_k4` — Rai-Nano-3B RLVR-v1 Q4_K_M + Adaptive-K4 (t=0.75) + ngram-cache (`dev`, `measured`)
- **Timestamp:** `2026-12-01T00:52:27Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 2.4 of 16 cores, gpu draws 40 of 240 W, no game, no memory pressure`
- **Hypothesis:** Test whether RLVR policy updates unlock attempt-2 Adaptive-K4 (K=1 greedy attempt 1, K=4 t=0.75 repair on failed attempt 2) to lift 3B RLVR-v1 past 10/20.
- **Config:** `{"hf": null, "model_path": "checkpoints/colab_gguf/rai-3b-rlvr-drgrpo-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 8192, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp013d_rai_3b_rlvr_v1_adaptive_k4.json`
- **Analysis:** compile_errs=9, oracle_errs=11, scope_errs=0, runtime_errs=0.
- **Next lead:** 

### `exp013e_rai_3b_rlv2_egca` — Rai-Nano-3B RLVR-v2 EGCA (SSA-line credit, 11 hard mem/f32/bool/repair ELF oracles, 21 updates) + ngram-cache (`dev`, `measured`)
- **Timestamp:** `2026-12-01T00:55:24Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.6 of 16 cores, gpu draws 41 of 240 W, no game, no memory pressure`
- **Hypothesis:** RESEARCH.md §6.4 controlled A/B on hard RLVR-v2 pool against exp013c (identical seed=42, G=8, temp=1.0): SSA-line credit assignment lifts 3B beyond 10/20 or beats uniform Dr. GRPO on verified/s.
- **Config:** `{"hf": null, "model_path": "checkpoints/colab_gguf/rai-3b-rlv2-egca-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp013e_rai_3b_rlv2_egca.json`
- **Analysis:** compile_errs=12, oracle_errs=8, scope_errs=0, runtime_errs=0.
- **Next lead:** 

### `exp015a_rai_7b_compact_prompt_v2` — Rai-7B-Compact Q4_K_M + cached ISA prompt-v2 + ngram-cache (`dev`, `measured`)
- **Timestamp:** `2026-12-01T01:02:32Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.7 of 16 cores, gpu draws 36 of 240 W, no game, no memory pressure`
- **Hypothesis:** Prefix-cached ISA cheat-sheet (prompt_version=v2, amortized to ~0ms via --cache-reuse 64) eliminates remaining Rig compile errors (bool->i64, load8.i64, std calls) on Rai-7B-Compact, jumping accuracy from 12/20 to 15+/20!
- **Config:** `{"hf": null, "model_path": "checkpoints/colab_gguf/rai-7b-lora-v4-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "v2", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp015a_rai_7b_compact_prompt_v2.json`
- **Analysis:** compile_errs=8, oracle_errs=6, scope_errs=2, runtime_errs=0.
- **Next lead:** 

### `exp015b_rai_3b_rlvr_prompt_v2` — Rai-Nano-3B RLVR-v1 Q4_K_M + cached ISA prompt-v2 + ngram-cache (`dev`, `measured`)
- **Timestamp:** `2026-12-01T01:02:52Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.8 of 16 cores, gpu draws 38 of 240 W, no game, no memory pressure`
- **Hypothesis:** Prefix-cached ISA cheat-sheet (prompt_version=v2) eliminates remaining Rig syntax/type errors on 3B-RLVR while keeping ~540 tok/s via --cache-reuse 64.
- **Config:** `{"hf": null, "model_path": "checkpoints/colab_gguf/rai-3b-rlvr-drgrpo-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "f16/f16", "prompt": "v2", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp015b_rai_3b_rlvr_prompt_v2.json`
- **Analysis:** compile_errs=19, oracle_errs=7, scope_errs=0, runtime_errs=0.
- **Next lead:** 

### `exp015c_rai_7b_compact_escalate_nano_v2` — Rai-7B-Compact Q4_K_M + progressive prompt escalation (nano->v2 on repair) + ngram-cache (`dev`, `measured`)
- **Timestamp:** `2026-12-01T01:05:14Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.8 of 16 cores, gpu draws 36 of 240 W, no game, no memory pressure`
- **Hypothesis:** Fast-path nano prompt on attempt 1 (solving 11/20 fast) escalating to full Rig ISA v2 spec only on attempt-2 repair captures the 14/20 union of nano and v2 at higher verified/s and 0 extra VRAM.
- **Config:** `{"hf": null, "model_path": "checkpoints/colab_gguf/rai-7b-lora-v4-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp015c_rai_7b_compact_escalate_nano_v2.json`
- **Analysis:** compile_errs=7, oracle_errs=9, scope_errs=0, runtime_errs=1.
- **Next lead:** 

### `exp013f_rai_7b_rlv2_egca_nano` — Rai-7B-Compact EGCA RLVR-v2 (29 updates on hard mem/f32/bool/repair ELF oracles) + nano + ngram-cache (`dev`, `measured`)
- **Timestamp:** `2026-12-01T01:10:43Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 2.1 of 16 cores, gpu draws 37 of 240 W, no game, no memory pressure`
- **Hypothesis:** 29 active EGCA SSA-line-credited RLVR-v2 updates on Rai-7B-Compact push accuracy above 12/20 and lift verified/s over 7B SFT (0.509).
- **Config:** `{"hf": null, "model_path": "checkpoints/colab_gguf/rai-7b-rlv2-egca-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp013f_rai_7b_rlv2_egca_nano.json`
- **Analysis:** compile_errs=5, oracle_errs=11, scope_errs=0, runtime_errs=1.
- **Next lead:** 

### `exp013g_rai_7b_rlv2_egca_prompt_v2` — Rai-7B-Compact EGCA RLVR-v2 + cached ISA prompt-v2 + ngram-cache (`dev`, `measured`)
- **Timestamp:** `2026-12-01T01:11:15Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.5 of 16 cores, gpu draws 41 of 240 W, no game, no memory pressure`
- **Hypothesis:** Combining 29-update EGCA RLVR-v2 with prefix-cached ISA prompt-v2 pushes Rai-7B-Compact past 0.546 verified/s and 12/20 pass@1.
- **Config:** `{"hf": null, "model_path": "checkpoints/colab_gguf/rai-7b-rlv2-egca-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "v2", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev/exp013g_rai_7b_rlv2_egca_prompt_v2.json`
- **Analysis:** compile_errs=8, oracle_errs=6, scope_errs=2, runtime_errs=0.
- **Next lead:** 

### `exp016c_clean_cascade_3b_rlvr_to_7b_iq4xs_v2` — Clean-Cascade: Rai-3B-RLVR Q4_K_M (nano) -> rigc -> Rai-7B-Compact IQ4_XS (v2) + ngram-cache (`dev`, `measured`)
- **Timestamp:** `2026-12-01T01:17:06Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.8 of 16 cores, gpu draws 36 of 240 W, no game, no memory pressure`
- **Hypothesis:** With compact -b 512 -ub 256 scratch buffers, BOTH Rai-3B-RLVR (10/20, 0 FP, 547 tok/s) and Rai-7B-Compact IQ4_XS (prompt-v2) fit simultaneously under 8 GB RTX 3070, targeting 13+/20 at 0 FP and >0.75 verified/s!
- **Config:** `{"fast_model": "checkpoints/colab_gguf/rai-3b-rlvr-drgrpo-v32k-q4_k_m.gguf", "strong_model": "checkpoints/colab_gguf/rai-7b-lora-v4-v32k-iq4_xs.gguf", "fast_prompt": "nano", "strong_prompt": "v2", "spec_type": "ngram-simple,ngram-cache", "fast_ctx": 2048, "strong_ctx": 2560, "kv": "q8_0/q8_0", "max_attempts": 2}`
- **Artifact:** `results/dev/exp016c_clean_cascade_3b_rlvr_to_7b_iq4xs_v2.json`
- **Analysis:** compile_errs=12, oracle_errs=5, scope_errs=0, runtime_errs=0.
- **Next lead:** 

### `exp016e_clean_cascade_0.5b_wsp_to_7b_q4km_v2` — Clean-Cascade: WSP-0.5B-MLP64 (nano) -> rigc -> Rai-7B-Compact Q4_K_M (v2) + ngram-cache (`dev`, `measured`)
- **Timestamp:** `2026-12-01T01:17:30Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.1 of 16 cores, gpu draws 37 of 240 W, no game, no memory pressure`
- **Hypothesis:** Ultra-light 267MB WSP-0.5B-MLP64 (1,220 tok/s, 4/4 clarify 0 FP) handles trivial + clarify work orders in ~220ms and escalates rigc failures to clean Rai-7B-Compact Q4_K_M (prompt-v2) in ~6.6 GiB combined VRAM!
- **Config:** `{"fast_model": "checkpoints/wsp_0.5b_surgical_mlp64/gguf/wsp-0.5b-mlp64-v32k-q4_k_m.gguf", "strong_model": "checkpoints/colab_gguf/rai-7b-lora-v4-v32k-q4_k_m.gguf", "fast_prompt": "nano", "strong_prompt": "v2", "spec_type": "ngram-simple,ngram-cache", "fast_ctx": 2048, "strong_ctx": 3072, "kv": "q8_0/q8_0", "max_attempts": 2}`
- **Artifact:** `results/dev/exp016e_clean_cascade_0.5b_wsp_to_7b_q4km_v2.json`
- **Analysis:** compile_errs=11, oracle_errs=11, scope_errs=1, runtime_errs=0.
- **Next lead:** 

### `exp016f_clean_cascade_0.5b_wsp_to_3b_rlvr` — Clean-Cascade: WSP-0.5B-MLP64 (nano) -> rigc -> Rai-3B-RLVR Q4_K_M (nano) + ngram-cache (`dev`, `measured`)
- **Timestamp:** `2026-12-01T01:18:08Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.6 of 16 cores, gpu draws 36 of 240 W, no game, no memory pressure`
- **Hypothesis:** WSP-0.5B-MLP64 (267MB, 1,220 tok/s, 0 FP, solves dev_f32_lerp & dev_std_mem_prefix_match!) + Rai-3B-RLVR (10/20, 547 tok/s, 0 FP) in ~4.4 GiB VRAM hits 12/20 (matching 7B!) and smashes 0.90+ verified/s!
- **Config:** `{"fast_model": "checkpoints/wsp_0.5b_surgical_mlp64/gguf/wsp-0.5b-mlp64-v32k-q4_k_m.gguf", "strong_model": "checkpoints/colab_gguf/rai-3b-rlvr-drgrpo-v32k-q4_k_m.gguf", "fast_prompt": "nano", "strong_prompt": "nano", "spec_type": "ngram-simple,ngram-cache", "fast_ctx": 2048, "strong_ctx": 3072, "kv": "f16/f16", "max_attempts": 2}`
- **Artifact:** `results/dev/exp016f_clean_cascade_0.5b_wsp_to_3b_rlvr.json`
- **Analysis:** compile_errs=13, oracle_errs=10, scope_errs=0, runtime_errs=0.
- **Next lead:** 

### `exp016g_clean_cascade_1.5b_iq4xs_to_3b_rlvr` — Clean-Cascade: WSP-1.5B-IQ4XS (nano) -> rigc -> Rai-3B-RLVR Q4_K_M (nano) + ngram-cache (`dev`, `measured`)
- **Timestamp:** `2026-12-01T01:18:27Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.6 of 16 cores, gpu draws 36 of 240 W, no game, no memory pressure`
- **Hypothesis:** WSP-1.5B-IQ4XS (707MB, 737 tok/s, solves dev_prefix_sum_i64 & dev_f32_lerp) + Rai-3B-RLVR (10/20, 547 tok/s) in ~5.1 GiB VRAM hits 12/20 and shatters 0.90-1.00+ verified/s!
- **Config:** `{"fast_model": "checkpoints/wsp_1.5b_imatrix/wsp-1.5b-v32k-iq4_xs.gguf", "strong_model": "checkpoints/colab_gguf/rai-3b-rlvr-drgrpo-v32k-q4_k_m.gguf", "fast_prompt": "nano", "strong_prompt": "nano", "spec_type": "ngram-simple,ngram-cache", "fast_ctx": 2048, "strong_ctx": 3072, "kv": "f16/f16", "max_attempts": 2}`
- **Artifact:** `results/dev/exp016g_clean_cascade_1.5b_iq4xs_to_3b_rlvr.json`
- **Analysis:** compile_errs=11, oracle_errs=7, scope_errs=0, runtime_errs=0.
- **Next lead:** 

### `exp016h_clean_cascade_0.5b_wsp_to_1.5b_iq4xs` — Clean-Cascade: WSP-0.5B-MLP64 (nano) -> rigc -> WSP-1.5B-IQ4XS (nano) + ngram-cache (`dev`, `measured`)
- **Timestamp:** `2026-12-01T01:19:06Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.8 of 16 cores, gpu draws 36 of 240 W, no game, no memory pressure`
- **Hypothesis:** Ultra-tiny 974MB total cascade (~3.3 GiB VRAM incl. desktop): 0.5B-WSP (1,220 tok/s, 0 FP) handles trivial/clarify tasks and escalates rigc failures to WSP-1.5B-IQ4XS (737 tok/s), testing >1.1 verified/s!
- **Config:** `{"fast_model": "checkpoints/wsp_0.5b_surgical_mlp64/gguf/wsp-0.5b-mlp64-v32k-q4_k_m.gguf", "strong_model": "checkpoints/wsp_1.5b_imatrix/wsp-1.5b-v32k-iq4_xs.gguf", "fast_prompt": "nano", "strong_prompt": "nano", "spec_type": "ngram-simple,ngram-cache", "fast_ctx": 2048, "strong_ctx": 3072, "kv": "f16/f16", "max_attempts": 2}`
- **Artifact:** `results/dev/exp016h_clean_cascade_0.5b_wsp_to_1.5b_iq4xs.json`
- **Analysis:** compile_errs=15, oracle_errs=9, scope_errs=0, runtime_errs=0.
- **Next lead:** 

### `exp018_holdout_00_unmod_1.5b` — SEALED HOLDOUT Anchor: Unmodified Qwen2.5-Coder-1.5B Q4_K_M (v2) (`holdout`, `measured`)
- **Timestamp:** `2026-12-01T01:35:00Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.9 of 16 cores, gpu draws 29 of 240 W, no game, no memory pressure`
- **Hypothesis:** Sealed holdout baseline anchor for unmodified 1.5B.
- **Config:** `{"hf": "Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF:Q4_K_M", "model_path": null, "draft_model": null, "spec_type": "none", "ctx": 4096, "kv": "f16/f16", "prompt": "v2", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/holdout/exp018_holdout_00_unmod_1.5b.json`
- **Analysis:** compile_errs=19, oracle_errs=0, scope_errs=1, runtime_errs=2.
- **Next lead:** 

### `exp018_holdout_01_unmod_7b` — SEALED HOLDOUT Anchor: Unmodified Qwen2.5-Coder-7B Q4_K_M (v2) (`holdout`, `measured`)
- **Timestamp:** `2026-12-01T01:36:20Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.7 of 16 cores, gpu draws 38 of 240 W, no game, no memory pressure`
- **Hypothesis:** Sealed holdout baseline anchor for unmodified 7B.
- **Config:** `{"hf": "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF:Q4_K_M", "model_path": null, "draft_model": null, "spec_type": "none", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "v2", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/holdout/exp018_holdout_01_unmod_7b.json`
- **Analysis:** compile_errs=18, oracle_errs=2, scope_errs=0, runtime_errs=0.
- **Next lead:** 

### `exp018_holdout_02_wsp_0.5b` — SEALED HOLDOUT Ultra-Fast: WSP §7.3 Surgical-MLP64 0.5B-v32k Q4_K_M + ngram-cache (`holdout`, `measured`)
- **Timestamp:** `2026-12-01T01:36:29Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.4 of 16 cores, gpu draws 41 of 240 W, no game, no memory pressure`
- **Hypothesis:** Verify WSP §7.3 0.0116% surgical clarify recovery and ~1,200 tok/s generalize to sealed holdout (incl. GPU kernels).
- **Config:** `{"hf": null, "model_path": "checkpoints/wsp_0.5b_surgical_mlp64/gguf/wsp-0.5b-mlp64-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/holdout/exp018_holdout_02_wsp_0.5b.json`
- **Analysis:** compile_errs=15, oracle_errs=6, scope_errs=1, runtime_errs=0.
- **Next lead:** 

### `exp018_holdout_03_wsp_1.5b_iq4xs` — SEALED HOLDOUT Fast Single: WSP-1.5B-v32k Rig-imatrix IQ4_XS + ngram-cache (`holdout`, `measured`)
- **Timestamp:** `2026-12-01T01:36:39Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 2.2 of 16 cores, gpu draws 39 of 240 W, no game, no memory pressure`
- **Hypothesis:** Verify WSP causal graft + Rig-imatrix IQ4_XS generalize cleanly to sealed holdout.
- **Config:** `{"hf": null, "model_path": "checkpoints/wsp_1.5b_imatrix/wsp-1.5b-v32k-iq4_xs.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/holdout/exp018_holdout_03_wsp_1.5b_iq4xs.json`
- **Analysis:** compile_errs=12, oracle_errs=4, scope_errs=0, runtime_errs=0.
- **Next lead:** 

### `exp018_holdout_04_rai_3b_rlvr` — SEALED HOLDOUT Balanced Single: Rai-Nano-3B RLVR Dr. GRPO Q4_K_M + ngram-cache (`holdout`, `measured`)
- **Timestamp:** `2026-12-01T01:36:52Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 2.7 of 16 cores, gpu draws 39 of 240 W, no game, no memory pressure`
- **Hypothesis:** Verify 3B RLVR Dr. GRPO generalizes cleanly with 0 FP clarify to sealed holdout.
- **Config:** `{"hf": null, "model_path": "checkpoints/colab_gguf/rai-3b-rlvr-drgrpo-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "f16/f16", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/holdout/exp018_holdout_04_rai_3b_rlvr.json`
- **Analysis:** compile_errs=5, oracle_errs=8, scope_errs=0, runtime_errs=0.
- **Next lead:** 

### `exp018_holdout_05_rai_7b_compact_v2` — SEALED HOLDOUT Strong Single: Rai-7B-Compact Q4_K_M (cached ISA prompt-v2) + ngram-cache (`holdout`, `measured`)
- **Timestamp:** `2026-12-01T01:37:17Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.1 of 16 cores, gpu draws 38 of 240 W, no game, no memory pressure`
- **Hypothesis:** Verify Rai-7B-Compact + cached ISA prompt-v2 generalizes cleanly to sealed holdout (incl. GPU kernels).
- **Config:** `{"hf": null, "model_path": "checkpoints/colab_gguf/rai-7b-lora-v4-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "v2", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/holdout/exp018_holdout_05_rai_7b_compact_v2.json`
- **Analysis:** compile_errs=5, oracle_errs=6, scope_errs=2, runtime_errs=0.
- **Next lead:** 

### `exp018_holdout_06_cascade_0.5b_to_3b` — SEALED HOLDOUT Speed Champ: Clean-Cascade WSP-0.5B-MLP64 -> rigc -> Rai-3B-RLVR (`holdout`, `measured`)
- **Timestamp:** `2026-12-01T01:37:33Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 2.1 of 16 cores, gpu draws 41 of 240 W, no game, no memory pressure`
- **Hypothesis:** Verify our 1.08 verified/s default 0.5B->3B cascade generalizes cleanly to sealed holdout in ~4.35 GiB VRAM.
- **Config:** `{"fast_model": "checkpoints/wsp_0.5b_surgical_mlp64/gguf/wsp-0.5b-mlp64-v32k-q4_k_m.gguf", "strong_model": "checkpoints/colab_gguf/rai-3b-rlvr-drgrpo-v32k-q4_k_m.gguf", "fast_prompt": "nano", "strong_prompt": "nano", "spec_type": "ngram-simple,ngram-cache", "fast_ctx": 2048, "strong_ctx": 3072, "kv": "f16/f16", "max_attempts": 2}`
- **Artifact:** `results/holdout/exp018_holdout_06_cascade_0.5b_to_3b.json`
- **Analysis:** compile_errs=10, oracle_errs=7, scope_errs=0, runtime_errs=0.
- **Next lead:** 

### `exp018_holdout_07_cascade_3b_to_7b` — SEALED HOLDOUT Accuracy Champ: Clean-Cascade Rai-3B-RLVR -> rigc -> Rai-7B-Compact IQ4_XS (v2) (`holdout`, `measured`)
- **Timestamp:** `2026-12-01T01:37:57Z` | **Commit:** `9ac5512` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.2 of 16 cores, gpu draws 36 of 240 W, no game, no memory pressure`
- **Hypothesis:** Verify our 14/20 3B->7B max-accuracy cascade generalizes cleanly to sealed holdout under 8 GB VRAM.
- **Config:** `{"fast_model": "checkpoints/colab_gguf/rai-3b-rlvr-drgrpo-v32k-q4_k_m.gguf", "strong_model": "checkpoints/colab_gguf/rai-7b-lora-v4-v32k-iq4_xs.gguf", "fast_prompt": "nano", "strong_prompt": "v2", "spec_type": "ngram-simple,ngram-cache", "fast_ctx": 2048, "strong_ctx": 2560, "kv": "q8_0/q8_0", "max_attempts": 2}`
- **Artifact:** `results/holdout/exp018_holdout_07_cascade_3b_to_7b.json`
- **Analysis:** compile_errs=6, oracle_errs=6, scope_errs=0, runtime_errs=1.
- **Next lead:** 

### `exp100a_v3_unmod_1.5b` — Phase2 Anchor: Unmodified Qwen2.5-Coder-1.5B Q4_K_M (v3_compact) (`dev_v3`, `baseline`)
- **Timestamp:** `2026-12-01T02:20:39Z` | **Commit:** `326395b` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.2 of 16 cores, gpu draws 36 of 240 W, no game, no memory pressure`
- **Hypothesis:** Establish unmodified 1.5B anchor on 160-task eval_dev_v3 with aligned v3_compact prompt.
- **Config:** `{"hf": "Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF:Q4_K_M", "model_path": null, "draft_model": null, "spec_type": "none", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "v3_compact", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev_v3/exp100a_v3_unmod_1.5b.json`
- **Analysis:** compile_errs=1, oracle_errs=0, scope_errs=1, runtime_errs=0.
- **Next lead:** 

### `exp100b_v3_unmod_7b` — Phase2 Anchor: Unmodified Qwen2.5-Coder-7B Q4_K_M (v3_compact) (`dev_v3`, `baseline`)
- **Timestamp:** `2026-12-01T02:31:52Z` | **Commit:** `326395b` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.9 of 16 cores, gpu draws 45 of 240 W, no game, no memory pressure`
- **Hypothesis:** Establish unmodified 7B anchor on 160-task eval_dev_v3 with aligned v3_compact prompt.
- **Config:** `{"hf": "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF:Q4_K_M", "model_path": null, "draft_model": null, "spec_type": "none", "ctx": 3072, "kv": "q8_0/q8_0", "prompt": "v3_compact", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev_v3/exp100b_v3_unmod_7b.json`
- **Analysis:** compile_errs=76, oracle_errs=2, scope_errs=189, runtime_errs=0.
- **Next lead:** 

### `exp100c_v3_p1_wsp_1.5b` — Phase1 Champ on v3: WSP-1.5B-v32k Rig-imatrix IQ4_XS + ngram-cache (`dev_v3`, `baseline`)
- **Timestamp:** `2026-12-01T02:33:13Z` | **Commit:** `326395b` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.3 of 16 cores, gpu draws 52 of 240 W, no game, no memory pressure`
- **Hypothesis:** Establish Phase 1 1.5B champion baseline on 160-task eval_dev_v3.
- **Config:** `{"hf": null, "model_path": "checkpoints/wsp_1.5b_imatrix/wsp-1.5b-v32k-iq4_xs.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev_v3/exp100c_v3_p1_wsp_1.5b.json`
- **Analysis:** compile_errs=125, oracle_errs=33, scope_errs=1, runtime_errs=10.
- **Next lead:** 

### `exp100d_v3_p1_rai_3b_rlvr` — Phase1 Champ on v3: Rai-Nano-3B RLVR Dr. GRPO Q4_K_M + ngram-cache (`dev_v3`, `baseline`)
- **Timestamp:** `2026-12-01T02:35:09Z` | **Commit:** `326395b` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.4 of 16 cores, gpu draws 41 of 240 W, no game, no memory pressure`
- **Hypothesis:** Establish Phase 1 3B RLVR champion baseline on 160-task eval_dev_v3.
- **Config:** `{"hf": null, "model_path": "checkpoints/colab_gguf/rai-3b-rlvr-drgrpo-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev_v3/exp100d_v3_p1_rai_3b_rlvr.json`
- **Analysis:** compile_errs=94, oracle_errs=53, scope_errs=2, runtime_errs=13.
- **Next lead:** 

### `exp100e_v3_p1_rai_7b_v2` — Phase1 Champ on v3: Rai-7B-Compact Q4_K_M (v2) + ngram-cache (`dev_v3`, `baseline`)
- **Timestamp:** `2026-12-01T02:38:13Z` | **Commit:** `326395b` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.4 of 16 cores, gpu draws 65 of 240 W, no game, no memory pressure`
- **Hypothesis:** Establish Phase 1 7B champion baseline on 160-task eval_dev_v3.
- **Config:** `{"hf": null, "model_path": "checkpoints/colab_gguf/rai-7b-lora-v4-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 3072, "kv": "q8_0/q8_0", "prompt": "v2", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev_v3/exp100e_v3_p1_rai_7b_v2.json`
- **Analysis:** compile_errs=96, oracle_errs=38, scope_errs=1, runtime_errs=2.
- **Next lead:** 

### `exp100f_v3_p1_cascade_0.5b_3b` — Phase1 Champ on v3: Clean-Cascade WSP-0.5B-MLP64 -> rigc -> Rai-3B-RLVR (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T02:40:32Z` | **Commit:** `326395b` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.2 of 16 cores, gpu draws 37 of 240 W, no game, no memory pressure`
- **Hypothesis:** Establish Phase 1 0.5B->3B cascade champion baseline on 160-task eval_dev_v3.
- **Config:** `{"fast_model": "checkpoints/wsp_0.5b_surgical_mlp64/gguf/wsp-0.5b-mlp64-v32k-q4_k_m.gguf", "strong_model": "checkpoints/colab_gguf/rai-3b-rlvr-drgrpo-v32k-q4_k_m.gguf", "fast_prompt": "nano", "strong_prompt": "nano", "spec_type": "ngram-simple,ngram-cache", "fast_ctx": 2048, "strong_ctx": 3072, "kv": "q8_0/q8_0", "max_attempts": 2}`
- **Artifact:** `results/dev_v3/exp100f_v3_p1_cascade_0.5b_3b.json`
- **Analysis:** compile_errs=107, oracle_errs=49, scope_errs=9, runtime_errs=9.
- **Next lead:** 

### `exp101a_factorspec_3b_off` — MilestoneD A/B Base: Rai-3B-RLVR FactorSpec-Server (spec=on, mask=off, fs=off) (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T03:24:50Z` | **Commit:** `f234043` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.9 of 16 cores, gpu draws 43 of 240 W, no game, no memory pressure`
- **Hypothesis:** Control baseline for C++20 FactorSpec server on eval_dev_v3 (160 tasks).
- **Config:** `{"model_path": "checkpoints/colab_gguf/rai-3b-rlvr-drgrpo-v32k-q4_k_m.gguf", "mask": "off", "factorspec": "off", "spec": "on", "draft_max": 16, "prompt": "nano"}`
- **Artifact:** `results/dev_v3/exp101a_factorspec_3b_off.json`
- **Analysis:** mask_us=0.0us/step interv=0 forced=0 draft_acc=31.0%; compile_errs=96, oracle_errs=41.
- **Next lead:** 

### `exp101b_factorspec_3b_on` — MilestoneD A/B Full: Rai-3B-RLVR FactorSpec-Server (spec=on, mask=on, fs=on) (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T03:28:24Z` | **Commit:** `f234043` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.0 of 16 cores, gpu draws 65 of 240 W, no game, no memory pressure`
- **Hypothesis:** Test 5800X CPU stateful incremental Rig SSA masker + FactorSpec forced-token injection on eval_dev_v3.
- **Config:** `{"model_path": "checkpoints/colab_gguf/rai-3b-rlvr-drgrpo-v32k-q4_k_m.gguf", "mask": "on", "factorspec": "on", "spec": "on", "draft_max": 16, "prompt": "nano"}`
- **Artifact:** `results/dev_v3/exp101b_factorspec_3b_on.json`
- **Analysis:** mask_us=1.5us/step interv=221 forced=1076 draft_acc=51.8%; compile_errs=46, oracle_errs=45.
- **Next lead:** 

### `exp101c_factorspec_3b_v2_on` — MilestoneD A/B v2: Rai-3B-RLVR FactorSpec-Server v2 (circuit-breaker + dyn-ngram + mask + fs) (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T03:33:28Z` | **Commit:** `f234043` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.8 of 16 cores, gpu draws 45 of 240 W, no game, no memory pressure`
- **Hypothesis:** Eliminate 512-token unterminated-block traps via 6-intervention circuit breaker and boost draft acceptance via online ngram-cache update + 2-gram fallback.
- **Config:** `{"model_path": "checkpoints/colab_gguf/rai-3b-rlvr-drgrpo-v32k-q4_k_m.gguf", "mask": "on", "factorspec": "on", "spec": "on", "draft_max": 16, "prompt": "nano"}`
- **Artifact:** `results/dev_v3/exp101c_factorspec_3b_v2_on.json`
- **Analysis:** mask_us=1.6us/step interv=168 forced=1051 draft_acc=49.8%; compile_errs=54, oracle_errs=45.
- **Next lead:** 

### `exp101d_factorspec_3b_fsonly` — MilestoneD A/B FS-Only: Rai-3B-RLVR FactorSpec-Server (spec=on, mask=off, fs=on, zero-copy) (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T03:37:41Z` | **Commit:** `f234043` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.1 of 16 cores, gpu draws 44 of 240 W, no game, no memory pressure`
- **Hypothesis:** Isolate FactorSpec forced-token injection + dynamic n-gram speedup without mask loop perturbations.
- **Config:** `{"model_path": "checkpoints/colab_gguf/rai-3b-rlvr-drgrpo-v32k-q4_k_m.gguf", "mask": "off", "factorspec": "on", "spec": "on", "draft_max": 16, "prompt": "nano"}`
- **Artifact:** `results/dev_v3/exp101d_factorspec_3b_fsonly.json`
- **Analysis:** mask_us=0.3us/step interv=0 forced=1097 draft_acc=30.8%; compile_errs=94, oracle_errs=39.
- **Next lead:** 

### `exp102_none_0.5b_7b` — Upgrade2 A/B (none): WSP-0.5B-MLP64 -> rigc -> Rai-7B-Compact (v2) (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T03:41:44Z` | **Commit:** `f234043` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.6 of 16 cores, gpu draws 46 of 240 W, no game, no memory pressure`
- **Hypothesis:** Controlled A/B of Upgrade 2 deterministic signature pre-routing (--pre-route none) on 160-task eval_dev_v3.
- **Config:** `{"fast_model": "checkpoints/wsp_0.5b_surgical_mlp64/gguf/wsp-0.5b-mlp64-v32k-q4_k_m.gguf", "strong_model": "checkpoints/colab_gguf/rai-7b-lora-v4-v32k-q4_k_m.gguf", "fast_prompt": "nano", "strong_prompt": "v2", "pre_route": "none", "spec_type": "ngram-simple,ngram-cache", "fast_ctx": 2048, "strong_ctx": 3072, "kv": "q8_0/q8_0", "max_attempts": 2}`
- **Artifact:** `results/dev_v3/exp102_none_0.5b_7b.json`
- **Analysis:** pre_route=none skip=0/160 esc=100; compile_errs=112, oracle_errs=43, scope_errs=7, runtime_errs=4.
- **Next lead:** 

### `exp102_kernel_0.5b_7b` — Upgrade2 A/B (kernel): WSP-0.5B-MLP64 -> rigc -> Rai-7B-Compact (v2) (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T03:44:40Z` | **Commit:** `f234043` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.9 of 16 cores, gpu draws 58 of 240 W, no game, no memory pressure`
- **Hypothesis:** Controlled A/B of Upgrade 2 deterministic signature pre-routing (--pre-route kernel) on 160-task eval_dev_v3.
- **Config:** `{"fast_model": "checkpoints/wsp_0.5b_surgical_mlp64/gguf/wsp-0.5b-mlp64-v32k-q4_k_m.gguf", "strong_model": "checkpoints/colab_gguf/rai-7b-lora-v4-v32k-q4_k_m.gguf", "fast_prompt": "nano", "strong_prompt": "v2", "pre_route": "kernel", "spec_type": "ngram-simple,ngram-cache", "fast_ctx": 2048, "strong_ctx": 3072, "kv": "q8_0/q8_0", "max_attempts": 2}`
- **Artifact:** `results/dev_v3/exp102_kernel_0.5b_7b.json`
- **Analysis:** pre_route=kernel skip=13/160 esc=88; compile_errs=115, oracle_errs=43, scope_errs=1, runtime_errs=4.
- **Next lead:** 

### `exp102_heavy_0.5b_7b` — Upgrade2 A/B (heavy): WSP-0.5B-MLP64 -> rigc -> Rai-7B-Compact (v2) (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T03:47:38Z` | **Commit:** `f234043` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.7 of 16 cores, gpu draws 54 of 240 W, no game, no memory pressure`
- **Hypothesis:** Controlled A/B of Upgrade 2 deterministic signature pre-routing (--pre-route heavy) on 160-task eval_dev_v3.
- **Config:** `{"fast_model": "checkpoints/wsp_0.5b_surgical_mlp64/gguf/wsp-0.5b-mlp64-v32k-q4_k_m.gguf", "strong_model": "checkpoints/colab_gguf/rai-7b-lora-v4-v32k-q4_k_m.gguf", "fast_prompt": "nano", "strong_prompt": "v2", "pre_route": "heavy", "spec_type": "ngram-simple,ngram-cache", "fast_ctx": 2048, "strong_ctx": 3072, "kv": "q8_0/q8_0", "max_attempts": 2}`
- **Artifact:** `results/dev_v3/exp102_heavy_0.5b_7b.json`
- **Analysis:** pre_route=heavy skip=31/160 esc=77; compile_errs=111, oracle_errs=43, scope_errs=1, runtime_errs=6.
- **Next lead:** 

### `exp103_rai2_0.5b_v5` — Rai2-0.5B-v5-v32k Q4_K_M (v3_compact + ngram_v5) (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T04:19:45Z` | **Commit:** `7a33111` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 2.0 of 16 cores, gpu draws 42 of 240 W, no game, no memory pressure`
- **Hypothesis:** First Phase 2 Corpus-v5 + Upgrade-1 model (0.5B, 265 MiB) on 160-task eval_dev_v3.
- **Config:** `{"hf": null, "model_path": "checkpoints/rai2_0.5b_v5/gguf/rai2-0.5b-v5-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "v3_compact", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev_v3/exp103_rai2_0.5b_v5.json`
- **Analysis:** compile_errs=74, oracle_errs=85, scope_errs=7, runtime_errs=7.
- **Next lead:** 

### `exp104a_rai2_1.5b_v5_q4km` — Rai2-1.5B-v5-v32k Q4_K_M (v3_compact + ngram_v5) (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T04:23:09Z` | **Commit:** `7a33111` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.7 of 16 cores, gpu draws 65 of 240 W, no game, no memory pressure`
- **Hypothesis:** Phase 2 Corpus-v5 + Upgrade-1 1.5B (Q4_K_M) vs Phase 1 WSP-1.5B (60/144) and Rai-7B (77/144) on eval_dev_v3.
- **Config:** `{"hf": null, "model_path": "checkpoints/rai2_1.5b_v5/gguf/rai2-1.5b-v5-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "v3_compact", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev_v3/exp104a_rai2_1.5b_v5_q4km.json`
- **Analysis:** compile_errs=64, oracle_errs=51, scope_errs=6, runtime_errs=3.
- **Next lead:** 

### `exp104b_rai2_1.5b_v5_q4km_aligned` — Rai2-1.5B-v5-v32k Q4_K_M (aligned ngram_v5) (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T04:25:40Z` | **Commit:** `7a33111` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.3 of 16 cores, gpu draws 56 of 240 W, no game, no memory pressure`
- **Hypothesis:** Tokenizer-aligned v5 static n-gram cache boosts Rai2-1.5B-v5 decode throughput past 1.0 verified/s.
- **Config:** `{"hf": null, "model_path": "checkpoints/rai2_1.5b_v5/gguf/rai2-1.5b-v5-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "v3_compact", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev_v3/exp104b_rai2_1.5b_v5_q4km_aligned.json`
- **Analysis:** compile_errs=68, oracle_errs=49, scope_errs=4, runtime_errs=3.
- **Next lead:** 

### `exp104c_rai2_1.5b_v5_iq4xs` — Rai2-1.5B-v5-v32k Rig-imatrix IQ4_XS (aligned ngram_v5) (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T04:27:10Z` | **Commit:** `7a33111` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.3 of 16 cores, gpu draws 58 of 240 W, no game, no memory pressure`
- **Hypothesis:** Rig-imatrix IQ4_XS on Rai2-1.5B-v5 matches or beats Q4_K_M accuracy with higher tok/s and lower VRAM.
- **Config:** `{"hf": null, "model_path": "checkpoints/rai2_1.5b_v5/gguf/rai2-1.5b-v5-v32k-iq4_xs.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "v3_compact", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev_v3/exp104c_rai2_1.5b_v5_iq4xs.json`
- **Analysis:** compile_errs=68, oracle_errs=41, scope_errs=4, runtime_errs=3.
- **Next lead:** 

### `exp105_off_1.5b_v5` — Milestone D v2 (off): Rai2-1.5B-v5 IQ4_XS + Chained FactorSpec (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T04:30:00Z` | **Commit:** `7a33111` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.4 of 16 cores, gpu draws 50 of 240 W, no game, no memory pressure`
- **Hypothesis:** Benchmark rebuilt C++20 Chained Markov + FactorSpec + Lazy SSA Masker (off) on Phase 2 Rai2-1.5B-v5 IQ4_XS (eval_dev_v3).
- **Config:** `{"model_path": "checkpoints/rai2_1.5b_v5/gguf/rai2-1.5b-v5-v32k-iq4_xs.gguf", "mask": "off", "factorspec": "off", "spec": "on", "draft_max": 16, "prompt": "v3_compact"}`
- **Artifact:** `results/dev_v3/exp105_off_1.5b_v5.json`
- **Analysis:** mask_us=0.0us/step interv=0 forced=0 draft_acc=23.5%; compile_errs=61, oracle_errs=48.
- **Next lead:** 

### `exp105_fsonly_1.5b_v5` — Milestone D v2 (fsonly): Rai2-1.5B-v5 IQ4_XS + Chained FactorSpec (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T04:31:43Z` | **Commit:** `7a33111` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.0 of 16 cores, gpu draws 49 of 240 W, no game, no memory pressure`
- **Hypothesis:** Benchmark rebuilt C++20 Chained Markov + FactorSpec + Lazy SSA Masker (fsonly) on Phase 2 Rai2-1.5B-v5 IQ4_XS (eval_dev_v3).
- **Config:** `{"model_path": "checkpoints/rai2_1.5b_v5/gguf/rai2-1.5b-v5-v32k-iq4_xs.gguf", "mask": "off", "factorspec": "on", "spec": "on", "draft_max": 16, "prompt": "v3_compact"}`
- **Artifact:** `results/dev_v3/exp105_fsonly_1.5b_v5.json`
- **Analysis:** mask_us=1.5us/step interv=0 forced=6639 draft_acc=26.2%; compile_errs=68, oracle_errs=46.
- **Next lead:** 

### `exp105_on_1.5b_v5` — Milestone D v2 (on): Rai2-1.5B-v5 IQ4_XS + Chained FactorSpec (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T04:33:30Z` | **Commit:** `7a33111` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.2 of 16 cores, gpu draws 39 of 240 W, no game, no memory pressure`
- **Hypothesis:** Benchmark rebuilt C++20 Chained Markov + FactorSpec + Lazy SSA Masker (on) on Phase 2 Rai2-1.5B-v5 IQ4_XS (eval_dev_v3).
- **Config:** `{"model_path": "checkpoints/rai2_1.5b_v5/gguf/rai2-1.5b-v5-v32k-iq4_xs.gguf", "mask": "on", "factorspec": "on", "spec": "on", "draft_max": 16, "prompt": "v3_compact"}`
- **Artifact:** `results/dev_v3/exp105_on_1.5b_v5.json`
- **Analysis:** mask_us=3.4us/step interv=97 forced=4190 draft_acc=36.0%; compile_errs=56, oracle_errs=45.
- **Next lead:** 

### `exp106_rai2_7b_v5_q4km` — Rai2-7B-v5-v32k Q4_K_M (v3_compact + aligned ngram_v5) (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T04:38:43Z` | **Commit:** `55d3073` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 2.0 of 16 cores, gpu draws 58 of 240 W, no game, no memory pressure`
- **Hypothesis:** Phase 2 Corpus-v5 + Upgrade-1 7B flagship on 160-task eval_dev_v3 vs Phase 1 Rai-7B (77/144) and Rai2-1.5B-v5 (85/144).
- **Config:** `{"hf": null, "model_path": "checkpoints/rai2_7b_v5/gguf/rai2-7b-v5-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "v3_compact", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev_v3/exp106_rai2_7b_v5_q4km.json`
- **Analysis:** compile_errs=35, oracle_errs=42, scope_errs=0, runtime_errs=1.
- **Next lead:** 

### `exp107_rai2_qwen3_8b_v5_q4km` — Rai2-Qwen3-8B-v5 (COMPACT-32k, Q4_K_M, no-think, Upgrade-1, q8_0 KV, ngram-cache) (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T13:07:02Z` | **Commit:** `f0f5b46` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.9 of 16 cores, gpu draws 34 of 240 W, no game, no memory pressure`
- **Hypothesis:** Stage-1 Qwen3-8B (--no-think, 250 steps on Corpus v5) tests whether Qwen3 architecture beats Qwen2.5-Coder-7B (106/144) on unseen Rig algorithms inside 8 GB VRAM.
- **Config:** `{"hf": null, "model_path": "checkpoints/rai2_qwen3_8b_v5/gguf/rai2-qwen3-8b-v5-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "v3_compact", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev_v3/exp107_rai2_qwen3_8b_v5_q4km.json`
- **Analysis:** compile_errs=44, oracle_errs=36, scope_errs=0, runtime_errs=5.
- **Next lead:** 

### `exp108a_coevo_ab_pinned_f51bb95` — Rai2-7B-v5 (A/B Control: pinned rigc@f51bb95 + expected/got repair_slice) (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T13:10:17Z` | **Commit:** `84dc5e9` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.6 of 16 cores, gpu draws 34 of 240 W, no game, no memory pressure`
- **Hypothesis:** Controlled A/B baseline: isolate gain of surfacing rigc expected/got in Upgrade-1 repair_slice on pinned rigc@f51bb95 before enabling Co-Evolution Wave 1 hints.
- **Config:** `{"hf": null, "model_path": "checkpoints/rai2_7b_v5/gguf/rai2-7b-v5-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "v3_compact", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev_v3/exp108a_coevo_ab_pinned_f51bb95.json`
- **Analysis:** compile_errs=32, oracle_errs=44, scope_errs=0, runtime_errs=1.
- **Next lead:** 

### `exp108b_coevo_ab_wave1_562dc91` — Rai2-7B-v5 (Co-Evolution Wave 1: rigc@562dc91 got_type+hint diagnostics) (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T13:13:04Z` | **Commit:** `84dc5e9` | **rigc:** `562dc91` | **Load:** `quiet: cpu 0.6 of 16 cores, gpu draws 43 of 240 W, no game, no memory pressure`
- **Hypothesis:** Controlled A/B treatment: Co-Evolution Wave 1 rigc@562dc91 additive got_type+hint JSON diagnostics directly increase Attempt-2 compile rescues zero-shot on Rai2-7B-v5.
- **Config:** `{"hf": null, "model_path": "checkpoints/rai2_7b_v5/gguf/rai2-7b-v5-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "v3_compact", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev_v3/exp108b_coevo_ab_wave1_562dc91.json`
- **Analysis:** compile_errs=29, oracle_errs=40, scope_errs=0, runtime_errs=8.
- **Next lead:** 

### `exp109a_rai2_0.5b_v52_q4km` — Rai2-0.5B-v5.2 (COMPACT-32k, Q4_K_M, Stage-2 RLEF+v5_hard, Upgrade-1, q8_0 KV, ngram-cache) (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T13:50:48Z` | **Commit:** `975bbe1` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.9 of 16 cores, gpu draws 35 of 240 W, no game, no memory pressure`
- **Hypothesis:** Stage-2 Corpus v5.2 (11.9k v5_hard + 526x4 Student RLEF + 2x clarify) pushes 0.5B well past 62/144 and restores 16/16 clarify at 0 FP.
- **Config:** `{"hf": null, "model_path": "checkpoints/rai2_0.5b_v52/gguf/rai2-0.5b-v52-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "v3_compact", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev_v3/exp109a_rai2_0.5b_v52_q4km.json`
- **Analysis:** compile_errs=73, oracle_errs=80, scope_errs=0, runtime_errs=11.
- **Next lead:** 

### `exp109b_rai2_0.5b_v52_iq4xs` — Rai2-0.5B-v5.2 (COMPACT-32k, Rig-imatrix IQ4_XS, Stage-2 RLEF+v5_hard, Upgrade-1) (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T13:51:46Z` | **Commit:** `eb755f3` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.6 of 16 cores, gpu draws 44 of 240 W, no game, no memory pressure`
- **Hypothesis:** Rig-imatrix IQ4_XS (221 MB) pushes 0.5B-v5.2 verified/s past 1.1+ while preserving accuracy.
- **Config:** `{"hf": null, "model_path": "checkpoints/rai2_0.5b_v52/gguf/rai2-0.5b-v52-v32k-iq4_xs.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "v3_compact", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev_v3/exp109b_rai2_0.5b_v52_iq4xs.json`
- **Analysis:** compile_errs=78, oracle_errs=78, scope_errs=1, runtime_errs=6.
- **Next lead:** 

### `exp110a_rai2_14b_v5_iq3_xs` — Rai2-14B-v5 (COMPACT-32k, Rig-imatrix IQ3_XS 5.3GB, Upgrade-1, q8_0 KV, ngram-cache) (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T13:57:29Z` | **Commit:** `eb755f3` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.6 of 16 cores, gpu draws 44 of 240 W, no game, no memory pressure`
- **Hypothesis:** 14B-Compact-32k Rig-imatrix IQ3_XS fits inside 8 GB RTX 3070 VRAM and sets a new Stage-1 single-model accuracy record over 7B (107/144).
- **Config:** `{"hf": null, "model_path": "checkpoints/rai2_14b_v5/gguf/rai2-14b-v5-v32k-iq3_xs.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "v3_compact", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev_v3/exp110a_rai2_14b_v5_iq3_xs.json`
- **Analysis:** compile_errs=21, oracle_errs=21, scope_errs=4, runtime_errs=4.
- **Next lead:** 

### `exp110b_rai2_14b_v5_iq3_xxs` — Rai2-14B-v5 (COMPACT-32k, Rig-imatrix IQ3_XXS 4.9GB, Upgrade-1, q8_0 KV, ngram-cache) (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T14:03:24Z` | **Commit:** `eb755f3` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.0 of 16 cores, gpu draws 47 of 240 W, no game, no memory pressure`
- **Hypothesis:** 14B-Compact-32k Rig-imatrix IQ3_XXS trades 0.4 GB less VRAM for higher speed and room for a 0.5B Tier-1 cascade.
- **Config:** `{"hf": null, "model_path": "checkpoints/rai2_14b_v5/gguf/rai2-14b-v5-v32k-iq3_xxs.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "v3_compact", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev_v3/exp110b_rai2_14b_v5_iq3_xxs.json`
- **Analysis:** compile_errs=27, oracle_errs=37, scope_errs=5, runtime_errs=2.
- **Next lead:** 

### `exp111a_rai2_7b_v52_q4km` — Rai2-7B-v5.2 (COMPACT-32k, Q4_K_M, Stage-2 RLEF+v5_hard, Upgrade-1, q8_0 KV, ngram-cache) (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T14:10:21Z` | **Commit:** `deb2395` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.7 of 16 cores, gpu draws 35 of 240 W, no game, no memory pressure`
- **Hypothesis:** Stage-2 Corpus v5.2 (11.9k v5_hard + 526x4 Student RLEF) pushes Rai2-7B from 107/144 into 118-128/144 (82-89%) with strong Attempt-2 repair rescues.
- **Config:** `{"hf": null, "model_path": "checkpoints/rai2_7b_v52/gguf/rai2-7b-v52-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "v3_compact", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev_v3/exp111a_rai2_7b_v52_q4km.json`
- **Analysis:** compile_errs=18, oracle_errs=25, scope_errs=4, runtime_errs=6.
- **Next lead:** 

### `exp111b_rai2_7b_v52_coevo_wave1` — Rai2-7B-v5.2 (Co-Evolution Wave 1: rigc@562dc91 got_type+hint diagnostics) (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T14:13:21Z` | **Commit:** `deb2395` | **rigc:** `562dc91` | **Load:** `quiet: cpu 2.1 of 16 cores, gpu draws 65 of 240 W, no game, no memory pressure`
- **Hypothesis:** With Stage-2 RLEF repair training, Co-Evolution Wave 1 rigc@562dc91 diagnostics convert even more Attempt-1 compile failures into passing Attempt-2 rescues.
- **Config:** `{"hf": null, "model_path": "checkpoints/rai2_7b_v52/gguf/rai2-7b-v52-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "v3_compact", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev_v3/exp111b_rai2_7b_v52_coevo_wave1.json`
- **Analysis:** compile_errs=19, oracle_errs=25, scope_errs=4, runtime_errs=6.
- **Next lead:** 

### `exp111c_rai2_7b_v52_iq4xs` — Rai2-7B-v5.2 (COMPACT-32k, Rig-imatrix IQ4_XS, Stage-2 RLEF+v5_hard, Upgrade-1) (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T14:16:09Z` | **Commit:** `deb2395` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.9 of 16 cores, gpu draws 43 of 240 W, no game, no memory pressure`
- **Hypothesis:** Rig-imatrix IQ4_XS cuts 7B VRAM by ~500-600 MiB and increases verified/s while matching Q4_K_M accuracy, unlocking resident 1.5B->7B cascades.
- **Config:** `{"hf": null, "model_path": "checkpoints/rai2_7b_v52/gguf/rai2-7b-v52-v32k-iq4_xs.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "v3_compact", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev_v3/exp111c_rai2_7b_v52_iq4xs.json`
- **Analysis:** compile_errs=25, oracle_errs=39, scope_errs=0, runtime_errs=4.
- **Next lead:** 

### `exp112_rai2_qwen3_8b_v52_q4km` — Rai2-Qwen3-8B-v5.2 (COMPACT-32k, Q4_K_M, no-think, Stage-2 RLEF+v5_hard, Upgrade-1) (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T14:22:22Z` | **Commit:** `deb2395` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.2 of 16 cores, gpu draws 39 of 240 W, no game, no memory pressure`
- **Hypothesis:** Stage-2 Corpus v5.2 (val=0.0124) pushes Qwen3-8B from 103/144 into 118-126/144 inside 6 GB VRAM.
- **Config:** `{"hf": null, "model_path": "checkpoints/rai2_qwen3_8b_v52/gguf/rai2-qwen3-8b-v52-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "v3_compact", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev_v3/exp112_rai2_qwen3_8b_v52_q4km.json`
- **Analysis:** compile_errs=32, oracle_errs=42, scope_errs=1, runtime_errs=3.
- **Next lead:** 

### `exp113_rai2_0.5b_v52_wsp_iq4xs` — WSP-Rai2-0.5B-v5.2 (Surgical-MLP64, COMPACT-32k, Rig-imatrix IQ4_XS 221MB) (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T14:25:56Z` | **Commit:** `deb2395` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.3 of 16 cores, gpu draws 29 of 240 W, no game, no memory pressure`
- **Hypothesis:** WSP §7.3 Surgical-MLP64 (<0.05% weights) restores 0.5B-v5.2 clarify from 2/16 to ~16/16 (0 FP) while preserving ~71/144 coding and ~1.43 ver/s!
- **Config:** `{"hf": null, "model_path": "checkpoints/rai2_0.5b_v52_wsp/gguf/rai2-0.5b-v52-wsp-v32k-iq4_xs.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "v3_compact", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev_v3/exp113_rai2_0.5b_v52_wsp_iq4xs.json`
- **Analysis:** compile_errs=68, oracle_errs=62, scope_errs=3, runtime_errs=7.
- **Next lead:** 

### `exp114_none_0.5b_v52_7b_v52` — Phase2 Cascade (pre=none): WSP-0.5B-v5.2 IQ4_XS -> Rai2-7B-v5.2 Q4_K_M (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T14:29:11Z` | **Commit:** `deb2395` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.8 of 16 cores, gpu draws 35 of 240 W, no game, no memory pressure`
- **Hypothesis:** Upgrade-2 3-way A/B on Phase 2 Stage-2 cascade: combine 0.5B-v5.2 (1.46 ver/s, 72/144) with 7B-v5.2 (118/144) for >80% accuracy at ~1.0+ ver/s inside 8 GB VRAM.
- **Config:** `{"fast_model": "checkpoints/rai2_0.5b_v52_wsp/gguf/rai2-0.5b-v52-wsp-v32k-iq4_xs.gguf", "strong_model": "checkpoints/rai2_7b_v52/gguf/rai2-7b-v52-v32k-q4_k_m.gguf", "fast_prompt": "v3_compact", "strong_prompt": "v3_compact", "pre_route": "none", "spec_type": "ngram-simple,ngram-cache", "fast_ctx": 3072, "strong_ctx": 3072, "kv": "q8_0/q8_0", "max_attempts": 2}`
- **Artifact:** `results/dev_v3/exp114_none_0.5b_v52_7b_v52.json`
- **Analysis:** pre_route=none skip=0/160 esc=71; compile_errs=45, oracle_errs=50, scope_errs=2, runtime_errs=5.
- **Next lead:** 

### `exp114_kernel_0.5b_v52_7b_v52` — Phase2 Cascade (pre=kernel): WSP-0.5B-v5.2 IQ4_XS -> Rai2-7B-v5.2 Q4_K_M (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T14:31:25Z` | **Commit:** `deb2395` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.3 of 16 cores, gpu draws 38 of 240 W, no game, no memory pressure`
- **Hypothesis:** Upgrade-2 3-way A/B on Phase 2 Stage-2 cascade: combine 0.5B-v5.2 (1.46 ver/s, 72/144) with 7B-v5.2 (118/144) for >80% accuracy at ~1.0+ ver/s inside 8 GB VRAM.
- **Config:** `{"fast_model": "checkpoints/rai2_0.5b_v52_wsp/gguf/rai2-0.5b-v52-wsp-v32k-iq4_xs.gguf", "strong_model": "checkpoints/rai2_7b_v52/gguf/rai2-7b-v52-v32k-q4_k_m.gguf", "fast_prompt": "v3_compact", "strong_prompt": "v3_compact", "pre_route": "kernel", "spec_type": "ngram-simple,ngram-cache", "fast_ctx": 3072, "strong_ctx": 3072, "kv": "q8_0/q8_0", "max_attempts": 2}`
- **Artifact:** `results/dev_v3/exp114_kernel_0.5b_v52_7b_v52.json`
- **Analysis:** pre_route=kernel skip=13/160 esc=69; compile_errs=43, oracle_errs=50, scope_errs=1, runtime_errs=5.
- **Next lead:** 

### `exp114_heavy_0.5b_v52_7b_v52` — Phase2 Cascade (pre=heavy): WSP-0.5B-v5.2 IQ4_XS -> Rai2-7B-v5.2 Q4_K_M (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T14:33:44Z` | **Commit:** `deb2395` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.0 of 16 cores, gpu draws 40 of 240 W, no game, no memory pressure`
- **Hypothesis:** Upgrade-2 3-way A/B on Phase 2 Stage-2 cascade: combine 0.5B-v5.2 (1.46 ver/s, 72/144) with 7B-v5.2 (118/144) for >80% accuracy at ~1.0+ ver/s inside 8 GB VRAM.
- **Config:** `{"fast_model": "checkpoints/rai2_0.5b_v52_wsp/gguf/rai2-0.5b-v52-wsp-v32k-iq4_xs.gguf", "strong_model": "checkpoints/rai2_7b_v52/gguf/rai2-7b-v52-v32k-q4_k_m.gguf", "fast_prompt": "v3_compact", "strong_prompt": "v3_compact", "pre_route": "heavy", "spec_type": "ngram-simple,ngram-cache", "fast_ctx": 3072, "strong_ctx": 3072, "kv": "q8_0/q8_0", "max_attempts": 2}`
- **Artifact:** `results/dev_v3/exp114_heavy_0.5b_v52_7b_v52.json`
- **Analysis:** pre_route=heavy skip=31/160 esc=63; compile_errs=36, oracle_errs=52, scope_errs=1, runtime_errs=5.
- **Next lead:** 

### `exp115_heavy_1.5b_v5_7b_v52` — Phase2 Cascade (pre=heavy): Rai2-1.5B-v5 IQ4_XS -> Rai2-7B-v5.2 Q4_K_M (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T14:36:21Z` | **Commit:** `e3ae7d1` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.7 of 16 cores, gpu draws 38 of 240 W, no game, no memory pressure`
- **Hypothesis:** Resident 1.5B (85/144, 1.03 ver/s, 16/16 clarify) -> 7B-v5.2 (118/144) cascade hits ~82% accuracy with 16/16 clarify and >1.0 ver/s inside 8 GB VRAM.
- **Config:** `{"fast_model": "checkpoints/rai2_1.5b_v5/gguf/rai2-1.5b-v5-v32k-iq4_xs.gguf", "strong_model": "checkpoints/rai2_7b_v52/gguf/rai2-7b-v52-v32k-q4_k_m.gguf", "fast_prompt": "v3_compact", "strong_prompt": "v3_compact", "pre_route": "heavy", "spec_type": "ngram-simple,ngram-cache", "fast_ctx": 3072, "strong_ctx": 3072, "kv": "q8_0/q8_0", "max_attempts": 2}`
- **Artifact:** `results/dev_v3/exp115_heavy_1.5b_v5_7b_v52.json`
- **Analysis:** pre_route=heavy skip=31/160 esc=50; compile_errs=36, oracle_errs=36, scope_errs=3, runtime_errs=3.
- **Next lead:** 

### `exp115_none_1.5b_v5_7b_v52` — Phase2 Cascade (pre=none): Rai2-1.5B-v5 IQ4_XS -> Rai2-7B-v5.2 Q4_K_M (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T14:39:27Z` | **Commit:** `e3ae7d1` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.0 of 16 cores, gpu draws 36 of 240 W, no game, no memory pressure`
- **Hypothesis:** With strong Tier-1 (1.5B-v5 = 85/144, 1.03 ver/s, 9/12 GPU kernels), pre=none avoids unnecessary 7B invocations and pushes verified/s toward ~0.90-1.0 at ~80.6% accuracy.
- **Config:** `{"fast_model": "checkpoints/rai2_1.5b_v5/gguf/rai2-1.5b-v5-v32k-iq4_xs.gguf", "strong_model": "checkpoints/rai2_7b_v52/gguf/rai2-7b-v52-v32k-q4_k_m.gguf", "fast_prompt": "v3_compact", "strong_prompt": "v3_compact", "pre_route": "none", "spec_type": "ngram-simple,ngram-cache", "fast_ctx": 3072, "strong_ctx": 3072, "kv": "q8_0/q8_0", "max_attempts": 2}`
- **Artifact:** `results/dev_v3/exp115_none_1.5b_v5_7b_v52.json`
- **Analysis:** pre_route=none skip=0/160 esc=58; compile_errs=42, oracle_errs=37, scope_errs=3, runtime_errs=3.
- **Next lead:** 

### `exp116_none_0.5b_v52_14b_v5` — Phase2 Ultra-Cascade (pre=none): WSP-0.5B-v5.2 IQ4_XS -> Rai2-14B-v5 IQ3_XS (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T14:49:12Z` | **Commit:** `c45e77a` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.6 of 16 cores, gpu draws 46 of 240 W, no game, no memory pressure`
- **Hypothesis:** Resident 221MB 0.5B + 5.3GB 14B-IQ3_XS with q4_0 KV (ctx 2048) fits inside 8 GB VRAM and delivers ~118-122/144 (~83%) at ~1.8-2x higher verified/s than 14B alone!
- **Config:** `{"fast_model": "checkpoints/rai2_0.5b_v52_wsp/gguf/rai2-0.5b-v52-wsp-v32k-iq4_xs.gguf", "strong_model": "checkpoints/rai2_14b_v5/gguf/rai2-14b-v5-v32k-iq3_xs.gguf", "fast_prompt": "v3_compact", "strong_prompt": "v3_compact", "pre_route": "none", "spec_type": "ngram-simple,ngram-cache", "fast_ctx": 2048, "strong_ctx": 2048, "kv": "q4_0/q4_0", "max_attempts": 2}`
- **Artifact:** `results/dev_v3/exp116_none_0.5b_v52_14b_v5.json`
- **Analysis:** pre_route=none skip=0/160 esc=144; compile_errs=14, oracle_errs=13, scope_errs=160, runtime_errs=2.
- **Next lead:** 

### `exp116c_hetero_cpu0.5b_gpu14b` — Hetero Workstation Cascade: 5800X-CPU WSP-0.5B-v5.2 IQ4_XS -> RTX3070-GPU Rai2-14B-v5 IQ3_XS (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T14:55:32Z` | **Commit:** `c45e77a` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.8 of 16 cores, gpu draws 16 of 240 W, no game, no memory pressure`
- **Hypothesis:** Running 221MB 0.5B on 5800X CPU (0 MiB VRAM, 8 physical cores) frees 100% of RTX 3070 VRAM for 14B-IQ3_XS at full q8_0 KV (ctx 4096), delivering ~118-122/144 at ~1.6x faster verified/s than 14B alone!
- **Config:** `{"fast_model": "checkpoints/rai2_0.5b_v52_wsp/gguf/rai2-0.5b-v52-wsp-v32k-iq4_xs.gguf", "strong_model": "checkpoints/rai2_14b_v5/gguf/rai2-14b-v5-v32k-iq3_xs.gguf", "fast_prompt": "v3_compact", "strong_prompt": "v3_compact", "pre_route": "none", "spec_type": "ngram-simple,ngram-cache", "fast_ctx": 2048, "strong_ctx": 4096, "kv": "q8_0/q8_0", "max_attempts": 2}`
- **Artifact:** `results/dev_v3/exp116c_hetero_cpu0.5b_gpu14b.json`
- **Analysis:** pre_route=none skip=0/160 esc=72; compile_errs=42, oracle_errs=50, scope_errs=1, runtime_errs=5.
- **Next lead:** 

### `exp117_rai2_qwen3_8b_v52_rlvr_q4km` — Rai2-Qwen3-8B-v5.2-RLVR (AZR Dr.GRPO+EGCA+OG-OPSD, COMPACT-32k, Q4_K_M, no-think) (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T15:10:06Z` | **Commit:** `74ddc74` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.3 of 16 cores, gpu draws 16 of 240 W, no game, no memory pressure`
- **Hypothesis:** First Phase 2 AZR Dr.GRPO + EGCA + OG-OPSD RLVR run improves Qwen3-8B-v5.2 past 106/144 while preserving 16/16 clarify via 256 anchor steps.
- **Config:** `{"hf": null, "model_path": "checkpoints/rai2_qwen3_8b_v52_rlvr/gguf/rai2-qwen3-8b-v52-rlvr-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "v3_compact", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev_v3/exp117_rai2_qwen3_8b_v52_rlvr_q4km.json`
- **Analysis:** compile_errs=34, oracle_errs=43, scope_errs=1, runtime_errs=3.
- **Next lead:** 

### `exp118a_rai2_1.5b_v52_iq4xs` — Rai2-1.5B-v5.2 (COMPACT-32k, Rig-imatrix IQ4_XS 707MB, Stage-2 RLEF+v5_hard, Upgrade-1) (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T15:17:01Z` | **Commit:** `de8726c` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.2 of 16 cores, gpu draws 13 of 240 W, no game, no memory pressure`
- **Hypothesis:** Stage-2 Corpus v5.2 (val=0.0117) jumps 1.5B from 85/144 (1.03 ver/s) toward 95-105/144 at ~1.15-1.3+ ver/s!
- **Config:** `{"hf": null, "model_path": "checkpoints/rai2_1.5b_v52/gguf/rai2-1.5b-v52-v32k-iq4_xs.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "v3_compact", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev_v3/exp118a_rai2_1.5b_v52_iq4xs.json`
- **Analysis:** compile_errs=51, oracle_errs=45, scope_errs=2, runtime_errs=0.
- **Next lead:** 

### `exp118b_cascade_1.5b_v52_7b_v52` — Phase2 Stage-2 Cascade (pre=none): Rai2-1.5B-v5.2 IQ4_XS -> Rai2-7B-v5.2 Q4_K_M (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T15:19:00Z` | **Commit:** `de8726c` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.3 of 16 cores, gpu draws 33 of 240 W, no game, no memory pressure`
- **Hypothesis:** Upgrading Tier-1 from 1.5B-v5 (85/144) to 1.5B-v5.2 slashes escalations to 7B-v5.2 and pushes our 80%+ resident cascade toward ~1.0+ ver/s!
- **Config:** `{"fast_model": "checkpoints/rai2_1.5b_v52/gguf/rai2-1.5b-v52-v32k-iq4_xs.gguf", "strong_model": "checkpoints/rai2_7b_v52/gguf/rai2-7b-v52-v32k-q4_k_m.gguf", "fast_prompt": "v3_compact", "strong_prompt": "v3_compact", "pre_route": "none", "spec_type": "ngram-simple,ngram-cache", "fast_ctx": 3072, "strong_ctx": 3072, "kv": "q8_0/q8_0", "max_attempts": 2}`
- **Artifact:** `results/dev_v3/exp118b_cascade_1.5b_v52_7b_v52.json`
- **Analysis:** pre_route=none skip=0/160 esc=52; compile_errs=30, oracle_errs=40, scope_errs=2, runtime_errs=2.
- **Next lead:** 

### `exp118d_rai2_1.5b_v52_q4km` — Rai2-1.5B-v5.2 (COMPACT-32k, Q4_K_M 793MB, Stage-2 RLEF+v5_hard, Upgrade-1) (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T15:31:37Z` | **Commit:** `652da15` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.7 of 16 cores, gpu draws 11 of 240 W, no game, no memory pressure`
- **Hypothesis:** Controlled quant ablation vs Rig-imatrix IQ4_XS (96/144, 1.651 ver/s) on Stage-2 1.5B.
- **Config:** `{"hf": null, "model_path": "checkpoints/rai2_1.5b_v52/gguf/rai2-1.5b-v52-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "v3_compact", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev_v3/exp118d_rai2_1.5b_v52_q4km.json`
- **Analysis:** compile_errs=41, oracle_errs=47, scope_errs=2, runtime_errs=9.
- **Next lead:** 

### `exp118c_kernel_1.5b_v52_7b_v52` — Phase2 Stage-2 Cascade (pre=kernel): Rai2-1.5B-v5.2 IQ4_XS -> Rai2-7B-v5.2 Q4_K_M (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T15:33:41Z` | **Commit:** `652da15` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.4 of 16 cores, gpu draws 32 of 240 W, no game, no memory pressure`
- **Hypothesis:** Upgrade-2 pre=kernel A/B on our 121/144 (1.092 ver/s) Stage-2 1.5B->7B champion cascade.
- **Config:** `{"fast_model": "checkpoints/rai2_1.5b_v52/gguf/rai2-1.5b-v52-v32k-iq4_xs.gguf", "strong_model": "checkpoints/rai2_7b_v52/gguf/rai2-7b-v52-v32k-q4_k_m.gguf", "fast_prompt": "v3_compact", "strong_prompt": "v3_compact", "pre_route": "kernel", "spec_type": "ngram-simple,ngram-cache", "fast_ctx": 3072, "strong_ctx": 3072, "kv": "q8_0/q8_0", "max_attempts": 2}`
- **Artifact:** `results/dev_v3/exp118c_kernel_1.5b_v52_7b_v52.json`
- **Analysis:** pre_route=kernel skip=13/160 esc=50; compile_errs=29, oracle_errs=39, scope_errs=2, runtime_errs=2.
- **Next lead:** 

### `exp118e_vclar_1.5b_v52_7b_v52` — Phase2 Stage-2 Champion Cascade (verify_clarify): Rai2-1.5B-v5.2 IQ4_XS -> Rai2-7B-v5.2 Q4_K_M (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T15:37:26Z` | **Commit:** `22d50b4` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.2 of 16 cores, gpu draws 18 of 240 W, no game, no memory pressure`
- **Hypothesis:** Tier-2 clarify verification eliminates Tier-1 1.5B's sole false clarify (d3_rc_undef_value), lifting our >1.0 ver/s cascade to 122/144 (84.7%), 24/24 repair, 16/16 clarify, 0 FP!
- **Config:** `{"fast_model": "checkpoints/rai2_1.5b_v52/gguf/rai2-1.5b-v52-v32k-iq4_xs.gguf", "strong_model": "checkpoints/rai2_7b_v52/gguf/rai2-7b-v52-v32k-q4_k_m.gguf", "fast_prompt": "v3_compact", "strong_prompt": "v3_compact", "pre_route": "none", "spec_type": "ngram-simple,ngram-cache", "fast_ctx": 3072, "strong_ctx": 3072, "kv": "q8_0/q8_0", "max_attempts": 2}`
- **Artifact:** `results/dev_v3/exp118e_vclar_1.5b_v52_7b_v52.json`
- **Analysis:** pre_route=none skip=0/160 esc=52; compile_errs=30, oracle_errs=40, scope_errs=2, runtime_errs=2.
- **Next lead:** 

### `exp119a_rai2_1.5b_v52_rlvr_iq4xs` — Rai2-1.5B-v5.2-RLVR (COMPACT-32k, Rig-imatrix IQ4_XS 707MB, Stage-3 AZR Dr. GRPO+EGCA+OPSD) (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T15:56:38Z` | **Commit:** `82e675a` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.3 of 16 cores, gpu draws 18 of 240 W, no game, no memory pressure`
- **Hypothesis:** 49 active Dr. GRPO+OPSD updates on Rai2-1.5B-v5.2 (96/144, 1.651 ver/s) boost both accuracy (96 -> 100-108/144) and speed via conciseness reward!
- **Config:** `{"hf": null, "model_path": "checkpoints/rai2_1.5b_v52_rlvr/gguf/rai2-1.5b-v52-rlvr-v32k-iq4_xs.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "v3_compact", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev_v3/exp119a_rai2_1.5b_v52_rlvr_iq4xs.json`
- **Analysis:** compile_errs=41, oracle_errs=55, scope_errs=0, runtime_errs=2.
- **Next lead:** 

### `exp119b_vclar_1.5b_rlvr_7b_v52` — Phase2 Stage-3 Cascade (verify_clarify): Rai2-1.5B-v5.2-RLVR IQ4_XS -> Rai2-7B-v5.2 Q4_K_M (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T15:59:34Z` | **Commit:** `82e675a` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.1 of 16 cores, gpu draws 17 of 240 W, no game, no memory pressure`
- **Hypothesis:** 1.5B-v5.2-RLVR solved 3 tasks even 1.5B-v5.2->7B-v5.2 missed (+3 multi_std) with fewer tokens; check if 1.5B-RLVR->7B-v5.2 pushes our >1.0 ver/s 8GB cascade to 123-125/144 with 0 FP!
- **Config:** `{"fast_model": "checkpoints/rai2_1.5b_v52_rlvr/gguf/rai2-1.5b-v52-rlvr-v32k-iq4_xs.gguf", "strong_model": "checkpoints/rai2_7b_v52/gguf/rai2-7b-v52-v32k-q4_k_m.gguf", "fast_prompt": "v3_compact", "strong_prompt": "v3_compact", "pre_route": "none", "spec_type": "ngram-simple,ngram-cache", "fast_ctx": 3072, "strong_ctx": 3072, "kv": "q8_0/q8_0", "max_attempts": 2}`
- **Artifact:** `results/dev_v3/exp119b_vclar_1.5b_rlvr_7b_v52.json`
- **Analysis:** pre_route=none skip=0/160 esc=51; compile_errs=31, oracle_errs=38, scope_errs=1, runtime_errs=2.
- **Next lead:** 

### `exp119c_rai2_1.5b_v52_rlvr_iq4xs_ngram` — Rai2-1.5B-v5.2-RLVR IQ4_XS + Rig static n-gram cache (v32k_v5_aligned) (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T16:09:34Z` | **Commit:** `6a7dd37` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.6 of 16 cores, gpu draws 24 of 240 W, no game, no memory pressure`
- **Hypothesis:** Adding static Rig n-gram cache (v32k_v5_aligned) boosts 1.5B-v5.2-RLVR from 1.351 ver/s to ~1.65-1.75 ver/s (matching/beating exp118a 1.651 ver/s)!
- **Config:** `{"hf": null, "model_path": "checkpoints/rai2_1.5b_v52_rlvr/gguf/rai2-1.5b-v52-rlvr-v32k-iq4_xs.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "v3_compact", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev_v3/exp119c_rai2_1.5b_v52_rlvr_iq4xs_ngram.json`
- **Analysis:** compile_errs=43, oracle_errs=53, scope_errs=0, runtime_errs=2.
- **Next lead:** 

### `exp119d_vclar_1.5b_rlvr_7b_v52_ngram` — Phase2 Champion Cascade (+Rig n-gram cache): Rai2-1.5B-v5.2-RLVR IQ4_XS -> Rai2-7B-v5.2 Q4_K_M (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T16:11:30Z` | **Commit:** `6a7dd37` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.4 of 16 cores, gpu draws 34 of 240 W, no game, no memory pressure`
- **Hypothesis:** Adding static Rig n-gram cache (v32k_v5_aligned) to BOTH tiers pushes our 123/144 (85.4%, 0 FP) champion cascade from 1.173 ver/s toward 1.30+ ver/s!
- **Config:** `{"fast_model": "checkpoints/rai2_1.5b_v52_rlvr/gguf/rai2-1.5b-v52-rlvr-v32k-iq4_xs.gguf", "strong_model": "checkpoints/rai2_7b_v52/gguf/rai2-7b-v52-v32k-q4_k_m.gguf", "fast_prompt": "v3_compact", "strong_prompt": "v3_compact", "pre_route": "none", "spec_type": "ngram-simple,ngram-cache", "fast_ctx": 3072, "strong_ctx": 3072, "kv": "q8_0/q8_0", "max_attempts": 2}`
- **Artifact:** `results/dev_v3/exp119d_vclar_1.5b_rlvr_7b_v52_ngram.json`
- **Analysis:** pre_route=none skip=0/160 esc=49; compile_errs=31, oracle_errs=35, scope_errs=1, runtime_errs=3.
- **Next lead:** 

### `exp119e_rai2_1.5b_v52_rlvr_iq4xs_dm8` — Rai2-1.5B-v5.2-RLVR IQ4_XS (draft-max=8 + Rig n-gram cache) (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T16:13:49Z` | **Commit:** `6a7dd37` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.4 of 16 cores, gpu draws 19 of 240 W, no game, no memory pressure`
- **Hypothesis:** draft-max=8 avoids over-verifying 16 draft tokens on 1.5B, recovering ~680 tok/s and ~1.65+ ver/s on 1.5B-v5.2-RLVR!
- **Config:** `{"hf": null, "model_path": "checkpoints/rai2_1.5b_v52_rlvr/gguf/rai2-1.5b-v52-rlvr-v32k-iq4_xs.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "v3_compact", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev_v3/exp119e_rai2_1.5b_v52_rlvr_iq4xs_dm8.json`
- **Analysis:** compile_errs=42, oracle_errs=55, scope_errs=0, runtime_errs=2.
- **Next lead:** 

### `exp120_rai2_14b_v52_iq3_xs` — Rai2-14B-v5.2 (COMPACT-32k, Rig-imatrix IQ3_XS 5.3GB, Stage-2 RLEF+v5_hard, q8_0 KV, ctx=2048, ngram-cache) (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T16:49:23Z` | **Commit:** `5ad6624` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.5 of 16 cores, gpu draws 12 of 240 W, no game, no memory pressure`
- **Hypothesis:** Stage-2 Corpus v5.2 (val 0.1363 -> 0.0145) pushed 0.5B/1.5B/7B by +10 to +11 tasks each; resuming Rai2-14B-v5 (122/144) on v5.2 targets 130-136/144 (90-94%!) inside 8 GB VRAM!
- **Config:** `{"hf": null, "model_path": "checkpoints/rai2_14b_v52/gguf/rai2-14b-v52-v32k-iq3_xs.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 2048, "kv": "q8_0/q8_0", "prompt": "v3_compact", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev_v3/exp120_rai2_14b_v52_iq3_xs.json`
- **Analysis:** compile_errs=13, oracle_errs=23, scope_errs=8, runtime_errs=0.
- **Next lead:** 

### `exp120b_rai2_14b_wise50_iq3_xs` — Rai2-14B-WiSE50 (0.50*v5 + 0.50*v5.2, COMPACT-32k, Rig-imatrix IQ3_XS 5.3GB, q8_0 KV, ctx=3072, ngram-cache) (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T17:05:34Z` | **Commit:** `5ad6624` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.4 of 16 cores, gpu draws 11 of 240 W, no game, no memory pressure`
- **Hypothesis:** Exact linear weight-space WiSE-FT (0.50*14B-v5 + 0.50*14B-v5.2, 131/144=91.0% union on same LoRA trajectory) restores 0 FP & 24/24 repair while keeping +9 hard loop/array gains -> targeting 128-131/144 (89-91%!) inside 8 GB VRAM!
- **Config:** `{"hf": null, "model_path": "checkpoints/rai2_14b_wise50/gguf/rai2-14b-wise50-v32k-iq3_xs.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 3072, "kv": "q8_0/q8_0", "prompt": "v3_compact", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/dev_v3/exp120b_rai2_14b_wise50_iq3_xs.json`
- **Analysis:** compile_errs=24, oracle_errs=23, scope_errs=4, runtime_errs=0.
- **Next lead:** 

### `holdout_p1_wsp_1.5b_iq4xs` — SEALED HOLDOUT P1 Anchor: WSP-1.5B-v32k Rig-imatrix IQ4_XS (nano) (`holdout_v3`, `measured`)
- **Timestamp:** `2026-12-01T17:09:30Z` | **Commit:** `c06655f` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.3 of 16 cores, gpu draws 11 of 240 W, no game, no memory pressure`
- **Hypothesis:** Sealed one-shot holdout_v3 anchor for Phase 1 1.5B champion.
- **Config:** `{"hf": null, "model_path": "checkpoints/wsp_1.5b_imatrix/wsp-1.5b-v32k-iq4_xs.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/holdout_v3/holdout_p1_wsp_1.5b_iq4xs.json`
- **Analysis:** compile_errs=149, oracle_errs=33, scope_errs=4, runtime_errs=8.
- **Next lead:** 

### `holdout_p1_rai_3b_rlvr_q4km` — SEALED HOLDOUT P1 Anchor: Rai-Nano-3B RLVR Dr. GRPO Q4_K_M (nano) (`holdout_v3`, `measured`)
- **Timestamp:** `2026-12-01T17:11:14Z` | **Commit:** `c06655f` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.7 of 16 cores, gpu draws 29 of 240 W, no game, no memory pressure`
- **Hypothesis:** Sealed one-shot holdout_v3 anchor for Phase 1 3B RLVR champion.
- **Config:** `{"hf": null, "model_path": "checkpoints/colab_gguf/rai-3b-rlvr-drgrpo-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "nano", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/holdout_v3/holdout_p1_rai_3b_rlvr_q4km.json`
- **Analysis:** compile_errs=133, oracle_errs=39, scope_errs=1, runtime_errs=10.
- **Next lead:** 

### `holdout_p1_rai_7b_compact_q4km` — SEALED HOLDOUT P1 Anchor: Rai-7B-Compact Q4_K_M (v2) (`holdout_v3`, `measured`)
- **Timestamp:** `2026-12-01T17:13:49Z` | **Commit:** `c06655f` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.3 of 16 cores, gpu draws 29 of 240 W, no game, no memory pressure`
- **Hypothesis:** Sealed one-shot holdout_v3 anchor for Phase 1 7B champion.
- **Config:** `{"hf": null, "model_path": "checkpoints/colab_gguf/rai-7b-lora-v4-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 3072, "kv": "q8_0/q8_0", "prompt": "v2", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/holdout_v3/holdout_p1_rai_7b_compact_q4km.json`
- **Analysis:** compile_errs=112, oracle_errs=28, scope_errs=2, runtime_errs=3.
- **Next lead:** 

### `holdout_p2_wsp_0.5b_v52_iq4xs` — SEALED HOLDOUT P2 Edge: WSP-Rai2-0.5B-v5.2 Surgical-MLP64 IQ4_XS (221MB) (`holdout_v3`, `measured`)
- **Timestamp:** `2026-12-01T17:14:40Z` | **Commit:** `c06655f` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.2 of 16 cores, gpu draws 30 of 240 W, no game, no memory pressure`
- **Hypothesis:** Sealed one-shot holdout_v3 evaluation of Phase 2 221 MB ultra-tiny edge champion.
- **Config:** `{"hf": null, "model_path": "checkpoints/rai2_0.5b_v52_wsp/gguf/rai2-0.5b-v52-wsp-v32k-iq4_xs.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "v3_compact", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/holdout_v3/holdout_p2_wsp_0.5b_v52_iq4xs.json`
- **Analysis:** compile_errs=68, oracle_errs=81, scope_errs=6, runtime_errs=2.
- **Next lead:** 

### `holdout_p2_rai2_1.5b_v52_iq4xs` — SEALED HOLDOUT P2 Speed Champ: Rai2-1.5B-v5.2 Rig-imatrix IQ4_XS (707MB) (`holdout_v3`, `measured`)
- **Timestamp:** `2026-12-01T17:16:15Z` | **Commit:** `c06655f` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.2 of 16 cores, gpu draws 12 of 240 W, no game, no memory pressure`
- **Hypothesis:** Sealed one-shot holdout_v3 evaluation of Phase 2 single-model speed champion.
- **Config:** `{"hf": null, "model_path": "checkpoints/rai2_1.5b_v52/gguf/rai2-1.5b-v52-v32k-iq4_xs.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "v3_compact", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/holdout_v3/holdout_p2_rai2_1.5b_v52_iq4xs.json`
- **Analysis:** compile_errs=67, oracle_errs=59, scope_errs=2, runtime_errs=4.
- **Next lead:** 

### `holdout_p2_rai2_7b_v52_q4km` — SEALED HOLDOUT P2 7B Champ: Rai2-7B-v5.2 COMPACT-32k Q4_K_M (3.9GB) (`holdout_v3`, `measured`)
- **Timestamp:** `2026-12-01T17:18:57Z` | **Commit:** `c06655f` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.4 of 16 cores, gpu draws 32 of 240 W, no game, no memory pressure`
- **Hypothesis:** Sealed one-shot holdout_v3 evaluation of Phase 2 single-model 7B champion.
- **Config:** `{"hf": null, "model_path": "checkpoints/rai2_7b_v52/gguf/rai2-7b-v52-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "v3_compact", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/holdout_v3/holdout_p2_rai2_7b_v52_q4km.json`
- **Analysis:** compile_errs=42, oracle_errs=29, scope_errs=5, runtime_errs=3.
- **Next lead:** 

### `holdout_p2_cascade_1.5b_rlvr_7b_v52` — SEALED HOLDOUT P2 DEFAULT CHAMPION: Rai2-1.5B-v5.2-RLVR IQ4_XS -> Rai2-7B-v5.2 Q4_K_M (`holdout_v3`, `measured`)
- **Timestamp:** `2026-12-01T17:21:21Z` | **Commit:** `c06655f` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.3 of 16 cores, gpu draws 33 of 240 W, no game, no memory pressure`
- **Hypothesis:** Sealed one-shot holdout_v3 evaluation of Phase 2 overall champion resident 8GB cascade.
- **Config:** `{"fast_model": "checkpoints/rai2_1.5b_v52_rlvr/gguf/rai2-1.5b-v52-rlvr-v32k-iq4_xs.gguf", "strong_model": "checkpoints/rai2_7b_v52/gguf/rai2-7b-v52-v32k-q4_k_m.gguf", "fast_prompt": "v3_compact", "strong_prompt": "v3_compact", "pre_route": "none", "spec_type": "ngram-simple,ngram-cache", "fast_ctx": 3072, "strong_ctx": 3072, "kv": "q8_0/q8_0", "max_attempts": 2}`
- **Artifact:** `results/holdout_v3/holdout_p2_cascade_1.5b_rlvr_7b_v52.json`
- **Analysis:** pre_route=none skip=0/160 esc=67; compile_errs=53, oracle_errs=49, scope_errs=1, runtime_errs=5.
- **Next lead:** 

### `holdout_p2_rai2_14b_v5_iq3xs` — SEALED HOLDOUT P2 14B Flagship: Rai2-14B-v5 COMPACT-32k Rig-imatrix IQ3_XS (5.3GB) (`holdout_v3`, `measured`)
- **Timestamp:** `2026-12-01T17:26:36Z` | **Commit:** `c06655f` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.2 of 16 cores, gpu draws 30 of 240 W, no game, no memory pressure`
- **Hypothesis:** Sealed one-shot holdout_v3 evaluation of Phase 2 single-model 14B flagship.
- **Config:** `{"hf": null, "model_path": "checkpoints/rai2_14b_v5/gguf/rai2-14b-v5-v32k-iq3_xs.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 3072, "kv": "q8_0/q8_0", "prompt": "v3_compact", "grammar": "none", "max_attempts": 2, "temp": 0.0}`
- **Artifact:** `results/holdout_v3/holdout_p2_rai2_14b_v5_iq3xs.json`
- **Analysis:** compile_errs=34, oracle_errs=37, scope_errs=5, runtime_errs=2.
- **Next lead:** 

### `exp200a` — Rai2-1.5B-v5.2 IQ4_XS + RigSolver(25ms) (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T17:46:39Z` | **Commit:** `4624529` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.1 of 16 cores, gpu draws 15 of 240 W, no game, no memory pressure`
- **Hypothesis:** Phase 3A RigSolver empirical budget sweep (25ms, 8 cores) on 1.5B-v5.2 dev_v3
- **Config:** `{"hf": null, "model_path": "checkpoints/rai2_1.5b_v52/gguf/rai2-1.5b-v52-v32k-iq4_xs.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "v3_compact", "grammar": "none", "max_attempts": 2, "temp": 0.0, "rig_solver": true, "rig_solver_budget_ms": 25.0, "rig_solver_rescues": 7}`
- **Artifact:** `results/dev_v3/exp200a.json`
- **Analysis:** compile_errs=33, oracle_errs=44, scope_errs=0, runtime_errs=2.
- **Next lead:** 

### `exp200b` — Rai2-1.5B-v5.2 IQ4_XS + RigSolver(50ms) (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T17:47:47Z` | **Commit:** `4624529` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.2 of 16 cores, gpu draws 37 of 240 W, no game, no memory pressure`
- **Hypothesis:** Phase 3A RigSolver empirical budget sweep (50ms, 8 cores) on 1.5B-v5.2 dev_v3
- **Config:** `{"hf": null, "model_path": "checkpoints/rai2_1.5b_v52/gguf/rai2-1.5b-v52-v32k-iq4_xs.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "v3_compact", "grammar": "none", "max_attempts": 2, "temp": 0.0, "rig_solver": true, "rig_solver_budget_ms": 50.0, "rig_solver_rescues": 7}`
- **Artifact:** `results/dev_v3/exp200b.json`
- **Analysis:** compile_errs=33, oracle_errs=44, scope_errs=0, runtime_errs=2.
- **Next lead:** 

### `exp200c` — Rai2-1.5B-v5.2 IQ4_XS + RigSolver(150ms) (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T17:48:56Z` | **Commit:** `4624529` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.1 of 16 cores, gpu draws 35 of 240 W, no game, no memory pressure`
- **Hypothesis:** Phase 3A RigSolver empirical budget sweep (150ms, 8 cores) on 1.5B-v5.2 dev_v3
- **Config:** `{"hf": null, "model_path": "checkpoints/rai2_1.5b_v52/gguf/rai2-1.5b-v52-v32k-iq4_xs.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "v3_compact", "grammar": "none", "max_attempts": 2, "temp": 0.0, "rig_solver": true, "rig_solver_budget_ms": 150.0, "rig_solver_rescues": 12}`
- **Artifact:** `results/dev_v3/exp200c.json`
- **Analysis:** compile_errs=33, oracle_errs=35, scope_errs=0, runtime_errs=2.
- **Next lead:** 

### `exp200d` — Rai2-1.5B-v5.2 IQ4_XS + RigSolver(50ms-sw) (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T17:52:00Z` | **Commit:** `4624529` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.3 of 16 cores, gpu draws 10 of 240 W, no game, no memory pressure`
- **Hypothesis:** Non-blocking sliding-window 8-core RigSolver (50ms, 20ms s1 timeout) on 1.5B-v5.2 dev_v3
- **Config:** `{"hf": null, "model_path": "checkpoints/rai2_1.5b_v52/gguf/rai2-1.5b-v52-v32k-iq4_xs.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "v3_compact", "grammar": "none", "max_attempts": 2, "temp": 0.0, "rig_solver": true, "rig_solver_budget_ms": 50.0, "rig_solver_rescues": 11}`
- **Artifact:** `results/dev_v3/exp200d.json`
- **Analysis:** compile_errs=33, oracle_errs=37, scope_errs=0, runtime_errs=2.
- **Next lead:** 

### `exp201a` — Rai2-7B-v5.2 Q4_K_M + RigSolver(50ms) (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T17:54:21Z` | **Commit:** `4624529` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.6 of 16 cores, gpu draws 36 of 240 W, no game, no memory pressure`
- **Hypothesis:** RigSolver (50ms, 8 cores) on Rai2-7B-v5.2 Q4_K_M dev_v3 (pinned f51bb95)
- **Config:** `{"hf": null, "model_path": "checkpoints/rai2_7b_v52/gguf/rai2-7b-v52-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "v3_compact", "grammar": "none", "max_attempts": 2, "temp": 0.0, "rig_solver": true, "rig_solver_budget_ms": 50.0, "rig_solver_rescues": 6}`
- **Artifact:** `results/dev_v3/exp201a.json`
- **Analysis:** compile_errs=18, oracle_errs=16, scope_errs=2, runtime_errs=4.
- **Next lead:** 

### `exp201b` — Rai2-7B-v5.2 Q4_K_M + Wave1(562dc91) + RigSolver(50ms) (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T17:56:40Z` | **Commit:** `4624529` | **rigc:** `562dc91` | **Load:** `quiet: cpu 0.3 of 16 cores, gpu draws 39 of 240 W, no game, no memory pressure`
- **Hypothesis:** Co-Evolution Wave 1 rigc@562dc91 rich diagnostics + RigSolver (50ms) on 7B-v5.2 dev_v3
- **Config:** `{"hf": null, "model_path": "checkpoints/rai2_7b_v52/gguf/rai2-7b-v52-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "v3_compact", "grammar": "none", "max_attempts": 2, "temp": 0.0, "rig_solver": true, "rig_solver_budget_ms": 50.0, "rig_solver_rescues": 6}`
- **Artifact:** `results/dev_v3/exp201b.json`
- **Analysis:** compile_errs=19, oracle_errs=15, scope_errs=2, runtime_errs=4.
- **Next lead:** 

### `exp202a` — 1.5B-RLVR -> RigSolver(50ms) -> 7B-v5.2 (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T17:58:25Z` | **Commit:** `4624529` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.3 of 16 cores, gpu draws 39 of 240 W, no game, no memory pressure`
- **Hypothesis:** 3-stage hybrid resident cascade (1.5B-RLVR -> RigSolver 50ms -> 7B-v5.2 -> RigSolver 50ms) on dev_v3 (pinned f51bb95)
- **Config:** `{"fast_model": "checkpoints/rai2_1.5b_v52_rlvr/gguf/rai2-1.5b-v52-rlvr-v32k-iq4_xs.gguf", "strong_model": "checkpoints/rai2_7b_v52/gguf/rai2-7b-v52-v32k-q4_k_m.gguf", "fast_prompt": "v3_compact", "strong_prompt": "v3_compact", "pre_route": "none", "spec_type": "ngram-simple,ngram-cache", "fast_ctx": 3072, "strong_ctx": 3072, "kv": "q8_0/q8_0", "max_attempts": 2, "rig_solver": true, "rig_solver_budget_ms": 50.0, "rig_solver_rescues": 14}`
- **Artifact:** `results/dev_v3/exp202a.json`
- **Analysis:** pre_route=none skip=0/160 esc=37; compile_errs=27, oracle_errs=24, scope_errs=1, runtime_errs=1.
- **Next lead:** 

### `exp202b` — 1.5B-RLVR -> RigSolver(50ms) -> 7B-v5.2 + Wave1(562dc91) (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T18:00:09Z` | **Commit:** `4624529` | **rigc:** `562dc91` | **Load:** `quiet: cpu 0.1 of 16 cores, gpu draws 37 of 240 W, no game, no memory pressure`
- **Hypothesis:** 3-stage hybrid resident cascade + Co-Evolution Wave 1 rigc@562dc91 on dev_v3
- **Config:** `{"fast_model": "checkpoints/rai2_1.5b_v52_rlvr/gguf/rai2-1.5b-v52-rlvr-v32k-iq4_xs.gguf", "strong_model": "checkpoints/rai2_7b_v52/gguf/rai2-7b-v52-v32k-q4_k_m.gguf", "fast_prompt": "v3_compact", "strong_prompt": "v3_compact", "pre_route": "none", "spec_type": "ngram-simple,ngram-cache", "fast_ctx": 3072, "strong_ctx": 3072, "kv": "q8_0/q8_0", "max_attempts": 2, "rig_solver": true, "rig_solver_budget_ms": 50.0, "rig_solver_rescues": 14}`
- **Artifact:** `results/dev_v3/exp202b.json`
- **Analysis:** pre_route=none skip=0/160 esc=37; compile_errs=27, oracle_errs=24, scope_errs=1, runtime_errs=1.
- **Next lead:** 

### `exp207a` — Rai2-1.5B-v5.2 IQ4_XS + RigSolver(50ms) + RigSketch(100ms) (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T19:07:22Z` | **Commit:** `7315b42` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.4 of 16 cores, gpu draws 16 of 240 W, no game, no memory pressure`
- **Hypothesis:** §8.2 RigSketch Single-ELF + logit-guided multi-hole collapse on 1.5B-v5.2 dev_v3 (pinned f51bb95)
- **Config:** `{"hf": null, "model_path": "checkpoints/rai2_1.5b_v52/gguf/rai2-1.5b-v52-v32k-iq4_xs.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "v3_compact", "grammar": "none", "max_attempts": 2, "temp": 0.0, "rig_solver": true, "rig_solver_budget_ms": 50.0, "rig_solver_rescues": 17}`
- **Artifact:** `results/dev_v3/exp207a.json`
- **Analysis:** compile_errs=32, oracle_errs=29, scope_errs=0, runtime_errs=0.
- **Next lead:** 

### `exp207b` — Rai2-7B-v5.2 Q4_K_M + RigSolver(50ms) + RigSketch(100ms) (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T19:09:48Z` | **Commit:** `7315b42` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 0.5 of 16 cores, gpu draws 35 of 240 W, no game, no memory pressure`
- **Hypothesis:** §8.2 RigSketch Single-ELF + logit-guided multi-hole collapse on 7B-v5.2 dev_v3 (pinned f51bb95)
- **Config:** `{"hf": null, "model_path": "checkpoints/rai2_7b_v52/gguf/rai2-7b-v52-v32k-q4_k_m.gguf", "draft_model": null, "spec_type": "ngram-simple,ngram-cache", "ctx": 4096, "kv": "q8_0/q8_0", "prompt": "v3_compact", "grammar": "none", "max_attempts": 2, "temp": 0.0, "rig_solver": true, "rig_solver_budget_ms": 50.0, "rig_solver_rescues": 10}`
- **Artifact:** `results/dev_v3/exp207b.json`
- **Analysis:** compile_errs=18, oracle_errs=16, scope_errs=2, runtime_errs=2.
- **Next lead:** 

### `exp207c` — 1.5B-RLVR -> RigSolver+RigSketch -> 7B-v5.2 (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-01T19:12:02Z` | **Commit:** `7315b42` | **rigc:** `f51bb95` | **Load:** `quiet: cpu 1.6 of 16 cores, gpu draws 19 of 240 W, no game, no memory pressure`
- **Hypothesis:** §8.2 RigSketch inside 3-stage hybrid resident cascade on dev_v3 (pinned f51bb95)
- **Config:** `{"fast_model": "checkpoints/rai2_1.5b_v52_rlvr/gguf/rai2-1.5b-v52-rlvr-v32k-iq4_xs.gguf", "strong_model": "checkpoints/rai2_7b_v52/gguf/rai2-7b-v52-v32k-q4_k_m.gguf", "fast_prompt": "v3_compact", "strong_prompt": "v3_compact", "pre_route": "none", "spec_type": "ngram-simple,ngram-cache", "fast_ctx": 3072, "strong_ctx": 3072, "kv": "q8_0/q8_0", "max_attempts": 2, "rig_solver": true, "rig_solver_budget_ms": 50.0, "rig_solver_rescues": 20}`
- **Artifact:** `results/dev_v3/exp207c.json`
- **Analysis:** pre_route=none skip=0/160 esc=33; compile_errs=26, oracle_errs=16, scope_errs=1, runtime_errs=2.
- **Next lead:** 

### `exp301e` — Rai3-1.5B Track A (`WireBPE` SFT `1200` steps) IQ4_XS + `ngram-cache` + `RigSolver+RigSketch+RigTrace` (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-02T10:36:00Z` | **rigc:** `7af3215` (Wave 2) | **Load:** `quiet`
- **Result:** `pass@1=99/144`, `pass@B=100/144 (69.4%)`, `repair=24/24`, `clarify=16/16 (FP=0)`, `verified/s=2.0110`, `tok/s=516.5`, `med=234.8ms` — decisively beat Track B `WireNative` (`exp301f`: `82/144`, `0/16` clarify, `1.9246 ver/s`).
- **Artifact:** `results/dev_v3/exp301e_tracka_1.5b_cache_full.json`

### `exp303a/c` — Rai3-1.5B-v6-RLVR (`300` steps Solver-Bridged RLVR) IQ4_XS (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-02T11:55:41Z` | **rigc:** `7af3215` (Wave 2) | **Load:** `quiet`
- **Result:** Raw (`exp303a`): `98/144`, `24/24` repair, `16/16 (0 FP)`, **`2.5634 ver/s`**, `611.1 tok/s`, `210.7ms` med. Full (`exp303c` `+RigSolver+RigSketch`): **`102/144 (70.8%)`**, `24/24` repair, `16/16 (0 FP)`, **`2.4091 ver/s`**, `562.3 tok/s`, `227.6ms` med. (3× rep `exp309a`: `102/144 ± 0`, `2.326 ± 0.032 ver/s`.)
- **Artifacts:** `results/dev_v3/exp303a_rai3_1.5b_rlvr_raw.json`, `results/dev_v3/exp303c_rai3_1.5b_rlvr_notrace.json`, `results/dev_v3/exp309a_rep{1,2,3}_rai3_1.5b_rlvr.json`

### `exp307a/b` & `exp309b/c` — Rai3-7B-v6-RLVR + Pure-Wire & Cross-Protocol Resident Cascades (`dev_v3`, `measured`)
- **Timestamp:** `2026-12-02T20:10:25Z` | **rigc:** `7af3215` (Wave 2) | **Load:** `quiet`
- **Result:** `Rai3-7B-v6-RLVR` (`exp307a`): `107/144` p@1, `110/144 (76.4%)` p@B, `16/16 (0 FP)`, **`1.1452 ver/s`**, `522.2ms` med (`+1` `RigTrace` cfg_loop rescue in `exp305b`). Pure-Wire RLVR Cascade (`exp309b` 3×): **`118/144 ± 0 (81.9%)`**, `24/24` repair, `12/12` GPU, `16/16 (0 FP)`, **`1.604 ± 0.037 ver/s`**, `6,597 MiB` VRAM. Cross-Protocol Cascade (`exp309c` 3×): **`129/144 ± 0 (89.6%)`**, `24/24` repair, `12/12` GPU, `16/16 (0 FP)`, **`1.304 ± 0.012 ver/s`**, `6,620 MiB` VRAM.
- **Artifacts:** `results/dev_v3/exp307a_rai3_7b_rlvr_full.json`, `results/dev_v3/exp309b_rep{1,2,3}_rai3_cascade_wire.json`, `results/dev_v3/exp309c_rep{1,2,3}_rai3_cascade_cross.json`

### `exp308c` — `RigInfer` `System A/B/C` Post-Puny Fix with Rai3 Cross-Protocol Cascade (`riginfer`, `measured`)
- **Timestamp:** `2026-12-02T20:34:41Z` | **rigc:** `7af3215` (Wave 2) | **Load:** `quiet`
- **Result:** System B `4/9` (`0.63×`) → **System C-Cold `6/9` autonomous local (`1.53×` cold Frontier compression, `2,442 → 1,596` tokens — NEW ALL-TIME RECORD!)**, `C-Warm` `9/9` in `42.3ms`, `C-Partial` `4.23×` (`577` tokens), outer E2E `4.87e-06`.
- **Artifacts:** `results/riginfer/exp308_riginfer_nano3_wire.json`, `results/riginfer/exp308b_riginfer_nano3_wire_fixed.json`, `results/riginfer/exp308c_riginfer_nano3_cross.json`

### `exp310a–g` — ONE-SHOT SEALED `eval_holdout_v4` (`176` Unseen Tasks, Wave 2 `rigc @ 7af3215`, ZERO Post-Hoc Tuning)
- **Timestamp:** `2026-12-02T20:31:25Z` | **rigc:** `7af3215` (Wave 2) | **Load:** `quiet`
- **Result:**
  - Phase 3.5 Anchors (`v3_compact`): `Rai2-1.5B-v5.2-RLVR` `85/160 @ 0.745 ver/s (FP=1)`; `Rai2-7B-v5.2` `108/160 @ 0.486 ver/s (FP=0)`; `Rai2 Cascade` `111/160 (69.4%) @ 0.503 ver/s (FP=0)`.
  - Rai Nano 3 (`v4_wire` / Cross-Protocol): `Rai3-1.5B-v6-RLVR` `75/160 @ 1.006 ver/s (+34.9% speed, FP=0)`; `Rai3-7B-v6-RLVR` `87/160 @ 0.510 ver/s (FP=0)`; `Rai3 Pure-Wire RLVR Cascade` `99/160 @ 0.654 ver/s (+29.9% speed, FP=0)`; **🏆 `Rai3 Cross-Protocol Cascade` `114/160 (71.3%, +3 tasks) @ 0.585 ver/s (+16.3% speed, cfg_loop 9/24, num_quant 9/16, FP=0)` — Pareto-dominates Phase 3.5 on BOTH unseen accuracy and throughput!**
- **Artifacts:** `results/holdout_v4/exp310{a,b,c,d,e,f,g}_*.json`

### `exp401a–d` & `exp402b` — Non-English Formal Agent Protocol (`RigSpec` IR + Zero-English Framing A/B, `measured`)
- **Timestamp:** `2026-12-03T02:51:47Z` – `02:59:43Z` | **rigc:** `7af3215` (Wave 2) | **Load:** `quiet`
- **Hypothesis:** Test replacing English prose in `Frontier ↔ Puny ↔ Nano` with compact header-delta `RigSpec` IR (`472 tok` / `469 tok` final vs `584 tok` English, `-19.7%`, 100% AST-executable) and zero-English worker prompt framing (`v4_wire_formal` `-40.4%` sys tok).
- **Result:**
  - `RigInfer` System C (`RigSpec` Frontier → Puny AST compiler → Cross-Protocol Cascade): `exp401a` **`5/9` local (`1.43×` cold, `1,702` tok, won `rms_inv_scale` via RS)**; `exp401d` **`5/9` local (`1.40×` cold, `1,750` tok, `41.2 ms` warm, outer E2E `4.87e-06`)**; pure zero-English `exp401b` (`rigspec_formal` zero-shot) dropped C to `2/9` (`0.99×`) while lifting System B `4/9 → 5/9`.
  - `eval_dev_v3` 160-task A/B (`exp402b`, `Rai3-1.5B-v6-RLVR IQ4_XS`, `v4_wire_formal` zero-shot): `94/144` (`-8` vs `exp309a` `102/144`), `22/24` repair, `0/16` clarify (`0 FP`), `1.474 ver/s` (`-36.6%`) → confirms zero-English worker framing must remain opt-in until Nano 3.2+ SFT/RLVR corpus alignment, while `RigSpec` header-delta IR + Puny AST lowering is ready now.
- **Artifacts:** `results/riginfer/exp401{a,b,c,d}_*.json`, `results/dev_v3/exp402b_1.5b_v6_rlvr_wire_formal.json`
