"""VRAM/RAM capacity planner for orchestrating local Rai worker fleets on 8 GB GPUs.

Combines live `nvidia-smi` GPU VRAM + `/proc/meminfo` host RAM readings with empirically
measured model/cascade footprints on the RTX 3070 8 GB (GA104) so an orchestrating LLM can
choose optimal single-model or compiler-verified 2-tier cascade topologies, reserve VRAM for
`rigvk` Vulkan kernel verification, and know safe `-np` concurrent slot ceilings.
"""

from __future__ import annotations

import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class FleetProfile:
    id: str
    label: str
    topology: str  # "single" | "cascade"
    models: tuple[str, ...]
    weight_file_mib: int
    vram_delta_mib: int  # Measured incremental GPU VRAM over live desktop (C=1)
    kv_per_extra_slot_mib: int  # Incremental VRAM per additional concurrent `-np` slot (q8_0 KV)
    host_ram_mib: int  # Measured llama-server RSS
    dev_pass_rate: str
    dev_clarify: str
    dev_false_clarify: int
    dev_verified_per_sec_c1: float
    dev_verified_per_sec_c4: float | None
    dev_median_ms: float
    recommended_role: str


# Empirically measured on Ryzen 7 5800X + NVIDIA RTX 3070 8 GB (GA104) with live desktop
# on eval_dev_v3 (160 tasks: 144 coding + 16 clarify, pinned rigc @ f51bb95, q8_0 KV, static Rig n-gram cache).
MEASURED_PROFILES: tuple[FleetProfile, ...] = (
    FleetProfile(
        id="wsp_rai2_0.5b_v52_iq4xs",
        label="WSP-Rai2-0.5B-v5.2 (Surgical-MLP64, COMPACT-32k, Rig-imatrix IQ4_XS)",
        topology="single",
        models=("checkpoints/rai2_0.5b_v52_wsp/gguf/rai2-0.5b-v52-wsp-v32k-iq4_xs.gguf",),
        weight_file_mib=221,
        vram_delta_mib=490,
        kv_per_extra_slot_mib=12,
        host_ram_mib=530,
        dev_pass_rate="72/144 (50.0%)",
        dev_clarify="14/16",
        dev_false_clarify=4,
        dev_verified_per_sec_c1=1.463,
        dev_verified_per_sec_c4=None,
        dev_median_ms=216.7,
        recommended_role="Ultra-tiny 221 MB edge worker (964 tok/s, 15.6 ms TTFT, ~0.49 GiB VRAM delta)",
    ),
    FleetProfile(
        id="rai2_1.5b_v52_iq4xs",
        label="Rai2-1.5B-v5.2 (COMPACT-32k, Rig-imatrix IQ4_XS + static Rig n-gram cache)",
        topology="single",
        models=("checkpoints/rai2_1.5b_v52/gguf/rai2-1.5b-v52-v32k-iq4_xs.gguf",),
        weight_file_mib=707,
        vram_delta_mib=1050,
        kv_per_extra_slot_mib=34,
        host_ram_mib=560,
        dev_pass_rate="96/144 (66.7%)",
        dev_clarify="16/16",
        dev_false_clarify=1,
        dev_verified_per_sec_c1=1.658,
        dev_verified_per_sec_c4=None,
        dev_median_ms=303.3,
        recommended_role="FASTEST SINGLE-MODEL WORKER: 1.66 ver/s (681 tok/s, +1.05 GiB VRAM, >5 GiB free for rigvk)",
    ),
    FleetProfile(
        id="rai2_7b_v52_q4km",
        label="Rai2-7B-v5.2 (COMPACT-32k, Q4_K_M + static Rig n-gram cache)",
        topology="single",
        models=("checkpoints/rai2_7b_v52/gguf/rai2-7b-v52-v32k-q4_k_m.gguf",),
        weight_file_mib=3994,
        vram_delta_mib=4300,
        kv_per_extra_slot_mib=84,
        host_ram_mib=620,
        dev_pass_rate="118/144 (81.9%)",
        dev_clarify="16/16",
        dev_false_clarify=0,
        dev_verified_per_sec_c1=0.700,
        dev_verified_per_sec_c4=None,
        dev_median_ms=805.4,
        recommended_role="Single-model 7B specialist (24/24 repair, 12/12 GPU kernels, 0 FP, ~2.0 GiB free for rigvk)",
    ),
    FleetProfile(
        id="cascade_1.5b_rlvr_to_7b_v52",
        label="Phase2 Champion Cascade: Rai2-1.5B-v5.2-RLVR IQ4_XS -> rigc -> Rai2-7B-v5.2 Q4_K_M",
        topology="cascade",
        models=(
            "checkpoints/rai2_1.5b_v52_rlvr/gguf/rai2-1.5b-v52-rlvr-v32k-iq4_xs.gguf",
            "checkpoints/rai2_7b_v52/gguf/rai2-7b-v52-v32k-q4_k_m.gguf",
        ),
        weight_file_mib=4701,
        vram_delta_mib=5110,
        kv_per_extra_slot_mib=118,
        host_ram_mib=1180,
        dev_pass_rate="123/144 (85.4%)",
        dev_clarify="16/16",
        dev_false_clarify=0,
        dev_verified_per_sec_c1=1.184,
        dev_verified_per_sec_c4=None,
        dev_median_ms=373.8,
        recommended_role="DEFAULT CHAMPION: 123/144 (85.4%), 24/24 repair, 0 FP, 1.18 ver/s, ~1.5 GiB free for rigvk",
    ),
    FleetProfile(
        id="rai2_14b_v5_iq3xs",
        label="Rai2-14B-v5 (COMPACT-32k, Rig-imatrix IQ3_XS 5.3GB, q8_0 KV)",
        topology="single",
        models=("checkpoints/rai2_14b_v5/gguf/rai2-14b-v5-v32k-iq3_xs.gguf",),
        weight_file_mib=5354,
        vram_delta_mib=5990,
        kv_per_extra_slot_mib=128,
        host_ram_mib=740,
        dev_pass_rate="122/144 (84.7%)",
        dev_clarify="16/16",
        dev_false_clarify=0,
        dev_verified_per_sec_c1=0.375,
        dev_verified_per_sec_c4=None,
        dev_median_ms=1675.1,
        recommended_role="Single-model 14B accuracy specialist (6 perfect 100% strata, 0 FP; tight 8 GB C=1 only)",
    ),
    FleetProfile(
        id="cascade_cpu0.5b_to_gpu14b",
        label="Heterogeneous Silicon Cascade: 5800X-CPU WSP-0.5B-v5.2 -> rigc -> RTX3070 Rai2-14B-v5 IQ3_XS",
        topology="cascade",
        models=(
            "checkpoints/rai2_0.5b_v52_wsp/gguf/rai2-0.5b-v52-wsp-v32k-iq4_xs.gguf",
            "checkpoints/rai2_14b_v5/gguf/rai2-14b-v5-v32k-iq3_xs.gguf",
        ),
        weight_file_mib=5575,
        vram_delta_mib=5990,
        kv_per_extra_slot_mib=128,
        host_ram_mib=1240,
        dev_pass_rate="116/144 (80.6%)",
        dev_clarify="14/16",
        dev_false_clarify=4,
        dev_verified_per_sec_c1=0.417,
        dev_verified_per_sec_c4=None,
        dev_median_ms=1197.0,
        recommended_role="Heterogeneous CPU+GPU cascade (0 MiB Tier-1 VRAM, -29% median latency vs 14B alone)",
    ),
    # --- Phase 4 (Rai Nano 3: Rig-Wire v4_wire + Wave 2 rigc @ 7af3215 + Solver-Bridged RLVR) ---
    FleetProfile(
        id="rai3_1.5b_v6_rlvr_iq4xs",
        label="Rai3-1.5B-v6-RLVR (Track A WireBPE COMPACT-32k, Rig-imatrix IQ4_XS + Rig-Wire cache)",
        topology="single",
        models=("checkpoints/rai3_1.5b_v6_rlvr/gguf/rai3-1.5b-v6-rlvr-v32k-iq4_xs.gguf",),
        weight_file_mib=707,
        vram_delta_mib=1050,
        kv_per_extra_slot_mib=34,
        host_ram_mib=560,
        dev_pass_rate="102/144 (70.8%, 75/160 H4)",
        dev_clarify="16/16",
        dev_false_clarify=0,
        dev_verified_per_sec_c1=2.326,
        dev_verified_per_sec_c4=None,
        dev_median_ms=235.0,
        recommended_role="ALL-TIME SPEED CHAMPION: 2.33 ver/s (2.56 raw, 1.01 H4, +35% vs Rai2-1.5B), 24/24 repair, 0 FP, >5 GiB free",
    ),
    FleetProfile(
        id="rai3_7b_v6_rlvr_q4km",
        label="Rai3-7B-v6-RLVR (Track A WireBPE COMPACT-32k, Q4_K_M + Rig-Wire cache + RigTrace)",
        topology="single",
        models=("checkpoints/rai3_7b_v6_rlvr/gguf/rai3-7b-v6-rlvr-v32k-q4_k_m.gguf",),
        weight_file_mib=3897,
        vram_delta_mib=4180,
        kv_per_extra_slot_mib=84,
        host_ram_mib=620,
        dev_pass_rate="110/144 (76.4%, 87/160 H4)",
        dev_clarify="16/16",
        dev_false_clarify=0,
        dev_verified_per_sec_c1=1.145,
        dev_verified_per_sec_c4=None,
        dev_median_ms=522.2,
        recommended_role="Pure Rig-Wire 7B specialist (+25% faster than Rai2-7B, -35% med latency, 0 FP)",
    ),
    FleetProfile(
        id="cascade_rai3_pure_wire_rlvr",
        label="Rai3 Pure-Wire RLVR Cascade: Rai3-1.5B-v6-RLVR -> RigSolver+RigSketch+RigTrace -> Rai3-7B-v6-RLVR",
        topology="cascade",
        models=(
            "checkpoints/rai3_1.5b_v6_rlvr/gguf/rai3-1.5b-v6-rlvr-v32k-iq4_xs.gguf",
            "checkpoints/rai3_7b_v6_rlvr/gguf/rai3-7b-v6-rlvr-v32k-q4_k_m.gguf",
        ),
        weight_file_mib=4604,
        vram_delta_mib=4950,
        kv_per_extra_slot_mib=118,
        host_ram_mib=1180,
        dev_pass_rate="118/144 (81.9%, 99/160 H4)",
        dev_clarify="16/16",
        dev_false_clarify=0,
        dev_verified_per_sec_c1=1.604,
        dev_verified_per_sec_c4=None,
        dev_median_ms=282.1,
        recommended_role="FASTEST RESIDENT 8 GB CASCADE: 1.60 ver/s (+30% H4 speed vs Rai2 Cascade), 24/24 repair, 12/12 GPU, 0 FP",
    ),
    FleetProfile(
        id="cascade_rai3_cross_protocol",
        label="Rai3 Cross-Protocol Champion Cascade: Rai3-1.5B-v6-RLVR [v4_wire] -> RigSolver+RigSketch -> Rai2-7B-v5.2 [v3_compact]",
        topology="cascade",
        models=(
            "checkpoints/rai3_1.5b_v6_rlvr/gguf/rai3-1.5b-v6-rlvr-v32k-iq4_xs.gguf",
            "checkpoints/rai2_7b_v52/gguf/rai2-7b-v52-v32k-q4_k_m.gguf",
        ),
        weight_file_mib=4701,
        vram_delta_mib=5010,
        kv_per_extra_slot_mib=118,
        host_ram_mib=1180,
        dev_pass_rate="129/144 (89.6%, 114/160 H4)",
        dev_clarify="16/16",
        dev_false_clarify=0,
        dev_verified_per_sec_c1=1.304,
        dev_verified_per_sec_c4=None,
        dev_median_ms=298.7,
        recommended_role="PHASE 4 SEALED H4 CHAMPION: 114/160 (71.3%) @ 0.585 ver/s (+3 tasks & +16% vs Rai2 Cascade), 6/9 RigInfer (1.53x), 0 FP",
    ),
)


def probe_host_resources() -> dict[str, int]:
    """Query live GPU VRAM (via nvidia-smi) and host RAM (via /proc/meminfo) in MiB."""
    vram_total = 0
    vram_used = 0
    vram_free = 0
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total,memory.used,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=5,
        )
        parts = [int(x.strip()) for x in r.stdout.strip().splitlines()[0].split(",")]
        vram_total, vram_used, vram_free = parts[0], parts[1], parts[2]
    except Exception:
        pass

    ram_total = 0
    ram_avail = 0
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                ram_total = int(line.split()[1]) // 1024
            elif line.startswith("MemAvailable:"):
                ram_avail = int(line.split()[1]) // 1024
    except Exception:
        pass

    return {
        "vram_total_mib": vram_total,
        "vram_used_mib": vram_used,
        "vram_free_mib": vram_free,
        "ram_total_mib": ram_total,
        "ram_avail_mib": ram_avail,
    }


def plan_fleet(
    *,
    free_vram_mib: int,
    free_ram_mib: int,
    reserve_vram_mib: int = 350,
    profiles: tuple[FleetProfile, ...] = MEASURED_PROFILES,
) -> list[dict[str, Any]]:
    """Compute which Rai profiles fit right now, remaining VRAM, and max safe `-np` slots."""
    usable_vram = max(0, free_vram_mib - reserve_vram_mib)
    plan: list[dict[str, Any]] = []
    for p in profiles:
        fits_vram = usable_vram >= p.vram_delta_mib
        fits_ram = free_ram_mib >= p.host_ram_mib
        fits = fits_vram and fits_ram
        headroom_mib = usable_vram - p.vram_delta_mib if fits else usable_vram - p.vram_delta_mib
        if fits:
            extra_slots = max(0, headroom_mib // max(1, p.kv_per_extra_slot_mib))
            max_slots = min(16, 1 + extra_slots)
            # Note: On GA104 with ngram-cache (m=16), C=1 already saturates the W4A16 compute ridge!
            optimal_slots = 1
        else:
            max_slots = 0
            optimal_slots = 0
        row = asdict(p)
        row.update(
            {
                "fits": fits,
                "vram_headroom_after_load_mib": headroom_mib,
                "max_concurrent_slots_by_vram": max_slots,
                "optimal_slots_with_ngram_spec": optimal_slots,
            }
        )
        plan.append(row)
    return plan
