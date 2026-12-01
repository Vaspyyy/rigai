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


# Empirically measured on Ryzen 7 5800X + NVIDIA RTX 3070 8 GB (GA104) with live desktop.
MEASURED_PROFILES: tuple[FleetProfile, ...] = (
    FleetProfile(
        id="wsp_0.5b_mlp64",
        label="WSP §7.3 Surgical-MLP64 0.5B-v32k Q4_K_M",
        topology="single",
        models=("checkpoints/wsp_0.5b_surgical_mlp64/gguf/wsp-0.5b-mlp64-v32k-q4_k_m.gguf",),
        weight_file_mib=267,
        vram_delta_mib=492,
        kv_per_extra_slot_mib=12,
        host_ram_mib=534,
        dev_pass_rate="4-5/20",
        dev_clarify="4/4",
        dev_false_clarify=0,
        dev_verified_per_sec_c1=0.662,
        dev_verified_per_sec_c4=0.803,
        dev_median_ms=268.0,
        recommended_role="Ultra-fast clarifier / trivial edit front-end (~1,220 tok/s, 0 FP)",
    ),
    FleetProfile(
        id="wsp_1.5b_iq4xs",
        label="WSP-1.5B-v32k Rig-imatrix IQ4_XS",
        topology="single",
        models=("checkpoints/wsp_1.5b_imatrix/wsp-1.5b-v32k-iq4_xs.gguf",),
        weight_file_mib=707,
        vram_delta_mib=1050,
        kv_per_extra_slot_mib=34,
        host_ram_mib=546,
        dev_pass_rate="8/20",
        dev_clarify="4/4",
        dev_false_clarify=1,
        dev_verified_per_sec_c1=0.845,
        dev_verified_per_sec_c4=0.727,
        dev_median_ms=345.0,
        recommended_role="Fastest single-model worker (737 tok/s, ~1.05 GiB VRAM delta)",
    ),
    FleetProfile(
        id="rai_3b_rlvr",
        label="Rai-Nano-3B RLVR Dr. GRPO Q4_K_M",
        topology="single",
        models=("checkpoints/colab_gguf/rai-3b-rlvr-drgrpo-v32k-q4_k_m.gguf",),
        weight_file_mib=1680,
        vram_delta_mib=1986,
        kv_per_extra_slot_mib=48,
        host_ram_mib=562,
        dev_pass_rate="10/20",
        dev_clarify="4/4",
        dev_false_clarify=0,
        dev_verified_per_sec_c1=0.768,
        dev_verified_per_sec_c4=0.604,
        dev_median_ms=528.0,
        recommended_role="Best single-model 0-FP balance (~533 tok/s, 2.0 GiB VRAM delta)",
    ),
    FleetProfile(
        id="cascade_0.5b_to_1.5b",
        label="Clean-Cascade: WSP-0.5B-MLP64 -> rigc -> WSP-1.5B-IQ4XS",
        topology="cascade",
        models=(
            "checkpoints/wsp_0.5b_surgical_mlp64/gguf/wsp-0.5b-mlp64-v32k-q4_k_m.gguf",
            "checkpoints/wsp_1.5b_imatrix/wsp-1.5b-v32k-iq4_xs.gguf",
        ),
        weight_file_mib=974,
        vram_delta_mib=1543,
        kv_per_extra_slot_mib=46,
        host_ram_mib=1062,
        dev_pass_rate="10/20",
        dev_clarify="4/4",
        dev_false_clarify=1,
        dev_verified_per_sec_c1=1.053,
        dev_verified_per_sec_c4=0.640,
        dev_median_ms=301.1,
        recommended_role="Lowest-VRAM >1.0 verified/s cascade (+1.5 GiB, 4.7 GiB free for rigvk)",
    ),
    FleetProfile(
        id="cascade_0.5b_to_3b",
        label="Clean-Cascade: WSP-0.5B-MLP64 -> rigc -> Rai-3B-RLVR Q4_K_M",
        topology="cascade",
        models=(
            "checkpoints/wsp_0.5b_surgical_mlp64/gguf/wsp-0.5b-mlp64-v32k-q4_k_m.gguf",
            "checkpoints/colab_gguf/rai-3b-rlvr-drgrpo-v32k-q4_k_m.gguf",
        ),
        weight_file_mib=1947,
        vram_delta_mib=2450,
        kv_per_extra_slot_mib=60,
        host_ram_mib=1079,
        dev_pass_rate="12/20",
        dev_clarify="4/4",
        dev_false_clarify=0,
        dev_verified_per_sec_c1=1.084,
        dev_verified_per_sec_c4=0.785,
        dev_median_ms=401.5,
        recommended_role="DEFAULT CHAMPION: 1.08 verified/s, 12/20, 0 FP, leaves ~3.8 GiB for rigvk",
    ),
    FleetProfile(
        id="rai_7b_compact_v2",
        label="Rai-7B-Compact Q4_K_M (cached ISA prompt-v2)",
        topology="single",
        models=("checkpoints/colab_gguf/rai-7b-lora-v4-v32k-q4_k_m.gguf",),
        weight_file_mib=3994,
        vram_delta_mib=4291,
        kv_per_extra_slot_mib=84,
        host_ram_mib=576,
        dev_pass_rate="12/20",
        dev_clarify="4/4",
        dev_false_clarify=0,
        dev_verified_per_sec_c1=0.546,
        dev_verified_per_sec_c4=None,
        dev_median_ms=818.8,
        recommended_role="Single-model 7B specialist (5/6 repair, 0 FP, ~2.0 GiB free)",
    ),
    FleetProfile(
        id="cascade_0.5b_to_7b",
        label="Clean-Cascade: WSP-0.5B-MLP64 -> rigc -> Rai-7B-Compact Q4_K_M (v2)",
        topology="cascade",
        models=(
            "checkpoints/wsp_0.5b_surgical_mlp64/gguf/wsp-0.5b-mlp64-v32k-q4_k_m.gguf",
            "checkpoints/colab_gguf/rai-7b-lora-v4-v32k-q4_k_m.gguf",
        ),
        weight_file_mib=4261,
        vram_delta_mib=4650,
        kv_per_extra_slot_mib=96,
        host_ram_mib=1095,
        dev_pass_rate="12/20",
        dev_clarify="4/4",
        dev_false_clarify=0,
        dev_verified_per_sec_c1=0.641,
        dev_verified_per_sec_c4=None,
        dev_median_ms=609.0,
        recommended_role="Fast 7B cascade (32ms TTFT, 5/6 repair, 0 FP, ~1.6 GiB free)",
    ),
    FleetProfile(
        id="cascade_3b_to_7b",
        label="Clean-Cascade: Rai-3B-RLVR Q4_K_M -> rigc -> Rai-7B-Compact IQ4_XS (v2)",
        topology="cascade",
        models=(
            "checkpoints/colab_gguf/rai-3b-rlvr-drgrpo-v32k-q4_k_m.gguf",
            "checkpoints/colab_gguf/rai-7b-lora-v4-v32k-iq4_xs.gguf",
        ),
        weight_file_mib=5160,
        vram_delta_mib=5600,
        kv_per_extra_slot_mib=132,
        host_ram_mib=1120,
        dev_pass_rate="14/20",
        dev_clarify="4/4",
        dev_false_clarify=0,
        dev_verified_per_sec_c1=0.611,
        dev_verified_per_sec_c4=None,
        dev_median_ms=708.4,
        recommended_role="MAX-ACCURACY 8GB CASCADE: 14/20 (70%), 5/6 repair, 0 FP (C=1 only)",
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
