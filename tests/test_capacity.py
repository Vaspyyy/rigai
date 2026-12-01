from rigai.capacity import plan_fleet


def test_capacity_plan_respects_vram_and_rigvk_reserve() -> None:
    # Simulate an RTX 3070 with 6,600 MiB free after desktop and 1,200 MiB reserved for rigvk
    plan = plan_fleet(free_vram_mib=6600, free_ram_mib=16000, reserve_vram_mib=1200)
    by_id = {p["id"]: p for p in plan}
    assert by_id["rai2_1.5b_v52_iq4xs"]["fits"] is True
    assert by_id["rai2_1.5b_v52_iq4xs"]["max_concurrent_slots_by_vram"] >= 8
    assert by_id["cascade_1.5b_rlvr_to_7b_v52"]["fits"] is True
    assert by_id["cascade_1.5b_rlvr_to_7b_v52"]["vram_headroom_after_load_mib"] == 6600 - 1200 - 5110
    # 14B IQ3_XS needs 5,990 MiB, so it must NOT fit when 1,200 MiB is reserved for rigvk
    assert by_id["rai2_14b_v5_iq3xs"]["fits"] is False
    assert by_id["rai2_14b_v5_iq3xs"]["max_concurrent_slots_by_vram"] == 0


def test_capacity_plan_tight_8gb_without_rigvk_allows_14b() -> None:
    plan = plan_fleet(free_vram_mib=6600, free_ram_mib=16000, reserve_vram_mib=350)
    by_id = {p["id"]: p for p in plan}
    assert by_id["rai2_14b_v5_iq3xs"]["fits"] is True
    assert by_id["rai2_14b_v5_iq3xs"]["optimal_slots_with_ngram_spec"] == 1
    assert by_id["cascade_1.5b_rlvr_to_7b_v52"]["fits"] is True
