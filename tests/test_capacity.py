from rigai.capacity import plan_fleet


def test_capacity_plan_respects_vram_and_rigvk_reserve() -> None:
    # Simulate an RTX 3070 with 6,200 MiB free after desktop and 1,500 MiB reserved for rigvk
    plan = plan_fleet(free_vram_mib=6200, free_ram_mib=16000, reserve_vram_mib=1500)
    by_id = {p["id"]: p for p in plan}
    assert by_id["cascade_0.5b_to_3b"]["fits"] is True
    assert by_id["cascade_0.5b_to_3b"]["vram_headroom_after_load_mib"] == 6200 - 1500 - 2450
    assert by_id["cascade_0.5b_to_3b"]["max_concurrent_slots_by_vram"] >= 4
    # 3B->7B cascade needs 5,600 MiB, so it must NOT fit when 1,500 MiB is reserved for rigvk
    assert by_id["cascade_3b_to_7b"]["fits"] is False
    assert by_id["cascade_3b_to_7b"]["max_concurrent_slots_by_vram"] == 0


def test_capacity_plan_tight_8gb_without_rigvk_allows_3b_to_7b() -> None:
    plan = plan_fleet(free_vram_mib=6400, free_ram_mib=16000, reserve_vram_mib=350)
    by_id = {p["id"]: p for p in plan}
    assert by_id["cascade_3b_to_7b"]["fits"] is True
    assert by_id["cascade_3b_to_7b"]["optimal_slots_with_ngram_spec"] == 1
