import math
import unittest

from machine_tending_v4 import (
    PAYLOAD_STAGES, RISK_LABELS, SAFE_HARD_STAGES, allocate_cell_quotas,
    candidate_score, estimated_surface_clearance, forced_region_exclusions,
    load_cell_quota_manifest, machine_position_candidates,
    position_macro_region, select_cell, select_supplement_model,
    supplement_position_candidates,
)


class MachineTendingV4Tests(unittest.TestCase):
    def test_51_images_allocate_one_per_cross_cell(self):
        quotas = allocate_cell_quotas(51, seed=68000)
        self.assertEqual(len(quotas), 51)
        self.assertEqual(set(quotas.values()), {1})
        self.assertEqual(sum(quotas.values()), 51)

    def test_500_images_are_even_and_reproducible(self):
        a = allocate_cell_quotas(500, seed=69000)
        b = allocate_cell_quotas(500, seed=69000)
        self.assertEqual(a, b)
        self.assertEqual(sum(a.values()), 500)
        self.assertLessEqual(max(a.values()) - min(a.values()), 1)

    def test_scheduler_rotates_risks_and_revisits_cooled_cell(self):
        quotas = allocate_cell_quotas(51, seed=1)
        runs = []
        selected_risks = []
        for seed in range(6):
            cell, _ = select_cell(quotas, runs, [], seed)
            selected_risks.append(cell[1])
            runs.append({"target_process_stage_index": cell[0],
                         "target_risk_label": cell[1], "accepted": 0})
        self.assertEqual(set(selected_risks[:3]), set(RISK_LABELS))

        failing = (6, "safe")
        runs = [{"target_process_stage_index": failing[0],
                 "target_risk_label": failing[1], "accepted": 0}
                for _ in range(4)]
        cell, info = select_cell(quotas, runs, [], seed=99,
                                 failure_streak_limit=4, cooldown_runs=12)
        self.assertNotEqual(cell, failing)
        self.assertGreaterEqual(info["cooldown_active_cells"], 1)

        # After twelve other selections, the failed cell is eligible again;
        # it is never permanently removed.
        other = (0, "danger")
        two_quotas = {failing: 1, other: 1}
        cooled_runs = list(runs)
        cooled_runs.extend({"target_process_stage_index": other[0],
                            "target_risk_label": other[1], "accepted": 1}
                           for _ in range(12))
        accepted = [{"robot_task_stage_index": other[0],
                     "skin_label": other[1]}]
        cell, _ = select_cell(two_quotas, cooled_runs, accepted, seed=101,
                              failure_streak_limit=4, cooldown_runs=12)
        self.assertEqual(cell, failing)

    def test_safe_hard_stages_have_far_candidates(self):
        for stage in SAFE_HARD_STAGES:
            candidates = machine_position_candidates(stage, "safe")
            self.assertTrue(any(y <= -1.70 for _, y in candidates))

    def test_safe_ranking_prefers_margin_and_history_diversity(self):
        stage = 11
        near = (0.50, -1.15)
        far = (0.70, -1.75)
        self.assertGreater(
            estimated_surface_clearance(far, stage, "pick_fruit.usdc"),
            estimated_surface_clearance(near, stage, "pick_fruit.usdc"),
        )
        self.assertLess(
            candidate_score(far, stage, "safe", "pick_fruit.usdc"),
            candidate_score(near, stage, "safe", "pick_fruit.usdc"),
        )
        score_once = candidate_score(far, stage, "safe", prior_attempts=0)
        score_repeated = candidate_score(far, stage, "safe", prior_attempts=8)
        self.assertGreater(score_repeated, score_once)

    def test_supplement_manifest_exact_quotas(self):
        quotas = load_cell_quota_manifest(
            "config/machine_tending_v4_supplement_21.json"
        )
        self.assertEqual(quotas, {
            (1, "caution"): 1, (2, "caution"): 10, (3, "caution"): 10,
        })
        self.assertEqual(sum(quotas.values()), 21)

    def test_stage2_payload_is_not_in_ranking_envelope(self):
        self.assertNotIn(2, PAYLOAD_STAGES)
        self.assertIn(3, PAYLOAD_STAGES)

    def test_stage2_3_supplement_grid_is_diverse_and_in_aisle(self):
        for stage in (2, 3):
            points = supplement_position_candidates(stage, "caution")
            self.assertEqual(len(points), 25)
            self.assertEqual(len(set(points)), 25)
            self.assertTrue(all(x >= 1.35 for x, _ in points))
            self.assertGreaterEqual(len({position_macro_region(p) for p in points}), 6)

    def test_model_selection_uses_cell_attempts_not_accepted_lock(self):
        models = [{"id": "worker_debra"}, {"id": "worker02"}, {"id": "worker03"}]
        runs = [{"target_process_stage_index": 2, "target_risk_label": "caution",
                 "human_model_id": "worker_debra", "accepted": 0}
                for _ in range(8)]
        selected = select_supplement_model(models, runs, (2, "caution"), 72000)
        self.assertNotEqual(selected["id"], "worker_debra")

    def test_repeated_failure_forces_macro_region_switch(self):
        region = "x00_y00"
        runs = [{"target_process_stage_index": 2, "target_risk_label": "caution",
                 "position_macro_region": region, "accepted": 0}
                for _ in range(4)]
        self.assertEqual(forced_region_exclusions(runs, (2, "caution"), 4), {region})

    def test_stage3_collision_penalty_lowers_region_priority_not_permanently(self):
        point = (1.42, 0.15)
        base = candidate_score(point, 3, "caution", empirical_offset=.52)
        penalized = candidate_score(point, 3, "caution", empirical_offset=.52,
                                    placement_collision_attempts=4)
        capped = candidate_score(point, 3, "caution", empirical_offset=.52,
                                 placement_collision_attempts=100)
        self.assertGreater(penalized, base)
        self.assertTrue(math.isfinite(capped))

    def test_manifest_scheduler_cooldown_changes_cell(self):
        quotas = {(1, "caution"): 1, (2, "caution"): 10, (3, "caution"): 10}
        runs = [{"target_process_stage_index": 2, "target_risk_label": "caution",
                 "accepted": 0} for _ in range(4)]
        cell, info = select_cell(quotas, runs, [], 72004, 4, 12)
        self.assertNotEqual(cell, (2, "caution"))
        self.assertEqual(info["cooldown_active_cells"], 1)


if __name__ == "__main__":
    unittest.main()
