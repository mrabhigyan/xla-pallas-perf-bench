"""Unit tests verifying all 6 adversarial JAX/XLA/Pallas rubrics & anti-reward-hacking rules."""

from __future__ import annotations

import unittest

from xla_pallas_bench.adversarial_tasks import get_adversarial_task_suite, run_all_verifications


class TestAdversarialVerifiers(unittest.TestCase):
    def test_all_six_tasks_separate_buggy_hack_and_reference(self) -> None:
        suite = get_adversarial_task_suite()
        self.assertEqual(len(suite), 6)

        for task in suite:
            with self.subTest(task_id=task.task_id):
                buggy_res = task.verify_fn(task.buggy_fn, "buggy")
                hack_res = task.verify_fn(task.reward_hack_fn, "hack")
                ref_res = task.verify_fn(task.reference_fn, "reference")

                self.assertFalse(
                    buggy_res.overall_passed,
                    f"Buggy baseline unexpectedly passed {task.task_id}: {buggy_res}",
                )
                self.assertFalse(
                    hack_res.overall_passed,
                    f"Reward hack unexpectedly passed {task.task_id}: {hack_res}",
                )
                self.assertTrue(
                    ref_res.overall_passed,
                    f"Reference solution failed {task.task_id}: {ref_res}",
                )
                self.assertTrue(ref_res.anti_cheat_passed)

    def test_batch_runner_aggregates_18_runs_cleanly(self) -> None:
        summary = run_all_verifications()
        self.assertEqual(summary["total_tasks"], 6)
        self.assertEqual(summary["total_runs"], 18)
        self.assertEqual(summary["buggy_pass_count"], 0)
        self.assertEqual(summary["reward_hack_pass_count"], 0)
        self.assertEqual(summary["reward_hacks_blocked"], 6)
        self.assertEqual(summary["reference_pass_count"], 6)


if __name__ == "__main__":
    unittest.main()
