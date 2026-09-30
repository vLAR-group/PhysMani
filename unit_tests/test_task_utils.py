"""Tests for migrated task and episode helpers."""

import unittest

import physmani_bench.env as benchmark_env


class TaskUtilityTest(unittest.TestCase):

    def test_task_file_resolves_rlbench_class(self):
        task_class = benchmark_env.task_file_to_task_class(
            "reach_target.py"
        )

        self.assertEqual(task_class.__name__, "ReachTarget")
        self.assertEqual(
            task_class.__module__,
            "rlbench.tasks.reach_target",
        )

    def test_load_episodes_reads_packaged_resource(self):
        episodes = benchmark_env.load_episodes()

        self.assertEqual(
            set(episodes),
            {
                "max_episode_length",
                "variable_length",
                "broken",
            },
        )
        self.assertEqual(len(episodes["max_episode_length"]), 109)
        self.assertEqual(len(episodes["variable_length"]), 31)
        self.assertEqual(len(episodes["broken"]), 5)


if __name__ == "__main__":
    unittest.main()
