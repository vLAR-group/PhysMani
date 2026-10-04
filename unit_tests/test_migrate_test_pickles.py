"""Regression coverage for the offline legacy test-data migration."""

import copy
import importlib.util
import json
import os
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest import mock

import numpy as np

from physmani_bench.episode_types import LowDimObsDemo
from physmani_bench.io_utils import read_pkl


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "unit_tests/fixtures/low_dim_obs_legacy.pkl"
SPEC = importlib.util.spec_from_file_location(
    "migrate_test_pickles", ROOT / "scripts/exp/physmani_data/migrate_test_pickles.py"
)
migration = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(migration)


class MigrationTest(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        self.root = Path(self.work.name)
        self.source = self.root / "source"
        self.episode = self.source / "task/all_variations/episodes/episode17"
        self.episode.mkdir(parents=True)
        self.original = FIXTURE.read_bytes()
        (self.episode / migration.LOW_DIM).write_bytes(self.original)
        (self.episode / "variation_number.pkl").write_bytes(pickle.dumps(0))
        (self.episode / "image.png").write_bytes(b"opaque image bytes\0\xff")
        self.output = self.root / "converted"

    def migrate(self, **kwargs):
        return migration.migrate(self.source, self.output,
                                 expected_tasks=1, episodes_per_task=1, **kwargs)

    def test_legacy_conversion_preserves_all_fields_and_source(self):
        destination = self.root / "new.pkl"
        with migration.without_legacy_imports():
            with self.assertRaises(ModuleNotFoundError):
                pickle.loads(self.original)
        record = migration.convert_episode(self.episode / migration.LOW_DIM, destination)
        with migration.without_legacy_imports(), destination.open("rb") as stream:
            converted = pickle.load(stream)
        self.assertIs(type(converted), LowDimObsDemo)
        self.assertEqual(len(converted), 2)
        migration.assert_equal(read_pkl(FIXTURE), converted)
        self.assertNotIn(b"utils.common_utils", destination.read_bytes())
        self.assertEqual((self.episode / migration.LOW_DIM).read_bytes(), self.original)
        self.assertEqual(record["frames"], 2)
        self.assertNotEqual(record["source_sha256"], record["output_sha256"])

    def test_copy_is_independent_and_remaps_container_links(self):
        index = self.source / "task/variation0/episodes"
        index.mkdir(parents=True)
        alias = Path("/container/original/test")
        (index / "episode0").symlink_to(alias / "task/all_variations/episodes/episode17")
        (index / "episode1").symlink_to("../../all_variations/episodes/episode17")
        report = self.migrate(aliases=[alias])
        new_episode = self.output / "test/task/all_variations/episodes/episode17"
        for name in ("image.png", "variation_number.pkl"):
            self.assertEqual((new_episode / name).read_bytes(), (self.episode / name).read_bytes())
            self.assertNotEqual((new_episode / name).stat().st_ino, (self.episode / name).stat().st_ino)
        for name in ("episode0", "episode1"):
            link = self.output / "test/task/variation0/episodes" / name
            self.assertFalse(os.path.isabs(os.readlink(link)))
            self.assertEqual(link.resolve(strict=True), new_episode)
        self.assertEqual(os.readlink(index / "episode0"), str(alias / "task/all_variations/episodes/episode17"))
        self.assertEqual(report["converted_episodes"], 1)
        self.assertEqual(report["copied_files"], 2)
        self.assertEqual(report["relative_links_verified"], 2)
        self.assertEqual(json.loads((self.output / "validation.json").read_text())["status"], "PASS")

    def test_refuses_existing_output_without_touching_it(self):
        self.output.mkdir()
        marker = self.output / "keep"
        marker.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            self.migrate()
        self.assertEqual(marker.read_bytes(), b"keep")
        self.assertEqual(list(self.output.iterdir()), [marker])

    def test_refuses_existing_pickle_destination(self):
        destination = self.root / "new.pkl"
        destination.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            migration.convert_episode(self.episode / migration.LOW_DIM, destination)
        self.assertEqual(destination.read_bytes(), b"keep")

    def test_refuses_nested_output_before_creating_files(self):
        self.output = self.source / "new"
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.migrate()
        self.assertFalse(self.output.exists())

    def test_refuses_external_links_before_creating_output(self):
        external = self.root / "external"
        external.mkdir()
        (self.source / "escape").symlink_to(external)
        with self.assertRaisesRegex(ValueError, "External/unmapped"):
            self.migrate()
        self.assertFalse(self.output.exists())

    def test_refuses_missing_link_target_before_creating_output(self):
        (self.source / "missing").symlink_to("does-not-exist")
        with self.assertRaises(FileNotFoundError):
            self.migrate()
        self.assertFalse(self.output.exists())

    def test_task_count_is_checked_before_creating_output(self):
        with self.assertRaisesRegex(ValueError, "task/episode counts"):
            migration.migrate(self.source, self.output)
        self.assertFalse(self.output.exists())

    def test_insufficient_space_is_checked_before_creating_output(self):
        with mock.patch.object(migration.shutil, "disk_usage", return_value=mock.Mock(free=0)):
            with self.assertRaisesRegex(OSError, "space"):
                self.migrate()
        self.assertFalse(self.output.exists())

    def test_corruption_stops_without_success_report(self):
        original_dump = pickle.dump

        def corrupt(obj, stream, **kwargs):
            altered = copy.deepcopy(obj)
            altered[0].gripper_pose[0] += 1
            original_dump(altered, stream, **kwargs)

        with mock.patch.object(migration.pickle, "dump", side_effect=corrupt):
            with self.assertRaisesRegex(ValueError, "gripper_pose.*array values"):
                self.migrate()
        self.assertFalse((self.output / "validation.json").exists())
        self.assertEqual((self.episode / migration.LOW_DIM).read_bytes(), self.original)

    def test_every_field_type_shape_dtype_and_order_are_checked(self):
        original = read_pkl(FIXTURE)
        mutations = [
            lambda d: d._observations.pop(),
            lambda d: d._observations.reverse(),
            lambda d: d[0].misc.pop("frame_id"),
            lambda d: d[0].misc.update(extra=1),
            lambda d: setattr(d[0], "gripper_open", 42.0),
            lambda d: setattr(d[0], "gripper_pose", d[0].gripper_pose.astype(np.float64)),
            lambda d: setattr(d[0], "gripper_pose", d[0].gripper_pose.reshape(1, -1)),
            lambda d: d[0].misc["front_camera_intrinsics"].__setitem__((0, 0), 42),
            lambda d: d._expert_trajectories.append(np.array([1, 2])),
        ]
        for index, mutate in enumerate(mutations):
            with self.subTest(mutation=index):
                altered = copy.deepcopy(original)
                mutate(altered)
                with self.assertRaises(ValueError):
                    migration.assert_equal(original, altered)
        with self.assertRaisesRegex(TypeError, "unsupported"):
            migration.assert_equal(object(), object())
        with self.assertRaises(ValueError):
            migration.assert_equal(np.array([np.nan]), np.array([np.nan]))

    def test_global_scan_handles_protocols_and_memoized_modules(self):
        current = read_pkl(FIXTURE)
        for protocol in range(2, 6):
            with self.subTest(protocol=protocol):
                refs = migration.pickle_globals(pickle.dumps(current, protocol=protocol))
                self.assertIn((migration.NEW_MODULE, "LowDimObsDemo"), refs)
                self.assertIn((migration.NEW_MODULE, "LowDimObservation"), refs)
        legacy = migration.pickle_globals(self.original)
        self.assertIn((migration.OLD_MODULE, "LowDimObsDemo"), legacy)
        self.assertIn((migration.OLD_MODULE, "LowDimObservation"), legacy)

    def test_global_scan_does_not_confuse_plain_strings_with_references(self):
        refs = migration.pickle_globals(pickle.dumps({"text": "utils.common_utils"}))
        self.assertEqual(refs, set())

    def test_global_scan_rejects_unresolved_references_and_trailing_data(self):
        for payload in (b"\x80\x02\x82\x01.", b"\x80\x04KK\x01\x93.",
                        pickle.dumps(0) + b"unexpected"):
            with self.subTest(payload=payload), self.assertRaises((ValueError, IndexError)):
                migration.pickle_globals(payload)


if __name__ == "__main__":
    unittest.main()
