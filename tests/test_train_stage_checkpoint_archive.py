from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from train_stage import _archive_subset_checkpoint, _should_archive_checkpoint
from upload_run import _iter_upload_files


class TrainStageCheckpointArchiveTest(TestCase):
    def test_every_four_completed_subsets_and_the_last_subset_are_archived(self) -> None:
        first_subset = 2  # The run resumes at subset_002 but its cadence stays anchored at zero.
        archived = [
            idx for idx in range(first_subset, 23)
            if _should_archive_checkpoint(every_n=4, run_start=0, stage_end=23, subset_idx=idx)
        ]
        self.assertEqual(archived, [3, 7, 11, 15, 19, 22])
        self.assertFalse(_should_archive_checkpoint(every_n=0, run_start=0, stage_end=23, subset_idx=22))

    def test_archive_survives_rotation_and_is_included_in_the_results_upload(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint_root = root / "checkpoints"
            source = checkpoint_root / "checkpoint-32"
            source.mkdir(parents=True)
            cfg = {"paths": {"artifact_root": str(root), "checkpoint_dir": str(checkpoint_root)}}
            (checkpoint_root / "sft_stage_state_subset_003.json").write_text(
                json.dumps({"status": "completed", "actual_global_step": 32}), encoding="utf-8",
            )
            for name in ("model.safetensors", "optimizer.pt", "scheduler.pt", "trainer_state.json"):
                (source / name).write_bytes(name.encode())

            archived = _archive_subset_checkpoint(cfg, subset_idx=3, allow_missing=False)
            path = Path(archived["path"])
            self.assertEqual(path.relative_to(root), Path("checkpoint_archive/subset_003/checkpoint-32"))
            self.assertEqual((path / "optimizer.pt").read_bytes(), b"optimizer.pt")
            self.assertEqual((path / "scheduler.pt").read_bytes(), b"scheduler.pt")
            self.assertFalse(list(path.parent.glob(".copy-*")))

            shutil.rmtree(source)
            self.assertEqual(_archive_subset_checkpoint(cfg, subset_idx=3, allow_missing=True), archived)
            self.assertIn(path / "model.safetensors", _iter_upload_files(root, ["checkpoints/*"]))

            shutil.rmtree(path)
            missing = _archive_subset_checkpoint(cfg, subset_idx=3, allow_missing=True)
            self.assertEqual(missing["status"], "unavailable")
            with self.assertRaisesRegex(SystemExit, "checkpoint is missing"):
                _archive_subset_checkpoint(cfg, subset_idx=3, allow_missing=False)
