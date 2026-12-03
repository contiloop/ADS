from __future__ import annotations

import sys
from pathlib import Path
from unittest import TestCase


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from config_loader import compose_config
from teacher_generation import _candidate_item, _teacher_request_audit
from train import _source_length_summary
from wandb_logging import subset_summary_payload


class AblationLoggingTest(TestCase):
    def test_length_metrics_use_fixed_bins_when_stratification_is_disabled(self) -> None:
        path = REPO_ROOT / "configs/config.yaml"
        rows = [{"source_tokens": n} for n in (1, 64, 65, 256, 257, 1280, 1281, None)]
        stratified = _source_length_summary(compose_config(path), rows)
        unstratified = _source_length_summary(
            compose_config(path, ["data.length_bucket_selection.enabled=false"]), rows,
        )

        self.assertEqual(stratified, unstratified)
        self.assertEqual(unstratified["counts"], {
            "1-64": 2, "65-256": 2, "257-1280": 2, "out_of_range": 1, "unknown": 1,
        })
        self.assertEqual(unstratified["ratios"]["1-64"], 0.25)
        metrics = subset_summary_payload({"source_lengths": {"qe_selected": unstratified}})
        self.assertEqual(metrics["subset/source_lengths/qe_selected/1-64/count"], 2)
        self.assertEqual(metrics["subset/source_lengths/qe_selected/1-64/ratio"], 0.25)

    def test_teacher_audit_distinguishes_no_draft_from_missing_audit(self) -> None:
        audit = _teacher_request_audit([
            {"item_ids": ["old"]},
            {"item_ids": ["a", "b"], "items_with_draft_field": 0, "items_with_student_draft": 0},
        ])
        self.assertEqual(audit, {
            "request_items": 3,
            "items_with_draft_field": 0,
            "items_with_student_draft": 0,
            "items_without_audit": 1,
        })

        row = {"id": "a", "source": "An English source", "student_translation": "학생 번역"}
        self.assertNotIn("draft", _candidate_item(row, source_only=True))
        self.assertEqual(_candidate_item(row, source_only=False)["draft"], "학생 번역")
        metrics = subset_summary_payload({"teacher_request_audit": audit})
        self.assertEqual(metrics["subset/teacher_request_audit/items_with_student_draft"], 0)
        self.assertEqual(metrics["subset/teacher_request_audit/items_without_audit"], 1)
