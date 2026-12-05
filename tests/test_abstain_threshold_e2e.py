"""End-to-end tests for M8 HTTP dispatch, CLI commands, and the full review -> release -> bind loop."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from clinical_rag_guard.api import dispatch
from clinical_rag_guard.cli import ClinicalRagPipeline, main as cli_main
from clinical_rag_guard.dept_acl_prefilter.contracts import DoctorIdentity
from clinical_rag_guard.dialogue_coref_resolver import DialogueTurn


class TestAbstainThresholdE2e(unittest.TestCase):
    """HTTP + CLI verification of review intake, release gating, version binding, and export basis."""

    def setUp(self) -> None:
        self.pipeline = ClinicalRagPipeline(db_path=":memory:")
        self.pipeline.bootstrap_sample_corpus()
        self.shift_id = "SHIFT-E2E-NIGHT"

    def tearDown(self) -> None:
        self.pipeline.db.close()

    def _ask_http(self, session: str, department: str, query: str) -> dict:
        doctor = {
            "CARDIOLOGY": ("DOC-CARD-102", "ATTENDING", ["PUBLIC", "DEPT_INTERNAL"]),
            "ENDOCRINOLOGY": ("DOC-ENDO-205", "RESIDENT", ["PUBLIC", "DEPT_INTERNAL"]),
        }[department]
        code, resp = dispatch(
            "POST",
            "/api/qa/ask",
            {
                "session_id": session,
                "doctor": {
                    "doctor_id": doctor[0],
                    "department": department,
                    "rank": doctor[1],
                    "granted_clearances": doctor[2],
                },
                "query_timestamp": "2026-06-15T12:00:00Z",
                "turns": [{"turn_id": 1, "speaker": "doctor", "text": query}],
            },
            pipeline=self.pipeline,
        )
        self.assertEqual(code, 200)
        return resp["receipt"]

    def _seed_enough_reviews_via_http(self) -> str:
        receipt_ids: list[str] = []
        for idx in range(16):
            receipt = self._ask_http(
                f"DLG-E2E-C-{idx}", "CARDIOLOGY", "非瓣膜性房颤 利伐沙班 CrCl 38 怎么减量？"
            )
            receipt_ids.append(receipt["receipt_id"])
        for idx in range(10):
            receipt = self._ask_http(
                f"DLG-E2E-E-{idx}", "ENDOCRINOLOGY", "eGFR 28 二甲双胍 SGLT2i 首选？"
            )
            receipt_ids.append(receipt["receipt_id"])

        for idx, receipt_id in enumerate(receipt_ids, 1):
            decision = "REJECT" if idx % 4 == 0 else "ACCEPT"
            code, resp = dispatch(
                "POST",
                "/api/threshold/reviews",
                {
                    "review_id": f"REV-E2E-{idx:04d}",
                    "receipt_id": receipt_id,
                    "review_decision": decision,
                    "shift_id": self.shift_id,
                    "reject_reason": "E2E 驳回依据" if decision == "REJECT" else "",
                },
                pipeline=self.pipeline,
            )
            self.assertEqual(code, 200, msg=resp)
        # Retransmit one review verbatim: must dedup, not double count.
        code, dup = dispatch(
            "POST",
            "/api/threshold/reviews",
            {
                "review_id": "REV-E2E-0001",
                "receipt_id": receipt_ids[0],
                "review_decision": "ACCEPT",
                "shift_id": self.shift_id,
                "reject_reason": "",
            },
            pipeline=self.pipeline,
        )
        self.assertEqual(code, 200)
        self.assertTrue(dup["duplicate"])
        return receipt_ids[0]

    def test_http_routes_registered_and_healthz_exposes_threshold_digest(self) -> None:
        code, routes = dispatch("GET", "/routes", pipeline=self.pipeline)
        self.assertEqual(code, 200)
        paths = {r["path"] for r in routes["routes"]}
        for path in (
            "/api/threshold/reviews",
            "/api/threshold/reviews/revoke",
            "/api/threshold/publish",
            "/api/threshold/active",
            "/api/threshold/batches",
            "/api/threshold/versions",
        ):
            self.assertIn(path, paths)

        code, health = dispatch("GET", "/healthz", pipeline=self.pipeline)
        self.assertEqual(code, 200)
        self.assertIn("threshold_digest", health)
        self.assertEqual(health["threshold_version_id"], "ATH-BASELINE-0000")

    def test_http_full_review_publish_bind_and_immutable_revocation_loop(self) -> None:
        self._seed_enough_reviews_via_http()

        code, batches = dispatch("GET", "/api/threshold/batches", pipeline=self.pipeline)
        self.assertEqual(code, 200)
        self.assertEqual(batches["batch_count"], 1)

        code, publish = dispatch(
            "POST", "/api/threshold/publish", {"shift_id": self.shift_id}, pipeline=self.pipeline
        )
        self.assertEqual(code, 200)
        self.assertTrue(publish["accepted"])
        version_id = publish["published_version"]["version_id"]

        # Exactly one active version.
        code, versions = dispatch("GET", "/api/threshold/versions", pipeline=self.pipeline)
        self.assertEqual(code, 200)
        self.assertEqual(sum(1 for v in versions["versions"] if v["status"] == "ACTIVE"), 1)

        # Active endpoint resolves a per-department binding.
        code, active = dispatch(
            "GET", "/api/threshold/active?department=CARDIOLOGY", pipeline=self.pipeline
        )
        self.assertEqual(code, 200)
        self.assertEqual(active["version_id"], version_id)
        self.assertEqual(active["binding"]["department"], "CARDIOLOGY")

        # New receipts bind to the published version.
        receipt = self._ask_http("DLG-E2E-AFTER", "CARDIOLOGY", "利伐沙班 CrCl 38 减量")
        self.assertEqual(receipt["threshold_binding"]["version_id"], version_id)

        # Late revocation after publication: audited, but version stays intact.
        digest_before = active["version_digest"]
        target = self.pipeline.threshold_hub.list_reviews()[0]
        code, revocation = dispatch(
            "POST",
            "/api/threshold/reviews/revoke",
            {"review_id": target.review_id, "reason": "晚到撤单"},
            pipeline=self.pipeline,
        )
        self.assertEqual(code, 200)
        self.assertFalse(revocation["batch_still_open"])
        code, active_after = dispatch("GET", "/api/threshold/active", pipeline=self.pipeline)
        self.assertEqual(active_after["version_digest"], digest_before)

    def test_http_publish_blocked_returns_409_and_keeps_baseline(self) -> None:
        receipt = self._ask_http("DLG-E2E-SMALL", "CARDIOLOGY", "利伐沙班 CrCl 减量")
        code, _ = dispatch(
            "POST",
            "/api/threshold/reviews",
            {
                "review_id": "REV-SMALL-1",
                "receipt_id": receipt["receipt_id"],
                "review_decision": "REJECT",
                "shift_id": "SHIFT-SMALL",
                "reject_reason": "样本不足",
            },
            pipeline=self.pipeline,
        )
        self.assertEqual(code, 200)
        code, blocked = dispatch(
            "POST", "/api/threshold/publish", {"shift_id": "SHIFT-SMALL"}, pipeline=self.pipeline
        )
        self.assertEqual(code, 409)
        self.assertFalse(blocked["accepted"])
        self.assertIn("RELEASE_INSUFFICIENT_HOSPITAL_SAMPLE", blocked["blocked_reasons"])
        self.assertEqual(self.pipeline.threshold_hub.get_active_version().version_id, "ATH-BASELINE-0000")

    def test_http_review_validation_errors(self) -> None:
        code, missing = dispatch(
            "POST",
            "/api/threshold/reviews",
            {"review_id": "REV-X", "review_decision": "ACCEPT"},
            pipeline=self.pipeline,
        )
        self.assertEqual(code, 400)

        code, unknown = dispatch(
            "POST",
            "/api/threshold/reviews",
            {
                "review_id": "REV-UNKNOWN",
                "receipt_id": "RCP-NOPE",
                "review_decision": "REJECT",
                "shift_id": self.shift_id,
            },
            pipeline=self.pipeline,
        )
        self.assertEqual(code, 422)
        self.assertEqual(unknown["status_code"], "REVIEW_RECEIPT_NOT_FOUND")

    def test_cli_review_publish_status_and_ledger_export_chain(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "cli_threshold.sqlite3")
            export_path = str(Path(tmpdir) / "ledger.json")

            # Generate a receipt via CLI ask.
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(
                    [
                        "--db", db_path, "ask",
                        "--department", "CARDIOLOGY",
                        "--rank", "ATTENDING",
                        "--query", "非瓣膜性房颤 利伐沙班 CrCl 38 mL/min 怎么减量？",
                    ]
                )
            self.assertEqual(rc, 0)
            receipt_id = json.loads(buf.getvalue())["receipt"]["receipt_id"]

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(
                    [
                        "--db", db_path, "review",
                        "--review-id", "REV-CLI-1",
                        "--receipt-id", receipt_id,
                        "--decision", "REJECT",
                        "--shift-id", "SHIFT-CLI",
                        "--reject-reason", "CLI 驳回",
                    ]
                )
            self.assertEqual(rc, 0)
            review_json = json.loads(buf.getvalue())
            self.assertTrue(review_json["result"]["accepted"])

            # Under-gated shift must block publication.
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(["--db", db_path, "threshold-publish", "--shift-id", "SHIFT-CLI"])
            self.assertEqual(rc, 0)
            blocked_json = json.loads(buf.getvalue())
            self.assertFalse(blocked_json["result"]["accepted"])

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(["--db", db_path, "threshold-status"])
            self.assertEqual(rc, 0)
            status_json = json.loads(buf.getvalue())
            self.assertEqual(status_json["governance"]["active_version_id"], "ATH-BASELINE-0000")
            self.assertEqual(len(status_json["governance"]["blocked_batches"]), 1)

            # Ledger export carries governance section and bound receipts.
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(
                    ["--db", db_path, "ledger", "--export-json", export_path]
                )
            self.assertEqual(rc, 0)
            bundle = json.loads(Path(export_path).read_text(encoding="utf-8"))
            self.assertIn("threshold_governance", bundle)
            self.assertTrue(bundle["receipts"][0]["threshold_binding"]["version_id"])


if __name__ == "__main__":
    unittest.main()
