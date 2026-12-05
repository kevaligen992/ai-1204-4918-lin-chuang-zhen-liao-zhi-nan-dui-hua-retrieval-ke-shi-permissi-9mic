"""Service and end-to-end tests for M8 abstention threshold hub: reviews, batching, release, immutability."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path

from clinical_rag_guard.abstain_threshold_hub import (
    BASELINE_VERSION_ID,
    HOSPITAL_DEFAULT_DEPARTMENT,
    AbstainThresholdHubService,
    ThresholdGovernanceConfig,
)
from clinical_rag_guard.cli import ClinicalRagPipeline
from clinical_rag_guard.core.guideline_wal_db import GuidelineWalDb
from clinical_rag_guard.dept_acl_prefilter.contracts import DoctorIdentity
from clinical_rag_guard.dialogue_coref_resolver import DialogueTurn


def _cardiology_doctor() -> DoctorIdentity:
    return DoctorIdentity("DOC-CARD-102", "CARDIOLOGY", "ATTENDING", ("PUBLIC", "DEPT_INTERNAL"))


def _endo_doctor() -> DoctorIdentity:
    return DoctorIdentity("DOC-ENDO-205", "ENDOCRINOLOGY", "RESIDENT", ("PUBLIC", "DEPT_INTERNAL"))


def _onco_doctor() -> DoctorIdentity:
    return DoctorIdentity("DOC-ONCO-301", "ONCOLOGY", "CHIEF", ("PUBLIC", "DEPT_INTERNAL", "RESTRICTED_CLINICAL"))


class TestAbstainThresholdHubService(unittest.TestCase):
    """WAL-backed governance tests using the fully bootstrapped M1..M7 pipeline."""

    def setUp(self) -> None:
        self.pipeline = ClinicalRagPipeline(db_path=":memory:")
        self.pipeline.bootstrap_sample_corpus()
        self.hub = self.pipeline.threshold_hub
        self.shift_id = "SHIFT-2026-12-05-NIGHT"

    def tearDown(self) -> None:
        self.pipeline.db.close()

    def _ask(self, doctor: DoctorIdentity, query: str, session: str) -> dict:
        outcome = self.pipeline.ask_dialogue(
            session_id=session,
            doctor=doctor,
            turns=[DialogueTurn(turn_id=1, speaker="doctor", text=query)],
            query_timestamp="2026-06-15T12:00:00Z",
        )
        return outcome["receipt"]

    def _seed_reviews(
        self,
        *,
        shift_id: str,
        per_dept: dict[str, int],
        reject_every: int = 3,
    ) -> tuple[int, int]:
        """Generate answered receipts and review them; return (total_reviews, total_rejects)."""
        doctors = {
            "CARDIOLOGY": (_cardiology_doctor(), "非瓣膜性房颤 利伐沙班 CrCl 38 mL/min 怎么减量？"),
            "ENDOCRINOLOGY": (_endo_doctor(), "eGFR 28 二甲双胍还能用吗 首选SGLT2i？"),
            "ONCOLOGY": (_onco_doctor(), "CAR-T 2级CRS 托珠单抗剂量和24小时上限？"),
        }
        total = 0
        rejects = 0
        review_seq = 0
        for department, count in per_dept.items():
            doctor, query = doctors[department]
            for idx in range(count):
                receipt = self._ask(doctor, query, f"{shift_id}-{department}-{idx}")
                review_seq += 1
                total += 1
                is_reject = (review_seq % reject_every == 0)
                if is_reject:
                    rejects += 1
                result = self.hub.record_review(
                    review_id=f"REV-{shift_id}-{review_seq:04d}",
                    receipt_id=receipt["receipt_id"],
                    review_decision="REJECT" if is_reject else "ACCEPT",
                    shift_id=shift_id,
                    reject_reason="医生判定证据不适用" if is_reject else "",
                )
                self.assertTrue(result.accepted, msg=result.detail)
        return total, rejects

    # ------------------------------------------------------------- baseline/binding
    def test_baseline_version_is_active_and_receipts_bind_to_it(self) -> None:
        active = self.hub.get_active_version()
        self.assertEqual(active.version_id, BASELINE_VERSION_ID)
        self.assertEqual(active.status, "BASELINE")
        binding = self.hub.bind_for_department("CARDIOLOGY")
        self.assertEqual(binding.version_id, BASELINE_VERSION_ID)
        self.assertTrue(binding.baseline)
        self.assertEqual(binding.confidence_threshold, 0.56)

        receipt = self._ask(_cardiology_doctor(), "利伐沙班 CrCl 减量", "DLG-BIND-1")
        self.assertEqual(receipt["threshold_binding"]["version_id"], BASELINE_VERSION_ID)
        self.assertEqual(
            receipt["threshold_binding"]["version_digest"],
            active.version_digest,
        )

    # ------------------------------------------------------------- idempotency
    def test_same_review_retransmission_is_deduplicated_and_not_double_counted(self) -> None:
        receipt = self._ask(_cardiology_doctor(), "利伐沙班 CrCl 减量", "DLG-DEDUP-1")
        kwargs = dict(
            review_id="REV-DEDUP-001",
            receipt_id=receipt["receipt_id"],
            review_decision="REJECT",
            shift_id=self.shift_id,
            reject_reason="漏检",
        )
        first = self.hub.record_review(**kwargs)
        self.assertTrue(first.accepted)
        self.assertFalse(first.duplicate)

        second = self.hub.record_review(**kwargs)
        self.assertTrue(second.accepted)
        self.assertTrue(second.duplicate)
        self.assertEqual(second.status_code, "REVIEW_DEDUPED")

        batch = self.hub.get_open_batch_for_shift(self.shift_id)
        assert batch is not None
        self.assertEqual(batch.review_count, 1)
        self.assertEqual(batch.reject_count, 1)

    def test_review_id_with_conflicting_payload_is_rejected_not_overwritten(self) -> None:
        receipt = self._ask(_cardiology_doctor(), "利伐沙班 CrCl 减量", "DLG-DEDUP-2")
        self.hub.record_review(
            review_id="REV-CONFLICT-1",
            receipt_id=receipt["receipt_id"],
            review_decision="ACCEPT",
            shift_id=self.shift_id,
        )
        conflict = self.hub.record_review(
            review_id="REV-CONFLICT-1",
            receipt_id=receipt["receipt_id"],
            review_decision="REJECT",
            shift_id=self.shift_id,
        )
        self.assertFalse(conflict.accepted)
        self.assertEqual(conflict.status_code, "REVIEW_RETRANSMISSION_CONFLICT")
        stored = self.hub.list_reviews(batch_id=conflict.review.batch_id if conflict.review else None)
        self.assertEqual(len(stored), 1)
        self.assertEqual(stored[0].review_decision, "ACCEPT")

    def test_review_against_unknown_or_abstained_receipt_is_rejected(self) -> None:
        missing = self.hub.record_review(
            review_id="REV-MISSING",
            receipt_id="RCP-DOES-NOT-EXIST",
            review_decision="REJECT",
            shift_id=self.shift_id,
        )
        self.assertFalse(missing.accepted)
        self.assertEqual(missing.status_code, "REVIEW_RECEIPT_NOT_FOUND")

        # OOD question produces an abstained receipt.
        ood = self._ask(_endo_doctor(), "医院地下车库月卡续费折扣和食堂周末菜单？", "DLG-OOD-1")
        self.assertTrue(ood["abstained"])
        abstained = self.hub.record_review(
            review_id="REV-OOD-1",
            receipt_id=ood["receipt_id"],
            review_decision="REJECT",
            shift_id=self.shift_id,
        )
        self.assertFalse(abstained.accepted)
        self.assertEqual(abstained.status_code, "REVIEW_RECEIPT_ABSTAINED")

    # ------------------------------------------------------------- release gating
    def test_release_blocked_when_hospital_sample_below_gate_keeps_baseline_active(self) -> None:
        self._seed_reviews(shift_id=self.shift_id, per_dept={"CARDIOLOGY": 5})
        result = self.hub.publish_shift_batch(self.shift_id)
        self.assertFalse(result.accepted)
        self.assertEqual(result.status_code, "BATCH_RELEASE_BLOCKED")
        self.assertIn("RELEASE_INSUFFICIENT_HOSPITAL_SAMPLE", result.blocked_reasons)
        # No new active version: baseline remains the only callable version.
        self.assertEqual(self.hub.get_active_version().version_id, BASELINE_VERSION_ID)
        batch = self.hub.get_batch(result.batch_id)
        assert batch is not None
        self.assertEqual(batch.status, "RELEASE_BLOCKED")

        # A blocked batch cannot be published a second time.
        again = self.hub.publish_shift_batch(self.shift_id)
        self.assertFalse(again.accepted)
        self.assertEqual(again.status_code, "BATCH_ALREADY_PUBLISHED")

    def test_successful_publish_creates_single_active_version_with_per_department_thresholds(self) -> None:
        # 30 total reviews with periodic rejects -> meets hospital gate (>=24, >=1 reject).
        total, rejects = self._seed_reviews(
            shift_id=self.shift_id,
            per_dept={"CARDIOLOGY": 14, "ENDOCRINOLOGY": 10, "ONCOLOGY": 6},
        )
        self.assertGreaterEqual(total, 24)
        self.assertGreaterEqual(rejects, 1)

        result = self.hub.publish_shift_batch(self.shift_id)
        self.assertTrue(result.accepted, msg=result.detail)
        version = result.published_version
        assert version is not None
        self.assertEqual(version.status, "ACTIVE")

        # Single-active-version invariant.
        statuses = [v.status for v in self.hub.list_versions()]
        self.assertEqual(statuses.count("ACTIVE"), 1)
        self.assertIn("SUPERSEDED", statuses)
        self.assertEqual(self.hub.get_active_version().version_id, version.version_id)

        # Complete version: hospital default plus every observed department.
        departments = {e.department for e in version.entries}
        self.assertIn(HOSPITAL_DEFAULT_DEPARTMENT, departments)
        self.assertEqual(
            departments,
            {HOSPITAL_DEFAULT_DEPARTMENT, "CARDIOLOGY", "ENDOCRINOLOGY", "ONCOLOGY"},
        )
        # Release evidence (basis) is embedded in the version.
        self.assertTrue(version.basis)
        self.assertEqual(version.release_conditions["observed_sample_size"], total)

    def test_small_department_is_pooled_to_hospital_anchor_in_published_version(self) -> None:
        # ONCOLOGY only gets 4 reviews (below dept_min_sample_size=12).
        self._seed_reviews(
            shift_id=self.shift_id,
            per_dept={"CARDIOLOGY": 14, "ENDOCRINOLOGY": 12, "ONCOLOGY": 4},
        )
        result = self.hub.publish_shift_batch(self.shift_id)
        self.assertTrue(result.accepted)
        version = result.published_version
        assert version is not None
        oncology = version.entry_for("ONCOLOGY")
        cardiology = version.entry_for("CARDIOLOGY")
        self.assertEqual(oncology.grouping_tier, "HOSPITAL_POOLED")
        self.assertLess(oncology.local_weight, cardiology.local_weight)

    # ------------------------------------------------------------- version binding after publish
    def test_receipts_after_publish_bind_to_new_version_and_use_its_threshold(self) -> None:
        self._seed_reviews(
            shift_id=self.shift_id,
            per_dept={"CARDIOLOGY": 16, "ENDOCRINOLOGY": 12},
        )
        published = self.hub.publish_shift_batch(self.shift_id)
        self.assertTrue(published.accepted)
        new_version_id = published.published_version.version_id

        receipt = self._ask(_cardiology_doctor(), "利伐沙班 CrCl 38 减量 15mg", "DLG-AFTER-1")
        binding = receipt["threshold_binding"]
        self.assertEqual(binding["version_id"], new_version_id)
        expected = published.published_version.entry_for("CARDIOLOGY")
        self.assertAlmostEqual(binding["confidence_threshold"], expected.confidence_threshold, places=6)
        self.assertFalse(binding["baseline"])

    def test_concurrent_receipts_all_bind_to_one_consistent_active_version(self) -> None:
        self._seed_reviews(
            shift_id=self.shift_id,
            per_dept={"CARDIOLOGY": 16, "ENDOCRINOLOGY": 12},
        )
        self.hub.publish_shift_batch(self.shift_id)
        active_id = self.hub.get_active_version().version_id

        bound: list[str] = []
        errors: list[Exception] = []

        def worker(idx: int) -> None:
            try:
                receipt = self._ask(_cardiology_doctor(), "利伐沙班 CrCl 减量", f"DLG-CONC-{idx}")
                bound.append(receipt["threshold_binding"]["version_id"])
            except Exception as exc:  # pragma: no cover - failure path
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        self.assertEqual(len(bound), 8)
        self.assertEqual(set(bound), {active_id})

    # ------------------------------------------------------------- late revocation
    def test_late_revocation_before_publish_recalibrates_open_batch(self) -> None:
        total, _ = self._seed_reviews(
            shift_id=self.shift_id,
            per_dept={"CARDIOLOGY": 10},
        )
        reviews = self.hub.list_reviews()
        target = next(r for r in reviews if r.review_decision == "REJECT")
        before = self.hub.get_open_batch_for_shift(self.shift_id)
        assert before is not None
        self.assertEqual(before.review_count, total)

        result = self.hub.revoke_review(target.review_id, "医生撤回复核单")
        self.assertTrue(result.accepted)
        self.assertTrue(result.batch_still_open)
        after = self.hub.get_open_batch_for_shift(self.shift_id)
        assert after is not None
        self.assertEqual(after.review_count, total - 1)
        self.assertEqual(after.reject_count, before.reject_count - 1)

        # Revoked record is excluded from calibration inputs.
        active_reviews = self.hub.list_reviews(include_revoked=False)
        self.assertNotIn(target.review_id, {r.review_id for r in active_reviews})

    def test_revocation_after_publication_never_rewrites_version_or_existing_receipts(self) -> None:
        self._seed_reviews(
            shift_id=self.shift_id,
            per_dept={"CARDIOLOGY": 16, "ENDOCRINOLOGY": 12},
        )
        published = self.hub.publish_shift_batch(self.shift_id)
        self.assertTrue(published.accepted)
        version_id = published.published_version.version_id
        version_digest_before = published.published_version.version_digest

        receipt_before = self._ask(_cardiology_doctor(), "利伐沙班 CrCl 减量", "DLG-IMMUT-1")
        receipt_payload_before = json.dumps(receipt_before, sort_keys=True, ensure_ascii=False)

        sealed_reviews = self.hub.list_reviews()
        target = sealed_reviews[0]
        result = self.hub.revoke_review(target.review_id, "晚到的撤回")
        self.assertTrue(result.accepted)
        self.assertFalse(result.batch_still_open)
        self.assertEqual(result.status_code, "REVIEW_REVOKED_AFTER_PUBLICATION")

        # Published version is byte-for-byte unchanged.
        active = self.hub.get_active_version()
        self.assertEqual(active.version_id, version_id)
        self.assertEqual(active.version_digest, version_digest_before)
        # Existing receipt is not rewritten.
        loaded = self.pipeline.ledger.get_receipt(receipt_before["receipt_id"])
        self.assertEqual(
            json.dumps(loaded, sort_keys=True, ensure_ascii=False),
            receipt_payload_before,
        )
        # The sealed batch stays published.
        batch = self.hub.get_batch(published.batch_id)
        self.assertEqual(batch.status, "PUBLISHED")

    def test_revoking_same_review_twice_is_idempotent(self) -> None:
        self._seed_reviews(shift_id=self.shift_id, per_dept={"CARDIOLOGY": 6})
        target = self.hub.list_reviews()[0]
        first = self.hub.revoke_review(target.review_id, "first")
        self.assertTrue(first.accepted)
        second = self.hub.revoke_review(target.review_id, "second")
        self.assertFalse(second.accepted)
        self.assertEqual(second.status_code, "REVIEW_ALREADY_REVOKED")

    # ------------------------------------------------------------- ledger export
    def test_ledger_export_contains_threshold_governance_basis(self) -> None:
        self._seed_reviews(
            shift_id=self.shift_id,
            per_dept={"CARDIOLOGY": 14, "ENDOCRINOLOGY": 12},
        )
        published = self.hub.publish_shift_batch(self.shift_id)
        self.assertTrue(published.accepted)
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "ledger_with_governance.json"
            self.pipeline.ledger.export_ledger_json(out)
            bundle = json.loads(out.read_text(encoding="utf-8"))
            self.assertIn("threshold_governance", bundle)
            gov = bundle["threshold_governance"]
            self.assertEqual(
                gov["snapshot"]["active_version_id"],
                published.published_version.version_id,
            )
            self.assertEqual(gov["active_version"]["version_digest"],
                             published.published_version.version_digest)
            self.assertTrue(gov["active_version"]["calibration_basis"])
            # Every receipt in the export carries its bound threshold version.
            for receipt in bundle["receipts"]:
                self.assertIn("threshold_binding", receipt)
                self.assertTrue(receipt["threshold_binding"]["version_id"])

    def test_file_backed_wal_repairs_governance_state_after_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "threshold_wal.sqlite3"
            pipe1 = ClinicalRagPipeline(db_path=db_path)
            pipe1.bootstrap_sample_corpus()
            receipt = pipe1.ask_dialogue(
                session_id="DLG-PERSIST",
                doctor=_cardiology_doctor(),
                turns=[DialogueTurn(turn_id=1, speaker="doctor", text="利伐沙班 CrCl 减量")],
                query_timestamp="2026-06-15T12:00:00Z",
            )["receipt"]
            intake = pipe1.submit_doctor_review(
                review_id="REV-PERSIST-1",
                receipt_id=receipt["receipt_id"],
                review_decision="REJECT",
                shift_id="SHIFT-PERSIST",
            )
            self.assertTrue(intake["accepted"])
            pipe1.db.close()

            pipe2 = ClinicalRagPipeline(db_path=db_path)
            pipe2.bootstrap_sample_corpus()
            reviews = pipe2.threshold_hub.list_reviews()
            self.assertEqual(len(reviews), 1)
            self.assertEqual(reviews[0].review_id, "REV-PERSIST-1")
            self.assertEqual(pipe2.threshold_hub.get_active_version().version_id, BASELINE_VERSION_ID)
            open_batch = pipe2.threshold_hub.get_open_batch_for_shift("SHIFT-PERSIST")
            self.assertIsNotNone(open_batch)
            pipe2.db.close()


class TestThresholdHubStandalone(unittest.TestCase):
    """Lightweight tests for hub construction against an empty database."""

    def test_baseline_is_recreated_idempotently_and_digest_is_stable(self) -> None:
        db = GuidelineWalDb(":memory:")
        hub = AbstainThresholdHubService(db, ThresholdGovernanceConfig())
        first = hub.ensure_baseline_version()
        second = hub.ensure_baseline_version()
        self.assertEqual(first.version_digest, second.version_digest)
        self.assertEqual(len(hub.list_versions()), 1)
        db.close()


if __name__ == "__main__":
    unittest.main()
