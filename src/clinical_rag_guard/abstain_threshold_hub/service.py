"""SQLite WAL-backed service for M8 doctor-review intake and abstention threshold version governance."""

from __future__ import annotations

import json
from typing import Any

from clinical_rag_guard.abstain_threshold_hub.calibration_engine import (
    HOSPITAL_DEFAULT_DEPARTMENT,
    calibrate_threshold_version,
    evaluate_release_conditions,
)
from clinical_rag_guard.abstain_threshold_hub.contracts import (
    ActiveThresholdBinding,
    BATCH_OPEN,
    BATCH_PUBLISHED,
    BATCH_RELEASE_BLOCKED,
    BatchReleaseResult,
    BATCH_NOT_FOUND,
    BATCH_ALREADY_PUBLISHED,
    CalibrationBatch,
    DoctorReviewRecord,
    GroupCalibrationBasis,
    REVIEW_ACCEPT,
    REVIEW_ALREADY_REVOKED,
    REVIEW_RECEIPT_ABSTAINED,
    REVIEW_RECEIPT_NOT_FOUND,
    REVIEW_REJECT,
    REVIEW_RETRANSMISSION_CONFLICT,
    REVIEW_STATUS_ACTIVE,
    REVIEW_STATUS_REVOKED,
    ReviewIntakeResult,
    ReviewRevocationResult,
    ThresholdGovernanceConfig,
    ThresholdVersion,
    VERSION_ACTIVE,
    VERSION_BASELINE,
    VERSION_SUPERSEDED,
)
from clinical_rag_guard.core.guideline_wal_db import (
    GuidelineWalDb,
    canonical_sha256,
    utc_now_iso,
)

BASELINE_VERSION_ID = "ATH-BASELINE-0000"


class AbstainThresholdHubService:
    """Ingests doctor accept/reject reviews and governs immutable abstention threshold versions."""

    def __init__(
        self,
        db: GuidelineWalDb,
        config: ThresholdGovernanceConfig | None = None,
        *,
        baseline_confidence_threshold: float = 0.56,
        baseline_ood_distance_threshold: float = 0.82,
        baseline_min_lexical_grounding_ratio: float = 0.16,
    ) -> None:
        self._db = db
        self._config = config or ThresholdGovernanceConfig()
        self._baseline_confidence = float(baseline_confidence_threshold)
        self._baseline_ood = float(baseline_ood_distance_threshold)
        self._baseline_grounding = float(baseline_min_lexical_grounding_ratio)
        self.ensure_baseline_version()

    # ------------------------------------------------------------------ baseline
    def ensure_baseline_version(self) -> ThresholdVersion:
        """Create the immutable policy-derived baseline version once; it is the first active version."""
        existing = self.get_version(BASELINE_VERSION_ID)
        if existing is not None:
            return existing
        from clinical_rag_guard.abstain_threshold_hub.contracts import DepartmentThresholdEntry

        now = utc_now_iso()
        entry = DepartmentThresholdEntry(
            department=HOSPITAL_DEFAULT_DEPARTMENT,
            confidence_threshold=self._baseline_confidence,
            ood_distance_threshold=self._baseline_ood,
            min_lexical_grounding_ratio=self._baseline_grounding,
            sample_size=0,
            reject_count=0,
            empirical_reject_rate=0.0,
            shrunken_reject_rate=0.0,
            local_weight=0.0,
            grouping_tier="BASELINE_POLICY",
            threshold_source="POLICY_BASELINE",
        )
        release_conditions = {"baseline": True, "policy_derived": True}
        digest = canonical_sha256(
            {
                "version_id": BASELINE_VERSION_ID,
                "entries": [e.to_dict() for e in (entry,)],
                "release_conditions": release_conditions,
            }
        )
        version = ThresholdVersion(
            version_id=BASELINE_VERSION_ID,
            version_seq=0,
            status=VERSION_BASELINE,
            source_batch_id="",
            published_at=now,
            superseded_at="",
            baseline_confidence_threshold=self._baseline_confidence,
            default_department=HOSPITAL_DEFAULT_DEPARTMENT,
            entries=(entry,),
            release_conditions=release_conditions,
            version_digest=digest,
            basis=(),
        )
        with self._db.transaction() as conn:
            self._insert_version(conn, version)
        return version

    # ------------------------------------------------------------------ versions
    def _insert_version(self, conn: Any, version: ThresholdVersion) -> None:
        conn.execute(
            """
            INSERT INTO abstain_threshold_versions (
                version_id, version_seq, status, source_batch_id, published_at,
                superseded_at, baseline_confidence_threshold, default_department,
                entries_json, release_conditions_json, version_digest, basis_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(version_id) DO NOTHING
            """,
            (
                version.version_id,
                version.version_seq,
                version.status,
                version.source_batch_id,
                version.published_at,
                version.superseded_at,
                version.baseline_confidence_threshold,
                version.default_department,
                json.dumps([e.to_dict() for e in version.entries], ensure_ascii=False),
                json.dumps(version.release_conditions, ensure_ascii=False),
                version.version_digest,
                json.dumps([b.to_dict() for b in version.basis], ensure_ascii=False),
            ),
        )

    def _row_to_version(self, row: Any) -> ThresholdVersion:
        from clinical_rag_guard.abstain_threshold_hub.contracts import DepartmentThresholdEntry

        entries = tuple(DepartmentThresholdEntry(**item) for item in json.loads(row["entries_json"]))
        basis = tuple(GroupCalibrationBasis(**item) for item in json.loads(row["basis_json"] or "[]"))
        return ThresholdVersion(
            version_id=row["version_id"],
            version_seq=int(row["version_seq"]),
            status=row["status"],
            source_batch_id=row["source_batch_id"],
            published_at=row["published_at"],
            superseded_at=row["superseded_at"],
            baseline_confidence_threshold=float(row["baseline_confidence_threshold"]),
            default_department=row["default_department"],
            entries=entries,
            release_conditions=json.loads(row["release_conditions_json"]),
            version_digest=row["version_digest"],
            basis=basis,
        )

    def get_version(self, version_id: str) -> ThresholdVersion | None:
        with self._db.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM abstain_threshold_versions WHERE version_id = ?",
                (version_id,),
            ).fetchone()
        return self._row_to_version(row) if row else None

    def list_versions(self) -> list[ThresholdVersion]:
        with self._db.transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM abstain_threshold_versions ORDER BY version_seq ASC, version_id ASC"
            ).fetchall()
        return [self._row_to_version(row) for row in rows]

    def get_active_version(self) -> ThresholdVersion:
        """Return the single complete threshold version currently callable by Q&A."""
        with self._db.transaction() as conn:
            row = conn.execute(
                """
                SELECT * FROM abstain_threshold_versions
                WHERE status IN (?, ?)
                ORDER BY version_seq DESC
                LIMIT 1
                """,
                (VERSION_ACTIVE, VERSION_BASELINE),
            ).fetchone()
        if row is None:
            return self.ensure_baseline_version()
        return self._row_to_version(row)

    def active_version_digest(self) -> str:
        return self.get_active_version().version_digest

    def bind_for_department(self, department: str) -> ActiveThresholdBinding:
        """Atomically capture the active version's effective threshold for a department."""
        version = self.get_active_version()
        entry = version.entry_for(department.upper())
        return ActiveThresholdBinding(
            version_id=version.version_id,
            version_seq=version.version_seq,
            version_digest=version.version_digest,
            department=entry.department,
            grouping_tier=entry.grouping_tier,
            confidence_threshold=entry.confidence_threshold,
            ood_distance_threshold=entry.ood_distance_threshold,
            min_lexical_grounding_ratio=entry.min_lexical_grounding_ratio,
            threshold_source=entry.threshold_source,
            baseline=version.status == VERSION_BASELINE,
        )

    # ------------------------------------------------------------------ reviews
    def _get_review_row(self, conn: Any, review_id: str) -> Any:
        return conn.execute(
            "SELECT * FROM abstain_doctor_reviews WHERE review_id = ?",
            (review_id,),
        ).fetchone()

    def _row_to_review(self, row: Any) -> DoctorReviewRecord:
        return DoctorReviewRecord(
            review_id=row["review_id"],
            receipt_id=row["receipt_id"],
            doctor_id=row["doctor_id"],
            department=row["department"],
            review_decision=row["review_decision"],
            reject_reason=row["reject_reason"],
            receipt_decision_status=row["receipt_decision_status"],
            calibrated_confidence=float(row["calibrated_confidence"]),
            threshold_version_id=row["threshold_version_id"],
            shift_id=row["shift_id"],
            status=row["status"],
            batch_id=row["batch_id"],
            revoke_reason=row["revoke_reason"],
            review_recorded_at=row["review_recorded_at"],
            revoked_at=row["revoked_at"],
        )

    def _get_or_create_open_batch(self, conn: Any, shift_id: str, now: str) -> str:
        row = conn.execute(
            "SELECT batch_id FROM abstain_calibration_batches WHERE shift_id = ? AND status = ?",
            (shift_id, BATCH_OPEN),
        ).fetchone()
        if row:
            return str(row["batch_id"])
        batch_id = f"BAT-{canonical_sha256({'shift_id': shift_id, 'opened_at': now})[:14]}"
        conn.execute(
            """
            INSERT INTO abstain_calibration_batches (
                batch_id, shift_id, status, opens_at, sealed_at, published_version_id,
                review_count, reject_count, blocked_reasons_json, basis_json, created_at
            ) VALUES (?, ?, ?, ?, '', '', 0, 0, '[]', '{}', ?)
            """,
            (batch_id, shift_id, BATCH_OPEN, now, now),
        )
        return batch_id

    def record_review(
        self,
        *,
        review_id: str,
        receipt_id: str,
        review_decision: str,
        shift_id: str,
        reject_reason: str = "",
        recorded_at: str | None = None,
    ) -> ReviewIntakeResult:
        """Idempotently ingest a doctor verdict; retransmitting the same review never double counts."""
        decision = review_decision.upper()
        if decision not in (REVIEW_ACCEPT, REVIEW_REJECT):
            raise ValueError(f"Unsupported review decision: {review_decision}")
        now = recorded_at or utc_now_iso()

        with self._db.transaction() as conn:
            existing_row = self._get_review_row(conn, review_id)
            if existing_row is not None:
                existing = self._row_to_review(existing_row)
                same = (
                    existing.receipt_id == receipt_id
                    and existing.review_decision == decision
                    and existing.reject_reason == reject_reason
                )
                if not same:
                    return ReviewIntakeResult(
                        accepted=False,
                        status_code=REVIEW_RETRANSMISSION_CONFLICT,
                        review_id=review_id,
                        duplicate=True,
                        review=existing,
                        detail=(
                            f"review_id {review_id} already exists with a different payload; "
                            "retransmission must be byte-identical and is never re-counted"
                        ),
                    )
                return ReviewIntakeResult(
                    accepted=True,
                    status_code="REVIEW_DEDUPED",
                    review_id=review_id,
                    duplicate=True,
                    review=existing,
                    detail="Identical retransmission deduplicated; no additional count applied",
                )

            receipt_row = conn.execute(
                "SELECT receipt_payload_json FROM qa_evidence_receipts WHERE receipt_id = ?",
                (receipt_id,),
            ).fetchone()
            if receipt_row is None:
                return ReviewIntakeResult(
                    accepted=False,
                    status_code=REVIEW_RECEIPT_NOT_FOUND,
                    review_id=review_id,
                    duplicate=False,
                    review=None,
                    detail=f"Receipt {receipt_id} not found in WAL ledger",
                )
            receipt_payload = json.loads(receipt_row["receipt_payload_json"])
            if bool(receipt_payload.get("abstained", False)):
                return ReviewIntakeResult(
                    accepted=False,
                    status_code=REVIEW_RECEIPT_ABSTAINED,
                    review_id=review_id,
                    duplicate=False,
                    review=None,
                    detail="Abstained receipts carry no answer to accept or reject",
                )

            binding = receipt_payload.get("threshold_binding") or {}
            active_version_id = str(binding.get("version_id", BASELINE_VERSION_ID))
            department = str(receipt_payload.get("doctor_department", "GENERAL")).upper()
            doctor_id = str(receipt_payload.get("doctor_id", "DOC-UNKNOWN"))
            confidence = float(receipt_payload.get("calibrated_confidence", 0.0))
            decision_status = str(receipt_payload.get("decision_status", ""))

            batch_id = self._get_or_create_open_batch(conn, shift_id, now)
            review = DoctorReviewRecord(
                review_id=review_id,
                receipt_id=receipt_id,
                doctor_id=doctor_id,
                department=department,
                review_decision=decision,
                reject_reason=reject_reason,
                receipt_decision_status=decision_status,
                calibrated_confidence=confidence,
                threshold_version_id=active_version_id,
                shift_id=shift_id,
                status=REVIEW_STATUS_ACTIVE,
                batch_id=batch_id,
                revoke_reason="",
                review_recorded_at=now,
                revoked_at="",
            )
            conn.execute(
                """
                INSERT INTO abstain_doctor_reviews (
                    review_id, receipt_id, doctor_id, department, review_decision, reject_reason,
                    receipt_decision_status, calibrated_confidence, threshold_version_id, shift_id,
                    status, batch_id, revoke_reason, review_recorded_at, revoked_at, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    review.review_id,
                    review.receipt_id,
                    review.doctor_id,
                    review.department,
                    review.review_decision,
                    review.reject_reason,
                    review.receipt_decision_status,
                    review.calibrated_confidence,
                    review.threshold_version_id,
                    review.shift_id,
                    review.status,
                    review.batch_id,
                    review.revoke_reason,
                    review.review_recorded_at,
                    review.revoked_at,
                    json.dumps(review.to_dict(), ensure_ascii=False),
                ),
            )
            conn.execute(
                """
                UPDATE abstain_calibration_batches
                SET review_count = review_count + 1,
                    reject_count = reject_count + ?
                WHERE batch_id = ?
                """,
                (1 if decision == REVIEW_REJECT else 0, batch_id),
            )

        return ReviewIntakeResult(
            accepted=True,
            status_code="REVIEW_RECORDED",
            review_id=review_id,
            duplicate=False,
            review=review,
            detail=f"Review bound to open batch {batch_id} of shift {shift_id}",
        )

    def list_reviews(self, *, batch_id: str | None = None, include_revoked: bool = True) -> list[DoctorReviewRecord]:
        with self._db.transaction() as conn:
            if batch_id:
                rows = conn.execute(
                    "SELECT * FROM abstain_doctor_reviews WHERE batch_id = ? ORDER BY review_recorded_at ASC, review_id ASC",
                    (batch_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM abstain_doctor_reviews ORDER BY review_recorded_at ASC, review_id ASC"
                ).fetchall()
        reviews = [self._row_to_review(row) for row in rows]
        if not include_revoked:
            reviews = [r for r in reviews if r.status == REVIEW_STATUS_ACTIVE]
        return reviews

    # ------------------------------------------------------------------ revocation
    def revoke_review(self, review_id: str, reason: str, *, revoked_at: str | None = None) -> ReviewRevocationResult:
        """Revoke a late review record; only OPEN (unpublished) batches can be affected."""
        now = revoked_at or utc_now_iso()
        with self._db.transaction() as conn:
            row = self._get_review_row(conn, review_id)
            if row is None:
                return ReviewRevocationResult(
                    accepted=False,
                    status_code=REVIEW_RECEIPT_NOT_FOUND,
                    review_id=review_id,
                    affected_batch_id="",
                    batch_still_open=False,
                    detail=f"Review {review_id} not found",
                )
            review = self._row_to_review(row)
            if review.status == REVIEW_STATUS_REVOKED:
                return ReviewRevocationResult(
                    accepted=False,
                    status_code=REVIEW_ALREADY_REVOKED,
                    review_id=review_id,
                    affected_batch_id=review.batch_id,
                    batch_still_open=False,
                    detail="Review record was already revoked; operation is idempotent",
                )

            batch_row = conn.execute(
                "SELECT status FROM abstain_calibration_batches WHERE batch_id = ?",
                (review.batch_id,),
            ).fetchone()
            batch_open = bool(batch_row and batch_row["status"] == BATCH_OPEN)

            conn.execute(
                """
                UPDATE abstain_doctor_reviews
                SET status = ?, revoke_reason = ?, revoked_at = ?,
                    payload_json = ?
                WHERE review_id = ?
                """,
                (
                    REVIEW_STATUS_REVOKED,
                    reason,
                    now,
                    json.dumps(
                        {**json.loads(row["payload_json"]), "status": REVIEW_STATUS_REVOKED,
                         "revoke_reason": reason, "revoked_at": now},
                        ensure_ascii=False,
                    ),
                    review_id,
                ),
            )

            if batch_open:
                conn.execute(
                    """
                    UPDATE abstain_calibration_batches
                    SET review_count = MAX(0, review_count - 1),
                        reject_count = MAX(0, reject_count - ?)
                    WHERE batch_id = ?
                    """,
                    (1 if review.review_decision == REVIEW_REJECT else 0, review.batch_id),
                )
                detail = (
                    f"Review revoked before publication; batch {review.batch_id} counters corrected "
                    "and the record is excluded from the next calibration"
                )
            else:
                detail = (
                    f"Review belongs to already-sealed batch {review.batch_id}; revocation is audited "
                    "but published thresholds and existing receipts are never rewritten"
                )

        return ReviewRevocationResult(
            accepted=True,
            status_code="REVIEW_REVOKED" if batch_open else "REVIEW_REVOKED_AFTER_PUBLICATION",
            review_id=review_id,
            affected_batch_id=review.batch_id,
            batch_still_open=batch_open,
            detail=detail,
        )

    # ------------------------------------------------------------------ batches
    def _row_to_batch(self, row: Any) -> CalibrationBatch:
        return CalibrationBatch(
            batch_id=row["batch_id"],
            shift_id=row["shift_id"],
            status=row["status"],
            opens_at=row["opens_at"],
            sealed_at=row["sealed_at"],
            published_version_id=row["published_version_id"],
            review_count=int(row["review_count"]),
            reject_count=int(row["reject_count"]),
            blocked_reasons=tuple(json.loads(row["blocked_reasons_json"] or "[]")),
            basis=tuple(GroupCalibrationBasis(**item) for item in json.loads(row["basis_json"] or "[]")),
            created_at=row["created_at"],
        )

    def list_batches(self) -> list[CalibrationBatch]:
        with self._db.transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM abstain_calibration_batches ORDER BY created_at ASC, batch_id ASC"
            ).fetchall()
        return [self._row_to_batch(row) for row in rows]

    def get_batch(self, batch_id: str) -> CalibrationBatch | None:
        with self._db.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM abstain_calibration_batches WHERE batch_id = ?",
                (batch_id,),
            ).fetchone()
        return self._row_to_batch(row) if row else None

    def get_open_batch_for_shift(self, shift_id: str) -> CalibrationBatch | None:
        with self._db.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM abstain_calibration_batches WHERE shift_id = ? AND status = ?",
                (shift_id, BATCH_OPEN),
            ).fetchone()
        return self._row_to_batch(row) if row else None

    def publish_shift_batch(self, shift_id: str, *, published_at: str | None = None) -> BatchReleaseResult:
        """Seal the shift's open batch and atomically publish at most one new ACTIVE version."""
        now = published_at or utc_now_iso()
        with self._db.transaction() as conn:
            batch_row = conn.execute(
                "SELECT * FROM abstain_calibration_batches WHERE shift_id = ? AND status = ?",
                (shift_id, BATCH_OPEN),
            ).fetchone()
            if batch_row is None:
                any_row = conn.execute(
                    "SELECT * FROM abstain_calibration_batches WHERE shift_id = ? ORDER BY created_at DESC LIMIT 1",
                    (shift_id,),
                ).fetchone()
                if any_row is None:
                    return BatchReleaseResult(
                        accepted=False,
                        status_code=BATCH_NOT_FOUND,
                        batch_id="",
                        shift_id=shift_id,
                        published_version=None,
                        blocked_reasons=(),
                        detail=f"No calibration batch exists for shift {shift_id}",
                    )
                sealed = self._row_to_batch(any_row)
                return BatchReleaseResult(
                    accepted=False,
                    status_code=BATCH_ALREADY_PUBLISHED,
                    batch_id=sealed.batch_id,
                    shift_id=shift_id,
                    published_version=None,
                    blocked_reasons=sealed.blocked_reasons,
                    detail="Shift batch was already sealed; published thresholds are immutable",
                )

            batch = self._row_to_batch(batch_row)
            review_rows = conn.execute(
                "SELECT * FROM abstain_doctor_reviews WHERE batch_id = ? AND status = ?",
                (batch.batch_id, REVIEW_STATUS_ACTIVE),
            ).fetchall()
            active_reviews = [self._row_to_review(row) for row in review_rows]

            previous_version = self.get_active_version()
            entries, basis, hospital_summary = calibrate_threshold_version(
                active_reviews=active_reviews,
                previous_entries=previous_version.entries,
                config=self._config,
                ood_distance_threshold=self._baseline_ood,
                min_lexical_grounding_ratio=self._baseline_grounding,
            )
            release_ok, blocked_reasons = evaluate_release_conditions(hospital_summary, self._config)

            if not release_ok:
                conn.execute(
                    """
                    UPDATE abstain_calibration_batches
                    SET status = ?, sealed_at = ?, blocked_reasons_json = ?, basis_json = ?
                    WHERE batch_id = ?
                    """,
                    (
                        BATCH_RELEASE_BLOCKED,
                        now,
                        json.dumps(list(blocked_reasons), ensure_ascii=False),
                        json.dumps([b.to_dict() for b in basis], ensure_ascii=False),
                        batch.batch_id,
                    ),
                )
                return BatchReleaseResult(
                    accepted=False,
                    status_code="BATCH_RELEASE_BLOCKED",
                    batch_id=batch.batch_id,
                    shift_id=shift_id,
                    published_version=None,
                    blocked_reasons=blocked_reasons,
                    detail=(
                        "Release conditions not met; the currently active threshold version "
                        "remains in force and this batch cannot be re-published"
                    ),
                )

            next_seq = int(
                conn.execute("SELECT COALESCE(MAX(version_seq), 0) + 1 AS seq FROM abstain_threshold_versions").fetchone()["seq"]
            )
            version_id = f"ATH-{next_seq:04d}-{canonical_sha256({'batch': batch.batch_id, 'seq': next_seq})[:10]}"
            release_conditions = {
                "release_evaluated_at": now,
                "hospital_min_sample_size": self._config.hospital_min_sample_size,
                "observed_sample_size": hospital_summary["total_sample_size"],
                "observed_reject_count": hospital_summary["total_reject_count"],
                "dept_min_sample_size": self._config.dept_min_sample_size,
                "dept_min_reject_count": self._config.dept_min_reject_count,
                "max_shift_delta": self._config.max_shift_delta,
                "threshold_floor": self._config.threshold_floor,
                "threshold_ceiling": self._config.threshold_ceiling,
                "hospital_summary": hospital_summary,
            }
            digest = canonical_sha256(
                {
                    "version_id": version_id,
                    "seq": next_seq,
                    "entries": [e.to_dict() for e in entries],
                    "release_conditions": release_conditions,
                }
            )
            new_version = ThresholdVersion(
                version_id=version_id,
                version_seq=next_seq,
                status=VERSION_ACTIVE,
                source_batch_id=batch.batch_id,
                published_at=now,
                superseded_at="",
                baseline_confidence_threshold=self._baseline_confidence,
                default_department=HOSPITAL_DEFAULT_DEPARTMENT,
                entries=entries,
                release_conditions=release_conditions,
                version_digest=digest,
                basis=basis,
            )

            # Single-active-version invariant: supersede every prior active/baseline row first.
            conn.execute(
                """
                UPDATE abstain_threshold_versions
                SET status = ?, superseded_at = ?
                WHERE status IN (?, ?)
                """,
                (VERSION_SUPERSEDED, now, VERSION_ACTIVE, VERSION_BASELINE),
            )
            self._insert_version(conn, new_version)
            conn.execute(
                """
                UPDATE abstain_calibration_batches
                SET status = ?, sealed_at = ?, published_version_id = ?,
                    review_count = ?, reject_count = ?, basis_json = ?
                WHERE batch_id = ?
                """,
                (
                    BATCH_PUBLISHED,
                    now,
                    version_id,
                    hospital_summary["total_sample_size"],
                    hospital_summary["total_reject_count"],
                    json.dumps([b.to_dict() for b in basis], ensure_ascii=False),
                    batch.batch_id,
                ),
            )

        return BatchReleaseResult(
            accepted=True,
            status_code="THRESHOLD_VERSION_PUBLISHED",
            batch_id=batch.batch_id,
            shift_id=shift_id,
            published_version=new_version,
            blocked_reasons=(),
            detail=f"Published single active threshold version {version_id} from shift {shift_id}",
        )

    # ------------------------------------------------------------------ audit helpers
    def governance_snapshot(self) -> dict[str, Any]:
        """Compact governance state for ledger export and health diagnostics."""
        active = self.get_active_version()
        batches = self.list_batches()
        reviews = self.list_reviews()
        return {
            "active_version_id": active.version_id,
            "active_version_digest": active.version_digest,
            "active_version_seq": active.version_seq,
            "active_version_status": active.status,
            "version_count": len(self.list_versions()),
            "batch_count": len(batches),
            "open_batches": [b.batch_id for b in batches if b.status == BATCH_OPEN],
            "published_batches": [b.batch_id for b in batches if b.status == BATCH_PUBLISHED],
            "blocked_batches": [b.batch_id for b in batches if b.status == BATCH_RELEASE_BLOCKED],
            "review_total": len(reviews),
            "review_active": sum(1 for r in reviews if r.status == REVIEW_STATUS_ACTIVE),
            "review_revoked": sum(1 for r in reviews if r.status == REVIEW_STATUS_REVOKED),
            "active_threshold_entries": [e.to_dict() for e in active.entries],
        }
