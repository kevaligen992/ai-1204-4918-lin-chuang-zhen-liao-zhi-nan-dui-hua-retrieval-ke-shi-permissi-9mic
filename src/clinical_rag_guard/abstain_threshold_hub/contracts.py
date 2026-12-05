"""Data contracts for M8 doctor-review-driven abstention threshold governance and versioned release."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

REVIEW_ACCEPT = "ACCEPT"
REVIEW_REJECT = "REJECT"

REVIEW_STATUS_ACTIVE = "ACTIVE"
REVIEW_STATUS_REVOKED = "REVOKED"

BATCH_OPEN = "OPEN"
BATCH_PUBLISHED = "PUBLISHED"
BATCH_RELEASE_BLOCKED = "RELEASE_BLOCKED"

VERSION_BASELINE = "BASELINE"
VERSION_ACTIVE = "ACTIVE"
VERSION_SUPERSEDED = "SUPERSEDED"

# Reason codes emitted by the threshold governance hub (mirrors docs/SPEC.md table).
REVIEW_RETRANSMISSION_CONFLICT = "REVIEW_RETRANSMISSION_CONFLICT"
REVIEW_RECEIPT_NOT_FOUND = "REVIEW_RECEIPT_NOT_FOUND"
REVIEW_RECEIPT_ABSTAINED = "REVIEW_RECEIPT_ABSTAINED"
REVIEW_ALREADY_REVOKED = "REVIEW_ALREADY_REVOKED"
BATCH_NOT_FOUND = "BATCH_NOT_FOUND"
BATCH_ALREADY_PUBLISHED = "BATCH_ALREADY_PUBLISHED"
RELEASE_INSUFFICIENT_HOSPITAL_SAMPLE = "RELEASE_INSUFFICIENT_HOSPITAL_SAMPLE"
RELEASE_NO_SIGNAL = "RELEASE_NO_SIGNAL"


@dataclass(frozen=True)
class ThresholdGovernanceConfig:
    """Sample-size gates, Beta-Binomial shrinkage, and per-shift movement guardrails."""

    dept_min_sample_size: int = 12
    dept_min_reject_count: int = 2
    hospital_min_sample_size: int = 24
    shrinkage_prior_strength: float = 10.0
    max_shift_delta: float = 0.12
    threshold_floor: float = 0.30
    threshold_ceiling: float = 0.92
    reject_quantile: float = 0.25

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "ThresholdGovernanceConfig":
        data = raw or {}
        return cls(
            dept_min_sample_size=max(1, int(data.get("dept_min_sample_size", 12))),
            dept_min_reject_count=max(1, int(data.get("dept_min_reject_count", 2))),
            hospital_min_sample_size=max(1, int(data.get("hospital_min_sample_size", 24))),
            shrinkage_prior_strength=max(0.0, float(data.get("shrinkage_prior_strength", 10.0))),
            max_shift_delta=max(0.01, float(data.get("max_shift_delta", 0.12))),
            threshold_floor=max(0.05, min(0.90, float(data.get("threshold_floor", 0.30)))),
            threshold_ceiling=max(0.10, min(0.99, float(data.get("threshold_ceiling", 0.92)))),
            reject_quantile=max(0.05, min(0.95, float(data.get("reject_quantile", 0.25)))),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DoctorReviewRecord:
    """A doctor's per-receipt accept/reject verdict; review_id is the idempotency key."""

    review_id: str
    receipt_id: str
    doctor_id: str
    department: str
    review_decision: str
    reject_reason: str
    receipt_decision_status: str
    calibrated_confidence: float
    threshold_version_id: str
    shift_id: str
    status: str
    batch_id: str
    revoke_reason: str
    review_recorded_at: str
    revoked_at: str

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "DoctorReviewRecord":
        decision = str(raw["review_decision"]).upper()
        if decision not in (REVIEW_ACCEPT, REVIEW_REJECT):
            raise ValueError(f"Unsupported review decision: {decision}")
        return cls(
            review_id=str(raw["review_id"]),
            receipt_id=str(raw["receipt_id"]),
            doctor_id=str(raw.get("doctor_id", "DOC-UNKNOWN")),
            department=str(raw.get("department", "GENERAL")).upper(),
            review_decision=decision,
            reject_reason=str(raw.get("reject_reason", "")),
            receipt_decision_status=str(raw.get("receipt_decision_status", "")),
            calibrated_confidence=float(raw.get("calibrated_confidence", 0.0)),
            threshold_version_id=str(raw.get("threshold_version_id", "")),
            shift_id=str(raw.get("shift_id", "")),
            status=str(raw.get("status", REVIEW_STATUS_ACTIVE)).upper(),
            batch_id=str(raw.get("batch_id", "")),
            revoke_reason=str(raw.get("revoke_reason", "")),
            review_recorded_at=str(raw["review_recorded_at"]),
            revoked_at=str(raw.get("revoked_at", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReviewIntakeResult:
    """Result of ingesting (or deduplicating) a doctor review verdict."""

    accepted: bool
    status_code: str
    review_id: str
    duplicate: bool
    review: DoctorReviewRecord | None
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "status_code": self.status_code,
            "review_id": self.review_id,
            "duplicate": self.duplicate,
            "review": self.review.to_dict() if self.review else None,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class DepartmentThresholdEntry:
    """One department's calibrated abstention confidence threshold and its statistical basis."""

    department: str
    confidence_threshold: float
    ood_distance_threshold: float
    min_lexical_grounding_ratio: float
    sample_size: int
    reject_count: int
    empirical_reject_rate: float
    shrunken_reject_rate: float
    local_weight: float
    grouping_tier: str
    threshold_source: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "department": self.department,
            "confidence_threshold": round(self.confidence_threshold, 6),
            "ood_distance_threshold": round(self.ood_distance_threshold, 6),
            "min_lexical_grounding_ratio": round(self.min_lexical_grounding_ratio, 6),
            "sample_size": self.sample_size,
            "reject_count": self.reject_count,
            "empirical_reject_rate": round(self.empirical_reject_rate, 6),
            "shrunken_reject_rate": round(self.shrunken_reject_rate, 6),
            "local_weight": round(self.local_weight, 6),
            "grouping_tier": self.grouping_tier,
            "threshold_source": self.threshold_source,
        }


@dataclass(frozen=True)
class GroupCalibrationBasis:
    """Per-department statistical evidence and grouping adjudication captured at seal time."""

    department: str
    sample_size: int
    accept_count: int
    reject_count: int
    empirical_reject_rate: float
    rejected_confidences: tuple[float, ...]
    accepted_confidences: tuple[float, ...]
    grouping_tier: str
    local_weight: float
    shrunken_reject_rate: float
    candidate_threshold: float
    previous_threshold: float
    published_threshold: float
    release_blocked: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "department": self.department,
            "sample_size": self.sample_size,
            "accept_count": self.accept_count,
            "reject_count": self.reject_count,
            "empirical_reject_rate": round(self.empirical_reject_rate, 6),
            "rejected_confidences": [round(x, 6) for x in self.rejected_confidences],
            "accepted_confidences": [round(x, 6) for x in self.accepted_confidences],
            "grouping_tier": self.grouping_tier,
            "local_weight": round(self.local_weight, 6),
            "shrunken_reject_rate": round(self.shrunken_reject_rate, 6),
            "candidate_threshold": round(self.candidate_threshold, 6),
            "previous_threshold": round(self.previous_threshold, 6),
            "published_threshold": round(self.published_threshold, 6),
            "release_blocked": self.release_blocked,
        }


@dataclass(frozen=True)
class ThresholdVersion:
    """An immutable, complete abstention threshold version; exactly one is ACTIVE at a time."""

    version_id: str
    version_seq: int
    status: str
    source_batch_id: str
    published_at: str
    superseded_at: str
    baseline_confidence_threshold: float
    default_department: str
    entries: tuple[DepartmentThresholdEntry, ...]
    release_conditions: dict[str, Any]
    version_digest: str
    basis: tuple[GroupCalibrationBasis, ...] = field(default_factory=tuple)

    def confidence_threshold_for(self, department: str) -> float:
        target = (department or self.default_department).upper()
        for entry in self.entries:
            if entry.department == target:
                return entry.confidence_threshold
        return self.baseline_confidence_threshold

    def entry_for(self, department: str) -> DepartmentThresholdEntry:
        target = (department or self.default_department).upper()
        for entry in self.entries:
            if entry.department == target:
                return entry
        for entry in self.entries:
            if entry.department == self.default_department:
                return entry
        return self.entries[0]

    def to_dict(self, *, include_basis: bool = False) -> dict[str, Any]:
        payload = {
            "version_id": self.version_id,
            "version_seq": self.version_seq,
            "status": self.status,
            "source_batch_id": self.source_batch_id,
            "published_at": self.published_at,
            "superseded_at": self.superseded_at,
            "baseline_confidence_threshold": round(self.baseline_confidence_threshold, 6),
            "default_department": self.default_department,
            "entries": [e.to_dict() for e in self.entries],
            "release_conditions": dict(self.release_conditions),
            "version_digest": self.version_digest,
        }
        if include_basis:
            payload["calibration_basis"] = [b.to_dict() for b in self.basis]
        return payload


@dataclass(frozen=True)
class CalibrationBatch:
    """A shift-scoped accumulation window for doctor reviews, sealed atomically at release."""

    batch_id: str
    shift_id: str
    status: str
    opens_at: str
    sealed_at: str
    published_version_id: str
    review_count: int
    reject_count: int
    blocked_reasons: tuple[str, ...]
    basis: tuple[GroupCalibrationBasis, ...]
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "shift_id": self.shift_id,
            "status": self.status,
            "opens_at": self.opens_at,
            "sealed_at": self.sealed_at,
            "published_version_id": self.published_version_id,
            "review_count": self.review_count,
            "reject_count": self.reject_count,
            "blocked_reasons": list(self.blocked_reasons),
            "calibration_basis": [b.to_dict() for b in self.basis],
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class BatchReleaseResult:
    """Outcome of attempting to seal a shift batch and publish the next threshold version."""

    accepted: bool
    status_code: str
    batch_id: str
    shift_id: str
    published_version: ThresholdVersion | None
    blocked_reasons: tuple[str, ...]
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "status_code": self.status_code,
            "batch_id": self.batch_id,
            "shift_id": self.shift_id,
            "published_version": (
                self.published_version.to_dict(include_basis=True)
                if self.published_version
                else None
            ),
            "blocked_reasons": list(self.blocked_reasons),
            "detail": self.detail,
        }


@dataclass(frozen=True)
class ReviewRevocationResult:
    """Outcome of a late review-record revocation request."""

    accepted: bool
    status_code: str
    review_id: str
    affected_batch_id: str
    batch_still_open: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ActiveThresholdBinding:
    """Snapshot of the single active threshold version captured at Q&A time for receipt binding."""

    version_id: str
    version_seq: int
    version_digest: str
    department: str
    grouping_tier: str
    confidence_threshold: float
    ood_distance_threshold: float
    min_lexical_grounding_ratio: float
    threshold_source: str
    baseline: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_id": self.version_id,
            "version_seq": self.version_seq,
            "version_digest": self.version_digest,
            "department": self.department,
            "grouping_tier": self.grouping_tier,
            "confidence_threshold": round(self.confidence_threshold, 6),
            "ood_distance_threshold": round(self.ood_distance_threshold, 6),
            "min_lexical_grounding_ratio": round(self.min_lexical_grounding_ratio, 6),
            "threshold_source": self.threshold_source,
            "baseline": self.baseline,
        }
