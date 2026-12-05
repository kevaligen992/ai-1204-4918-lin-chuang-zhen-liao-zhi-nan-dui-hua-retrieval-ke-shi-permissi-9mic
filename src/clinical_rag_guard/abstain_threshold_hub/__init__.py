"""Public facade for M8 doctor-review-driven abstention threshold governance hub."""

from clinical_rag_guard.abstain_threshold_hub.calibration_engine import (
    HOSPITAL_DEFAULT_DEPARTMENT,
    adjudicate_grouping_tier,
    calibrate_threshold_version,
    clamp,
    evaluate_release_conditions,
    linear_quantile,
    local_shrinkage_weight,
    shrunken_reject_rate,
)
from clinical_rag_guard.abstain_threshold_hub.contracts import (
    ActiveThresholdBinding,
    BatchReleaseResult,
    CalibrationBatch,
    DepartmentThresholdEntry,
    DoctorReviewRecord,
    GroupCalibrationBasis,
    ReviewIntakeResult,
    ReviewRevocationResult,
    ThresholdGovernanceConfig,
    ThresholdVersion,
)
from clinical_rag_guard.abstain_threshold_hub.service import (
    BASELINE_VERSION_ID,
    AbstainThresholdHubService,
)

__all__ = [
    "BASELINE_VERSION_ID",
    "HOSPITAL_DEFAULT_DEPARTMENT",
    "AbstainThresholdHubService",
    "ActiveThresholdBinding",
    "BatchReleaseResult",
    "CalibrationBatch",
    "DepartmentThresholdEntry",
    "DoctorReviewRecord",
    "GroupCalibrationBasis",
    "ReviewIntakeResult",
    "ReviewRevocationResult",
    "ThresholdGovernanceConfig",
    "ThresholdVersion",
    "adjudicate_grouping_tier",
    "calibrate_threshold_version",
    "clamp",
    "evaluate_release_conditions",
    "linear_quantile",
    "local_shrinkage_weight",
    "shrunken_reject_rate",
]
