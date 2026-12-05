"""Hierarchical Beta-Binomial shrinkage calibration, grouping adjudication, and release guards.

Design intent (see docs/SPEC.md M8):
- Hospital-wide pooling alone drowns small-department missed-detection signal.
- Per-department calibration on tiny samples is dominated by sampling noise.
The engine therefore keeps a hospital-wide pool as the shrinkage anchor and partially
pools each department toward it, with explicit sample-size gates that decide the
grouping tier, plus bounded per-shift threshold movement and hard release conditions.
"""

from __future__ import annotations

from typing import Any, Sequence

from clinical_rag_guard.abstain_threshold_hub.contracts import (
    DepartmentThresholdEntry,
    GroupCalibrationBasis,
    ThresholdGovernanceConfig,
)

HOSPITAL_DEFAULT_DEPARTMENT = "HOSPITAL_WIDE"

TIER_DEPARTMENT_LOCAL = "DEPARTMENT_LOCAL"
TIER_DEPARTMENT_LOW_SIGNAL = "DEPARTMENT_LOW_SIGNAL"
TIER_HOSPITAL_POOLED = "HOSPITAL_POOLED"
TIER_CARRIED_OVER = "CARRIED_OVER"

SOURCE_REJECT_QUANTILE = "REJECT_QUANTILE_SHRUNKEN"
SOURCE_POOLED_ONLY = "HOSPITAL_POOLED_ONLY"
SOURCE_CARRIED = "CARRIED_FROM_PREVIOUS_VERSION"


def linear_quantile(samples: Sequence[float], quantile: float) -> float:
    """Deterministic linear-interpolation quantile over an already-sortable sample."""
    if not samples:
        return 0.0
    ordered = sorted(float(x) for x in samples)
    if len(ordered) == 1:
        return ordered[0]
    q = min(1.0, max(0.0, float(quantile)))
    position = q * (len(ordered) - 1)
    lower_idx = int(position)
    upper_idx = min(lower_idx + 1, len(ordered) - 1)
    fraction = position - lower_idx
    return ordered[lower_idx] * (1.0 - fraction) + ordered[upper_idx] * fraction


def clamp(value: float, low: float, high: float) -> float:
    """Clamp value into the inclusive [low, high] interval."""
    return max(low, min(high, value))


def adjudicate_grouping_tier(
    sample_size: int,
    reject_count: int,
    config: ThresholdGovernanceConfig,
) -> str:
    """Decide the calibration grouping tier from departmental sample-size gates."""
    if sample_size < config.dept_min_sample_size:
        return TIER_HOSPITAL_POOLED
    if reject_count < config.dept_min_reject_count:
        return TIER_DEPARTMENT_LOW_SIGNAL
    return TIER_DEPARTMENT_LOCAL


def local_shrinkage_weight(sample_size: int, prior_strength: float) -> float:
    """Beta-Binomial local-evidence weight n / (n + kappa); 0 for empty groups."""
    n = max(0, int(sample_size))
    kappa = max(0.0, float(prior_strength))
    if n + kappa <= 0.0:
        return 0.0
    return n / (n + kappa)


def shrunken_reject_rate(
    reject_count: int,
    sample_size: int,
    hospital_rate: float,
    config: ThresholdGovernanceConfig,
) -> float:
    """Posterior mean reject rate under a Beta prior anchored on the hospital pool."""
    n = max(0, int(sample_size))
    k = max(0, int(reject_count))
    kappa = config.shrinkage_prior_strength
    hospital_rate = clamp(hospital_rate, 0.0, 1.0)
    if n + kappa <= 0.0:
        return hospital_rate
    return (k + kappa * hospital_rate) / (n + kappa)


def _department_stats(reviews: Sequence[Any]) -> dict[str, dict[str, Any]]:
    buckets: dict[str, dict[str, Any]] = {}
    for review in reviews:
        dept = str(review.department).upper()
        bucket = buckets.setdefault(
            dept,
            {
                "sample_size": 0,
                "reject_count": 0,
                "accept_count": 0,
                "rejected_confidences": [],
                "accepted_confidences": [],
            },
        )
        bucket["sample_size"] += 1
        if review.review_decision == "REJECT":
            bucket["reject_count"] += 1
            bucket["rejected_confidences"].append(float(review.calibrated_confidence))
        else:
            bucket["accept_count"] += 1
            bucket["accepted_confidences"].append(float(review.calibrated_confidence))
    return buckets


def _pooled_signal_threshold(
    rejected_confidences: Sequence[float],
    accepted_confidences: Sequence[float],
    config: ThresholdGovernanceConfig,
) -> float:
    """Hospital-pooled candidate threshold derived from reject-case confidence quantile."""
    if rejected_confidences:
        return linear_quantile(rejected_confidences, config.reject_quantile)
    if accepted_confidences:
        return linear_quantile(accepted_confidences, config.reject_quantile)
    return config.threshold_floor


def _guardrail(
    candidate: float,
    previous: float,
    config: ThresholdGovernanceConfig,
) -> float:
    """Apply per-shift movement cap and hard threshold bounds."""
    moved = clamp(candidate, previous - config.max_shift_delta, previous + config.max_shift_delta)
    return clamp(moved, config.threshold_floor, config.threshold_ceiling)


def calibrate_threshold_version(
    *,
    active_reviews: Sequence[Any],
    previous_entries: Sequence[DepartmentThresholdEntry],
    config: ThresholdGovernanceConfig,
    ood_distance_threshold: float,
    min_lexical_grounding_ratio: float,
) -> tuple[tuple[DepartmentThresholdEntry, ...], tuple[GroupCalibrationBasis, ...], dict[str, Any]]:
    """Calibrate a complete threshold version with hierarchical shrinkage and grouping gates.

    Returns the new version entries, the per-group calibration basis (release evidence),
    and hospital-level release statistics.
    """
    previous_map = {entry.department: entry for entry in previous_entries}
    hospital_previous = (
        previous_map[HOSPITAL_DEFAULT_DEPARTMENT].confidence_threshold
        if HOSPITAL_DEFAULT_DEPARTMENT in previous_map
        else config.threshold_floor
    )

    dept_stats = _department_stats(active_reviews)
    total_n = sum(b["sample_size"] for b in dept_stats.values())
    total_r = sum(b["reject_count"] for b in dept_stats.values())
    hospital_rate = (total_r / total_n) if total_n else 0.0

    all_rejected = [c for b in dept_stats.values() for c in b["rejected_confidences"]]
    all_accepted = [c for b in dept_stats.values() for c in b["accepted_confidences"]]
    hospital_signal = _pooled_signal_threshold(all_rejected, all_accepted, config)
    hospital_candidate = _guardrail(hospital_signal, hospital_previous, config)

    basis: list[GroupCalibrationBasis] = []
    entries: list[DepartmentThresholdEntry] = []

    # Hospital-wide anchor entry first.
    hospital_weight = local_shrinkage_weight(total_n, config.shrinkage_prior_strength)
    hospital_tier = TIER_DEPARTMENT_LOCAL if total_n >= config.dept_min_sample_size else TIER_HOSPITAL_POOLED
    hospital_source = SOURCE_REJECT_QUANTILE if all_rejected else SOURCE_POOLED_ONLY
    entries.append(
        DepartmentThresholdEntry(
            department=HOSPITAL_DEFAULT_DEPARTMENT,
            confidence_threshold=hospital_candidate,
            ood_distance_threshold=ood_distance_threshold,
            min_lexical_grounding_ratio=min_lexical_grounding_ratio,
            sample_size=total_n,
            reject_count=total_r,
            empirical_reject_rate=hospital_rate,
            shrunken_reject_rate=hospital_rate,
            local_weight=hospital_weight,
            grouping_tier=hospital_tier,
            threshold_source=hospital_source,
        )
    )
    basis.append(
        GroupCalibrationBasis(
            department=HOSPITAL_DEFAULT_DEPARTMENT,
            sample_size=total_n,
            accept_count=total_n - total_r,
            reject_count=total_r,
            empirical_reject_rate=hospital_rate,
            rejected_confidences=tuple(sorted(all_rejected)),
            accepted_confidences=tuple(sorted(all_accepted)),
            grouping_tier=hospital_tier,
            local_weight=hospital_weight,
            shrunken_reject_rate=hospital_rate,
            candidate_threshold=hospital_candidate,
            previous_threshold=hospital_previous,
            published_threshold=hospital_candidate,
            release_blocked=False,
        )
    )

    all_departments = sorted(set(dept_stats) | {d for d in previous_map if d != HOSPITAL_DEFAULT_DEPARTMENT})
    for department in all_departments:
        stats = dept_stats.get(department)
        prev_entry = previous_map.get(department)
        previous_threshold = (
            prev_entry.confidence_threshold if prev_entry is not None else hospital_previous
        )

        if stats is None:
            # No new evidence this shift: carry the previously published threshold forward unchanged.
            carried = prev_entry or entries[0]
            entries.append(
                DepartmentThresholdEntry(
                    department=department,
                    confidence_threshold=carried.confidence_threshold,
                    ood_distance_threshold=ood_distance_threshold,
                    min_lexical_grounding_ratio=min_lexical_grounding_ratio,
                    sample_size=0,
                    reject_count=0,
                    empirical_reject_rate=0.0,
                    shrunken_reject_rate=hospital_rate,
                    local_weight=0.0,
                    grouping_tier=TIER_CARRIED_OVER,
                    threshold_source=SOURCE_CARRIED,
                )
            )
            basis.append(
                GroupCalibrationBasis(
                    department=department,
                    sample_size=0,
                    accept_count=0,
                    reject_count=0,
                    empirical_reject_rate=0.0,
                    rejected_confidences=(),
                    accepted_confidences=(),
                    grouping_tier=TIER_CARRIED_OVER,
                    local_weight=0.0,
                    shrunken_reject_rate=hospital_rate,
                    candidate_threshold=carried.confidence_threshold,
                    previous_threshold=previous_threshold,
                    published_threshold=carried.confidence_threshold,
                    release_blocked=False,
                )
            )
            continue

        n = stats["sample_size"]
        k = stats["reject_count"]
        empirical = k / n if n else 0.0
        tier = adjudicate_grouping_tier(n, k, config)
        weight = local_shrinkage_weight(n, config.shrinkage_prior_strength)
        shrunken = shrunken_reject_rate(k, n, hospital_rate, config)

        if k > 0:
            local_signal = linear_quantile(stats["rejected_confidences"], config.reject_quantile)
            source = SOURCE_REJECT_QUANTILE
        else:
            # No local false-accept signal: defer entirely to the hospital pool.
            local_signal = hospital_candidate
            source = SOURCE_POOLED_ONLY

        raw_candidate = weight * local_signal + (1.0 - weight) * hospital_candidate
        published_threshold = _guardrail(raw_candidate, previous_threshold, config)
        entries.append(
            DepartmentThresholdEntry(
                department=department,
                confidence_threshold=published_threshold,
                ood_distance_threshold=ood_distance_threshold,
                min_lexical_grounding_ratio=min_lexical_grounding_ratio,
                sample_size=n,
                reject_count=k,
                empirical_reject_rate=empirical,
                shrunken_reject_rate=shrunken,
                local_weight=weight,
                grouping_tier=tier,
                threshold_source=source,
            )
        )
        basis.append(
            GroupCalibrationBasis(
                department=department,
                sample_size=n,
                accept_count=stats["accept_count"],
                reject_count=k,
                empirical_reject_rate=empirical,
                rejected_confidences=tuple(sorted(stats["rejected_confidences"])),
                accepted_confidences=tuple(sorted(stats["accepted_confidences"])),
                grouping_tier=tier,
                local_weight=weight,
                shrunken_reject_rate=shrunken,
                candidate_threshold=published_threshold,
                previous_threshold=previous_threshold,
                published_threshold=published_threshold,
                release_blocked=False,
            )
        )

    hospital_summary = {
        "total_sample_size": total_n,
        "total_reject_count": total_r,
        "hospital_reject_rate": hospital_rate,
        "hospital_signal_threshold": hospital_signal,
        "hospital_published_threshold": hospital_candidate,
        "department_count": len([e for e in entries if e.department != HOSPITAL_DEFAULT_DEPARTMENT]),
    }
    return tuple(entries), tuple(basis), hospital_summary


def evaluate_release_conditions(
    hospital_summary: dict[str, Any],
    config: ThresholdGovernanceConfig,
) -> tuple[bool, tuple[str, ...]]:
    """Apply hospital-wide release gates; failure keeps the currently active version in force."""
    reasons: list[str] = []
    if hospital_summary["total_sample_size"] < config.hospital_min_sample_size:
        reasons.append("RELEASE_INSUFFICIENT_HOSPITAL_SAMPLE")
    if hospital_summary["total_reject_count"] < 1:
        reasons.append("RELEASE_NO_SIGNAL")
    return (not reasons), tuple(reasons)
