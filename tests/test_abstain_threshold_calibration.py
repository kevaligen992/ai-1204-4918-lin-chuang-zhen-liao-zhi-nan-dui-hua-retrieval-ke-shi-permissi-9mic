"""Unit tests for M8 hierarchical shrinkage calibration, grouping adjudication, and release gates."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from clinical_rag_guard.abstain_threshold_hub import (
    HOSPITAL_DEFAULT_DEPARTMENT,
    ThresholdGovernanceConfig,
    calibrate_threshold_version,
    clamp,
    evaluate_release_conditions,
    linear_quantile,
    local_shrinkage_weight,
    shrunken_reject_rate,
)


def _review(department: str, decision: str, confidence: float) -> SimpleNamespace:
    return SimpleNamespace(department=department, review_decision=decision, calibrated_confidence=confidence)


class TestCalibrationEngine(unittest.TestCase):
    """Pure-function tests for quantiles, shrinkage, grouping tiers, and guardrails."""

    def setUp(self) -> None:
        self.config = ThresholdGovernanceConfig(
            dept_min_sample_size=12,
            dept_min_reject_count=2,
            hospital_min_sample_size=24,
            shrinkage_prior_strength=10.0,
            max_shift_delta=0.12,
            threshold_floor=0.30,
            threshold_ceiling=0.92,
            reject_quantile=0.25,
        )

    def test_linear_quantile_uses_deterministic_interpolation(self) -> None:
        samples = [0.40, 0.50, 0.60, 0.70]
        # position = 0.25 * 3 = 0.75 -> 0.25 way between 0.40 and 0.50
        self.assertAlmostEqual(linear_quantile(samples, 0.25), 0.475, places=6)
        self.assertEqual(linear_quantile([], 0.25), 0.0)
        self.assertEqual(linear_quantile([0.61], 0.25), 0.61)

    def test_clamp_and_local_weight_monotonicity(self) -> None:
        self.assertEqual(clamp(5.0, 0.0, 1.0), 1.0)
        self.assertEqual(clamp(-1.0, 0.0, 1.0), 0.0)
        self.assertEqual(local_shrinkage_weight(0, 10.0), 0.0)
        self.assertAlmostEqual(local_shrinkage_weight(10, 10.0), 0.5)
        self.assertGreater(local_shrinkage_weight(40, 10.0), local_shrinkage_weight(5, 10.0))

    def test_shrunken_rate_pulls_small_department_toward_hospital_pool(self) -> None:
        # Tiny department with 1 reject in 2 samples (50%) but hospital pool is only 10%.
        pooled = shrunken_reject_rate(1, 2, 0.10, self.config)
        # (1 + 10*0.10) / (2 + 10) = 2/12 = 0.1667, heavily pulled toward the pool.
        self.assertAlmostEqual(pooled, 2.0 / 12.0, places=6)
        self.assertLess(pooled, 0.5)

    def test_small_department_is_pooled_while_large_department_keeps_local_signal(self) -> None:
        reviews = []
        # Large CARDIOLOGY department: 20 samples, 4 rejects with low confidence.
        for i in range(4):
            reviews.append(_review("CARDIOLOGY", "REJECT", 0.42 + 0.01 * i))
        for i in range(16):
            reviews.append(_review("CARDIOLOGY", "ACCEPT", 0.70 + 0.01 * i))
        # Tiny ICU department: 3 samples, 2 noisy rejects.
        reviews.extend(
            [
                _review("ICU", "REJECT", 0.40),
                _review("ICU", "REJECT", 0.45),
                _review("ICU", "ACCEPT", 0.80),
            ]
        )
        # Padding departments so the hospital gate (24) is met.
        for i in range(10):
            reviews.append(_review("ENDOCRINOLOGY", "ACCEPT", 0.75))

        entries, basis, summary = calibrate_threshold_version(
            active_reviews=reviews,
            previous_entries=(),
            config=self.config,
            ood_distance_threshold=0.82,
            min_lexical_grounding_ratio=0.16,
        )
        entry_map = {e.department: e for e in entries}
        basis_map = {b.department: b for b in basis}

        self.assertEqual(entry_map[HOSPITAL_DEFAULT_DEPARTMENT].sample_size, summary["total_sample_size"])
        self.assertEqual(basis_map["ICU"].grouping_tier, "HOSPITAL_POOLED")
        self.assertLess(entry_map["ICU"].local_weight, entry_map["CARDIOLOGY"].local_weight)
        self.assertEqual(basis_map["CARDIOLOGY"].grouping_tier, "DEPARTMENT_LOCAL")
        # Every entry is a complete, bounded threshold.
        for entry in entries:
            self.assertGreaterEqual(entry.confidence_threshold, self.config.threshold_floor)
            self.assertLessEqual(entry.confidence_threshold, self.config.threshold_ceiling)

    def test_low_signal_department_uses_hospital_threshold_source(self) -> None:
        reviews = [_review("RADIOLOGY", "ACCEPT", 0.70 + 0.01 * i) for i in range(14)]
        for i in range(12):
            reviews.append(_review("CARDIOLOGY", "REJECT", 0.45))
        entries, basis, _ = calibrate_threshold_version(
            active_reviews=reviews,
            previous_entries=(),
            config=self.config,
            ood_distance_threshold=0.82,
            min_lexical_grounding_ratio=0.16,
        )
        basis_map = {b.department: b for b in basis}
        entry_map = {e.department: e for e in entries}
        self.assertEqual(basis_map["RADIOLOGY"].grouping_tier, "DEPARTMENT_LOW_SIGNAL")
        self.assertEqual(entry_map["RADIOLOGY"].threshold_source, "HOSPITAL_POOLED_ONLY")

    def test_per_shift_movement_is_capped_and_thresholds_are_bounded(self) -> None:
        from clinical_rag_guard.abstain_threshold_hub.contracts import DepartmentThresholdEntry

        previous = (
            DepartmentThresholdEntry(
                department=HOSPITAL_DEFAULT_DEPARTMENT,
                confidence_threshold=0.80,
                ood_distance_threshold=0.82,
                min_lexical_grounding_ratio=0.16,
                sample_size=100,
                reject_count=10,
                empirical_reject_rate=0.1,
                shrunken_reject_rate=0.1,
                local_weight=1.0,
                grouping_tier="DEPARTMENT_LOCAL",
                threshold_source="REJECT_QUANTILE_SHRUNKEN",
            ),
        )
        # Rejects with very low confidence would otherwise drag the threshold far below 0.80.
        reviews = [_review("CARDIOLOGY", "REJECT", 0.30) for _ in range(30)]
        entries, _, _ = calibrate_threshold_version(
            active_reviews=reviews,
            previous_entries=previous,
            config=self.config,
            ood_distance_threshold=0.82,
            min_lexical_grounding_ratio=0.16,
        )
        hospital = next(e for e in entries if e.department == HOSPITAL_DEFAULT_DEPARTMENT)
        self.assertGreaterEqual(hospital.confidence_threshold, 0.80 - self.config.max_shift_delta - 1e-9)

    def test_departments_without_new_evidence_carry_previous_threshold_forward(self) -> None:
        from clinical_rag_guard.abstain_threshold_hub.contracts import DepartmentThresholdEntry

        previous = (
            DepartmentThresholdEntry(
                department=HOSPITAL_DEFAULT_DEPARTMENT,
                confidence_threshold=0.56,
                ood_distance_threshold=0.82,
                min_lexical_grounding_ratio=0.16,
                sample_size=0,
                reject_count=0,
                empirical_reject_rate=0.0,
                shrunken_reject_rate=0.0,
                local_weight=0.0,
                grouping_tier="BASELINE_POLICY",
                threshold_source="POLICY_BASELINE",
            ),
            DepartmentThresholdEntry(
                department="ONCOLOGY",
                confidence_threshold=0.63,
                ood_distance_threshold=0.82,
                min_lexical_grounding_ratio=0.16,
                sample_size=20,
                reject_count=3,
                empirical_reject_rate=0.15,
                shrunken_reject_rate=0.15,
                local_weight=0.8,
                grouping_tier="DEPARTMENT_LOCAL",
                threshold_source="REJECT_QUANTILE_SHRUNKEN",
            ),
        )
        reviews = [_review("CARDIOLOGY", "ACCEPT", 0.7) for _ in range(25)]
        entries, _, _ = calibrate_threshold_version(
            active_reviews=reviews,
            previous_entries=previous,
            config=self.config,
            ood_distance_threshold=0.82,
            min_lexical_grounding_ratio=0.16,
        )
        oncology = next(e for e in entries if e.department == "ONCOLOGY")
        self.assertEqual(oncology.confidence_threshold, 0.63)
        self.assertEqual(oncology.grouping_tier, "CARRIED_OVER")

    def test_release_conditions_require_minimum_sample_and_at_least_one_reject(self) -> None:
        ok, reasons = evaluate_release_conditions(
            {"total_sample_size": 30, "total_reject_count": 4}, self.config
        )
        self.assertTrue(ok)
        self.assertEqual(reasons, ())

        bad_sample, r1 = evaluate_release_conditions(
            {"total_sample_size": 10, "total_reject_count": 4}, self.config
        )
        self.assertFalse(bad_sample)
        self.assertIn("RELEASE_INSUFFICIENT_HOSPITAL_SAMPLE", r1)

        no_signal, r2 = evaluate_release_conditions(
            {"total_sample_size": 30, "total_reject_count": 0}, self.config
        )
        self.assertFalse(no_signal)
        self.assertIn("RELEASE_NO_SIGNAL", r2)


if __name__ == "__main__":
    unittest.main()
