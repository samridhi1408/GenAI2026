"""Deterministic label handling, independent of model clients or credentials."""
import unittest

from bioloopbench.entrytasks.reporting import step_assessment, step_summary


class StepReportingTests(unittest.TestCase):
    def test_conservative_comparisons(self):
        for ref, prediction, correct in [
            ("4", "Step 4.", True), ("4b", "4(b)", True), ("4b", " Step 4(B). ", True),
            ("41", "4.1", False), ("4", "4b", False), ("4.1", "4.1.", True),
            ("04", "4", False), ("4.01", "4.1", False), ("4", 4, True)]:
            with self.subTest(ref=ref, prediction=prediction):
                item = step_assessment([ref], {"step": prediction})
                self.assertEqual(item["prediction_status"], "valid")
                self.assertIs(item["correct"], correct)

    def test_missing_and_invalid_are_distinct(self):
        for prediction in (None, "", " ", 4.1, True, -4, ["4"], {"step": "4"}, "4-5", "4 or 5", "4..1", "4 b"):
            with self.subTest(prediction=prediction):
                item = step_assessment(["4"], {"step": prediction})
                self.assertEqual(item["prediction_status"], "missing" if prediction in (None, "", " ") else "invalid")
                self.assertIsNone(item["correct"])
        for refs in ("4", [4], [""], None):
            with self.assertRaises(ValueError):
                step_assessment(refs, None)

    def test_unsupported_reference_and_empty_denominators(self):
        def summary(refs, prediction):
            return step_summary([{"step_evaluation": step_assessment(refs, {"step": prediction})}])
        for name in ("accuracy_all_eligible", "accuracy_valid_predictions", "prediction_coverage"):
            self.assertEqual(summary([], "4")[name], {"numerator": 0, "denominator": 0, "value": None})
        uncertain = summary(["4", "5–7"], "6")
        self.assertEqual(uncertain["unresolved_comparisons"], 1)
        self.assertEqual(uncertain["accuracy_all_eligible"], {"numerator": None, "denominator": 1, "value": None})
        self.assertEqual(summary(["4", "5–7"], "4")["confirmed_correct"], 1)
        self.assertIsNone(summary(["4"], None)["accuracy_valid_predictions"]["value"])
