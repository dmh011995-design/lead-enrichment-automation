"""
Basic unit tests for the Lead Enrichment & Auto-Drafting Tool.

Run with:
    python -m unittest discover tests
"""

import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lead_enrichment_tool import (  # noqa: E402
    Lead,
    MockProvider,
    load_leads_from_csv,
    enrich_leads,
)


class TestLoadLeadsFromCSV(unittest.TestCase):
    def test_loads_valid_csv(self):
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["name", "company", "role", "pain_point"])
            writer.writerow(["Ana Reyes", "Acme Corp", "Ops Lead", "Too much manual data entry"])
            path = Path(f.name)

        leads = load_leads_from_csv(path)
        self.assertEqual(len(leads), 1)
        self.assertEqual(leads[0].name, "Ana Reyes")
        self.assertEqual(leads[0].company, "Acme Corp")
        path.unlink()

    def test_raises_on_missing_columns(self):
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["name", "company"])  # missing role, pain_point
            writer.writerow(["Ana Reyes", "Acme Corp"])
            path = Path(f.name)

        with self.assertRaises(ValueError):
            load_leads_from_csv(path)
        path.unlink()


class TestMockProvider(unittest.TestCase):
    def setUp(self):
        self.provider = MockProvider()
        self.lead = Lead(
            name="Diego Torres",
            company="Northwind Manufacturing",
            role="Plant Manager",
            pain_point="We have no automated way to flag equipment maintenance "
                        "issues before they turn into costly unplanned downtime",
        )

    def test_returns_required_keys(self):
        result = self.provider.analyze_and_draft(self.lead)
        for key in ("priority_score", "segment", "reasoning", "subject", "body"):
            self.assertIn(key, result)

    def test_score_is_in_valid_range(self):
        result = self.provider.analyze_and_draft(self.lead)
        self.assertGreaterEqual(result["priority_score"], 1)
        self.assertLessEqual(result["priority_score"], 10)
        self.assertIn(result["segment"], {"Hot", "Warm", "Cold"})

    def test_email_mentions_company_and_name(self):
        result = self.provider.analyze_and_draft(self.lead)
        self.assertIn("Diego", result["body"])
        self.assertIn("Northwind Manufacturing", result["body"])


class TestEnrichLeadsPipeline(unittest.TestCase):
    def test_preserves_order_and_produces_one_result_per_lead(self):
        leads = [
            Lead("A", "CompA", "Manager", "manual reporting takes hours"),
            Lead("B", "CompB", "Director", "missed appointments cost revenue"),
            Lead("C", "CompC", "Analyst", "slow onboarding process"),
        ]
        results = enrich_leads(leads, MockProvider(), max_workers=3)
        self.assertEqual(len(results), 3)
        self.assertEqual([r.name for r in results], ["A", "B", "C"])
        self.assertTrue(all(r.status == "ok" for r in results))


if __name__ == "__main__":
    unittest.main()
