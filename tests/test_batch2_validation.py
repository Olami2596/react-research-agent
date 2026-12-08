import json
import unittest
from pathlib import Path

from src.agent.output_validator import (
    run_output_validation,
    validate_claim_mappings,
    validate_evidence_records,
    validate_report_citations,
)


PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "data" / "outputs"


def fixture_data():
    source = {
        "source_id": "S001",
        "title": "Example healthcare AI study",
        "url": "https://example.org/study",
        "domain": "example.org",
        "content": "The study reports that AI improved diagnostic workflow efficiency.",
    }
    evidence = {
        "evidence_id": "E001",
        "source_id": "S001",
        "source_title": source["title"],
        "source_url": source["url"],
        "source_domain": "example.org",
        "statement": "AI improved diagnostic workflow efficiency.",
        "supporting_text": "AI improved diagnostic workflow efficiency.",
        "evidence_type": "explicit",
        "verification_status": "supported",
        "verification_reason": "The quote directly supports the statement.",
    }
    mapping = {
        "claim_id": "C001",
        "claim": "AI improved diagnostic workflow efficiency.",
        "support_status": "supported",
        "corroboration_status": "single_domain_support",
        "distinct_supporting_source_count": 1,
        "distinct_domain_count": 1,
        "supporting_evidence": [
            {
                "evidence_id": "E001",
                "source_id": "S001",
                "source_url": source["url"],
                "source_domain": "example.org",
                "statement": evidence["statement"],
                "supporting_text": evidence["supporting_text"],
                "verification_status": "supported",
            }
        ],
        "partially_supporting_evidence": [],
        "contradicting_evidence": [],
        "uncertain_contradicting_evidence": [],
        "synthesis_evidence_ids": ["E001"],
        "reasoning": "The evidence directly supports the claim.",
    }
    report = (
        "## Findings\n"
        "AI improved diagnostic workflow efficiency "
        "(https://example.org/study)."
    )
    return [source], [evidence], [mapping], report


class EvidenceValidationTests(unittest.TestCase):
    def test_valid_evidence_passes(self):
        sources, evidence, _, _ = fixture_data()
        result = validate_evidence_records(evidence, sources)
        errors = [i for i in result["issues"] if i["severity"] == "error"]
        self.assertEqual(errors, [])

    def test_non_verbatim_quote_is_rejected(self):
        sources, evidence, _, _ = fixture_data()
        evidence[0]["supporting_text"] = "AI definitely cured every patient."
        result = validate_evidence_records(evidence, sources)
        self.assertIn(
            "quote_not_verbatim",
            {issue["code"] for issue in result["issues"]},
        )

    def test_unknown_source_is_rejected(self):
        sources, evidence, _, _ = fixture_data()
        evidence[0]["source_id"] = "S999"
        result = validate_evidence_records(evidence, sources)
        self.assertIn(
            "unknown_source_reference",
            {issue["code"] for issue in result["issues"]},
        )


class ClaimMappingValidationTests(unittest.TestCase):
    def test_valid_mapping_passes(self):
        _, evidence, mappings, _ = fixture_data()
        result = validate_claim_mappings(mappings, evidence)
        errors = [i for i in result["issues"] if i["severity"] == "error"]
        self.assertEqual(errors, [])

    def test_incorrect_source_count_is_rejected(self):
        _, evidence, mappings, _ = fixture_data()
        mappings[0]["distinct_supporting_source_count"] = 4
        result = validate_claim_mappings(mappings, evidence)
        self.assertIn(
            "incorrect_source_count",
            {issue["code"] for issue in result["issues"]},
        )

    def test_unknown_evidence_id_is_rejected(self):
        _, evidence, mappings, _ = fixture_data()
        mappings[0]["supporting_evidence"][0]["evidence_id"] = "E999"
        result = validate_claim_mappings(mappings, evidence)
        self.assertIn(
            "unknown_evidence_reference",
            {issue["code"] for issue in result["issues"]},
        )

    def test_partially_verified_evidence_cannot_be_fully_supporting(self):
        _, evidence, mappings, _ = fixture_data()
        evidence[0]["verification_status"] = "partially_supported"
        result = validate_claim_mappings(mappings, evidence)
        self.assertIn(
            "partial_evidence_as_support",
            {issue["code"] for issue in result["issues"]},
        )


class ReportCitationTests(unittest.TestCase):
    def test_known_url_passes(self):
        _, _, mappings, report = fixture_data()
        result = validate_report_citations(report, mappings)
        errors = [i for i in result["issues"] if i["severity"] == "error"]
        self.assertEqual(errors, [])

    def test_unknown_url_is_rejected(self):
        _, _, mappings, _ = fixture_data()
        report = "Finding: AI works. https://not-in-evidence.example/article"
        result = validate_report_citations(report, mappings)
        self.assertIn(
            "unknown_report_url",
            {issue["code"] for issue in result["issues"]},
        )

    def test_missing_visible_claim_url_is_flagged(self):
        _, _, mappings, _ = fixture_data()
        result = validate_report_citations(
            "The findings suggest improved diagnostic efficiency.",
            mappings,
        )
        self.assertIn(
            "claim_without_visible_url",
            {issue["code"] for issue in result["issues"]},
        )


def load_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(
            f"Required previous pipeline artifact is missing: {path}"
        )
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def run_real_artifact_validation():
    """Validate the saved real-source test artifacts and run one semantic audit."""
    print("\n" + "=" * 72)
    print("REAL RESEARCH ARTIFACT VALIDATION")
    print("=" * 72)

    selected_sources = load_json(OUTPUT_DIR / "selected_sources.json")
    evidence_records = load_json(OUTPUT_DIR / "real_source_evidence.json")
    claim_mappings = load_json(OUTPUT_DIR / "real_source_claim_mappings.json")

    report_path = OUTPUT_DIR / "real_source_final_report.md"
    if not report_path.exists():
        raise FileNotFoundError(f"Required report is missing: {report_path}")
    report = report_path.read_text(encoding="utf-8")

    question = (
        "How is artificial intelligence being used in healthcare, "
        "particularly in clinical diagnostics, drug discovery, healthcare "
        "delivery, and the ethical and practical challenges of implementation?"
    )

    validation = run_output_validation(
        question=question,
        report=report,
        selected_sources=selected_sources,
        evidence_records=evidence_records,
        claim_mappings=claim_mappings,
        run_semantic_review=True,
    )

    output_path = OUTPUT_DIR / "real_source_validation_report.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(validation, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Selected sources: {len(selected_sources)}")
    print(f"Evidence records: {len(evidence_records)}")
    print(f"Claim mappings: {len(claim_mappings)}")
    print(f"Report words: {len(report.split())}")
    print(f"Overall status: {validation['overall_status']}")
    print(f"Deterministic errors: {validation['deterministic_error_count']}")
    print(f"Deterministic warnings: {validation['deterministic_warning_count']}")
    print("\nEvaluation metrics:")
    print(json.dumps(validation.get("evaluation_metrics", {}), indent=4))

    for check in validation["deterministic_checks"]:
        print(
            f"\n{check['name']}: "
            f"{len(check['issues'])} issue(s)"
        )
        for issue in check["issues"]:
            print(
                f"  [{issue['severity'].upper()}] "
                f"{issue['code']}: {issue['message']}"
            )

    semantic = validation.get("semantic_review")
    if semantic:
        print("\nSemantic grounding review:")
        print(f"Status: {semantic.get('overall_status')}")
        print(semantic.get("summary", ""))
        for finding in semantic.get("findings", []):
            print(
                f"  [{finding['severity'].upper()}] "
                f"{finding['classification']}: "
                f"{finding['report_excerpt']}"
            )
            print(f"    Reason: {finding['reason']}")

    if validation.get("semantic_review_error"):
        print(
            "\nSemantic review warning: "
            f"{validation['semantic_review_error']}"
        )

    print(f"\nValidation report saved to: {output_path}")

    # Deterministic errors fail the integration test. Semantic findings are
    # surfaced for review but do not automatically fail the code test.
    if validation["deterministic_error_count"]:
        raise AssertionError(
            "Real artifact validation found deterministic integrity errors. "
            "Review the validation report before integrating the changes."
        )


def main():
    print("=" * 72)
    print("BATCH 2 VALIDATION TEST SUITE")
    print("=" * 72)

    suite = unittest.defaultTestLoader.loadTestsFromModule(
        __import__(__name__)
    )
    result = unittest.TextTestRunner(verbosity=2).run(suite)

    if not result.wasSuccessful():
        raise SystemExit("Unit tests failed. Real artifact validation was not run.")

    print("\nAll deterministic unit tests passed.")
    run_real_artifact_validation()

    print("\n" + "=" * 72)
    print("BATCH 2 VALIDATION TEST RUN COMPLETED")
    print("=" * 72)


if __name__ == "__main__":
    main()
