import json
import re
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from src.llm.model_router import chat_completion

VALID_VERIFICATION_STATUSES = {
    "supported",
    "partially_supported",
    "unsupported",
    "unverified",
}

RELATIONSHIP_GROUPS = (
    "supporting_evidence",
    "partially_supporting_evidence",
    "contradicting_evidence",
    "uncertain_contradicting_evidence",
)

URL_PATTERN = re.compile(r"https?://[^\s<>\"]+", re.IGNORECASE)


def normalize_url(url: str) -> str:
    """Normalize URL strings for source-registry comparisons."""
    if not isinstance(url, str) or not url.strip():
        return ""

    cleaned = url.strip().rstrip(".,;:!?)]}】")
    try:
        parts = urlsplit(cleaned)
    except ValueError:
        return cleaned.rstrip("/").lower()

    if not parts.scheme or not parts.netloc:
        return cleaned.rstrip("/").lower()

    return urlunsplit(
        (
            parts.scheme.lower(),
            parts.netloc.lower().removeprefix("www."),
            parts.path.rstrip("/"),
            parts.query,
            "",
        )
    )


def _issue(severity: str, code: str, message: str, **details) -> dict:
    result = {
        "severity": severity,
        "code": code,
        "message": message,
    }
    if details:
        result["details"] = details
    return result


def _source_registry(selected_sources: list[dict]) -> tuple[dict, list[dict]]:
    registry = {}
    issues = []

    for index, source in enumerate(selected_sources):
        if not isinstance(source, dict):
            issues.append(
                _issue(
                    "error",
                    "invalid_source_record",
                    "A selected source is not an object.",
                    index=index,
                )
            )
            continue

        source_id = source.get("source_id")
        if not isinstance(source_id, str) or not source_id.strip():
            issues.append(
                _issue(
                    "error",
                    "missing_source_id",
                    "A selected source has no valid source_id.",
                    index=index,
                )
            )
            continue

        if source_id in registry:
            issues.append(
                _issue(
                    "error",
                    "duplicate_source_id",
                    "Selected sources contain a duplicate source_id.",
                    source_id=source_id,
                )
            )
            continue

        registry[source_id] = source

    return registry, issues


def validate_evidence_records(
    evidence_records: list[dict],
    selected_sources: list[dict],
) -> dict:
    """Validate evidence IDs, source links, quote fidelity, and statuses."""
    issues = []
    source_registry, source_issues = _source_registry(selected_sources)
    issues.extend(source_issues)

    seen_ids = set()
    checked_quotes = 0

    for index, evidence in enumerate(evidence_records):
        if not isinstance(evidence, dict):
            issues.append(
                _issue(
                    "error",
                    "invalid_evidence_record",
                    "An evidence record is not an object.",
                    index=index,
                )
            )
            continue

        evidence_id = evidence.get("evidence_id")
        source_id = evidence.get("source_id")

        if not isinstance(evidence_id, str) or not evidence_id.strip():
            issues.append(
                _issue(
                    "error",
                    "missing_evidence_id",
                    "An evidence record has no valid evidence_id.",
                    index=index,
                )
            )
        elif evidence_id in seen_ids:
            issues.append(
                _issue(
                    "error",
                    "duplicate_evidence_id",
                    "Evidence IDs must be unique.",
                    evidence_id=evidence_id,
                )
            )
        else:
            seen_ids.add(evidence_id)

        source = source_registry.get(source_id)
        if source is None:
            issues.append(
                _issue(
                    "error",
                    "unknown_source_reference",
                    "Evidence references a source outside the selected-source registry.",
                    evidence_id=evidence_id,
                    source_id=source_id,
                )
            )
            continue

        evidence_url = normalize_url(evidence.get("source_url", ""))
        source_url = normalize_url(source.get("url", ""))

        if not evidence_url or evidence_url != source_url:
            issues.append(
                _issue(
                    "error",
                    "source_url_mismatch",
                    "Evidence source_url does not match the selected source registry.",
                    evidence_id=evidence_id,
                    source_id=source_id,
                )
            )

        statement = evidence.get("statement")
        quote = evidence.get("supporting_text")
        if not isinstance(statement, str) or not statement.strip():
            issues.append(
                _issue(
                    "error",
                    "missing_evidence_statement",
                    "Evidence statement is missing or empty.",
                    evidence_id=evidence_id,
                )
            )

        if not isinstance(quote, str) or not quote.strip():
            issues.append(
                _issue(
                    "error",
                    "missing_supporting_quote",
                    "Evidence supporting_text is missing or empty.",
                    evidence_id=evidence_id,
                )
            )
        else:
            checked_quotes += 1
            original_content = source.get("content")
            if not isinstance(original_content, str) or quote not in original_content:
                issues.append(
                    _issue(
                        "error",
                        "quote_not_verbatim",
                        "The evidence quotation is not an exact substring of the selected source content.",
                        evidence_id=evidence_id,
                        source_id=source_id,
                    )
                )

        status = evidence.get("verification_status")
        if status not in VALID_VERIFICATION_STATUSES:
            issues.append(
                _issue(
                    "error",
                    "invalid_verification_status",
                    "Evidence has an unrecognized verification status.",
                    evidence_id=evidence_id,
                    status=status,
                )
            )

        if evidence.get("evidence_type") not in ("explicit", "interpretation"):
            issues.append(
                _issue(
                    "warning",
                    "unknown_evidence_type",
                    "Evidence type is missing or unrecognized.",
                    evidence_id=evidence_id,
                )
            )

    return {
        "name": "evidence_integrity",
        "records_checked": len(evidence_records),
        "quotes_checked": checked_quotes,
        "issues": issues,
    }


def _expected_corroboration(source_ids: set, domains: set) -> str:
    if len(domains) >= 2:
        return "multiple_distinct_domains"
    if len(domains) == 1:
        return "single_domain_support"
    if len(source_ids) >= 2:
        return "multiple_sources_domain_unknown"
    if len(source_ids) == 1:
        return "single_source_domain_unknown"
    return "no_verified_support"


def validate_claim_mappings(
    claim_mappings: list[dict],
    evidence_records: list[dict],
) -> dict:
    """Ensure claim mappings only reference eligible, correctly grouped evidence."""
    issues = []
    evidence_registry = {
        item.get("evidence_id"): item
        for item in evidence_records
        if isinstance(item, dict) and item.get("evidence_id")
    }

    seen_claim_ids = set()
    checked_relationships = 0
    single_source_supported_claims = 0
    multi_source_supported_claims = 0

    for index, mapping in enumerate(claim_mappings):
        if not isinstance(mapping, dict):
            issues.append(
                _issue(
                    "error",
                    "invalid_claim_mapping",
                    "A claim mapping is not an object.",
                    index=index,
                )
            )
            continue

        claim_id = mapping.get("claim_id")
        if not isinstance(claim_id, str) or not claim_id.strip():
            issues.append(
                _issue(
                    "error",
                    "missing_claim_id",
                    "A claim mapping has no valid claim_id.",
                    index=index,
                )
            )
        elif claim_id in seen_claim_ids:
            issues.append(
                _issue(
                    "error",
                    "duplicate_claim_id",
                    "Claim IDs must be unique.",
                    claim_id=claim_id,
                )
            )
        else:
            seen_claim_ids.add(claim_id)

        if not isinstance(mapping.get("claim"), str) or not mapping["claim"].strip():
            issues.append(
                _issue(
                    "error",
                    "missing_claim_text",
                    "A claim mapping has no claim text.",
                    claim_id=claim_id,
                )
            )

        for group in RELATIONSHIP_GROUPS:
            records = mapping.get(group, [])
            if not isinstance(records, list):
                issues.append(
                    _issue(
                        "error",
                        "invalid_relationship_group",
                        "A relationship group must be a list.",
                        claim_id=claim_id,
                        group=group,
                    )
                )
                continue

            for record in records:
                checked_relationships += 1
                if not isinstance(record, dict):
                    issues.append(
                        _issue(
                            "error",
                            "invalid_mapped_evidence",
                            "A mapped evidence entry is not an object.",
                            claim_id=claim_id,
                            group=group,
                        )
                    )
                    continue

                evidence_id = record.get("evidence_id")
                canonical = evidence_registry.get(evidence_id)

                if canonical is None:
                    issues.append(
                        _issue(
                            "error",
                            "unknown_evidence_reference",
                            "Claim mapping references an evidence ID that does not exist.",
                            claim_id=claim_id,
                            evidence_id=evidence_id,
                        )
                    )
                    continue

                if record.get("source_id") != canonical.get("source_id"):
                    issues.append(
                        _issue(
                            "error",
                            "mapped_source_id_mismatch",
                            "Mapped evidence source_id differs from the canonical evidence record.",
                            claim_id=claim_id,
                            evidence_id=evidence_id,
                        )
                    )

                if normalize_url(record.get("source_url", "")) != normalize_url(
                    canonical.get("source_url", "")
                ):
                    issues.append(
                        _issue(
                            "error",
                            "mapped_source_url_mismatch",
                            "Mapped evidence source_url differs from the canonical evidence record.",
                            claim_id=claim_id,
                            evidence_id=evidence_id,
                        )
                    )

                status = canonical.get("verification_status")
                if status not in ("supported", "partially_supported"):
                    issues.append(
                        _issue(
                            "error",
                            "ineligible_mapped_evidence",
                            "Claim mapping includes evidence that did not pass verification.",
                            claim_id=claim_id,
                            evidence_id=evidence_id,
                            verification_status=status,
                        )
                    )

                if group == "supporting_evidence" and status != "supported":
                    issues.append(
                        _issue(
                            "error",
                            "partial_evidence_as_support",
                            "Partially verified evidence cannot appear as fully supporting evidence.",
                            claim_id=claim_id,
                            evidence_id=evidence_id,
                        )
                    )

                if group == "contradicting_evidence" and status != "supported":
                    issues.append(
                        _issue(
                            "error",
                            "partial_evidence_as_definitive_contradiction",
                            "Partially verified evidence cannot appear as a definitive contradiction.",
                            claim_id=claim_id,
                            evidence_id=evidence_id,
                        )
                    )

                if (
                    group == "uncertain_contradicting_evidence"
                    and status == "supported"
                ):
                    issues.append(
                        _issue(
                            "warning",
                            "fully_verified_uncertain_contradiction",
                            "Fully verified evidence is classified as an uncertain contradiction; review the mapping.",
                            claim_id=claim_id,
                            evidence_id=evidence_id,
                        )
                    )

        supporting = mapping.get("supporting_evidence", [])
        if not isinstance(supporting, list):
            supporting = []

        source_ids = {
            item.get("source_id")
            for item in supporting
            if isinstance(item, dict) and item.get("source_id")
        }
        domains = {
            item.get("source_domain")
            for item in supporting
            if isinstance(item, dict) and item.get("source_domain")
        }

        expected_source_count = len(source_ids)
        expected_domain_count = len(domains)

        if mapping.get("support_status") in ("supported", "mixed", "partially_supported"):
            if expected_source_count == 1:
                single_source_supported_claims += 1
                issues.append(
                    _issue(
                        "warning",
                        "single_source_support_not_corroborated",
                        "This claim has one distinct supporting source record; independent corroboration has not been established.",
                        claim_id=claim_id,
                    )
                )
            elif expected_source_count >= 2:
                multi_source_supported_claims += 1
                issues.append(
                    _issue(
                        "warning",
                        "source_independence_unverified",
                        "Multiple source records support this claim, but editorial or ownership independence has not been assessed.",
                        claim_id=claim_id,
                        distinct_source_count=expected_source_count,
                        distinct_domain_count=expected_domain_count,
                    )
                )

        actual_source_count = mapping.get("distinct_supporting_source_count")
        actual_domain_count = mapping.get("distinct_domain_count")

        if actual_source_count != expected_source_count:
            issues.append(
                _issue(
                    "error",
                    "incorrect_source_count",
                    "distinct_supporting_source_count does not match the supporting evidence.",
                    claim_id=claim_id,
                    expected=expected_source_count,
                    actual=actual_source_count,
                )
            )

        if actual_domain_count != expected_domain_count:
            issues.append(
                _issue(
                    "error",
                    "incorrect_domain_count",
                    "distinct_domain_count does not match the supporting evidence.",
                    claim_id=claim_id,
                    expected=expected_domain_count,
                    actual=actual_domain_count,
                )
            )

        expected_status = _expected_corroboration(source_ids, domains)
        actual_status = mapping.get("corroboration_status")
        if actual_status != expected_status:
            issues.append(
                _issue(
                    "error",
                    "incorrect_corroboration_status",
                    "corroboration_status does not match the distinct source/domain counts.",
                    claim_id=claim_id,
                    expected=expected_status,
                    actual=actual_status,
                )
            )

        synthesis_ids = mapping.get("synthesis_evidence_ids", [])
        if not isinstance(synthesis_ids, list):
            issues.append(
                _issue(
                    "error",
                    "invalid_synthesis_provenance",
                    "synthesis_evidence_ids must be a list.",
                    claim_id=claim_id,
                )
            )
        else:
            for evidence_id in synthesis_ids:
                if evidence_id not in evidence_registry:
                    issues.append(
                        _issue(
                            "error",
                            "unknown_synthesis_evidence",
                            "Synthesis provenance references an unknown evidence ID.",
                            claim_id=claim_id,
                            evidence_id=evidence_id,
                        )
                    )

    return {
        "name": "claim_mapping_integrity",
        "mappings_checked": len(claim_mappings),
        "relationships_checked": checked_relationships,
        "single_source_supported_claims": single_source_supported_claims,
        "multi_source_supported_claims": multi_source_supported_claims,
        "issues": issues,
    }


def validate_report_citations(
    report: str,
    claim_mappings: list[dict],
) -> dict:
    """Check that report URLs are known and identify supported claims lacking URL citations."""
    issues = []

    report_urls = {
        normalize_url(match.group(0))
        for match in URL_PATTERN.finditer(report or "")
        if normalize_url(match.group(0))
    }

    evidence_urls = set()
    for mapping in claim_mappings:
        for group in RELATIONSHIP_GROUPS:
            for item in (
                mapping.get(group, [])
                if isinstance(mapping.get(group, []), list)
                else []
            ):
                if isinstance(item, dict) and item.get("source_url"):
                    evidence_urls.add(normalize_url(item["source_url"]))

    unknown_urls = sorted(report_urls - evidence_urls)
    for url in unknown_urls:
        issues.append(
            _issue(
                "error",
                "unknown_report_url",
                "The report contains a URL that is not present in the mapped evidence registry.",
                url=url,
            )
        )

    missing_claim_citations = []
    for mapping in claim_mappings:
        if mapping.get("support_status") not in (
            "supported",
            "mixed",
            "partially_supported",
        ):
            continue

        supporting_urls = {
            normalize_url(item.get("source_url", ""))
            for item in mapping.get("supporting_evidence", [])
            if isinstance(item, dict) and item.get("source_url")
        }

        # A claim may be discussed in a section without a URL. This is a
        # review warning, not an automatic rejection of the entire report.
        if supporting_urls and not (supporting_urls & report_urls):
            claim_id = mapping.get("claim_id")
            missing_claim_citations.append(claim_id)
            issues.append(
                _issue(
                    "warning",
                    "claim_without_visible_url",
                    "No exact supporting-source URL for this claim was detected anywhere in the report.",
                    claim_id=claim_id,
                )
            )

    if not report or not report.strip():
        issues.append(_issue("error", "empty_report", "The final report is empty."))

    return {
        "name": "report_citation_integrity",
        "report_urls_found": len(report_urls),
        "known_evidence_urls": len(evidence_urls),
        "missing_claim_citations": missing_claim_citations,
        "issues": issues,
    }


def review_report_grounding(
    question: str,
    report: str,
    claim_mappings: list[dict],
    max_report_chars: int = 16000,
) -> dict:
    """
    Ask the configured model to audit report statements against the
    claim mappings. This is an advisory semantic review, not a truth oracle.
    """
    compact_claims = []

    for mapping in claim_mappings:
        evidence = []
        for group in RELATIONSHIP_GROUPS:
            for item in (
                mapping.get(group, [])
                if isinstance(mapping.get(group, []), list)
                else []
            ):
                if not isinstance(item, dict):
                    continue
                evidence.append(
                    {
                        "evidence_id": item.get("evidence_id"),
                        "relationship_group": group,
                        "source_url": item.get("source_url"),
                        "statement": item.get("statement"),
                        "supporting_text": (item.get("supporting_text") or "")[:350],
                        "verification_status": item.get("verification_status"),
                    }
                )

        compact_claims.append(
            {
                "claim_id": mapping.get("claim_id"),
                "claim": mapping.get("claim"),
                "support_status": mapping.get("support_status"),
                "corroboration_status": mapping.get("corroboration_status"),
                "evidence": evidence,
            }
        )

    system_prompt = """
You are a strict research-report grounding auditor.

Compare the supplied report only against the supplied claim mappings and
their source quotations. Do not use outside knowledge.

Find substantive factual statements in the report that:
- are directly supported by the mapped evidence;
- are only partly supported or overstate the evidence;
- are unsupported by the supplied evidence;
- cannot be assessed from the supplied material.

Pay particular attention to inferred outcomes, quantitative claims,
causal claims, generalizations, and claims placed under a research topic
that has no supporting evidence.

Do not flag ordinary background definitions as unsupported if they are
clearly presented as general definitions rather than findings from this
research. Do not demand that every sentence have a citation.

Return JSON only:
{
  "overall_status": "grounded | needs_review | insufficient_evidence",
  "findings": [
    {
      "severity": "warning | error",
      "classification": "supported | partially_supported | unsupported | unverifiable",
      "report_excerpt": "A short exact excerpt from the report.",
      "reason": "Why the excerpt is or is not supported.",
      "evidence_ids": ["E001"]
    }
  ],
  "summary": "A concise overall assessment."
}

Rules:
1. Never invent evidence IDs.
2. Use only evidence IDs supplied in the mappings.
3. A source quotation being verbatim does not prove the source itself is true.
4. Multiple excerpts from one source do not count as independent corroboration.
5. If the report claims independent corroboration without evidence from
   distinct domains, flag it.
6. Be conservative. If support is unclear, use unverifiable.
7. Keep findings focused on meaningful factual assertions.
"""

    payload = {
        "research_question": question,
        "claim_mappings": compact_claims,
        "report": (report or "")[:max_report_chars],
    }

    response = chat_completion(
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": json.dumps(payload, ensure_ascii=False),
            },
        ],
        temperature=0.0,
        max_tokens=2200,
        response_format={"type": "json_object"},
    )

    if not getattr(response, "choices", None):
        raise ValueError("Grounding review returned no response choices.")

    choice = response.choices[0]
    if getattr(choice, "finish_reason", None) == "length":
        raise ValueError("Grounding review response was truncated.")
    content = choice.message.content
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Grounding review returned empty content.")

    content = content.strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*", "", content, flags=re.IGNORECASE)
        content = re.sub(r"\s*```$", "", content)

    result = json.loads(content)
    if not isinstance(result, dict):
        raise ValueError("Grounding review must return a JSON object.")

    findings = result.get("findings")
    if not isinstance(findings, list):
        raise ValueError("Grounding review did not return a findings list.")

    valid_evidence_ids = {
        item.get("evidence_id")
        for mapping in claim_mappings
        for group in RELATIONSHIP_GROUPS
        for item in (
            mapping.get(group, []) if isinstance(mapping.get(group, []), list) else []
        )
        if isinstance(item, dict) and item.get("evidence_id")
    }

    sanitized_findings = []
    for finding in findings:
        if not isinstance(finding, dict):
            continue

        evidence_ids = finding.get("evidence_ids", [])
        if not isinstance(evidence_ids, list):
            evidence_ids = []

        sanitized_findings.append(
            {
                "severity": (
                    finding.get("severity")
                    if finding.get("severity") in ("warning", "error")
                    else "warning"
                ),
                "classification": (
                    finding.get("classification")
                    if finding.get("classification")
                    in (
                        "supported",
                        "partially_supported",
                        "unsupported",
                        "unverifiable",
                    )
                    else "unverifiable"
                ),
                "report_excerpt": str(finding.get("report_excerpt", ""))[:500],
                "reason": str(finding.get("reason", ""))[:1000],
                "evidence_ids": [
                    evidence_id
                    for evidence_id in evidence_ids
                    if isinstance(evidence_id, str)
                    and evidence_id in valid_evidence_ids
                ],
            }
        )

    overall_status = result.get("overall_status")
    if overall_status not in ("grounded", "needs_review", "insufficient_evidence"):
        overall_status = "needs_review"

    return {
        "overall_status": overall_status,
        "findings": sanitized_findings,
        "summary": str(result.get("summary", ""))[:2000],
    }


def run_output_validation(
    question: str,
    report: str,
    selected_sources: list[dict],
    evidence_records: list[dict],
    claim_mappings: list[dict],
    run_semantic_review: bool = True,
) -> dict:
    """Run deterministic integrity checks and an optional semantic audit."""
    evidence_result = validate_evidence_records(evidence_records, selected_sources)
    mapping_result = validate_claim_mappings(claim_mappings, evidence_records)
    citation_result = validate_report_citations(report, claim_mappings)

    deterministic_results = [
        evidence_result,
        mapping_result,
        citation_result,
    ]

    deterministic_issues = [
        issue for result in deterministic_results for issue in result["issues"]
    ]

    semantic_review = None
    semantic_error = None

    if run_semantic_review:
        try:
            semantic_review = review_report_grounding(
                question=question,
                report=report,
                claim_mappings=claim_mappings,
            )
        except Exception as error:
            semantic_error = f"{type(error).__name__}: {error}"

    error_count = sum(issue["severity"] == "error" for issue in deterministic_issues)
    warning_count = sum(
        issue["severity"] == "warning" for issue in deterministic_issues
    )

    if error_count:
        overall_status = "failed"
    elif run_semantic_review and semantic_error:
        # Deterministic checks alone cannot certify report grounding.
        overall_status = "incomplete_semantic_review"
    elif warning_count:
        overall_status = "passed_with_warnings"
    elif semantic_review and semantic_review["overall_status"] != "grounded":
        overall_status = "passed_with_warnings"
    else:
        overall_status = "passed"

    quote_failures = sum(
        issue["code"] == "quote_not_verbatim" for issue in evidence_result["issues"]
    )
    quote_count = evidence_result["quotes_checked"]

    mapping_errors = sum(
        issue["severity"] == "error" for issue in mapping_result["issues"]
    )
    relationship_count = mapping_result["relationships_checked"]

    report_url_count = citation_result["report_urls_found"]
    unknown_url_count = sum(
        issue["code"] == "unknown_report_url" for issue in citation_result["issues"]
    )
    eligible_citation_claims = sum(
        mapping.get("support_status") in ("supported", "mixed", "partially_supported")
        and any(
            isinstance(item, dict) and item.get("source_url")
            for item in mapping.get("supporting_evidence", [])
        )
        for mapping in claim_mappings
    )
    missing_citation_claims = len(citation_result["missing_claim_citations"])

    evaluation_metrics = {
        "quote_fidelity_rate": (
            round((quote_count - quote_failures) / quote_count, 4)
            if quote_count
            else None
        ),
        "claim_mapping_integrity_rate": (
            round(max(0, relationship_count - mapping_errors) / relationship_count, 4)
            if relationship_count
            else None
        ),
        "report_citation_url_precision": (
            round((report_url_count - unknown_url_count) / report_url_count, 4)
            if report_url_count
            else None
        ),
        "claim_citation_coverage": (
            round(
                (eligible_citation_claims - missing_citation_claims)
                / eligible_citation_claims,
                4,
            )
            if eligible_citation_claims
            else None
        ),
    }

    return {
        "overall_status": overall_status,
        "evaluation_metrics": evaluation_metrics,
        "corroboration_metrics": {
            "single_source_supported_claims": mapping_result.get(
                "single_source_supported_claims", 0
            ),
            "multi_source_supported_claims": mapping_result.get(
                "multi_source_supported_claims", 0
            ),
            "independent_corroboration_established": 0,
            "note": (
                "Source count and domain diversity are descriptive only; "
                "editorial or ownership independence is not established."
            ),
        },
        "deterministic_checks": deterministic_results,
        "deterministic_error_count": error_count,
        "deterministic_warning_count": warning_count,
        "semantic_review": semantic_review,
        "semantic_review_error": semantic_error,
        "limitations": [
            "Exact quotation matching validates quotation fidelity, not the truth of the original source.",
            "URL presence does not prove that a citation is placed beside the correct sentence.",
            "The semantic review is an LLM-assisted assessment and requires human review for high-stakes use.",
        ],
    }


def save_validation_report(validation: dict, output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(validation, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )
    return path
