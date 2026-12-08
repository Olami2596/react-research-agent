import json
from collections import Counter
from datetime import datetime
from pathlib import Path

from src.pipeline.common import clean_text, unique_strings, get_source_domain
from src.pipeline.research import create_research_plan, collect_sources, select_sources_for_evidence, enrich_evidence_metadata
from src.pipeline.reporting import synthesize_claims, generate_final_report
from src.llm.model_router import print_usage, reset_usage
from src.agent.source_evaluator import evaluate_sources
from src.agent.evidence_extractor import extract_evidence
from src.agent.claim_mapper import map_claims
from src.agent.output_validator import run_output_validation, save_validation_report

def run_research(question: str) -> None:
    """Execute the complete research workflow."""

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Please provide a valid research question.")

    question = question.strip()
    reset_usage()
    stage_errors = []

    print("\n" + "=" * 60)
    print("RESEARCH AGENT STARTED")
    print("=" * 60)

    print(f"\nResearch question:\n{question}")

    # --------------------------------------------------------
    # A. CREATE RESEARCH PLAN
    # --------------------------------------------------------

    print("\n========== RESEARCH PLANNING ==========")

    try:
        topics = create_research_plan(question)
    except Exception as error:
        stage_errors.append({"stage": "research_planning", "error": f"{type(error).__name__}: {error}"})
        print(f"Research planning unavailable; using a conservative fallback plan: {error}")
        topics = [
            {
                "topic_id": "T01",
                "topic_name": "Background and current context",
                "description": "Establish the subject, key concepts and current context relevant to the research question.",
                "search_query": f"{question} overview background key concepts",
            },
            {
                "topic_id": "T02",
                "topic_name": "Applications and evidence",
                "description": "Identify documented applications, findings and practical evidence relevant to the research question.",
                "search_query": f"{question} applications findings evidence",
            },
            {
                "topic_id": "T03",
                "topic_name": "Risks and limitations",
                "description": "Identify limitations, risks, disagreements and unresolved questions relevant to the research question.",
                "search_query": f"{question} risks limitations challenges",
            },
        ]

    print(f"\nResearch areas identified: {len(topics)}")

    for topic in topics:

        print(f"\n{topic['topic_id']} - " f"{topic['topic_name']}")

        print(f"Description: {topic['description']}")
        print(f"Search query: {topic['search_query']}")

    # --------------------------------------------------------
    # B. COLLECT SOURCES
    # --------------------------------------------------------

    all_sources = collect_sources(topics)

    if not all_sources:
        print("WARNING: No usable sources were retrieved. Continuing to produce an evidence-gap report.")

    # --------------------------------------------------------
    # C. EVALUATE ALL COLLECTED SOURCES
    # --------------------------------------------------------

    print("\n========== SOURCE EVALUATION ==========")

    try:
        evaluated_sources = evaluate_sources(query=question, sources=all_sources)
    except Exception as error:
        stage_errors.append({"stage": "source_evaluation", "error": f"{type(error).__name__}: {error}"})
        print(f"Source evaluation unavailable; retaining sources as not evaluated: {error}")
        evaluated_sources = []

    if not isinstance(evaluated_sources, list) or not evaluated_sources:
        evaluated_sources = []
    if not evaluated_sources:
        # Keep collected sources in the pipeline without asserting they passed evaluation.
        evaluated_sources = [
            {
                **source,
                "source_id": f"S{index:03d}",
                "relevance_score": 0,
                "suitability": "low",
                "evidence_quality": "insufficient",
                "evaluation_status": "not_evaluated",
                "evaluation_reasoning": "Source evaluation unavailable.",
            }
            for index, source in enumerate(all_sources, start=1)
        ]

    actual_evaluated_count = sum(
        item.get("evaluation_status") == "evaluated"
        for item in evaluated_sources
    )
    print(f"Sources collected: {len(all_sources)}")
    print(f"Sources successfully evaluated: {actual_evaluated_count}/{len(all_sources)}")

    if actual_evaluated_count != len(all_sources):
        print(
            "WARNING: The number of evaluated sources differs "
            "from the number collected."
        )

    # --------------------------------------------------------
    # D. SELECT SOURCES FOR EVIDENCE EXTRACTION
    # --------------------------------------------------------

    print("\n========== SOURCE SELECTION ==========")

    selected_sources = select_sources_for_evidence(
        evaluated_sources=evaluated_sources,
        topics=topics,
    )

    if not selected_sources:
        print("No sources were selected; continuing with an evidence-gap report.")

    print(f"\nSelected sources: {len(selected_sources)}")

    # --------------------------------------------------------
    # E. EXTRACT AND VERIFY EVIDENCE
    # --------------------------------------------------------

    print("\n========== EVIDENCE EXTRACTION ==========")

    try:
        evidence_records = extract_evidence(
            query=question,
            evaluated_sources=selected_sources,
        )
    except Exception as error:
        stage_errors.append({"stage": "evidence_extraction", "error": f"{type(error).__name__}: {error}"})
        print(f"Evidence extraction unavailable; continuing with an evidence gap: {error}")
        evidence_records = []

    if not isinstance(evidence_records, list):
        evidence_records = []

    # Restore topic and evaluation metadata.
    evidence_records = enrich_evidence_metadata(
        evidence_records=evidence_records,
        selected_sources=selected_sources,
    )

    print(f"\nEvidence records extracted: " f"{len(evidence_records)}")

    evidence_status_counts = Counter(
        item.get("verification_status", "unknown") for item in evidence_records
    )

    print("\nEvidence verification summary:")

    for status, count in evidence_status_counts.items():
        print(f"  {status}: {count}")

    for evidence in evidence_records:

        print(
            f"\n{evidence.get('evidence_id')} | "
            f"{evidence.get('verification_status')}"
        )

        print(f"Topic: {evidence.get('topic_name')}")

        print(f"Source: {evidence.get('source_title')}")

        print(evidence.get("statement"))

    # --------------------------------------------------------
    # F. SYNTHESIZE RESEARCH CLAIMS
    # --------------------------------------------------------

    print("\n========== CLAIM SYNTHESIS ==========")

    try:
        synthesized_claims = synthesize_claims(
            question=question,
            topics=topics,
            evidence_records=evidence_records,
        )
    except Exception as error:
        stage_errors.append({"stage": "claim_synthesis", "error": f"{type(error).__name__}: {error}"})
        print(f"Claim synthesis unavailable; continuing: {error}")
        synthesized_claims = []

    claims = [item["claim"] for item in synthesized_claims]

    # Keep the synthesis provenance for the final mappings.
    claim_provenance = {
        item["claim"].casefold(): item["evidence_ids"] for item in synthesized_claims
    }

    print(f"\nEvidence records available: " f"{len(evidence_records)}")

    print(f"Synthesized research claims: " f"{len(synthesized_claims)}")

    for index, item in enumerate(
        synthesized_claims,
        start=1,
    ):

        print(f"\nC{index:03d}: {item['claim']}")

        print("Underlying evidence: " f"{', '.join(item['evidence_ids'])}")

    # --------------------------------------------------------
    # G. MAP CLAIMS TO EVIDENCE
    # --------------------------------------------------------

    print("\n========== CLAIM-TO-EVIDENCE MAPPING ==========")

    try:
        claim_mappings = map_claims(
            query=question,
            claims=claims,
            evidence_records=evidence_records,
        )
    except Exception as error:
        stage_errors.append({"stage": "claim_mapping", "error": f"{type(error).__name__}: {error}"})
        print(f"Claim mapping unavailable; continuing with unsupported mappings: {error}")
        claim_mappings = []

    if not isinstance(claim_mappings, list):
        claim_mappings = []
    if synthesized_claims and not claim_mappings:
        claim_mappings = [
            {
                "claim_id": f"C{index:03d}",
                "claim": item["claim"],
                "support_status": "unsupported",
                "corroboration_status": "mapping_unavailable",
                "distinct_supporting_source_count": 0,
                "supporting_evidence": [],
                "partially_supporting_evidence": [],
                "contradicting_evidence": [],
                "uncertain_contradicting_evidence": [],
                "reasoning": "Claim mapping unavailable; no support status is asserted.",
            }
            for index, item in enumerate(synthesized_claims, start=1)
        ]

    # Attach the original synthesis provenance to each mapping.
    for mapping in claim_mappings:

        claim_text = clean_text(
            mapping.get("claim"),
            1000,
        )

        mapping["synthesis_evidence_ids"] = claim_provenance.get(
            claim_text.casefold(),
            [],
        )

    for mapping in claim_mappings:

        print(
            f"\n{mapping.get('claim_id')} | "
            f"{str(mapping.get('support_status', 'unknown')).upper()}"
        )

        print(mapping.get("claim"))

        print("Supporting evidence: " f"{len(mapping.get('supporting_evidence', []))}")

        print(
            "Partially supporting evidence: "
            f"{len(mapping.get('partially_supporting_evidence', []))}"
        )

        print(
            "Definitive contradictions: "
            f"{len(mapping.get('contradicting_evidence', []))}"
        )

        print(
            "Uncertain contradictions: "
            f"{len(mapping.get('uncertain_contradicting_evidence', []))}"
        )

        print(
            "Distinct source records supporting claim (not independence): "
            f"{mapping.get('distinct_supporting_source_count', 0)}"
        )

        print("Corroboration: " f"{mapping.get('corroboration_status', 'unknown')}")

    # --------------------------------------------------------
    # H. GENERATE FINAL REPORT
    # --------------------------------------------------------

    print("\n========== GENERATING FINAL REPORT ==========")

    report_generation_metadata = {
        "status": "failed",
        "sections_requested": 0,
        "sections_generated": 0,
        "sections_fallback": 0,
        "failed_topics": [],
    }
    try:
        if not claim_mappings:
            raise RuntimeError("No claim mappings are available; using an evidence-gap report.")
        final_report = generate_final_report(
            question=question,
            topics=topics,
            claim_mappings=claim_mappings,
        )
        report_generation_metadata = getattr(
            generate_final_report,
            "last_run_metadata",
            {"status": "unknown"},
        )
    except Exception as error:
        print(f"Report generation unavailable; creating a traceable fallback report: {error}")
        report_generation_metadata = {
            "status": "fallback",
            "sections_requested": 0,
            "sections_generated": 0,
            "sections_fallback": 1,
            "failed_topics": [{"topic": "all", "error": f"{type(error).__name__}: {error}"}],
        }
        lines = [f"# Research report: {question}", "", "## Evidence-based findings"]
        for mapping in claim_mappings:
            lines.extend([
                f"### {mapping.get('claim_id', '')}: {mapping.get('claim', '')}",
                f"**Status:** {mapping.get('support_status', 'unknown')}",
                clean_text(mapping.get("reasoning"), 500) or "No mapping rationale available.",
                "",
            ])
        if not claim_mappings:
            lines.append("Insufficient verified evidence was available to establish findings.")
        final_report = "\n".join(lines)
    if not isinstance(final_report, str) or not final_report.strip():
        report_generation_metadata["status"] = "fallback"
        final_report = f"# Research report: {question}\n\nInsufficient verified evidence was available."

    # --------------------------------------------------------
    # I. VALIDATE EVIDENCE, CLAIM MAPPINGS AND FINAL REPORT
    # --------------------------------------------------------

    print("\n========== OUTPUT VALIDATION ==========")

    try:
        validation_report = run_output_validation(
            question=question,
            report=final_report,
            selected_sources=selected_sources,
            evidence_records=evidence_records,
            claim_mappings=claim_mappings,
            run_semantic_review=bool(
                any(
                    item.get("verification_status") in ("supported", "partially_supported")
                    for item in evidence_records
                )
                and claim_mappings
            ),
        )
    except Exception as error:
        validation_report = {
            "overall_status": "incomplete_validation",
            "deterministic_error_count": 0,
            "deterministic_warning_count": 1,
            "semantic_review": None,
            "semantic_review_error": f"{type(error).__name__}: {error}",
            "validation_error": "Validation could not complete; report retained with this limitation.",
        }

    verified_evidence_count = sum(
        item.get("verification_status") == "supported"
        for item in evidence_records
    )
    partial_evidence_count = sum(
        item.get("verification_status") == "partially_supported"
        for item in evidence_records
    )
    verified_topic_names = {
        item.get("topic_name")
        for item in evidence_records
        if item.get("verification_status") in ("supported", "partially_supported")
        and item.get("topic_name")
    }
    topics_with_evidence = sum(
        bool(topic.get("topic_name") in verified_topic_names)
        for topic in topics
    )
    topic_coverage_complete = bool(topics) and topics_with_evidence == len(topics)
    report_generation_complete = report_generation_metadata.get("status") == "complete"
    research_complete = bool(
        evidence_records
        and (verified_evidence_count + partial_evidence_count) > 0
        and synthesized_claims
        and claim_mappings
        and topic_coverage_complete
        and report_generation_complete
    )
    if research_complete:
        research_completeness = "complete"
    elif not evidence_records or not synthesized_claims or not claim_mappings:
        research_completeness = "incomplete_evidence"
    elif not topic_coverage_complete:
        research_completeness = "partial_topic_coverage"
    else:
        research_completeness = "incomplete_report_generation"

    validation_report["research_completeness"] = research_completeness
    validation_report["topic_coverage"] = {
        "topics_total": len(topics),
        "topics_with_verified_evidence": topics_with_evidence,
        "complete": topic_coverage_complete,
    }
    validation_report["report_generation"] = report_generation_metadata
    validation_report["source_evaluation_coverage"] = {
        "sources_collected": len(all_sources),
        "sources_evaluated": actual_evaluated_count,
        "complete": actual_evaluated_count == len(all_sources),
    }
    validation_report["stage_errors"] = stage_errors
    if not research_complete and validation_report.get("overall_status") not in ("failed",):
        if not report_generation_complete:
            validation_report["overall_status"] = "incomplete_report_generation"
        else:
            validation_report["overall_status"] = "incomplete_research"
        validation_report["deterministic_warning_count"] = (
            validation_report.get("deterministic_warning_count", 0) + 1
        )

    validation_status = validation_report.get("overall_status", "unknown")

    print(f"Validation status: {validation_status}")
    print(
        "Deterministic errors: "
        f"{validation_report.get('deterministic_error_count', 0)}"
    )
    print(
        "Deterministic warnings: "
        f"{validation_report.get('deterministic_warning_count', 0)}"
    )

    semantic_review = validation_report.get("semantic_review")
    if semantic_review:
        print(
            "Semantic grounding review: "
            f"{semantic_review.get('overall_status', 'unknown')}"
        )
        print(semantic_review.get("summary", ""))

    if validation_report.get("semantic_review_error"):
        print(
            "WARNING: Semantic grounding review could not complete: "
            f"{validation_report['semantic_review_error']}"
        )

    # Save a timestamped audit bundle for reproducibility.
    run_output_dir = Path("data/outputs") / datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_output_dir.mkdir(parents=True, exist_ok=True)

    artifacts_to_save = {
        "collected_sources.json": all_sources,
        "evaluated_sources.json": evaluated_sources,
        "selected_sources.json": selected_sources,
        "evidence_records.json": evidence_records,
        "synthesized_claims.json": synthesized_claims,
        "claim_mappings.json": claim_mappings,
        "stage_errors.json": stage_errors,
    }

    for filename, artifact in artifacts_to_save.items():
        with (run_output_dir / filename).open("w", encoding="utf-8") as file:
            json.dump(artifact, file, indent=4, ensure_ascii=False)

    (run_output_dir / "final_report.md").write_text(
        final_report.strip() + "\n",
        encoding="utf-8",
    )

    try:
        validation_path = save_validation_report(
            validation_report,
            run_output_dir / "validation_report.json",
        )
    except Exception as error:
        validation_path = run_output_dir / "validation_report.json"
        validation_report["save_error"] = f"{type(error).__name__}: {error}"
        validation_path.write_text(
            json.dumps(validation_report, indent=4, ensure_ascii=False),
            encoding="utf-8",
        )

    print(f"Audit bundle saved to: {run_output_dir}")
    print(f"Validation report saved to: {validation_path}")

    print("\n" + "=" * 60)
    print("FINAL RESEARCH REPORT")
    print("=" * 60)

    print(final_report)

    # --------------------------------------------------------
    # J. RESEARCH SUMMARY
    # --------------------------------------------------------

    claim_status_counts = Counter(
        mapping.get("support_status", "unknown") for mapping in claim_mappings
    )

    corroboration_counts = Counter(
        mapping.get("corroboration_status", "unknown") for mapping in claim_mappings
    )

    summary = {
        "research_topics": len(topics),
        "search_queries_with_results": len(
            unique_strings([source.get("search_query", "") for source in all_sources])
        ),
        "search_strategy": "Direct Tavily search (no ReAct LLM calls)",
        "sources_collected": len(all_sources),
        "unique_source_domains": len(
            {
                get_source_domain(source.get("url", ""))
                for source in all_sources
                if get_source_domain(source.get("url", ""))
            }
        ),
        "sources_evaluated": actual_evaluated_count,
        "source_evaluation_coverage": (
            round(actual_evaluated_count / len(all_sources), 4)
            if all_sources else 0.0
        ),
        "topics_with_verified_evidence": topics_with_evidence,
        "topic_coverage_complete": topic_coverage_complete,
        "report_generation": report_generation_metadata,
        "sources_selected": len(selected_sources),
        "evidence_extracted": len(evidence_records),
        "verified_evidence": verified_evidence_count,
        "partially_verified_evidence": partial_evidence_count,
        "research_completeness": research_completeness,
        "stage_errors": stage_errors,
        "evidence_verification": dict(evidence_status_counts),
        "claims_synthesized": len(synthesized_claims),
        "claims_mapped": len(claim_mappings),
        "claim_statuses": dict(claim_status_counts),
        "corroboration_statuses": dict(corroboration_counts),
        "output_validation_status": validation_status,
        "output_validation_errors": validation_report.get(
            "deterministic_error_count", 0
        ),
        "output_validation_warnings": validation_report.get(
            "deterministic_warning_count", 0
        ),
        "audit_bundle": str(run_output_dir),
    }

    with (run_output_dir / "research_summary.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4, ensure_ascii=False)

    print("\n========== RESEARCH PIPELINE SUMMARY ==========")

    print(
        json.dumps(
            summary,
            indent=4,
            ensure_ascii=False,
        )
    )

    # --------------------------------------------------------
    # K. TOKEN AND PROVIDER USAGE
    # --------------------------------------------------------

    print("\n========== MODEL USAGE ==========")

    print_usage()
