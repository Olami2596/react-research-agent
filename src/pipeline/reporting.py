import json
import re
from src.pipeline.common import *
from src.llm.model_router import chat_completion

MAX_CLAIM_SYNTHESIS_TOKENS = 800
MAX_REPORT_TOKENS = 1800
MAX_REPORT_QUOTE_LENGTH = 400

def synthesize_claims(
    question: str,
    topics: list[dict],
    evidence_records: list[dict],
) -> list[dict]:
    """
    Synthesize claims in small topic-scoped requests.

    A failed model response falls back to the original evidence statements,
    preserving provenance and allowing the research run to continue.
    """
    eligible = [
        item for item in evidence_records
        if item.get("verification_status") in ("supported", "partially_supported")
        and item.get("evidence_id") and item.get("statement")
    ]
    if not eligible:
        return []

    system_prompt = """You synthesize concise factual claims from supplied evidence.
Return JSON: {"claims":[{"claim":"...","evidence_ids":["E001"]}]}.
Use only supplied statements. Preserve uncertainty and qualifications.
Never invent evidence IDs. Merge related statements; keep distinct findings separate.
A claim must cite one or more supplied evidence IDs. Return JSON only."""
    merged = {}
    for topic in topics:
        topic_evidence = [
            item for item in eligible
            if (
                (topic.get("topic_id") and item.get("topic_id") == topic.get("topic_id"))
                or item.get("topic_name") == topic.get("topic_name")
            )
        ][:8]
        if not topic_evidence:
            continue
        compact = [{
            "evidence_id": item["evidence_id"],
            "statement": clean_text(item.get("statement"), 350),
            "verification_status": item.get("verification_status"),
            "source_id": item.get("source_id"),
        } for item in topic_evidence]
        allowed = {item["evidence_id"] for item in compact}
        topic_claims = []
        try:
            response = chat_completion(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": json.dumps({
                        "research_question": question,
                        "topic": topic.get("topic_name"),
                        "evidence": compact,
                    }, ensure_ascii=False)},
                ],
                temperature=0.1,
                max_tokens=MAX_CLAIM_SYNTHESIS_TOKENS,
                response_format={"type": "json_object"},
            )
            if not response.choices:
                raise ValueError("No synthesis response choices.")
            choice = response.choices[0]
            if getattr(choice, "finish_reason", None) == "length":
                raise ValueError("Synthesis response was truncated.")
            parsed = parse_json_response(choice.message.content)
            raw = parsed.get("claims")
            if not isinstance(raw, list):
                raise ValueError("Missing claims list.")
            for item in raw:
                if not isinstance(item, dict):
                    continue
                claim = clean_text(item.get("claim"), 500)
                ids = unique_strings([
                    value for value in item.get("evidence_ids", [])
                    if isinstance(value, str) and value in allowed
                ]) if isinstance(item.get("evidence_ids"), list) else []
                if claim and ids:
                    topic_claims.append({"claim": claim, "evidence_ids": ids, "topic_name": topic.get("topic_name"), "topic_id": topic.get("topic_id")})
        except Exception as error:
            print(f"Claim synthesis for {topic.get('topic_name')} unavailable; using evidence statements: {error}")

        if not topic_claims:
            # Deterministic fallback: do not invent a synthesis beyond the statement.
            topic_claims = [{
                "claim": clean_text(item["statement"], 500),
                "evidence_ids": [item["evidence_id"]],
                "topic_name": topic.get("topic_name"),
                "topic_id": topic.get("topic_id"),
            } for item in topic_evidence]

        for item in topic_claims:
            key = item["claim"].casefold()
            if key in merged:
                merged[key]["evidence_ids"] = unique_strings(
                    merged[key]["evidence_ids"] + item["evidence_ids"]
                )
            else:
                merged[key] = item

    return list(merged.values())

def _report_evidence(mapping: dict) -> list[dict]:
    """Return unique mapped evidence with its relationship category."""
    groups = (
        "supporting_evidence",
        "partially_supporting_evidence",
        "contradicting_evidence",
        "uncertain_contradicting_evidence",
    )
    records = []
    seen = set()
    for group in groups:
        values = mapping.get(group, [])
        if not isinstance(values, list):
            continue
        for item in values:
            if not isinstance(item, dict):
                continue
            evidence_id = item.get("evidence_id")
            if not evidence_id or evidence_id in seen:
                continue
            seen.add(evidence_id)
            records.append({**item, "relationship_category": group})
    return records


def _render_mapping_fallback(mapping: dict) -> str:
    """Create a traceable claim entry without adding any new factual content."""
    lines = [
        f"### {mapping.get('claim_id', '')}: {clean_text(mapping.get('claim'), 700)}",
        f"**Assessment:** {mapping.get('support_status', 'unknown')}.",
    ]
    reasoning = clean_text(mapping.get("reasoning"), 500)
    if reasoning:
        lines.append(reasoning)

    source_count = mapping.get("distinct_supporting_source_count", 0)
    if source_count == 1:
        lines.append(
            "**Corroboration limitation:** This claim has support from one distinct source; "
            "independent corroboration has not been established."
        )
    elif source_count > 1:
        lines.append(
            f"**Source coverage:** {source_count} distinct source records provide support. "
            "Editorial or ownership independence has not been established."
        )

    evidence = _report_evidence(mapping)
    if evidence:
        lines.append("**Evidence trail:**")
        for item in evidence:
            evidence_id = item.get("evidence_id", "unknown")
            source_url = item.get("source_url")
            relation = item.get("relationship_category", "").replace("_", " ")
            label = f"- {evidence_id} ({relation})"
            if source_url:
                label += f" — Source: {source_url}"
            else:
                label += " — Source URL unavailable"
            lines.append(label)
    else:
        lines.append("No eligible evidence was mapped to this claim.")
    return "\n".join(lines)


def generate_final_report(
    question: str,
    topics: list[dict],
    claim_mappings: list[dict],
) -> str:
    """
    Generate a report in independent topic-sized requests.

    A failed/truncated section is replaced by a deterministic, traceable
    evidence summary. Metadata is exposed on the function for the orchestrator
    so a fallback can never be mistaken for a fully generated report.
    """
    report_meta = {
        "status": "complete",
        "sections_requested": 0,
        "sections_generated": 0,
        "sections_fallback": 0,
        "failed_topics": [],
    }
    generate_final_report.last_run_metadata = report_meta

    mappings_by_topic: dict[str, list[dict]] = {
        clean_text(topic.get("topic_name"), 150): [] for topic in topics
    }

    for mapping in claim_mappings:
        if not isinstance(mapping, dict):
            continue
        evidence = _report_evidence(mapping)
        topic_names = unique_strings([
            clean_text(item.get("topic_name"), 150)
            for item in evidence
            if item.get("topic_name")
        ])
        if not topic_names:
            topic_names = ["Additional findings"]
            mappings_by_topic.setdefault("Additional findings", [])
        for topic_name in topic_names:
            mappings_by_topic.setdefault(topic_name, []).append(mapping)

    status_counts = {}
    for mapping in claim_mappings:
        status = mapping.get("support_status", "unknown")
        status_counts[status] = status_counts.get(status, 0) + 1

    supported_count = status_counts.get("supported", 0)
    partial_count = status_counts.get("partially_supported", 0)
    contradicted_count = status_counts.get("contradicted", 0)
    mixed_count = status_counts.get("mixed", 0)
    unsupported_count = status_counts.get("unsupported", 0)
    multi_source_count = sum(
        isinstance(item.get("distinct_supporting_source_count"), int)
        and item.get("distinct_supporting_source_count", 0) >= 2
        for item in claim_mappings
    )

    lines = [
        f"# Research report: {question}",
        "",
        "## Executive summary",
        (
            f"The research pipeline mapped {len(claim_mappings)} claims across "
            f"{len(topics)} planned research areas. The mapped claims include "
            f"{supported_count} supported, {partial_count} partially supported, "
            f"{mixed_count} mixed, {contradicted_count} contradicted and "
            f"{unsupported_count} unsupported findings."
        ),
        (
            f"{multi_source_count} claim(s) have support from at least two distinct "
            "source records. Distinct source records or domains do not, by themselves, "
            "establish editorial or ownership independence."
        ),
        "",
        "## Main findings",
    ]

    section_prompt = """You are writing one section of a carefully grounded research report.
Use ONLY the supplied claim mappings and evidence. Write 1-3 concise paragraphs.
Preserve qualifications and uncertainty. Do not add background facts, examples,
causal explanations, statistics, benefits, risks or implications not explicitly
supported by the supplied material. Distinguish one-source support from
multi-source support. Do not claim independent corroboration; source independence
has not been assessed. Cite factual statements with the supplied evidence IDs.
Return Markdown only. Do not invent URLs or facts."""

    for topic in topics:
        topic_name = clean_text(topic.get("topic_name"), 150) or "Research findings"
        topic_mappings = mappings_by_topic.get(topic_name, [])
        # Keep only the evidence relevant to this topic and minimize the prompt.
        compact_mappings = []
        citation_index = []
        seen_urls = set()
        for mapping in topic_mappings:
            evidence = [
                item for item in _report_evidence(mapping)
                if not item.get("topic_name") or item.get("topic_name") == topic_name
            ]
            compact_evidence = []
            for item in evidence:
                compact_evidence.append({
                    "evidence_id": item.get("evidence_id"),
                    "relationship": item.get("relationship_category"),
                    "source_id": item.get("source_id"),
                    "source_title": item.get("source_title"),
                    "source_url": item.get("source_url"),
                    "statement": clean_text(item.get("statement"), 300),
                    "verification_status": item.get("verification_status"),
                })
                url = item.get("source_url")
                evidence_id = item.get("evidence_id")
                if isinstance(url, str) and url.strip() and (evidence_id, url) not in seen_urls:
                    citation_index.append({
                        "evidence_id": evidence_id,
                        "source_url": url.strip(),
                    })
                    seen_urls.add((evidence_id, url))
            compact_mappings.append({
                "claim_id": mapping.get("claim_id"),
                "claim": clean_text(mapping.get("claim"), 350),
                "support_status": mapping.get("support_status"),
                "reasoning": clean_text(mapping.get("reasoning"), 180),
                "distinct_supporting_source_count": mapping.get(
                    "distinct_supporting_source_count", 0
                ),
                "corroboration_status": mapping.get("corroboration_status"),
                "evidence": compact_evidence,
            })

        lines.extend(["", f"### {topic_name}"])
        if not compact_mappings:
            lines.append(
                "Insufficient verified evidence was available for this research area."
            )
            continue

        report_meta["sections_requested"] += 1
        section_text = ""
        try:
            payload = {
                "research_question": clean_text(question, 500),
                "topic": topic_name,
                "claims_and_evidence": compact_mappings,
                "citation_index": citation_index,
            }
            response = chat_completion(
                messages=[
                    {"role": "system", "content": section_prompt},
                    {
                        "role": "user",
                        "content": json.dumps(payload, ensure_ascii=False),
                    },
                ],
                temperature=0.1,
                max_tokens=500,
            )
            if not getattr(response, "choices", None):
                raise ValueError("No report section response choices.")
            choice = response.choices[0]
            if getattr(choice, "finish_reason", None) == "length":
                raise ValueError("Report section was truncated.")
            content = getattr(getattr(choice, "message", None), "content", None)
            if not isinstance(content, str) or not content.strip():
                raise ValueError("Report section returned empty content.")
            section_text = content.strip()
            # Remove any URL not supplied for this topic. Exact URLs are
            # reattached deterministically in the evidence trail below.
            allowed_topic_urls = {
                item["source_url"] for item in citation_index
                if isinstance(item.get("source_url"), str)
            }
            url_pattern = re.compile(r"""https?://[^\s<>\]\["\']+""", re.IGNORECASE)

            def retain_registered_url(match):
                raw_url = match.group(0)
                candidate = raw_url.rstrip(".,;:!?)]}】")
                trailing = raw_url[len(candidate):]
                return candidate + trailing if candidate in allowed_topic_urls else ""

            section_text = url_pattern.sub(retain_registered_url, section_text)
            report_meta["sections_generated"] += 1
        except Exception as error:
            report_meta["sections_fallback"] += 1
            report_meta["failed_topics"].append({
                "topic": topic_name,
                "error": f"{type(error).__name__}: {error}",
            })
            section_text = "\n\n".join(
                _render_mapping_fallback(mapping) for mapping in topic_mappings
            )

        # Enforce a deterministic citation trail for each mapped claim.
        # This is additional provenance, not a claim that sources are independent.
        lines.append(section_text)
        lines.append("")
        lines.append("**Claim-level evidence trail**")
        for mapping in topic_mappings:
            topic_evidence = [
                item for item in _report_evidence(mapping)
                if not item.get("topic_name") or item.get("topic_name") == topic_name
            ]
            if not topic_evidence:
                continue
            references = []
            for item in topic_evidence:
                evidence_id = item.get("evidence_id")
                source_url = item.get("source_url")
                if evidence_id and source_url:
                    references.append(f"【{evidence_id}】 (Source: {source_url})")
                elif evidence_id:
                    references.append(f"【{evidence_id}】 (Source URL unavailable)")
            if references:
                lines.append(
                    f"- **{mapping.get('claim_id', '')}** — "
                    + "; ".join(unique_strings(references))
                )

    lines.extend([
        "",
        "## Research limitations",
        "- Evidence verification checks whether an extracted statement is faithfully supported by its quoted source passage; it does not independently establish that the source itself is accurate or unbiased.",
        "- A claim supported by one source is traceable but not independently corroborated.",
        "- Multiple source records or domains do not establish editorial or ownership independence.",
        "- Findings are limited to the sources retrieved, evaluated, selected and verified during this run.",
        "",
        "## Conclusion",
        (
            f"The available evidence produced {len(claim_mappings)} mapped claim(s). "
            "Interpret findings according to their individual support status and "
            "source coverage; gaps should remain explicit rather than being filled "
            "with unsupported assumptions."
        ),
    ])

    if report_meta["sections_fallback"]:
        report_meta["status"] = "partial_fallback"
    report_meta["sections_without_evidence"] = sum(
        not mappings_by_topic.get(clean_text(topic.get("topic_name"), 150), [])
        for topic in topics
    )
    return "\n".join(lines).strip()


generate_final_report.last_run_metadata = {
    "status": "not_run",
    "sections_requested": 0,
    "sections_generated": 0,
    "sections_fallback": 0,
    "failed_topics": [],
}
