import json

from src.llm.model_router import chat_completion

# ============================================================
# CONFIGURATION
# ============================================================

BATCH_SIZE = 4
MAX_MAPPING_TOKENS = 1000


# ============================================================
# JSON HELPERS
# ============================================================


def _parse_json(content: str) -> dict:
    """Parse a JSON response from the model."""

    if not content or not content.strip():
        raise ValueError("Empty mapping response.")

    content = content.strip()

    if content.startswith("```"):
        content = content.split("\n", 1)[1]
        content = content.rsplit("```", 1)[0]

    parsed = json.loads(content)

    if not isinstance(parsed, dict):
        raise ValueError("Expected a JSON object.")

    return parsed


def _empty_mapping(claim_record: dict, reason: str) -> dict:
    """Return a safe mapping when no eligible evidence exists."""

    return {
        "claim_id": claim_record["claim_id"],
        "claim": claim_record["claim"],
        "support_status": "unsupported",
        "corroboration_status": "no_verified_support",
        "distinct_supporting_source_count": 0,
        "distinct_domain_count": 0,
        "supporting_evidence": [],
        "partially_supporting_evidence": [],
        "contradicting_evidence": [],
        "uncertain_contradicting_evidence": [],
        "reasoning": reason,
    }


# ============================================================
# CLAIM-TO-EVIDENCE MAPPING
# ============================================================


def map_claims(
    query: str,
    claims: list[str],
    evidence_records: list[dict],
) -> list[dict]:
    """
    Map synthesized research claims to verified evidence.

    Claims are evaluated in batches.

    Only evidence that passed quotation verification is eligible.
    Partially verified evidence cannot provide definitive support
    or definitive contradiction.

    Original source and topic metadata are preserved.
    """

    # --------------------------------------------------------
    # STEP 1: VALIDATE INPUTS
    # --------------------------------------------------------

    if not isinstance(query, str) or not query.strip():
        raise ValueError("A valid research question is required.")

    if not isinstance(claims, list):
        raise ValueError("Claims must be a list.")

    if not isinstance(evidence_records, list):
        raise ValueError("Evidence records must be a list.")

    claim_records = [
        {
            "claim_id": f"C{index:03d}",
            "claim": claim.strip(),
        }
        for index, claim in enumerate(claims, start=1)
        if isinstance(claim, str) and claim.strip()
    ]

    if not claim_records:
        return []

    # --------------------------------------------------------
    # STEP 2: PREPARE ELIGIBLE EVIDENCE
    # --------------------------------------------------------

    evidence_registry = {}

    for evidence in evidence_records:

        if not isinstance(evidence, dict):
            continue

        evidence_id = evidence.get("evidence_id")
        source_id = evidence.get("source_id")
        verification_status = evidence.get("verification_status")

        if (
            not isinstance(evidence_id, str)
            or not isinstance(source_id, str)
            or not evidence.get("source_url")
            or not evidence.get("statement")
            or verification_status
            not in (
                "supported",
                "partially_supported",
            )
        ):
            continue

        evidence_registry[evidence_id] = evidence

    if not evidence_registry:

        return [
            _empty_mapping(
                item,
                "No eligible verified evidence was available.",
            )
            for item in claim_records
        ]

    # --------------------------------------------------------
    # STEP 3: PREPARE COMPACT EVIDENCE PAYLOAD
    # --------------------------------------------------------

    evidence_payload = []

    for item in evidence_registry.values():

        evidence_payload.append(
            {
                "evidence_id": item["evidence_id"],
                "source_id": item["source_id"],
                "source_title": item.get("source_title"),
                "source_url": item["source_url"],
                "source_domain": item.get("source_domain"),
                "topic_id": item.get("topic_id"),
                "topic_name": item.get("topic_name"),
                "source_suitability": item.get("source_suitability"),
                "source_evidence_quality": item.get("source_evidence_quality"),
                "statement": item["statement"],
                "verification_status": item["verification_status"],
                "verification_reason": item.get("verification_reason"),
            }
        )

    # --------------------------------------------------------
    # STEP 4: SPLIT CLAIMS INTO BATCHES
    # --------------------------------------------------------

    claim_batches = [
        claim_records[i : i + BATCH_SIZE]
        for i in range(0, len(claim_records), BATCH_SIZE)
    ]

    mapping_registry = {}

    system_prompt = """
You are a rigorous claim-to-evidence analyst.

Determine the relationship between each supplied claim and
each relevant evidence statement.

Return JSON in this format:

{
    "mappings": [
        {
            "claim_id": "C001",
            "evidence_relationships": [
                {
                    "evidence_id": "E001",
                    "relationship": "supports",
                    "reasoning": "Explanation."
                }
            ],
            "reasoning": "Overall assessment."
        }
    ]
}

ALLOWED RELATIONSHIPS:

- supports
- partially_supports
- contradicts

RULES:

1. Evaluate each claim independently.
2. Use only the supplied evidence.
3. Do not invent evidence IDs.
4. Do not treat topical relevance as proof.
5. Judge the actual meaning of the evidence statement.
6. Do not overstate what the evidence establishes.
7. A partially_supported evidence record can never provide
   definitive support or a definitive contradiction.
8. Only report contradictions when the evidence directly
   conflicts with the claim.
9. Do not interpret missing evidence as contradictory evidence.
10. Do not assume that multiple excerpts from one source
    constitute independent corroboration.
11. Include only relevant evidence relationships.
12. Return one mapping for every supplied claim ID.
13. Keep reasoning concise.
14. A source's domain or publication identity does not, by
    itself, establish that its reporting is independent.
15. Return valid JSON only.
"""

    def _terms(value: str) -> set[str]:
        stop = {
            "about",
            "after",
            "also",
            "among",
            "because",
            "been",
            "being",
            "could",
            "does",
            "from",
            "have",
            "into",
            "more",
            "most",
            "other",
            "over",
            "such",
            "than",
            "that",
            "their",
            "there",
            "these",
            "this",
            "those",
            "through",
            "using",
            "were",
            "what",
            "when",
            "where",
            "which",
            "with",
            "would",
            "research",
            "evidence",
        }
        return {
            token.lower().strip(".,:;()[]{}!?")
            for token in value.split()
            if len(token) > 3 and token.lower() not in stop
        }

    def _compact_evidence_for(batch: list[dict]) -> list[dict]:
        # Only send the most textually relevant evidence for the current claims.
        chosen_ids = set()
        for claim_record in batch:
            claim_terms = _terms(claim_record["claim"])
            ranked = []
            for evidence in evidence_payload:
                statement_terms = _terms(evidence.get("statement", ""))
                overlap = len(claim_terms & statement_terms)
                ranked.append((overlap, evidence))
            ranked.sort(key=lambda pair: pair[0], reverse=True)
            selected_for_claim = 0
            for overlap, evidence in ranked:
                if overlap <= 0:
                    break
                chosen_ids.add(evidence["evidence_id"])
                selected_for_claim += 1
                if selected_for_claim >= 6:
                    break
        return [item for item in evidence_payload if item["evidence_id"] in chosen_ids]

    # --------------------------------------------------------
    # STEP 5: MAP EACH CLAIM BATCH
    # --------------------------------------------------------

    for batch_number, batch in enumerate(
        claim_batches,
        start=1,
    ):

        prompt = {
            "research_question": query,
            "claims": batch,
            "evidence": _compact_evidence_for(batch),
        }

        print(
            f"Mapping claim batch {batch_number}/"
            f"{len(claim_batches)} ({len(batch)} claims)..."
        )

        try:

            response = chat_completion(
                messages=[
                    {
                        "role": "system",
                        "content": system_prompt,
                    },
                    {
                        "role": "user",
                        "content": json.dumps(
                            prompt,
                            ensure_ascii=False,
                        ),
                    },
                ],
                temperature=0.0,
                max_tokens=MAX_MAPPING_TOKENS,
                response_format={"type": "json_object"},
            )

            if not response.choices:
                raise ValueError("No mapping response choices.")

            choice = response.choices[0]
            if getattr(choice, "finish_reason", None) == "length":
                raise ValueError("Claim mapping response was truncated.")
            content = choice.message.content

            parsed = _parse_json(content)

            raw_mappings = parsed.get("mappings")

            if not isinstance(raw_mappings, list):
                raise ValueError("Mappings must be a list.")

            expected_claim_ids = {item["claim_id"] for item in batch}

            batch_registry = {}

            for item in raw_mappings:

                if not isinstance(item, dict):
                    continue

                claim_id = item.get("claim_id")

                if claim_id not in expected_claim_ids:
                    continue

                if claim_id in batch_registry:
                    continue

                relationships = item.get("evidence_relationships")

                if not isinstance(relationships, list):
                    continue

                batch_registry[claim_id] = {
                    "evidence_relationships": relationships,
                    "reasoning": (
                        item.get("reasoning")
                        if isinstance(item.get("reasoning"), str)
                        else ""
                    ),
                }

            missing_ids = expected_claim_ids - set(batch_registry)

            if missing_ids:
                raise ValueError(f"Missing claim mappings: {sorted(missing_ids)}")

            mapping_registry.update(batch_registry)

            print(
                f"Mapping batch {batch_number} completed: "
                f"{len(batch_registry)} claims."
            )

        except Exception as error:

            print(f"Claim mapping batch failed: {error}")

            # Preserve the run. A failed mapping is explicitly unsupported,
            # never silently promoted to a supported claim.
            for claim_record in batch:
                mapping_registry[claim_record["claim_id"]] = {
                    "evidence_relationships": [],
                    "reasoning": (
                        "Claim mapping unavailable; no support status can be established. "
                        f"Reason: {type(error).__name__}"
                    ),
                }

    # --------------------------------------------------------
    # STEP 6: PROCESS MAPPING RESULTS
    # --------------------------------------------------------

    final_mappings = []

    for claim_record in claim_records:

        claim_id = claim_record["claim_id"]

        model_mapping = mapping_registry[claim_id]

        supporting = []
        partially_supporting = []
        contradicting = []
        uncertain_contradicting = []

        seen_evidence = set()

        for relationship in model_mapping["evidence_relationships"]:

            if not isinstance(relationship, dict):
                continue

            evidence_id = relationship.get("evidence_id")
            relation = relationship.get("relationship")

            evidence = evidence_registry.get(evidence_id)

            if not evidence or evidence_id in seen_evidence:
                continue

            if relation not in (
                "supports",
                "partially_supports",
                "contradicts",
            ):
                continue

            seen_evidence.add(evidence_id)

            is_fully_verified = evidence.get("verification_status") == "supported"

            # Preserve original source and topic metadata.
            record = {
                "evidence_id": evidence_id,
                "source_id": evidence.get("source_id"),
                "source_title": evidence.get("source_title"),
                "source_url": evidence.get("source_url"),
                "source_domain": evidence.get("source_domain"),
                "topic_id": evidence.get("topic_id"),
                "topic_name": evidence.get("topic_name"),
                "source_suitability": evidence.get("source_suitability"),
                "source_evidence_quality": evidence.get("source_evidence_quality"),
                "statement": evidence.get("statement"),
                "supporting_text": evidence.get("supporting_text"),
                "verification_status": evidence.get("verification_status"),
                "verification_reason": evidence.get("verification_reason"),
                "reasoning": relationship.get("reasoning"),
            }

            if relation == "supports":

                if is_fully_verified:
                    supporting.append(record)
                else:
                    partially_supporting.append(record)

            elif relation == "partially_supports":

                partially_supporting.append(record)

            elif relation == "contradicts":

                if is_fully_verified:
                    contradicting.append(record)
                else:
                    uncertain_contradicting.append(record)

        # ----------------------------------------------------
        # STEP 7: CALCULATE SOURCE AND DOMAIN COUNTS
        # ----------------------------------------------------

        distinct_source_ids = {
            item["source_id"] for item in supporting if item.get("source_id")
        }

        distinct_domains = {
            item["source_domain"] for item in supporting if item.get("source_domain")
        }

        source_count = len(distinct_source_ids)
        domain_count = len(distinct_domains)

        # These counts describe distinct source IDs/domains only.
        # They do not establish editorial or ownership independence.

        if domain_count >= 2:
            corroboration = "multiple_distinct_domains"

        elif domain_count == 1:
            corroboration = "single_domain_support"

        elif source_count >= 2:
            corroboration = "multiple_sources_domain_unknown"

        elif source_count == 1:
            corroboration = "single_source_domain_unknown"

        else:
            corroboration = "no_verified_support"

        # ----------------------------------------------------
        # STEP 8: DETERMINE CLAIM STATUS
        # ----------------------------------------------------

        has_support = bool(supporting)
        has_partial = bool(partially_supporting)
        has_contradiction = bool(contradicting)
        has_uncertain_contradiction = bool(uncertain_contradicting)

        if has_contradiction and (has_support or has_partial):
            status = "mixed"

        elif has_contradiction:
            status = "contradicted"

        elif has_support and (has_partial or has_uncertain_contradiction):
            status = "partially_supported"

        elif has_support:
            status = "supported"

        elif has_partial:
            status = "partially_supported"

        else:
            # An uncertain contradiction is not positive supporting evidence.
            status = "unsupported"

        # ----------------------------------------------------
        # STEP 9: BUILD FINAL MAPPING
        # ----------------------------------------------------

        final_mappings.append(
            {
                "claim_id": claim_id,
                "claim": claim_record["claim"],
                "support_status": status,
                "corroboration_status": corroboration,
                "distinct_supporting_source_count": source_count,
                "distinct_domain_count": domain_count,
                "supporting_evidence": supporting,
                "partially_supporting_evidence": partially_supporting,
                "contradicting_evidence": contradicting,
                "uncertain_contradicting_evidence": uncertain_contradicting,
                "reasoning": model_mapping.get("reasoning", ""),
            }
        )

    return final_mappings
