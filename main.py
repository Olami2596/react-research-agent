"""Application entry point and backward-compatible public API.

Implementation is split across src.pipeline and src.agent modules.
"""
from src.pipeline import research as _research
from src.pipeline import reporting as _reporting
from src.pipeline import orchestrator as _orchestrator
from src.pipeline.common import (
    parse_json_response, clean_text, normalize_url,
    get_source_domain, unique_strings,
)
from src.llm.model_router import chat_completion, print_usage, reset_usage
from src.tools.web_search import search_web
from src.agent.react_agent import run_research_agent
from src.agent.source_evaluator import evaluate_sources
from src.agent.evidence_extractor import extract_evidence
from src.agent.claim_mapper import map_claims
from src.agent.output_validator import run_output_validation, save_validation_report


def _sync_pipeline_dependencies():
    """Preserve public monkeypatch points used by the existing test suite."""
    _research.chat_completion = chat_completion
    _research.search_web = search_web
    _research.run_research_agent = run_research_agent  # compatibility only; direct search is used
    _reporting.chat_completion = chat_completion
    _orchestrator.evaluate_sources = evaluate_sources
    _orchestrator.extract_evidence = extract_evidence
    _orchestrator.map_claims = map_claims
    _orchestrator.run_output_validation = run_output_validation
    _orchestrator.save_validation_report = save_validation_report
    _orchestrator.print_usage = print_usage
    _orchestrator.reset_usage = reset_usage


def create_research_plan(question):
    _sync_pipeline_dependencies()
    return _research.create_research_plan(question)


def collect_sources(topics):
    _sync_pipeline_dependencies()
    return _research.collect_sources(topics)


def select_sources_for_evidence(evaluated_sources, topics):
    return _research.select_sources_for_evidence(evaluated_sources, topics)


def enrich_evidence_metadata(evidence_records, selected_sources):
    return _research.enrich_evidence_metadata(evidence_records, selected_sources)


def synthesize_claims(question, topics, evidence_records):
    _sync_pipeline_dependencies()
    return _reporting.synthesize_claims(question, topics, evidence_records)


def generate_final_report(question, topics, claim_mappings):
    _sync_pipeline_dependencies()
    return _reporting.generate_final_report(question, topics, claim_mappings)


def run_research(question):
    _sync_pipeline_dependencies()
    return _orchestrator.run_research(question)


if __name__ == "__main__":
    print("=" * 60)
    print("GENERAL-PURPOSE RESEARCH AGENT")
    print("=" * 60)
    print("\nEnter any research question. The agent will identify the research areas automatically.")
    research_question = input("\nWhat would you like to research?\n> ")
    try:
        run_research(research_question)
    except KeyboardInterrupt:
        print("\nResearch interrupted by user.")
    except Exception as error:
        print("\n========== RESEARCH PIPELINE ERROR ==========")
        print(f"{type(error).__name__}: {error}")
        print("\nThe pipeline encountered an unrecoverable orchestration error.")
        print_usage()
