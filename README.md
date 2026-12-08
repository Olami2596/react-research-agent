# ReAct Research Agent

An evidence-grounded AI research pipeline that turns an open-ended
research question into a structured, source-traceable report.

The application decomposes a question into research topics, retrieves
web sources, evaluates and selects candidate material, extracts and
verifies evidence, synthesizes claims, maps claims back to evidence,
generates a Markdown report, and validates the result for traceability
and research completeness.

> **Important:** The final research pipeline uses direct Tavily search
> for predictable retrieval. The repository also contains a separate,
> tested ReAct tool-calling agent (`src/agent/react_agent.py`), but the
> main orchestrated pipeline does not currently invoke that agent for
> its search stage.

------------------------------------------------------------------------

## Table of contents

-   [What it does](#what-it-does)
-   [How the pipeline works](#how-the-pipeline-works)
-   [Architecture](#architecture)
-   [Technology stack](#technology-stack)
-   [Requirements](#requirements)
-   [Setup](#setup)
-   [Configuration](#configuration)
-   [Run the application](#run-the-application)
-   [Run the tests](#run-the-tests)
-   [Output and audit artifacts](#output-and-audit-artifacts)
-   [Validation and research
    statuses](#validation-and-research-statuses)
-   [ReAct agent component](#react-agent-component)
-   [Reliability and design
    decisions](#reliability-and-design-decisions)
-   [Limitations](#limitations)
-   [Project structure](#project-structure)
-   [Responsible use](#responsible-use)

------------------------------------------------------------------------

## What it does

Given a question such as:

> Research the applications of artificial intelligence in healthcare,
> including clinical diagnosis, medical imaging, drug discovery,
> benefits, risks and implementation challenges.

The system:

1.  Creates a research plan containing focused topics and search
    queries.
2.  Searches the web for candidate sources using Tavily.
3.  Evaluates the retrieved sources.
4.  Selects evaluated sources for evidence extraction.
5.  Extracts statements with source quotations.
6.  Checks whether each quotation is verbatim and verifies whether the
    passage supports the statement.
7.  Synthesizes evidence into research claims.
8.  Maps claims to supporting, partially supporting, or contradicting
    evidence.
9.  Generates a topic-organized Markdown report.
10. Runs deterministic integrity checks and an LLM-assisted semantic
    grounding review.
11. Saves a timestamped audit bundle containing intermediate artifacts
    and validation results.

The system is designed to expose uncertainty and evidence gaps. It
should not silently turn missing or weak evidence into confident
conclusions.

## How the pipeline works

``` text
User research question
        |
        v
Research planning
(topics + focused queries)
        |
        v
Tavily web search
(candidate source records)
        |
        v
Source evaluation
        |
        v
Source selection
(unevaluated sources excluded)
        |
        v
Evidence extraction
(statement + source quotation)
        |
        v
Evidence verification
(supported / partially supported /
 unsupported / unverified)
        |
        v
Claim synthesis
        |
        v
Claim-to-evidence mapping
        |
        v
Topic-based report generation
        |
        v
Output validation
(deterministic checks + semantic review)
        |
        v
Final report + validation report + audit bundle
```

### Pipeline stages

  -----------------------------------------------------------------------
  Stage                               Responsibility
  ----------------------------------- -----------------------------------
  Research planning                   Uses an LLM to decompose the
                                      question into 3--5 research topics
                                      and focused queries.

  Web search                          Uses Tavily advanced search to
                                      retrieve up to five results per
                                      topic.

  Source evaluation                   Assesses candidate sources for
                                      relevance and suitability.

  Source selection                    Selects evaluated sources for
                                      deeper processing; unevaluated
                                      sources are excluded.

  Evidence extraction                 Extracts source-linked statements
                                      and supporting quotations.

  Evidence verification               Checks quotation fidelity and
                                      whether the quoted passage supports
                                      the extracted statement.

  Claim synthesis                     Combines evidence records into
                                      concise research claims while
                                      retaining evidence provenance.

  Claim mapping                       Assesses the relationship between
                                      each claim and the available
                                      evidence.

  Report generation                   Generates separate topic sections
                                      to reduce the risk of long-response
                                      truncation.

  Output validation                   Checks evidence IDs, mappings,
                                      citations, completeness, and report
                                      grounding.
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## Architecture

The application entry point is `main.py`. Most implementation
responsibilities are separated into modules under `src/`.

-   **Pipeline modules** coordinate research, reporting, and
    orchestration.
-   **Agent modules** implement source evaluation, evidence extraction
    and verification, claim mapping, output validation, and the
    standalone ReAct agent.
-   **LLM routing** centralizes Groq and OpenRouter requests.
-   **Search tooling** wraps Tavily and normalizes search results.

### Key components

  -----------------------------------------------------------------------------------
  Component               File                                Purpose
  ----------------------- ----------------------------------- -----------------------
  Application entry point `main.py`                           Accepts the research
                                                              question and starts the
                                                              pipeline.

  Orchestrator            `src/pipeline/orchestrator.py`      Runs stages in order,
                                                              records failures,
                                                              calculates
                                                              completeness, and saves
                                                              artifacts.

  Research planning and   `src/pipeline/research.py`          Creates topics,
  retrieval                                                   collects sources,
                                                              selects sources, and
                                                              enriches evidence
                                                              metadata.

  Report generation       `src/pipeline/reporting.py`         Synthesizes claims and
                                                              generates topic-based
                                                              report sections.

  Shared helpers          `src/pipeline/common.py`            Provides common
                                                              parsing, text-cleaning,
                                                              URL, and source-domain
                                                              utilities.

  Source evaluator        `src/agent/source_evaluator.py`     Evaluates retrieved
                                                              sources.

  Evidence extractor and  `src/agent/evidence_extractor.py`   Extracts evidence,
  verifier                                                    validates quotations,
                                                              and verifies evidence
                                                              records.

  Claim mapper            `src/agent/claim_mapper.py`         Maps claims to evidence
                                                              and assesses support.

  Output validator        `src/agent/output_validator.py`     Performs deterministic
                                                              validation and semantic
                                                              grounding review.

  ReAct agent             `src/agent/react_agent.py`          Implements bounded
                                                              native tool calling
                                                              with the `search_web`
                                                              tool.

  Model router            `src/llm/model_router.py`           Routes LLM requests
                                                              through Groq with
                                                              OpenRouter fallback and
                                                              usage telemetry.

  Tavily search tool      `src/tools/web_search.py`           Retrieves and
                                                              normalizes web search
                                                              results.
  -----------------------------------------------------------------------------------

------------------------------------------------------------------------

## Technology stack

-   **Python** --- application and pipeline implementation.
-   **Groq** --- primary LLM provider.
-   **OpenRouter** --- optional fallback LLM provider.
-   **Tavily** --- web search and source retrieval.
-   **Pydantic** --- data validation support.
-   **python-dotenv** --- loads API credentials from a local `.env`
    file.
-   **pytest** --- automated testing.

The configured primary model is `openai/gpt-oss-120b` through Groq. The
configured OpenRouter fallback model is
`nvidia/nemotron-3-ultra-550b-a55b:free`.

## Requirements

-   Python (the project was tested in the development environment with
    Python 3.14.6).
-   A Groq API key.
-   A Tavily API key.
-   An OpenRouter API key is optional, but recommended if you want the
    configured fallback provider to be available.
-   Internet access for provider calls and web search.

## Setup

### 1. Clone the repository

``` bash
git clone https://github.com/<your-username>/<your-repository>.git
cd <your-repository>
```

Replace the URL with your GitHub repository URL after creating it.

### 2. Create and activate a virtual environment

**Windows PowerShell**

``` powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation because of the execution policy, use an
appropriate user-level policy for your environment or activate the
environment through your IDE.

### 3. Install dependencies

``` powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure API keys

Create a local `.env` file in the project root. You can start from the
example:

``` powershell
Copy-Item .env.example .env
```

Then edit `.env` and add your own credentials. See
[Configuration](#configuration).

**Never commit `.env` or API credentials to GitHub.**

------------------------------------------------------------------------

## Configuration

The project reads these environment variables:

  -------------------------------------------------------------------------
  Variable                                  Required? Purpose
  ---------------------- ---------------------------- ---------------------
  `GROQ_API_KEY`                                  Yes Authenticates
                                                      requests to the
                                                      primary Groq
                                                      provider.

  `TAVILY_API_KEY`                                Yes Authenticates web
                                                      search requests.

  `OPENROUTER_API_KEY`                       Optional Enables fallback
                                                      requests through
                                                      OpenRouter when Groq
                                                      is unavailable for
                                                      supported errors.
  -------------------------------------------------------------------------

Example `.env` file:

``` dotenv
GROQ_API_KEY=your_groq_api_key
OPENROUTER_API_KEY=your_openrouter_api_key
TAVILY_API_KEY=your_tavily_api_key
```

The `.env.example` file contains placeholders only. Replace them in your
local `.env` file.

------------------------------------------------------------------------

## Run the application

From the project root, with the virtual environment activated:

``` powershell
python main.py
```

Enter a research question when prompted. The pipeline will display
progress as it moves through planning, search, source evaluation,
evidence extraction and verification, claim synthesis, claim mapping,
report generation, and validation.

The final report and run summary are printed in the terminal.

------------------------------------------------------------------------

## Run the tests

Run the complete test suite:

``` powershell
python -m pytest tests -q
```

Run tests with individual test names:

``` powershell
python -m pytest tests -v
```

Run a specific test module:

``` powershell
python -m pytest tests/test_react_agent.py -q
```

### Test status

The final reliability version was run locally in the development
environment with:

``` text
41 passed
```

The live research run shared during development also completed with 32
successful Groq calls and no failed provider calls. These are
development results, not a guarantee that every future research question
or external API request will behave identically.

------------------------------------------------------------------------

## Output and audit artifacts

Each run creates a timestamped directory under:

``` text
data/outputs/
```

Example:

``` text
data/
└── outputs/
    └── run_YYYYMMDD_HHMMSS/
        ├── collected_sources.json
        ├── evaluated_sources.json
        ├── selected_sources.json
        ├── evidence_records.json
        ├── synthesized_claims.json
        ├── claim_mappings.json
        ├── stage_errors.json
        ├── final_report.md
        └── validation_report.json
```

The audit bundle preserves intermediate data so a finding can be traced
through the pipeline:

``` text
Report claim
    -> claim mapping
    -> evidence record
    -> source record
    -> source URL and retrieved text
```

Use these files when investigating why a source was selected, why an
extracted quotation was rejected, how a claim was classified, or why the
final validation status is incomplete.

------------------------------------------------------------------------

## Validation and research statuses

The validator combines deterministic checks with an optional
LLM-assisted semantic grounding review.

### Evidence verification statuses

  -----------------------------------------------------------------------
  Status                              Meaning
  ----------------------------------- -----------------------------------
  `supported`                         The quoted passage supports the
                                      extracted statement.

  `partially_supported`               The passage supports only part or a
                                      narrower version of the statement.

  `unsupported`                       The passage does not support the
                                      extracted statement.

  `unverified`                        Verification could not establish
                                      whether the passage supports the
                                      statement.
  -----------------------------------------------------------------------

### Research completeness

The pipeline separately tracks source-evaluation coverage, topic
evidence coverage, and report-generation completeness.

A report can have all requested sections generated while the research
itself remains incomplete. For example, a topic may have no verified
evidence. In that situation, the report should disclose the gap and the
validation status should not claim complete research.

Possible validation outcomes include:

-   `passed`
-   `passed_with_warnings`
-   `incomplete_research`
-   `incomplete_report_generation`
-   `incomplete_semantic_review`
-   `failed`

The exact outcome depends on the validation findings and the
completeness of the current run.

### Corroboration terminology

A claim linked to one source is traceable, but it is not independently
corroborated. Multiple source records or different web domains also do
not, by themselves, establish editorial or ownership independence. The
validator therefore treats source count and domain diversity as
descriptive signals rather than proof of independent corroboration.

------------------------------------------------------------------------

## ReAct agent component

The repository includes a separate ReAct (Reasoning and Acting) agent
in:

``` text
src/agent/react_agent.py
```

It uses native LLM tool calling with one permitted tool: `search_web`.

The agent:

-   accepts a research question;
-   lets the model request a web search through structured tool calling;
-   validates the tool name and arguments;
-   executes the search and returns an observation to the model;
-   limits the number of tool-use rounds;
-   bounds search observations added to the model context;
-   performs a final synthesis without providing tools after the
    iteration limit.

The agent can be run independently:

``` powershell
python -m src.agent.react_agent "Research question goes here"
```

The main research orchestrator currently uses direct Tavily search
because the research plan already supplies focused search queries. This
keeps the main pipeline simpler and more predictable. The standalone
ReAct component remains available for experimentation and future
agent-driven workflows.

------------------------------------------------------------------------

## Reliability and design decisions

Several implementation choices are intended to make the system more
robust:

-   **Bounded search results and source content:** keeps downstream
    prompts manageable.
-   **Small processing batches:** reduces the impact of malformed or
    truncated model responses.
-   **Source-selection quality gate:** unevaluated sources are not
    treated as approved for evidence extraction.
-   **Verbatim quotation checks:** rejects model-generated text that is
    presented as a direct quote but does not match the retrieved source
    passage.
-   **Fail-closed verification:** failed verification remains unverified
    rather than being upgraded to supported.
-   **Topic-sized report generation:** isolates report-generation
    failures and reduces the risk of one oversized response truncating
    the entire report.
-   **Traceable fallback sections:** when a report-generation fallback
    is required, it uses mapped evidence and records that fallback in
    run metadata.
-   **Provider fallback:** Groq is tried first; OpenRouter can be used
    for supported provider failures when configured.
-   **Usage telemetry:** provider-reported token usage and estimates are
    recorded for visibility. The estimated usage is informational and
    does not impose a cumulative run-token budget.
-   **Audit bundles:** preserve intermediate outputs and validation
    results for later inspection.

------------------------------------------------------------------------

## Limitations

This project is an evidence-grounded research assistant, not an
autonomous fact-checking authority.

-   Search results are limited by the search provider, queries, result
    count, and source selection.
-   Source evaluation is model-assisted and may misjudge source
    relevance or quality.
-   Evidence verification checks whether a statement follows from a
    quoted passage; it does not prove that the original source is true,
    unbiased, or current.
-   Strict quotation matching can reject useful evidence when the model
    paraphrases instead of returning an exact passage.
-   Some topics may receive insufficient verified evidence. The report
    and validation output should disclose these gaps.
-   A claim supported by one source is not independently corroborated.
-   Different domains do not necessarily mean independent ownership or
    editorial processes.
-   Semantic grounding review is also model-assisted and should not
    replace human review, especially for high-stakes decisions.
-   The system does not guarantee exhaustive research or fully
    corroborated findings.

------------------------------------------------------------------------

## Project structure

``` text
.
├── main.py
├── requirements.txt
├── .env.example
├── OPTIMIZATION_NOTES.md
├── src/
│   ├── agent/
│   │   ├── claim_mapper.py
│   │   ├── evidence_extractor.py
│   │   ├── output_validator.py
│   │   ├── react_agent.py
│   │   └── source_evaluator.py
│   ├── llm/
│   │   └── model_router.py
│   ├── pipeline/
│   │   ├── common.py
│   │   ├── orchestrator.py
│   │   ├── reporting.py
│   │   └── research.py
│   └── tools/
│       └── web_search.py
└── tests/
    ├── test_batch2_validation.py
    ├── test_batch3_quality.py
    ├── test_claim_mapper.py
    ├── test_claim_synthesis.py
    ├── test_corroboration_warnings.py
    ├── test_evidence_extraction.py
    ├── test_evidence_extractor.py
    ├── test_evidence_verification.py
    ├── test_final_report_chunking.py
    ├── test_five_source_extraction.py
    ├── test_model_router.py
    ├── test_orchestrator_resilience.py
    ├── test_pipeline_resilience.py
    ├── test_pipeline_source_integration.py
    ├── test_react_agent.py
    ├── test_react_integration.py
    ├── test_real_source_claim_mapping.py
    ├── test_real_source_extraction.py
    ├── test_real_source_report.py
    ├── test_search.py
    ├── test_source_content_preservation.py
    ├── test_source_evaluator.py
    ├── test_source_selection_quality_gate.py
    └── test_tavily_content.py
```

------------------------------------------------------------------------

## Responsible use

-   Review the source material before relying on important findings.
-   Treat partial, unverified, and single-source claims with appropriate
    caution.
-   Do not use the output as the sole basis for medical, legal,
    financial, or other high-stakes decisions.
-   Keep API credentials private and rotate any key that is accidentally
    exposed.
-   Follow the terms of use of the search and LLM providers.

------------------------------------------------------------------------

## License

No license has been specified yet. Add a `LICENSE` file before
presenting this repository as open source. Until then, all rights are
reserved by default.
