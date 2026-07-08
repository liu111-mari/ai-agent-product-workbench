# AI Agent Product Workbench Design

Date: 2026-07-08

## Goal

Build a local, demo-ready AI Agent Product Workbench for big-company AI application, AI product, AI Agent, RAG, and evaluation roles. The project must show more than text generation: it should demonstrate a product-to-engineering workflow with requirement understanding, RAG retrieval, tool-like actions, task planning, risk analysis, test-case generation, PRD drafting, and evaluation.

## Positioning

The workbench simulates an internal AI tool used by product managers, engineering leads, and QA engineers. A user inputs scattered feedback, a requirement draft, or API notes. The system turns that input into structured requirement intelligence, retrieves similar historical material, generates execution artifacts, and records evaluation results.

This is intentionally not a generic customer-service RAG bot, a pure Dify/Coze demo, or a prompt collection. Those directions are too shallow for the target roles because they do not prove workflow design, engineering judgment, or evaluation discipline.

## Target Users

- Product manager: clarifies demand type, user role, scenario, pain point, success metric, PRD draft, and iteration notes.
- Engineering lead: reviews related interfaces, dependencies, implementation tasks, risks, and acceptance boundaries.
- QA engineer: checks generated test cases, boundary cases, and risk coverage.
- AI product or evaluation interviewer: inspects workflow traces, retrieval evidence, tool calls, scoring dimensions, and bad-case analysis.

## Core Scenario

Input examples include:

- User feedback from support tickets or community comments.
- Product requirement fragments.
- API or interface documentation.
- Historical PRD snippets, metric definitions, and postmortem notes.

The workbench should answer:

- What type of requirement is this?
- Who is the user, what is the scenario, and what pain point matters?
- Which previous requirements, interfaces, metrics, or postmortems are relevant?
- What product, engineering, and QA tasks should be created?
- What risks or ambiguous points need human review?
- What PRD draft, test cases, and weekly summary can be produced?
- How well did the Agent perform, and what failed?

## MVP Scope

### Requirement Intake

The first version supports text input and seeded examples. File upload can be added after the core workflow is stable. Accepted content types are user feedback, rough requirement descriptions, API notes, and internal documentation snippets.

The system stores each requirement with a title, source type, raw text, created time, and generated analysis result.

### Requirement Understanding

The system classifies the requirement into one of:

- New feature
- Experience optimization
- Bug fix
- Data or analytics request
- Operations campaign
- Risk, compliance, or permission issue

It extracts:

- User role
- Scenario
- Pain point
- Expected outcome
- Success metric
- Acceptance criteria
- Open questions

### RAG Knowledge Base

The MVP includes a small local knowledge base with seeded documents:

- Historical PRD snippets
- API documents
- Metric definitions
- Project postmortems
- Internal FAQ entries

The system retrieves related documents for the current requirement and shows enough evidence for the user to understand why each item was used.

### Agent Workflow

The workflow has four explicit stages:

1. Router: classify the input and choose the workflow path.
2. Retriever: find related historical requirements, APIs, metrics, and postmortems.
3. Planner: generate product tasks, engineering tasks, QA tasks, and risks.
4. Writer: generate PRD draft, test cases, and weekly summary.

The MVP can implement these stages as deterministic Python services with an LLM adapter. It does not need a heavy multi-agent framework. The important interview signal is that the workflow is observable, testable, and grounded in retrieved context.

### Tool Calls

The MVP models tools as Python functions, not external MCP servers. Each tool call is logged with tool name, input, output summary, status, and timestamp.

Initial tools:

- Search historical requirements
- Search API documents
- Search metric definitions
- Search postmortems
- Generate test cases
- Generate PRD draft
- Generate weekly summary

### Evaluation Back Office

The MVP includes a simple evaluation page and local dataset. It supports:

- Seed evaluation cases
- Scoring dimensions from 1 to 5
- Bad-case labels
- Notes for expected fixes
- Version labels for prompt or workflow comparisons

Scoring dimensions:

- Requirement understanding
- Retrieval relevance
- Task decomposition quality
- Risk identification
- Test-case completeness
- PRD usefulness

Bad-case labels:

- Retrieval miss
- Wrong requirement classification
- Hallucinated interface
- Missing boundary case
- Overly coarse task breakdown
- Weak success metric
- Unsupported assumption

### Output Artifacts

The workbench generates:

- Structured requirement card
- Similar requirement and reference list
- Risk checklist
- Product task list
- Engineering task list
- QA test cases
- PRD draft
- Weekly summary
- Evaluation report table

## Out of Scope for First Version

- Complex frontend beyond Streamlit.
- Real enterprise SSO, permissions, or deployment.
- True multi-agent orchestration framework.
- Real MCP server integration.
- Full codebase parsing.
- Model fine-tuning.
- Large-scale vector database operations.
- Fully automatic evaluation without human scoring.

These are not first-version priorities because they increase implementation cost without improving the strongest resume narrative: a complete AI workflow with RAG, tool traces, and evaluation.

## Architecture

The project should be organized as a small Python application with clean boundaries:

- `app/`: Streamlit entry points and UI pages.
- `src/workbench/core/`: domain models and workflow orchestration.
- `src/workbench/storage/`: SQLite repositories.
- `src/workbench/rag/`: document loading, chunking, embedding, and retrieval.
- `src/workbench/llm/`: provider interface, mock provider, and OpenAI-compatible provider.
- `src/workbench/tools/`: tool functions and tool-call logging.
- `src/workbench/evaluation/`: scoring models, bad-case labels, and report generation.
- `data/seed/`: seed requirements, documents, and evaluation cases.
- `tests/`: focused unit tests for core services.
- `docs/`: PRD, implementation plan, evaluation report, resume bullets, and interview script.

The architecture should allow local demo mode without paid API credentials. The mock LLM provider must return deterministic output so tests and screenshots remain stable.

## Data Model

The SQLite schema should include:

- `requirements`: raw input and structured analysis.
- `knowledge_documents`: seed and user-added documents.
- `document_chunks`: retrievable chunks and metadata.
- `workflow_runs`: one execution per requirement analysis.
- `tool_calls`: trace records for each tool function.
- `generated_artifacts`: PRD drafts, tasks, test cases, weekly summaries.
- `evaluation_cases`: test inputs with expected focus.
- `evaluation_scores`: human scores and bad-case labels.

Vector storage can start with an in-memory or local persistent Chroma collection. If dependency setup becomes too heavy, a TF-IDF fallback is acceptable for the first implementation, as long as the interface remains replaceable.

## LLM Strategy

Use a provider abstraction:

- `MockLLMProvider` for tests, offline demo, and stable outputs.
- `OpenAICompatibleProvider` for real model calls when `OPENAI_API_KEY` and `OPENAI_BASE_URL` are configured.

The system must not hard-code one vendor into business logic. This matters in interviews because it shows engineering judgment and avoids turning the project into a single API wrapper.

## Streamlit Experience

The first screen should be the usable workbench, not a landing page.

Pages:

- Workbench: input requirement, run workflow, inspect structured output.
- Knowledge Base: view seeded documents and retrieval results.
- Evaluation: score runs, label bad cases, compare versions.
- Reports: show generated PRD, tasks, test cases, weekly summary, and resume/interview notes.

The UI should be simple and dense. It should prioritize inspection, comparison, and repeated workflow runs rather than marketing visuals.

## Testing Strategy

The first implementation should use test-driven development for core behavior:

- Requirement classification returns the expected category for representative examples.
- Requirement extraction returns required fields.
- Retrieval returns relevant seeded documents.
- Tool calls are logged with success or failure status.
- Workflow run produces required artifacts.
- Evaluation scoring validates dimensions and bad-case labels.

Streamlit itself can receive lighter smoke checks, but the core workflow should be covered by unit tests.

## Resume and Interview Narrative

### AI Product Narrative

Designed an AI Agent workbench for product-to-engineering collaboration, covering demand intake, scenario extraction, PRD drafting, workflow design, evaluation dimensions, and bad-case analysis. The project demonstrates how to judge whether a business workflow is suitable for LLM automation instead of treating AI as a generic chat interface.

### AI Application Development Narrative

Built a Python and Streamlit AI Agent workflow with RAG retrieval, provider-agnostic LLM abstraction, tool-call tracing, SQLite persistence, generated PRD/task/test artifacts, and evaluation reporting. The project demonstrates practical RAG and Agent engineering rather than a no-code platform demo.

### AI Evaluation Narrative

Created an evaluation dataset and scoring workflow for requirement understanding, retrieval relevance, task decomposition, risk identification, test-case completeness, and PRD usefulness. Bad cases are labeled and used to compare prompt or workflow versions.

## Acceptance Criteria

The MVP is acceptable when:

- A user can run the Streamlit app locally.
- Seed data can be loaded into SQLite.
- A requirement input produces a structured card, related documents, task lists, risks, test cases, PRD draft, and weekly summary.
- Tool calls are persisted and visible.
- Evaluation cases can be scored with bad-case labels.
- Tests cover the core workflow and pass locally.
- README explains setup, architecture, demo flow, evaluation method, and resume usage.

## Risks and Mitigations

- Risk: The project becomes a text-generation toy.
  Mitigation: Make workflow traces, retrieval evidence, tool calls, and evaluation pages first-class outputs.

- Risk: The implementation overreaches into heavy Agent frameworks.
  Mitigation: Use explicit Python stages and clean interfaces before adding framework dependencies.

- Risk: RAG quality is hard to demonstrate with tiny data.
  Mitigation: Seed realistic historical PRD, API, metric, and postmortem documents with obvious but nontrivial overlaps.

- Risk: Real LLM calls make tests unstable.
  Mitigation: Use a deterministic mock provider in tests and demos.

- Risk: The UI looks shallow.
  Mitigation: Build a dense operational Streamlit app focused on workflow inspection and evaluation, not a decorative landing page.

## Implementation Sequence

1. Create project structure, packaging, README, and seed data.
2. Implement domain models and SQLite schema.
3. Implement deterministic LLM provider and requirement analysis.
4. Implement knowledge loading and retrieval.
5. Implement tool functions and tool-call logging.
6. Implement workflow orchestration and artifact generation.
7. Implement Streamlit pages.
8. Implement evaluation scoring and report view.
9. Add resume bullets, interview script, and demo instructions.

