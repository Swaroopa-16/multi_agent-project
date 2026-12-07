"""LangGraph + CrewAI orchestration workflow for the College Policy Assistant."""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import concurrent.futures
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypedDict

import httpx
from crewai import Agent, Crew, LLM, Process, Task
from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph

from a2a_specialist_server import analyze_policy_context
from rag_store import CollegeRAGStore, VALID_DOMAINS

load_dotenv()

DOMAIN_KEYWORDS: dict[str, tuple[str, ...]] = {
    "attendance": (
        "attendance",
        "absent",
        "absence",
        "condonation",
        "duty leave",
        "medical leave",
        "75%",
        "80%",
        "classes",
    ),
    "examinations": (
        "exam",
        "examination",
        "re-evaluation",
        "reevaluation",
        "grade",
        "marks",
        "supplementary",
        "make-up",
        "makeup",
        "scrutiny",
        "appeal",
        "result",
    ),
    "fees": (
        "fee",
        "fees",
        "tuition",
        "installment",
        "scholarship",
        "waiver",
        "late fee",
        "late fine",
        "payment",
        "due date",
        "income",
    ),
    "library": (
        "library",
        "book",
        "books",
        "borrow",
        "overdue",
        "lost book",
        "librarian",
        "cataloguing",
    ),
}


class PolicyState(TypedDict, total=False):
    """State passed across LangGraph nodes."""

    enquiry_id: str
    tracking_token: str
    enquiry: str
    student_id: str | None
    requested_domain: str | None
    domain: str
    retrieved_chunks: list[dict[str, Any]]
    citations: list[dict[str, str]]
    conflicts: list[dict[str, Any]]
    effective_date_discrepancies: list[dict[str, Any]]
    exceptional_cases: list[dict[str, str]]
    missing_evidence: list[str]
    escalation_reasons: list[str]
    requires_staff_approval: bool
    a2a_status: str
    a2a_summary: str
    crew_execution_mode: str
    draft_answer: str
    final_answer: str
    routing_status: str
    routing_trace: list[str]
    timestamp: str


def _classify_domain(enquiry: str, requested_domain: str | None = None) -> str:
    if requested_domain and requested_domain.lower().strip() in VALID_DOMAINS:
        return requested_domain.lower().strip()

    lowered = enquiry.lower()
    scores: dict[str, int] = {d: 0 for d in VALID_DOMAINS}
    for domain, keywords in DOMAIN_KEYWORDS.items():
        for kw in keywords:
            if kw in lowered:
                scores[domain] += 1

    best_domain, best_score = max(scores.items(), key=lambda item: item[1])
    return best_domain if best_score > 0 else "general"


def _resolve_container_loopback(url: str) -> str:
    """Map localhost/127.0.0.1 Ollama URLs to host.docker.internal inside Docker."""
    if Path("/.dockerenv").exists():
        return re.sub(
            r"^(https?://)(?:localhost|127\.0\.0\.1)(?=[:/]|$)",
            r"\1host.docker.internal",
            url,
            flags=re.IGNORECASE,
        )
    return url


def _build_llm() -> LLM | None:
    """Construct a CrewAI LLM for either an API provider or local Ollama."""
    load_dotenv(override=True)
    provider = os.getenv("LLM_PROVIDER", "openai").strip().lower()
    timeout_seconds = float(os.getenv("LLM_TIMEOUT_SECONDS", "15"))

    if provider == "ollama":
        model_name = os.getenv("OLLAMA_MODEL", "llama3.1").strip()
        if not model_name.startswith("ollama/"):
            model_name = f"ollama/{model_name}"
        base_url = _resolve_container_loopback(
            os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip()
        )
        return LLM(
            model=model_name,
            base_url=base_url,
            temperature=0.2,
            timeout=timeout_seconds,
            max_retries=0,
        )

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key or api_key == "your-openai-api-key-here":
        return None

    model_name = os.getenv("OPENAI_MODEL_NAME", "gpt-4o-mini").strip()
    api_base_raw = os.getenv("OPENAI_API_BASE", "").strip()
    api_base = _resolve_container_loopback(api_base_raw) if api_base_raw else None

    kwargs: dict[str, Any] = {
        "model": model_name,
        "api_key": api_key,
        "temperature": 0.2,
        "timeout": timeout_seconds,
        "max_retries": 0,
    }
    if api_base:
        kwargs["base_url"] = api_base
        kwargs["custom_openai"] = True
    return LLM(**kwargs)


def classify_and_retrieve_node(state: PolicyState) -> dict[str, Any]:
    """Classify enquiry domain and retrieve top policy chunks from ChromaDB."""
    enquiry = state["enquiry"]
    domain = _classify_domain(enquiry, state.get("requested_domain"))
    store = CollegeRAGStore()

    chunks = store.query(
        query_text=enquiry,
        domain=domain if domain in VALID_DOMAINS else None,
        top_k=4,
    )

    # Supplement with cross-domain chunks if domain-filtered search yields too few results
    if len(chunks) < 2 and store.count() > 0:
        fallback_chunks = store.query(query_text=enquiry, domain=None, top_k=4)
        seen_ids = {c["id"] for c in chunks}
        for fc in fallback_chunks:
            if fc["id"] not in seen_ids:
                chunks.append(fc)
                seen_ids.add(fc["id"])

    citations = [
        {
            "source": c["source"],
            "section_or_page": c["section_or_page"],
            "domain": c["domain"],
            "effective_date": c["effective_date"],
            "citation": c["citation"],
        }
        for c in chunks
    ]

    trace = list(state.get("routing_trace", []))
    trace.append(f"classify_and_retrieve: domain={domain}, chunks={len(chunks)}")

    return {
        "domain": domain,
        "retrieved_chunks": chunks,
        "citations": citations,
        "routing_trace": trace,
    }


def consult_a2a_specialist_node(state: PolicyState) -> dict[str, Any]:
    """Consult the external A2A specialist service (with local fallback)."""
    a2a_url = (
        os.getenv("A2A_SPECIALIST_URL")
        or os.getenv("A2A_SERVER_URL")
        or "http://127.0.0.1:9999"
    ).rstrip("/")
    enquiry_id = state.get("enquiry_id", str(uuid.uuid4()))
    enquiry = state["enquiry"]
    domain = state.get("domain", "general")
    chunks = state.get("retrieved_chunks", [])

    payload = {
        "id": enquiry_id,
        "message": {
            "role": "user",
            "parts": [
                {"type": "text", "text": enquiry},
                {
                    "type": "data",
                    "data": {
                        "enquiry": enquiry,
                        "domain": domain,
                        "chunks": chunks,
                    },
                },
            ],
        },
    }

    a2a_status = "a2a_server_ok"
    analysis: dict[str, Any]
    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.post(f"{a2a_url}/tasks/send", json=payload)
            resp.raise_for_status()
            body = resp.json()
            analysis = body.get("result") or {}
            if not analysis and body.get("artifacts"):
                for part in body["artifacts"][0].get("parts", []):
                    if part.get("type") == "data" and isinstance(part.get("data"), dict):
                        analysis = part["data"]
                        break
            if not analysis:
                raise ValueError("Empty analysis returned by A2A specialist server.")
    except Exception as exc:
        a2a_status = f"local_fallback ({exc.__class__.__name__})"
        analysis = analyze_policy_context(enquiry=enquiry, domain=domain, chunks=chunks)

    trace = list(state.get("routing_trace", []))
    trace.append(
        "consult_a2a_specialist: "
        f"status={a2a_status}, conflicts={len(analysis.get('conflicts', []))}, "
        f"exceptions={len(analysis.get('exceptional_cases', []))}, "
        f"missing_evidence={len(analysis.get('missing_evidence', []))}"
    )

    return {
        "a2a_status": a2a_status,
        "a2a_summary": analysis.get("specialist_summary", ""),
        "conflicts": analysis.get("conflicts", []),
        "effective_date_discrepancies": analysis.get("effective_date_discrepancies", []),
        "exceptional_cases": analysis.get("exceptional_cases", []),
        "missing_evidence": analysis.get("missing_evidence", []),
        "escalation_reasons": analysis.get("escalation_reasons", []),
        "requires_staff_approval": bool(analysis.get("requires_staff_approval", False)),
        "routing_trace": trace,
    }


def _format_chunks_for_prompt(chunks: list[dict[str, Any]]) -> str:
    if not chunks:
        return "NO POLICY CHUNKS RETRIEVED."
    lines = []
    for idx, c in enumerate(chunks, start=1):
        lines.append(
            f"{idx}. Citation: {c['citation']} | Domain: {c['domain']} | "
            f"Effective Date: {c['effective_date']} | Score: {c.get('score', 0)}\n"
            f"   Text: {c['text']}"
        )
    return "\n".join(lines)


def _build_deterministic_draft(state: PolicyState) -> str:
    """Create a grounded response when no LLM API key or Ollama instance is reachable."""
    enquiry = state["enquiry"]
    domain = state.get("domain", "general")
    chunks = state.get("retrieved_chunks", [])
    conflicts = state.get("conflicts", [])
    exceptions = state.get("exceptional_cases", [])
    missing = state.get("missing_evidence", [])

    parts: list[str] = [
        f"Policy Guidance Summary (Domain: {domain.title()})",
        f"Enquiry: {enquiry}",
        "",
    ]

    if chunks:
        parts.append("Applicable Policy Rules:")
        for c in chunks[:3]:
            parts.append(
                f"- {c['text']} {c['citation']} (Effective: {c['effective_date']})"
            )
    else:
        parts.append(
            "No matching policy rules were found in the indexed college policy store."
        )

    if conflicts:
        parts.append("")
        parts.append("Conflicting Circulars & Effective-Date Notice:")
        for conf in conflicts:
            parts.append(
                f"- Conflict ({conf['conflict_id']}): {conf['older_citation']} "
                f"(effective {conf['older_effective_date']}) vs. {conf['newer_citation']} "
                f"(effective {conf['newer_effective_date']}). {conf['discrepancy_summary']}"
            )

    if exceptions:
        parts.append("")
        parts.append("Exceptional Case Handling:")
        for exc in exceptions:
            parts.append(f"- [{exc['keyword'].upper()}] {exc['guidance']}")

    if missing:
        parts.append("")
        parts.append("Missing Evidence / Information Needed:")
        for item in missing:
            parts.append(f"- {item}")

    return "\n".join(parts)


def run_policy_crew_node(state: PolicyState) -> dict[str, Any]:
    """Run the 3-agent CrewAI crew (or deterministic fallback if LLM unavailable)."""
    llm = _build_llm()
    trace = list(state.get("routing_trace", []))

    if llm is None:
        draft = _build_deterministic_draft(state)
        trace.append("run_policy_crew: deterministic_fallback (no LLM credentials/endpoint)")
        return {
            "crew_execution_mode": "deterministic_fallback",
            "draft_answer": draft,
            "routing_trace": trace,
        }

    chunks_context = _format_chunks_for_prompt(state.get("retrieved_chunks", []))
    conflicts_context = state.get("conflicts", [])
    date_context = state.get("effective_date_discrepancies", [])
    exceptions_context = state.get("exceptional_cases", [])
    missing_context = state.get("missing_evidence", [])

    enquiry_agent = Agent(
        role="Enquiry Agent",
        goal="Analyze the student's enquiry, identify the policy domain, intent, and missing factual details.",
        backstory=(
            "You are the front-desk academic student enquiry analyst for a university. "
            "You break down student questions clearly and spot missing details."
        ),
        llm=llm,
        verbose=False,
        allow_delegation=False,
    )

    specialist_agent = Agent(
        role="Policy Specialist Agent",
        goal=(
            "Evaluate retrieved college policy chunks, cite every rule strictly as "
            "[Source, Section/Page], and highlight circular conflicts or effective-date changes."
        ),
        backstory=(
            "You are the university registrar's policy specialist. You never fabricate rules "
            "and always cite exact [Source, Section/Page] tags and effective dates."
        ),
        llm=llm,
        verbose=False,
        allow_delegation=False,
    )

    reviewer_agent = Agent(
        role="Response Reviewer Agent",
        goal=(
            "Audit the drafted policy response for accurate [Source, Section/Page] citations, "
            "explicit conflict warnings, missing evidence flags, and staff approval escalation."
        ),
        backstory=(
            "You are the senior compliance reviewer ensuring student-facing policy answers "
            "are clear, empathetic, strictly grounded in citations, and properly escalated."
        ),
        llm=llm,
        verbose=False,
        allow_delegation=False,
    )

    task_intake = Task(
        description=(
            f"Analyze this student enquiry:\n\"{state['enquiry']}\"\n\n"
            f"Classified Domain: {state.get('domain', 'general')}\n"
            f"Detected Exceptional Keywords: {exceptions_context}\n"
            f"Detected Missing Evidence: {missing_context}\n\n"
            "Summarize the student's core question, any exceptional circumstances, "
            "and any missing facts or documents."
        ),
        expected_output="Structured intake summary listing question intent, exceptions, and missing details.",
        agent=enquiry_agent,
    )

    task_policy = Task(
        description=(
            f"Using ONLY the retrieved policy chunks and A2A specialist findings below, draft "
            f"a thorough policy answer to: \"{state['enquiry']}\"\n\n"
            f"Retrieved Policy Chunks:\n{chunks_context}\n\n"
            f"A2A Specialist Conflict Findings:\n{conflicts_context}\n\n"
            f"Effective-Date Discrepancies:\n{date_context}\n\n"
            "Requirements:\n"
            "1. Cite every policy rule inline using the exact [Source, Section/Page] format.\n"
            "2. Explicitly explain any conflict between an older handbook rule and a newer circular.\n"
            "3. Do not invent policy numbers or rules outside the retrieved chunks."
        ),
        expected_output="Grounded policy draft with inline [Source, Section/Page] citations and conflict notes.",
        agent=specialist_agent,
        context=[task_intake],
    )

    task_review = Task(
        description=(
            "Review and produce the final student-facing response based on the intake summary "
            "and policy draft.\n"
            f"Missing Evidence: {missing_context}\n"
            f"Requires Staff Approval: {state.get('requires_staff_approval', False)}\n"
            f"Escalation Reasons: {state.get('escalation_reasons', [])}\n\n"
            "Checklist:\n"
            "- Ensure every factual policy statement carries an exact [Source, Section/Page] citation.\n"
            "- If conflicting circulars exist, keep a clear warning noting both effective dates.\n"
            "- If evidence is missing or staff approval is required, state what documents or approvals are needed.\n"
            "- Keep the tone professional, concise, and actionable."
        ),
        expected_output="Final reviewed policy response ready for the student or staff approval queue.",
        agent=reviewer_agent,
        context=[task_intake, task_policy],
    )

    crew = Crew(
        agents=[enquiry_agent, specialist_agent, reviewer_agent],
        tasks=[task_intake, task_policy, task_review],
        process=Process.sequential,
        verbose=False,
    )

    crew_timeout = float(os.getenv("CREW_TIMEOUT_SECONDS", "25"))
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = executor.submit(crew.kickoff)
    try:
        result = future.result(timeout=crew_timeout)
        draft = str(result).strip()
        if not draft:
            raise ValueError("CrewAI returned an empty response.")
        mode = "crewai"
        trace.append("run_policy_crew: crewai_completed")
    except concurrent.futures.TimeoutError:
        future.cancel()
        draft = _build_deterministic_draft(state)
        mode = "deterministic_fallback (TimeoutError)"
        trace.append(f"run_policy_crew: fallback due to TimeoutError (>{crew_timeout}s)")
    except Exception as exc:
        draft = _build_deterministic_draft(state)
        mode = f"deterministic_fallback ({exc.__class__.__name__})"
        trace.append(f"run_policy_crew: fallback due to {exc.__class__.__name__}: {exc}")
    finally:
        executor.shutdown(wait=False, cancel_futures=True)

    return {
        "crew_execution_mode": mode,
        "draft_answer": draft,
        "routing_trace": trace,
    }


def finalize_and_validate_node(state: PolicyState) -> dict[str, Any]:
    """Enforce [Source, Section/Page] citations, conflict flags, and staff approval rules."""
    draft = state.get("draft_answer", "").strip()
    chunks = state.get("retrieved_chunks", [])
    conflicts = list(state.get("conflicts", []))
    date_discrepancies = list(state.get("effective_date_discrepancies", []))
    exceptional_cases = list(state.get("exceptional_cases", []))
    missing_evidence = list(state.get("missing_evidence", []))
    escalation_reasons = list(state.get("escalation_reasons", []))

    # Enforce [Source, Section/Page] citations from retrieved chunks
    expected_citations = [c["citation"] for c in chunks]
    missing_citations = [cit for cit in expected_citations if cit not in draft]

    # Also verify at least one [Source, Section/Page] pattern is present when chunks exist
    has_bracket_citation = bool(re.search(r"\[[^\[\]]+,\s*[^\[\]]+\]", draft))

    sections: list[str] = [draft] if draft else []

    if chunks and (not has_bracket_citation or missing_citations):
        cit_lines = "\n".join(
            f"- {c['citation']} (Domain: {c['domain']}, Effective: {c['effective_date']})"
            for c in chunks
        )
        sections.append(f"\nVerified Policy Citations:\n{cit_lines}")

    if conflicts and "conflict" not in draft.lower():
        conf_lines = "\n".join(
            f"- {c['conflict_id']}: {c['older_citation']} ({c['older_effective_date']}) "
            f"vs. {c['newer_citation']} ({c['newer_effective_date']})"
            for c in conflicts
        )
        sections.append(f"\nConflicting Circulars Flagged:\n{conf_lines}")

    if not chunks and "No matching policy" not in draft:
        missing_evidence.append(
            "No authoritative policy chunks retrieved; manual staff verification required."
        )

    # Recompute escalation reasons deterministically so nothing can slip past
    if conflicts and not any("conflict" in r.lower() for r in escalation_reasons):
        escalation_reasons.append(
            f"Unresolved circular conflict(s) detected ({len(conflicts)})."
        )
    if missing_evidence and not any("missing" in r.lower() for r in escalation_reasons):
        escalation_reasons.append(
            f"Missing evidence detected ({len(missing_evidence)} item(s))."
        )
    if exceptional_cases and not any("exceptional" in r.lower() for r in escalation_reasons):
        escalation_reasons.append(
            "Exceptional case keyword(s): "
            + ", ".join(item["keyword"] for item in exceptional_cases)
        )

    requires_staff_approval = bool(
        missing_evidence
        or conflicts
        or date_discrepancies
        or exceptional_cases
        or not chunks
    )

    if requires_staff_approval:
        routing_status = "escalated_for_staff_approval"
        if "staff approval" not in "\n".join(sections).lower():
            reasons_text = "; ".join(escalation_reasons)
            sections.append(
                f"\nStaff Approval Required: Yes\nReasons: {reasons_text}"
            )
    else:
        routing_status = "auto_resolved"

    final_answer = "\n".join(sections).strip()
    trace = list(state.get("routing_trace", []))
    trace.append(
        f"finalize_and_validate: routing_status={routing_status}, "
        f"requires_staff_approval={requires_staff_approval}"
    )

    return {
        "missing_evidence": missing_evidence,
        "escalation_reasons": escalation_reasons,
        "requires_staff_approval": requires_staff_approval,
        "final_answer": final_answer,
        "routing_status": routing_status,
        "routing_trace": trace,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def build_policy_graph():
    """Compile and return the LangGraph state machine."""
    graph = StateGraph(PolicyState)
    graph.add_node("classify_and_retrieve", classify_and_retrieve_node)
    graph.add_node("consult_a2a_specialist", consult_a2a_specialist_node)
    graph.add_node("run_policy_crew", run_policy_crew_node)
    graph.add_node("finalize_and_validate", finalize_and_validate_node)

    graph.add_edge(START, "classify_and_retrieve")
    graph.add_edge("classify_and_retrieve", "consult_a2a_specialist")
    graph.add_edge("consult_a2a_specialist", "run_policy_crew")
    graph.add_edge("run_policy_crew", "finalize_and_validate")
    graph.add_edge("finalize_and_validate", END)

    return graph.compile()


POLICY_GRAPH = build_policy_graph()


def run_policy_enquiry(
    enquiry: str,
    student_id: str | None = None,
    requested_domain: str | None = None,
) -> PolicyState:
    """Execute an end-to-end policy enquiry through the compiled LangGraph workflow."""
    enquiry_id = uuid.uuid4().hex[:8].upper()
    initial_state: PolicyState = {
        "enquiry_id": enquiry_id,
        "tracking_token": f"ENQ-{enquiry_id}",
        "enquiry": enquiry.strip(),
        "student_id": student_id,
        "requested_domain": requested_domain,
        "routing_trace": [],
    }
    return POLICY_GRAPH.invoke(initial_state)
