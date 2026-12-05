"""FastAPI service (port 8000) exposing the College Policy Assistant API."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel, Field

from rag_store import CollegeRAGStore
from workflow import run_policy_enquiry

load_dotenv()

API_HOST = os.getenv("API_HOST", "127.0.0.1")
API_PORT = int(os.getenv("API_PORT", "8000"))
A2A_SERVER_URL = os.getenv("A2A_SERVER_URL", "http://127.0.0.1:9999").rstrip("/")


class EnquiryRequest(BaseModel):
    enquiry: str = Field(..., min_length=3, description="Student policy enquiry text.")
    student_id: str | None = Field(default=None, description="Optional student identifier.")
    domain: str | None = Field(
        default=None,
        description="Optional domain hint: attendance, examinations, fees, or library.",
    )
    student_email: str | None = Field(
        default=None, description="Optional student/test-inbox email address."
    )


class EnquiryResponse(BaseModel):
    enquiry_id: str
    tracking_token: str
    enquiry: str
    domain: str
    routing_status: str
    routing_trace: list[str]
    a2a_status: str
    crew_execution_mode: str
    answer: str
    citations: list[dict[str, str]]
    conflicts: list[dict[str, Any]]
    effective_date_discrepancies: list[dict[str, Any]]
    exceptional_cases: list[dict[str, str]]
    missing_evidence: list[str]
    requires_staff_approval: bool
    escalation_reasons: list[str]
    timestamp: str


app = FastAPI(
    title="College Policy Assistant API",
    description="LangGraph + CrewAI + ChromaDB + A2A College Policy Assistant.",
    version="1.0.0",
)


@app.get("/health")
def health() -> dict[str, Any]:
    """Check API health, ChromaDB vector count, and A2A specialist reachability."""
    store = CollegeRAGStore()
    chunk_count = store.count()

    a2a_reachable = False
    try:
        with httpx.Client(timeout=2.5) as client:
            resp = client.get(f"{A2A_SERVER_URL}/health")
            a2a_reachable = resp.status_code == 200
    except Exception:
        a2a_reachable = False

    return {
        "status": "ok",
        "service": "college-policy-assistant-api",
        "rag_chunks": chunk_count,
        "a2a_server_url": A2A_SERVER_URL,
        "a2a_reachable": a2a_reachable,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.post("/run-enquiry", response_model=EnquiryResponse)
def run_enquiry(request: EnquiryRequest) -> EnquiryResponse:
    """Run a student policy enquiry through RAG, A2A specialist, and CrewAI."""
    domain_hint = None
    if request.domain and request.domain.lower().strip() not in ("", "auto", "general"):
        domain_hint = request.domain.lower().strip()

    state = run_policy_enquiry(
        enquiry=request.enquiry,
        student_id=request.student_id,
        requested_domain=domain_hint,
    )

    return EnquiryResponse(
        enquiry_id=state["enquiry_id"],
        tracking_token=state["tracking_token"],
        enquiry=state["enquiry"],
        domain=state.get("domain", "general"),
        routing_status=state.get("routing_status", "unknown"),
        routing_trace=state.get("routing_trace", []),
        a2a_status=state.get("a2a_status", "unknown"),
        crew_execution_mode=state.get("crew_execution_mode", "unknown"),
        answer=state.get("final_answer", ""),
        citations=state.get("citations", []),
        conflicts=state.get("conflicts", []),
        effective_date_discrepancies=state.get("effective_date_discrepancies", []),
        exceptional_cases=state.get("exceptional_cases", []),
        missing_evidence=state.get("missing_evidence", []),
        requires_staff_approval=bool(state.get("requires_staff_approval", False)),
        escalation_reasons=state.get("escalation_reasons", []),
        timestamp=state.get("timestamp", datetime.now(timezone.utc).isoformat()),
    )


@app.post("/audit-log")
def log_outcome(payload: dict[str, Any]) -> dict[str, Any]:
    """Optional local audit-log sink for n8n outcome logging."""
    log_path = Path(os.getenv("AUDIT_LOG_PATH", "./outcome_audit_log.jsonl"))
    entry = {
        "logged_at": datetime.now(timezone.utc).isoformat(),
        **payload,
    }
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return {"status": "logged", "path": str(log_path.resolve())}


if __name__ == "__main__":
    uvicorn.run(app, host=API_HOST, port=API_PORT)
