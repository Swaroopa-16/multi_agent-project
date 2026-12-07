"""Separate FastAPI A2A Specialist Service (port 9999).

Exposes `/.well-known/agent.json` and `/tasks/send` to detect circular conflicts,
effective-date discrepancies, missing evidence, and exceptional policy cases.
"""

from __future__ import annotations

import os
import re
import uuid
from datetime import datetime, timezone
from typing import Any

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

load_dotenv()

A2A_HOST = os.getenv("A2A_HOST", "127.0.0.1")
A2A_PORT = int(os.getenv("A2A_PORT", "9999"))

EXCEPTIONAL_KEYWORDS: dict[str, str] = {
    "waiver": "Fee/fine waiver requests require designated Finance Officer or Chief Librarian approval.",
    "medical": "Medical exceptions require verified medical documentation and Dean/Medical Board review.",
    "condonation": "Attendance condonation requires Medical Board verification and Dean of Academics sign-off.",
    "installment": "Installment plans require Finance Officer approval and supporting hardship proof.",
    "lost": "Lost library items require replacement/25% processing fee or FIR for waiver approval.",
    "appeal": "Grade/policy appeals require formal submission within the stipulated window and committee review.",
    "fine": "Fine disputes, caps, or waivers require verification against the latest circular and staff approval.",
}

_NUMBER_PATTERN = re.compile(r"(?:INR\s*)?\d+(?:\.\d+)?%?", re.IGNORECASE)


class A2ATaskRequest(BaseModel):
    """Flexible request schema supporting both A2A TaskSend and direct JSON payloads."""

    id: str | None = None
    jsonrpc: str | None = None
    method: str | None = None
    params: dict[str, Any] | None = None
    message: dict[str, Any] | None = None
    enquiry: str | None = None
    domain: str | None = None
    chunks: list[dict[str, Any]] = Field(default_factory=list)


def _extract_numeric_tokens(text: str) -> set[str]:
    return {m.group(0).strip().lower() for m in _NUMBER_PATTERN.finditer(text)}


def _detect_exceptional_cases(enquiry: str) -> list[dict[str, str]]:
    found: list[dict[str, str]] = []
    lowered = enquiry.lower()
    for keyword, guidance in EXCEPTIONAL_KEYWORDS.items():
        # Match exact word or plural form (e.g. waivers, installments, appeals, fines)
        pattern = rf"\b{re.escape(keyword)}s?\b"
        if re.search(pattern, lowered):
            found.append({"keyword": keyword, "guidance": guidance})
    return found


def _detect_conflicts_and_dates(
    chunks: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compare retrieved chunks for circular conflicts and effective-date discrepancies."""
    conflicts: list[dict[str, Any]] = []
    date_discrepancies: list[dict[str, Any]] = []

    if len(chunks) < 2:
        return conflicts, date_discrepancies

    seen_pairs: set[tuple[str, str]] = set()

    for i in range(len(chunks)):
        for j in range(i + 1, len(chunks)):
            c1 = chunks[i]
            c2 = chunks[j]
            id1 = str(c1.get("id", f"c{i}"))
            id2 = str(c2.get("id", f"c{j}"))
            pair_key = tuple(sorted((id1, id2)))
            if pair_key in seen_pairs:
                continue

            domain1 = str(c1.get("domain", "")).lower()
            domain2 = str(c2.get("domain", "")).lower()
            if domain1 != domain2:
                continue

            topic1 = str(c1.get("topic", "general")).lower()
            topic2 = str(c2.get("topic", "general")).lower()
            src1 = str(c1.get("source", "Unknown"))
            src2 = str(c2.get("source", "Unknown"))
            date1 = str(c1.get("effective_date", ""))
            date2 = str(c2.get("effective_date", ""))

            # Skip identical source+date unless topics explicitly conflict
            if src1 == src2 and date1 == date2:
                continue

            same_topic = topic1 == topic2 and topic1 != "general"
            both_have_distinct_topics = (
                topic1 != "general" and topic2 != "general" and topic1 != topic2
            )
            if both_have_distinct_topics:
                continue

            supersession_hint = any(
                marker in f"{c1.get('text', '')} {c2.get('text', '')}".lower()
                for marker in ("supersedes", "revises", "revision", "changed from", "updated")
            )
            nums1 = _extract_numeric_tokens(str(c1.get("text", "")))
            nums2 = _extract_numeric_tokens(str(c2.get("text", "")))
            diff_numbers = nums1 != nums2 and bool(nums1) and bool(nums2)

            if (same_topic or (supersession_hint and diff_numbers)) and date1 != date2:
                seen_pairs.add(pair_key)
                # Order chronologically so older vs newer is unambiguous
                if date1 <= date2:
                    older, newer = c1, c2
                else:
                    older, newer = c2, c1

                older_cit = older.get(
                    "citation", f"[{older.get('source')}, {older.get('section_or_page')}]"
                )
                newer_cit = newer.get(
                    "citation", f"[{newer.get('source')}, {newer.get('section_or_page')}]"
                )
                summary = (
                    f"Conflicting {domain1} rules between {older.get('source')} "
                    f"(effective {older.get('effective_date')}) and {newer.get('source')} "
                    f"(effective {newer.get('effective_date')}). "
                    f"Newer circular modifies thresholds/terms from the older rule."
                )
                conflicts.append(
                    {
                        "conflict_id": f"CONF-{domain1.upper()}-{len(conflicts) + 1}",
                        "domain": domain1,
                        "topic": topic1,
                        "older_source": older.get("source"),
                        "older_effective_date": older.get("effective_date"),
                        "older_citation": older_cit,
                        "newer_source": newer.get("source"),
                        "newer_effective_date": newer.get("effective_date"),
                        "newer_citation": newer_cit,
                        "discrepancy_summary": summary,
                        "unresolved": True,
                    }
                )
                date_discrepancies.append(
                    {
                        "domain": domain1,
                        "older_date": older.get("effective_date"),
                        "newer_date": newer.get("effective_date"),
                        "older_citation": older_cit,
                        "newer_citation": newer_cit,
                        "note": (
                            f"{newer.get('source')} ({newer.get('effective_date')}) supersedes "
                            f"{older.get('source')} ({older.get('effective_date')}); verify "
                            "student cohort/semester applicability before finalizing."
                        ),
                    }
                )

    return conflicts, date_discrepancies


def _detect_missing_evidence(
    enquiry: str,
    domain: str,
    chunks: list[dict[str, Any]],
    exceptional_cases: list[dict[str, str]],
    conflicts: list[dict[str, Any]],
) -> list[str]:
    """Identify missing supporting documents or ambiguous facts in the enquiry."""
    missing: list[str] = []
    lowered = enquiry.lower()
    exception_keys = {item["keyword"] for item in exceptional_cases}

    if not chunks:
        missing.append(
            "No matching policy documents were found in the RAG store for this enquiry."
        )
        return missing

    top_score = max(float(c.get("score", 0.0)) for c in chunks)
    if top_score < 0.15:
        missing.append(
            f"Low retrieval confidence (top similarity {top_score:.2f}); authoritative policy match is uncertain."
        )

    if {"medical", "condonation"} & exception_keys:
        if not any(
            kw in lowered
            for kw in ("certificate", "hospital", "discharge", "doctor", "medical board", "attached")
        ):
            missing.append(
                "Supporting medical certificate, hospital discharge summary, or Medical Board verification (within 7 days) is not provided."
            )

    if "lost" in exception_keys:
        if not any(kw in lowered for kw in ("fir", "police", "incident report", "replace")):
            missing.append(
                "Missing police FIR / official incident report (for waiver) or confirmation of book replacement/payment."
            )

    if {"installment", "waiver"} & exception_keys and domain == "fees":
        if not any(
            kw in lowered
            for kw in ("income certificate", "hardship", "cgpa", "salary", "proof", "tehsildar")
        ):
            missing.append(
                "Missing verified family income certificate / financial hardship proof (and CGPA record for merit-cum-means)."
            )

    if "appeal" in exception_keys:
        if not any(kw in lowered for kw in ("course", "subject", "result date", "portal", "receipt")):
            missing.append(
                "Missing course code, result publication date, or scrutiny fee payment details to verify the 10-working-day appeal window."
            )

    if domain == "attendance" and conflicts:
        if not any(
            kw in lowered for kw in ("lab", "laboratory", "core", "elective", "theory-only")
        ):
            missing.append(
                "Course type (core/laboratory vs. theory-only elective) is unspecified; AC-2025-14 applies 80% vs. 75% thresholds differently."
            )

    return missing


def analyze_policy_context(
    enquiry: str,
    domain: str | None = None,
    chunks: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Core specialist analysis used by the A2A server (and local fallback if needed)."""
    resolved_domain = (domain or "general").lower().strip()
    retrieved_chunks = chunks or []

    exceptional_cases = _detect_exceptional_cases(enquiry)
    conflicts, effective_date_discrepancies = _detect_conflicts_and_dates(retrieved_chunks)
    missing_evidence = _detect_missing_evidence(
        enquiry=enquiry,
        domain=resolved_domain,
        chunks=retrieved_chunks,
        exceptional_cases=exceptional_cases,
        conflicts=conflicts,
    )

    escalation_reasons: list[str] = []
    if conflicts:
        escalation_reasons.append(
            f"Detected {len(conflicts)} conflicting policy circular(s) / handbook rule(s)."
        )
    if effective_date_discrepancies:
        escalation_reasons.append(
            "Effective-date discrepancy requires verification of applicable circular/cohort."
        )
    if exceptional_cases:
        matched = ", ".join(item["keyword"] for item in exceptional_cases)
        escalation_reasons.append(
            f"Exceptional policy case keyword(s) detected: {matched}."
        )
    if missing_evidence:
        escalation_reasons.append(
            f"Missing supporting evidence ({len(missing_evidence)} item(s))."
        )

    requires_staff_approval = bool(escalation_reasons)

    summary_parts: list[str] = []
    if conflicts:
        summary_parts.append(
            f"Found {len(conflicts)} circular conflict(s): "
            + "; ".join(c["discrepancy_summary"] for c in conflicts)
        )
    else:
        summary_parts.append("No direct circular conflicts detected among retrieved chunks.")

    if exceptional_cases:
        summary_parts.append(
            "Exceptional keywords triggered: "
            + ", ".join(item["keyword"] for item in exceptional_cases)
            + "."
        )
    if missing_evidence:
        summary_parts.append("Missing evidence: " + " | ".join(missing_evidence))

    return {
        "domain": resolved_domain,
        "conflicts": conflicts,
        "effective_date_discrepancies": effective_date_discrepancies,
        "exceptional_cases": exceptional_cases,
        "missing_evidence": missing_evidence,
        "requires_staff_approval": requires_staff_approval,
        "escalation_reasons": escalation_reasons,
        "specialist_summary": " ".join(summary_parts),
        "analyzed_at": datetime.now(timezone.utc).isoformat(),
    }


def _parse_a2a_payload(payload: A2ATaskRequest) -> tuple[str, str, str, list[dict[str, Any]]]:
    """Extract task_id, enquiry, domain, and chunks from A2A or direct payload."""
    body = payload.params if payload.params else payload.model_dump()
    task_id = str(body.get("id") or payload.id or uuid.uuid4())

    enquiry = body.get("enquiry") or payload.enquiry or ""
    domain = body.get("domain") or payload.domain or "general"
    chunks = body.get("chunks") or payload.chunks or []

    message = body.get("message") or payload.message
    if isinstance(message, dict):
        for part in message.get("parts", []):
            if not isinstance(part, dict):
                continue
            part_type = part.get("type") or part.get("kind")
            if part_type == "text" and not enquiry:
                enquiry = str(part.get("text", ""))
            elif part_type == "data" and isinstance(part.get("data"), dict):
                data = part["data"]
                enquiry = enquiry or str(data.get("enquiry", ""))
                domain = str(data.get("domain", domain))
                if not chunks and isinstance(data.get("chunks"), list):
                    chunks = data["chunks"]

    if not enquiry.strip():
        raise HTTPException(
            status_code=422,
            detail="Missing 'enquiry' text in A2A message parts or request body.",
        )

    return task_id, enquiry, str(domain), list(chunks)


app = FastAPI(
    title="College Policy A2A Specialist Server",
    description="A2A-compatible specialist service for circular conflict, effective-date, and exception analysis.",
    version="1.0.0",
)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "a2a-policy-specialist",
        "host": A2A_HOST,
        "port": A2A_PORT,
    }


@app.get("/.well-known/agent.json")
def agent_card() -> dict[str, Any]:
    """Standard A2A Agent Card metadata endpoint."""
    base_url = (
        os.getenv("A2A_SPECIALIST_URL")
        or os.getenv("A2A_SERVER_URL")
        or f"http://{A2A_HOST}:{A2A_PORT}"
    )
    return {
        "name": "College Policy Conflict & Exception Specialist",
        "description": (
            "Audits college policy chunks for circular conflicts, effective-date discrepancies, "
            "missing student evidence, and exceptional approval triggers."
        ),
        "url": base_url,
        "version": "1.0.0",
        "capabilities": {
            "streaming": False,
            "pushNotifications": False,
            "stateTransitionHistory": False,
        },
        "defaultInputModes": ["text", "data"],
        "defaultOutputModes": ["text", "data"],
        "skills": [
            {
                "id": "circular-conflict-detection",
                "name": "Circular Conflict & Effective-Date Detection",
                "description": "Identifies conflicting handbook rules vs. newer circulars and date discrepancies.",
                "tags": ["policy", "conflicts", "effective-date"],
            },
            {
                "id": "exception-and-evidence-triage",
                "name": "Exceptional Case & Missing Evidence Triage",
                "description": "Flags waiver, medical, condonation, installment, lost, appeal, and fine cases.",
                "tags": ["waiver", "medical", "condonation", "installment", "lost", "appeal", "fine"],
            },
        ],
    }


@app.post("/tasks/send")
def tasks_send(payload: A2ATaskRequest) -> dict[str, Any]:
    """Execute A2A specialist analysis task and return structured A2A task artifact."""
    task_id, enquiry, domain, chunks = _parse_a2a_payload(payload)
    analysis = analyze_policy_context(enquiry=enquiry, domain=domain, chunks=chunks)

    return {
        "id": task_id,
        "status": {
            "state": "completed",
            "timestamp": analysis["analyzed_at"],
        },
        "artifacts": [
            {
                "name": "policy_specialist_analysis",
                "parts": [
                    {"type": "text", "text": analysis["specialist_summary"]},
                    {"type": "data", "data": analysis},
                ],
            }
        ],
        "result": analysis,
    }


if __name__ == "__main__":
    uvicorn.run(app, host=A2A_HOST, port=A2A_PORT)
