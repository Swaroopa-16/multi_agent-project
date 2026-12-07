"""Gradio UI to test College Policy Assistant enquiries and inspect routing, citations, and conflicts."""

from __future__ import annotations

import json
import os
from typing import Any

import gradio as gr
import httpx
from dotenv import load_dotenv

from api_server import forward_to_n8n
from workflow import run_policy_enquiry

load_dotenv()

API_SERVER_URL = os.getenv("API_SERVER_URL", "http://127.0.0.1:8000").rstrip("/")
GRADIO_HOST = os.getenv("GRADIO_HOST", "0.0.0.0")
GRADIO_PORT = int(os.getenv("GRADIO_PORT", "7860"))
DEFAULT_STUDENT_EMAIL = os.getenv("TEST_INBOX_EMAIL", "student.test@college.edu")

SAMPLE_ENQUIRIES = [
    [
        "How many books can an undergraduate borrow from the library and what is the daily overdue fine?",
        "library",
        "STU-2025-101",
    ],
    [
        "What is the minimum attendance percentage required to sit for end-semester exams?",
        "attendance",
        "STU-2025-204",
    ],
    [
        "I had 68% attendance due to dengue fever and need medical condonation. Can I take the exam?",
        "attendance",
        "STU-2025-312",
    ],
    [
        "I lost a library book and want a fine waiver, or can I pay my semester fees in installments?",
        "auto",
        "STU-2025-450",
    ],
]


def _run_direct_workflow(
    enquiry: str,
    domain_hint: str | None,
    student_id: str,
    resolved_email: str,
    send_to_n8n: bool,
) -> dict[str, Any]:
    """Run the local LangGraph/CrewAI workflow directly and optionally forward to n8n."""
    state = run_policy_enquiry(
        enquiry=enquiry.strip(),
        student_id=student_id.strip() or None,
        requested_domain=domain_hint,
    )
    result: dict[str, Any] = {
        "enquiry_id": state.get("enquiry_id"),
        "tracking_token": state.get("tracking_token"),
        "enquiry": state.get("enquiry"),
        "student_id": student_id.strip() or None,
        "student_email": resolved_email,
        "staff_reviewer_email": os.getenv("STAFF_REVIEWER_EMAIL", "dean.office@college.edu"),
        "domain": state.get("domain"),
        "routing_status": state.get("routing_status"),
        "routing_trace": list(state.get("routing_trace", [])),
        "a2a_status": state.get("a2a_status"),
        "crew_execution_mode": state.get("crew_execution_mode"),
        "answer": state.get("final_answer", ""),
        "citations": state.get("citations", []),
        "conflicts": state.get("conflicts", []),
        "effective_date_discrepancies": state.get("effective_date_discrepancies", []),
        "exceptional_cases": state.get("exceptional_cases", []),
        "missing_evidence": state.get("missing_evidence", []),
        "requires_staff_approval": state.get("requires_staff_approval", False),
        "escalation_reasons": state.get("escalation_reasons", []),
        "timestamp": state.get("timestamp"),
    }
    if send_to_n8n:
        n8n_status, n8n_url = forward_to_n8n(result)
        result["n8n_status"] = n8n_status
        result["n8n_webhook_url"] = n8n_url
        result["routing_trace"].append(f"n8n_forward: {n8n_status}")
    else:
        result["n8n_status"] = "not_requested"
        result["n8n_webhook_url"] = os.getenv("N8N_WEBHOOK_URL", "").strip() or None
    return result


def _execute_enquiry(
    enquiry: str,
    domain: str,
    student_id: str,
    student_email: str,
    use_api_server: bool,
    send_to_n8n: bool,
) -> tuple[str, str, str, str, str, str]:
    if not enquiry or not enquiry.strip():
        return (
            "Please enter a policy enquiry.",
            "No enquiry submitted.",
            "[]",
            "[]",
            "[]",
            "No escalation check run.",
        )

    domain_hint = None if domain in ("auto", "", None) else domain
    resolved_email = (student_email or "").strip() or DEFAULT_STUDENT_EMAIL
    result: dict[str, Any]
    source_note = "Direct Workflow"

    if use_api_server:
        try:
            with httpx.Client(timeout=120.0) as client:
                resp = client.post(
                    f"{API_SERVER_URL}/run-enquiry",
                    json={
                        "enquiry": enquiry.strip(),
                        "student_id": student_id.strip() or None,
                        "domain": domain_hint,
                        "student_email": resolved_email,
                        "send_to_n8n": send_to_n8n,
                    },
                )
                resp.raise_for_status()
                result = resp.json()
                source_note = f"FastAPI ({API_SERVER_URL})"
        except httpx.ConnectError as exc:
            result = _run_direct_workflow(
                enquiry=enquiry,
                domain_hint=domain_hint,
                student_id=student_id,
                resolved_email=resolved_email,
                send_to_n8n=send_to_n8n,
            )
            source_note = f"Direct Workflow Fallback (API unreachable: {exc.__class__.__name__})"
        except Exception as exc:
            return (
                f"API request failed ({exc.__class__.__name__}): {exc}",
                f"- **Execution Source:** `FastAPI ({API_SERVER_URL})`\n- **Error:** `{exc}`",
                "[]",
                "{}",
                "[]",
                "Check FastAPI server logs or uncheck 'Route via FastAPI server'.",
            )
    else:
        result = _run_direct_workflow(
            enquiry=enquiry,
            domain_hint=domain_hint,
            student_id=student_id,
            resolved_email=resolved_email,
            send_to_n8n=send_to_n8n,
        )

    routing_md = "\n".join(
        [
            f"- **Execution Source:** `{source_note}`",
            f"- **Tracking Token:** `[{result.get('tracking_token', 'N/A')}]`",
            f"- **Classified Domain:** `{result.get('domain', 'general')}`",
            f"- **Routing Status:** `{result.get('routing_status', 'unknown')}`",
            f"- **A2A Specialist:** `{result.get('a2a_status', 'unknown')}`",
            f"- **Crew Mode:** `{result.get('crew_execution_mode', 'unknown')}`",
            f"- **n8n Webhook Status:** `{result.get('n8n_status', 'not_requested')}`",
            f"- **n8n Target URL:** `{result.get('n8n_webhook_url') or 'Not configured'}`",
            "",
            "**Trace:**",
            *[f"1. `{step}`" for step in result.get("routing_trace", [])],
        ]
    )

    escalation_md = "\n".join(
        [
            f"- **Requires Staff Approval:** `{result.get('requires_staff_approval', False)}`",
            f"- **Escalation Reasons:** {json.dumps(result.get('escalation_reasons', []), indent=2)}",
            f"- **Exceptional Cases:** {json.dumps(result.get('exceptional_cases', []), indent=2)}",
            f"- **Missing Evidence:** {json.dumps(result.get('missing_evidence', []), indent=2)}",
        ]
    )

    conflicts_payload = {
        "conflicts": result.get("conflicts", []),
        "effective_date_discrepancies": result.get("effective_date_discrepancies", []),
    }

    return (
        str(result.get("answer", "")),
        routing_md,
        json.dumps(result.get("citations", []), indent=2),
        json.dumps(conflicts_payload, indent=2),
        json.dumps(result.get("missing_evidence", []), indent=2),
        escalation_md,
    )


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="College Policy Assistant") as demo:
        gr.Markdown(
            "# College Policy Assistant\n"
            "Test student policy enquiries across **RAG (ChromaDB)**, **A2A Specialist**, "
            "and **LangGraph + CrewAI**."
        )

        with gr.Row():
            with gr.Column(scale=2):
                enquiry_input = gr.Textbox(
                    label="Student Policy Enquiry",
                    placeholder="Ask about attendance thresholds, medical condonation, fee installments, exams, or library rules...",
                    lines=4,
                )
            with gr.Column(scale=1):
                domain_input = gr.Dropdown(
                    label="Domain Hint",
                    choices=["auto", "attendance", "examinations", "fees", "library"],
                    value="auto",
                )
                student_id_input = gr.Textbox(
                    label="Student ID (Optional)",
                    placeholder="STU-2025-101",
                )
                student_email_input = gr.Textbox(
                    label="Student Email (for n8n test inbox)",
                    value=DEFAULT_STUDENT_EMAIL,
                )
                use_api_checkbox = gr.Checkbox(
                    label="Route via FastAPI server (port 8000)",
                    value=True,
                )
                send_to_n8n_checkbox = gr.Checkbox(
                    label="Forward result to n8n webhook (N8N_WEBHOOK_URL)",
                    value=True,
                )
                submit_btn = gr.Button("Run Policy Enquiry", variant="primary")

        gr.Examples(
            examples=SAMPLE_ENQUIRIES,
            inputs=[enquiry_input, domain_input, student_id_input],
            label="Sample Test Enquiries",
        )

        with gr.Row():
            answer_output = gr.Textbox(
                label="Reviewed Policy Response (with [Source, Section/Page] citations)",
                lines=12,
            )
            routing_output = gr.Markdown(label="Routing Status & Execution Trace")

        with gr.Row():
            citations_output = gr.Code(label="Retrieved Citations", language="json")
            conflicts_output = gr.Code(
                label="Circular Conflicts & Effective-Date Discrepancies",
                language="json",
            )

        with gr.Row():
            missing_output = gr.Code(label="Missing Evidence", language="json")
            escalation_output = gr.Markdown(label="Escalation & Staff Approval Flags")

        submit_btn.click(
            fn=_execute_enquiry,
            inputs=[
                enquiry_input,
                domain_input,
                student_id_input,
                student_email_input,
                use_api_checkbox,
                send_to_n8n_checkbox,
            ],
            outputs=[
                answer_output,
                routing_output,
                citations_output,
                conflicts_output,
                missing_output,
                escalation_output,
            ],
        )

    return demo


if __name__ == "__main__":
    app = build_ui()
    app.launch(server_name=GRADIO_HOST, server_port=GRADIO_PORT)
