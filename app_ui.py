"""Gradio UI to test College Policy Assistant enquiries and inspect routing, citations, and conflicts."""

from __future__ import annotations

import json
import os
from typing import Any

import gradio as gr
import httpx
from dotenv import load_dotenv

from workflow import run_policy_enquiry

load_dotenv()

API_SERVER_URL = os.getenv("API_SERVER_URL", "http://127.0.0.1:8000").rstrip("/")
GRADIO_HOST = os.getenv("GRADIO_HOST", "127.0.0.1")
GRADIO_PORT = int(os.getenv("GRADIO_PORT", "7860"))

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


def _execute_enquiry(
    enquiry: str,
    domain: str,
    student_id: str,
    use_api_server: bool,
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
    result: dict[str, Any]
    source_note = "Direct Workflow"

    if use_api_server:
        try:
            with httpx.Client(timeout=90.0) as client:
                resp = client.post(
                    f"{API_SERVER_URL}/run-enquiry",
                    json={
                        "enquiry": enquiry.strip(),
                        "student_id": student_id.strip() or None,
                        "domain": domain_hint,
                    },
                )
                resp.raise_for_status()
                result = resp.json()
                source_note = f"FastAPI ({API_SERVER_URL})"
        except Exception as exc:
            state = run_policy_enquiry(
                enquiry=enquiry.strip(),
                student_id=student_id.strip() or None,
                requested_domain=domain_hint,
            )
            result = {
                "tracking_token": state.get("tracking_token"),
                "domain": state.get("domain"),
                "routing_status": state.get("routing_status"),
                "routing_trace": state.get("routing_trace", []),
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
            }
            source_note = f"Direct Workflow Fallback (API unreachable: {exc.__class__.__name__})"
    else:
        state = run_policy_enquiry(
            enquiry=enquiry.strip(),
            student_id=student_id.strip() or None,
            requested_domain=domain_hint,
        )
        result = {
            "tracking_token": state.get("tracking_token"),
            "domain": state.get("domain"),
            "routing_status": state.get("routing_status"),
            "routing_trace": state.get("routing_trace", []),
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
        }

    routing_md = "\n".join(
        [
            f"- **Execution Source:** `{source_note}`",
            f"- **Tracking Token:** `[{result.get('tracking_token', 'N/A')}]`",
            f"- **Classified Domain:** `{result.get('domain', 'general')}`",
            f"- **Routing Status:** `{result.get('routing_status', 'unknown')}`",
            f"- **A2A Specialist:** `{result.get('a2a_status', 'unknown')}`",
            f"- **Crew Mode:** `{result.get('crew_execution_mode', 'unknown')}`",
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
                use_api_checkbox = gr.Checkbox(
                    label="Route via FastAPI server (port 8000)",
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
            inputs=[enquiry_input, domain_input, student_id_input, use_api_checkbox],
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
