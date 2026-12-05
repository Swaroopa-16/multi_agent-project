# College Policy Assistant

A multi-agent College Policy Assistant built with **ChromaDB**, **FastAPI A2A Specialist Service**, **LangGraph**, **CrewAI**, **Gradio**, and **n8n**.

## Architecture

- **`rag_store.py` & `seed_policies.py`**: ChromaDB-backed `CollegeRAGStore` storing policy chunks with `source`, `section_or_page`, `domain` (`attendance`, `examinations`, `fees`, `library`), and `effective_date`, including intentionally conflicting handbook vs. circular documents.
- **`a2a_specialist_server.py`** (port `9999`): Standalone FastAPI A2A specialist service exposing `GET /.well-known/agent.json`, `GET /health`, and `POST /tasks/send` to detect circular conflicts, effective-date discrepancies, missing evidence, and exceptional cases (`waiver`, `medical`, `condonation`, `installment`, `lost`, `appeal`, `fine`).
- **`workflow.py`**: LangGraph `PolicyState` machine routing through RAG retrieval, A2A specialist consultation, and a 3-agent CrewAI crew (`Enquiry Agent`, `Policy Specialist Agent`, `Response Reviewer Agent`). Enforces `[Source, Section/Page]` citations and sets `requires_staff_approval=True` for missing evidence, unresolved conflicts, or exceptional cases.
- **`api_server.py`** (port `8000`): FastAPI service exposing `POST /run-enquiry`, `GET /health`, and `POST /audit-log`.
- **`app_ui.py`** (port `7860`): Gradio UI to test enquiries, inspect routing traces, citations, circular conflicts, missing evidence, and escalation flags.
- **`n8n/college_policy_workflow.json`**: Importable n8n workflow that triggers via webhook, calls `POST /run-enquiry`, pauses on a Wait webhook for staff approval when `requires_staff_approval` is `true`, emails the approved `[ENQ-<id>]` response to a test inbox, waits and verifies actual receipt via inbox search, and logs the final outcome (`receipt_verified`, `requires_staff_approval`, `conflicts`, `domain`, `timestamp`).

---

## 1. Setup Environment

Requires **Python 3.10–3.13** (Python 3.12 is used in `.venv`, as `crewai` requires `<3.14`).

Create a virtual environment, install dependencies, and configure `.env`:

```powershell
# Using uv (recommended if your default python is 3.14+)
uv venv .venv --python 3.12 --seed
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` to choose either:
- **API LLM**: set `LLM_PROVIDER=openai`, `OPENAI_API_KEY=...`, `OPENAI_MODEL_NAME=gpt-4o-mini`
- **Local Ollama**: set `LLM_PROVIDER=ollama`, `OLLAMA_BASE_URL=http://localhost:11434`, `OLLAMA_MODEL=llama3.1`

---

## 2. Seed Sample Policy Documents

Populate ChromaDB with the sample college policy documents and conflicting circulars:

```powershell
python seed_policies.py --reset
```

---

## 3. Start Services (Separate Terminals)

### Terminal 1 — Start the A2A Specialist Server (port 9999)

```powershell
uvicorn a2a_specialist_server:app --host 127.0.0.1 --port 9999
```

Verify Agent Card:
```powershell
Invoke-RestMethod -Uri http://127.0.0.1:9999/.well-known/agent.json
```

### Terminal 2 — Start the FastAPI Policy API Server (port 8000)

```powershell
uvicorn api_server:app --host 127.0.0.1 --port 8000
```

Verify API Health:
```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/health
```

### Terminal 3 — Start the Gradio UI (port 7860)

```powershell
python app_ui.py
```

Open `http://127.0.0.1:7860` in your browser.

---

## 4. Start n8n & Test Inbox (Optional End-to-End Automation)

Start a local test inbox (e.g., [Mailpit](https://mailpit.axllent.org/) on SMTP `1025` / HTTP API `8025`) and n8n:

```powershell
# Start Mailpit (if installed) for local SMTP + inbox search verification
mailpit

# Start n8n (requires Node.js / npx or global n8n install)
npx n8n start
```

1. Open n8n at `http://127.0.0.1:5678`.
2. Import [`n8n/college_policy_workflow.json`](n8n/college_policy_workflow.json).
3. Configure the SMTP credential in **Notify Staff for Approval** and **Send Approved Response to Test Inbox** (e.g. host `127.0.0.1`, port `1025`, SSL/TLS disabled for local Mailpit).
4. If using an IMAP-to-HTTP search bridge or MailHog instead of Mailpit, update the URL in **Search Test Inbox (IMAP / Mailpit API)** accordingly.
5. Activate the workflow.

---

## 5. Run a Test Enquiry

### Direct FastAPI Test (PowerShell)

```powershell
$body = @{
    enquiry = "What is the minimum attendance required for exams, and can I get medical condonation at 68%?"
    student_id = "STU-2025-101"
} | ConvertTo-Json

Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/run-enquiry -ContentType "application/json" -Body $body | ConvertTo-Json -Depth 6
```

### Direct FastAPI Test (curl)

```bash
curl -X POST http://127.0.0.1:8000/run-enquiry \
  -H "Content-Type: application/json" \
  -d '{"enquiry": "What is the minimum attendance required for exams, and can I get medical condonation at 68%?", "student_id": "STU-2025-101"}'
```

### Trigger via n8n Webhook

```bash
curl -X POST http://127.0.0.1:5678/webhook/college-policy-enquiry \
  -H "Content-Type: application/json" \
  -d '{"enquiry": "I need an installment plan and partial waiver for semester fees.", "student_id": "STU-2025-202", "student_email": "student.test@college.edu"}'
```

When `requires_staff_approval` is `true`, n8n sends an approval email containing `$execution.resumeUrl`. POST to that resume URL with `{"approved": true, "reviewer": "Dean Office"}` to release the `[ENQ-<id>]` response, verify receipt in the test inbox, and log the final outcome to `outcome_audit_log.jsonl` via `POST /audit-log`.
