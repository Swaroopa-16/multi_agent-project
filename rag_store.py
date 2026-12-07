"""ChromaDB-backed vector store for college policy documents and circulars."""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import chromadb
from dotenv import load_dotenv

load_dotenv()

VALID_DOMAINS = ("attendance", "examinations", "fees", "library")


@dataclass
class PolicyChunk:
    """Structured representation of a college policy chunk."""

    id: str
    text: str
    source: str
    section_or_page: str
    domain: str
    effective_date: str
    document_type: str = "policy"
    topic: str = "general"

    def to_metadata(self) -> dict[str, str]:
        return {
            "source": self.source,
            "section_or_page": self.section_or_page,
            "domain": self.domain,
            "effective_date": self.effective_date,
            "document_type": self.document_type,
            "topic": self.topic,
        }

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["citation"] = f"[{self.source}, {self.section_or_page}]"
        return data


SAMPLE_POLICY_DOCUMENTS: list[PolicyChunk] = [
    # -----------------------------------------------------------------------
    # ATTENDANCE (Includes conflicting older Handbook vs newer Circular)
    # -----------------------------------------------------------------------
    PolicyChunk(
        id="att_handbook_2023_sec4_2",
        text=(
            "Students must maintain a minimum of 75% overall attendance across all enrolled "
            "courses during a semester to be eligible for end-semester examinations. "
            "Medical condonation may be granted for attendance between 65% and 74% upon "
            "submission of a registered medical practitioner certificate approved by the "
            "Department Head."
        ),
        source="Student Handbook 2023-24",
        section_or_page="Section 4.2, Page 18",
        domain="attendance",
        effective_date="2023-07-01",
        document_type="handbook",
        topic="minimum_attendance_and_condonation",
    ),
    PolicyChunk(
        id="att_circular_2025_14",
        text=(
            "CONFIDENTIAL/URGENT REVISION — Academic Circular AC-2025-14 supersedes prior "
            "attendance thresholds effective Spring 2025. The mandatory minimum attendance "
            "threshold is raised to 80% for core and laboratory courses (75% remains for "
            "theory-only electives). Medical condonation is restricted strictly to 70%-79% "
            "attendance and requires BOTH a Medical Board verification and Dean of Academics "
            "approval submitted within 7 calendar days of resuming classes."
        ),
        source="Academic Circular AC-2025-14",
        section_or_page="Clause 2, Page 1",
        domain="attendance",
        effective_date="2025-01-15",
        document_type="circular",
        topic="minimum_attendance_and_condonation",
    ),
    PolicyChunk(
        id="att_handbook_2023_sec4_5",
        text=(
            "Duty leave for officially sanctioned inter-collegiate sports, hackathons, or "
            "NCC/NSS camps must be pre-approved by the Faculty Advisor at least 3 working days "
            "prior to the event. Duty leave credits cannot exceed 10% of scheduled classes."
        ),
        source="Student Handbook 2023-24",
        section_or_page="Section 4.5, Page 20",
        domain="attendance",
        effective_date="2023-07-01",
        document_type="handbook",
        topic="duty_leave",
    ),
    # -----------------------------------------------------------------------
    # EXAMINATIONS
    # -----------------------------------------------------------------------
    PolicyChunk(
        id="exam_reg_2024_sec6_1",
        text=(
            "Applications for answer-script re-evaluation or grade appeal must be submitted "
            "via the Examination Portal within 10 working days of result publication along with "
            "a non-refundable scrutiny fee of INR 500 per course. If the score changes by 5% "
            "or more, the scrutiny fee is refunded."
        ),
        source="Examination Regulations 2024",
        section_or_page="Section 6.1, Page 12",
        domain="examinations",
        effective_date="2024-08-01",
        document_type="regulation",
        topic="reevaluation_and_appeal",
    ),
    PolicyChunk(
        id="exam_reg_2024_sec8_3",
        text=(
            "A student who misses an end-semester examination due to hospitalization or "
            "bereavement in the immediate family may apply for a Make-Up / Supplementary "
            "Examination. Supporting hospital discharge summaries or official documentation "
            "must be uploaded within 5 days of the missed examination for Controller of "
            "Examinations review."
        ),
        source="Examination Regulations 2024",
        section_or_page="Section 8.3, Page 19",
        domain="examinations",
        effective_date="2024-08-01",
        document_type="regulation",
        topic="supplementary_exam",
    ),
    # -----------------------------------------------------------------------
    # FEES (Includes conflicting older Handbook vs newer Circular)
    # -----------------------------------------------------------------------
    PolicyChunk(
        id="fees_handbook_2023_sec7_1",
        text=(
            "Semester tuition fees must be paid by the notified due date. A late fine of "
            "INR 100 per day applies for up to 15 days after the deadline. Fee installment "
            "plans are restricted exclusively to final-year students facing documented "
            "emergencies, and fee waivers are not permitted under standard rules."
        ),
        source="Student Handbook 2023-24",
        section_or_page="Section 7.1, Page 34",
        domain="fees",
        effective_date="2023-07-01",
        document_type="handbook",
        topic="late_fee_and_installments",
    ),
    PolicyChunk(
        id="fees_circular_2025_08",
        text=(
            "Finance Circular FIN-2025-08 revises the semester fee late penalty and payment "
            "flexibility rules: late fines are changed from daily accrual to a flat INR 250 "
            "per week (capped at INR 2,000 maximum). Two-part semester fee installments "
            "(50% upfront, 50% within 45 days) and partial late-fine waivers are now open to "
            "all undergraduate and postgraduate students upon Finance Officer approval with "
            "supporting income or hardship proof."
        ),
        source="Finance Circular FIN-2025-08",
        section_or_page="Section 1-3, Page 1",
        domain="fees",
        effective_date="2025-02-01",
        document_type="circular",
        topic="late_fee_and_installments",
    ),
    PolicyChunk(
        id="fees_scholarship_2024_sec3",
        text=(
            "Merit-cum-means tuition fee waivers require a minimum CGPA of 8.0 and verified "
            "annual family income below INR 6,00,000. Applications must attach the latest "
            "income certificate issued by a Tehsildar or equivalent revenue authority."
        ),
        source="Scholarship & Financial Aid Policy 2024",
        section_or_page="Section 3.2, Page 5",
        domain="fees",
        effective_date="2024-06-15",
        document_type="policy",
        topic="fee_waiver",
    ),
    # -----------------------------------------------------------------------
    # LIBRARY
    # -----------------------------------------------------------------------
    PolicyChunk(
        id="lib_rules_2024_sec2_1",
        text=(
            "Undergraduate students may borrow up to 4 books for 14 days; postgraduate "
            "students may borrow up to 6 books for 21 days. An overdue fine of INR 5 per "
            "book per day applies after the due date. Overdue fines exceeding INR 500 freeze "
            "borrowing privileges until settled."
        ),
        source="Central Library Rules 2024",
        section_or_page="Section 2.1, Page 4",
        domain="library",
        effective_date="2024-07-10",
        document_type="policy",
        topic="borrowing_and_overdue_fine",
    ),
    PolicyChunk(
        id="lib_rules_2024_sec5_4",
        text=(
            "If a borrowed library book is lost or damaged beyond repair, the borrower must "
            "either replace it with the exact same or newer edition in unused condition or pay "
            "the current list price plus a 25% cataloguing and processing fee. Fine waivers "
            "for lost books due to theft or natural disaster require a police FIR or official "
            "incident report and Chief Librarian approval."
        ),
        source="Central Library Rules 2024",
        section_or_page="Section 5.4, Page 9",
        domain="library",
        effective_date="2024-07-10",
        document_type="policy",
        topic="lost_book_and_waiver",
    ),
]


class CollegeRAGStore:
    """ChromaDB-backed store for indexing and retrieving college policy chunks."""

    def __init__(
        self,
        persist_directory: str | None = None,
        collection_name: str | None = None,
    ) -> None:
        self.persist_directory = str(
            Path(persist_directory or os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")).resolve()
        )
        self.collection_name = collection_name or os.getenv(
            "CHROMA_COLLECTION_NAME", "college_policies"
        )
        Path(self.persist_directory).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=self.persist_directory)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        """Return total number of stored policy chunks."""
        return self._collection.count()

    def reset_collection(self) -> None:
        """Delete and recreate the ChromaDB collection."""
        self._client.delete_collection(name=self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_documents(self, documents: list[PolicyChunk | dict[str, Any]]) -> int:
        """Upsert policy chunks with required metadata into ChromaDB."""
        if not documents:
            return 0

        ids: list[str] = []
        texts: list[str] = []
        metadatas: list[dict[str, str]] = []

        for doc in documents:
            if isinstance(doc, PolicyChunk):
                chunk = doc
            else:
                domain = str(doc.get("domain", "")).lower().strip()
                if domain not in VALID_DOMAINS:
                    raise ValueError(
                        f"Invalid domain '{domain}'. Expected one of {VALID_DOMAINS}."
                    )
                chunk = PolicyChunk(
                    id=str(doc["id"]),
                    text=str(doc["text"]),
                    source=str(doc["source"]),
                    section_or_page=str(doc["section_or_page"]),
                    domain=domain,
                    effective_date=str(doc["effective_date"]),
                    document_type=str(doc.get("document_type", "policy")),
                    topic=str(doc.get("topic", "general")),
                )

            if chunk.domain not in VALID_DOMAINS:
                raise ValueError(
                    f"Invalid domain '{chunk.domain}'. Expected one of {VALID_DOMAINS}."
                )

            ids.append(chunk.id)
            texts.append(chunk.text)
            metadatas.append(chunk.to_metadata())

        self._collection.upsert(ids=ids, documents=texts, metadatas=metadatas)
        return len(ids)

    def query(
        self,
        query_text: str,
        domain: str | None = None,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Retrieve relevant policy chunks optionally filtered by domain."""
        total = self.count()
        if total == 0:
            return []

        where_filter: dict[str, Any] | None = None
        if domain and domain.lower().strip() in VALID_DOMAINS:
            where_filter = {"domain": domain.lower().strip()}

        n_results = min(max(top_k, 1), total)
        raw = self._collection.query(
            query_texts=[query_text],
            n_results=n_results,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        dists = (raw.get("distances") or [[]])[0]
        ids = (raw.get("ids") or [[]])[0]

        results: list[dict[str, Any]] = []
        for idx, text in enumerate(docs):
            meta = metas[idx] if idx < len(metas) and metas[idx] else {}
            distance = float(dists[idx]) if idx < len(dists) else 1.0
            score = round(max(0.0, 1.0 - distance), 4)
            source = str(meta.get("source", "Unknown Source"))
            section_or_page = str(meta.get("section_or_page", "N/A"))
            results.append(
                {
                    "id": ids[idx] if idx < len(ids) else f"chunk_{idx}",
                    "text": text,
                    "source": source,
                    "section_or_page": section_or_page,
                    "domain": str(meta.get("domain", "general")),
                    "effective_date": str(meta.get("effective_date", "unknown")),
                    "document_type": str(meta.get("document_type", "policy")),
                    "topic": str(meta.get("topic", "general")),
                    "distance": round(distance, 4),
                    "score": score,
                    "citation": f"[{source}, {section_or_page}]",
                }
            )
        return results

    def get_all_documents(self, domain: str | None = None) -> list[dict[str, Any]]:
        """Return all stored policy chunks, optionally filtered by domain."""
        where_filter = (
            {"domain": domain.lower().strip()}
            if domain and domain.lower().strip() in VALID_DOMAINS
            else None
        )
        raw = self._collection.get(where=where_filter, include=["documents", "metadatas"])
        docs = raw.get("documents") or []
        metas = raw.get("metadatas") or []
        ids = raw.get("ids") or []

        results: list[dict[str, Any]] = []
        for idx, text in enumerate(docs):
            meta = metas[idx] if idx < len(metas) and metas[idx] else {}
            source = str(meta.get("source", "Unknown Source"))
            section_or_page = str(meta.get("section_or_page", "N/A"))
            results.append(
                {
                    "id": ids[idx] if idx < len(ids) else f"chunk_{idx}",
                    "text": text,
                    "source": source,
                    "section_or_page": section_or_page,
                    "domain": str(meta.get("domain", "general")),
                    "effective_date": str(meta.get("effective_date", "unknown")),
                    "document_type": str(meta.get("document_type", "policy")),
                    "topic": str(meta.get("topic", "general")),
                    "citation": f"[{source}, {section_or_page}]",
                }
            )
        return results
