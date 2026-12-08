"""Parameterized read-only DB tools, ChromaDB Playbook RAG, and Langfuse callbacks."""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path
import sys
from typing import Any

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from database import Customer, SessionLocal, SupportTicket

load_dotenv()
logger = logging.getLogger(__name__)

PLAYBOOK_DIR = ROOT_DIR / "data" / "playbook"
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", str(ROOT_DIR / "chroma_db"))
COLLECTION_NAME = "telecom_retention_playbook"
DEFAULT_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-001")


def get_gemini_api_key() -> str:
    """Return configured Gemini API key, raising a clear error if unset or placeholder."""
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key or key == "your_google_ai_studio_key":
        raise RuntimeError(
            "GEMINI_API_KEY is not configured. Set a valid key in .env to run agents and RAG."
        )
    return key


def get_customer_profile(customer_id: str) -> dict[str, Any]:
    """Parameterized read-only query returning a customer's safe profile and telemetry."""
    with SessionLocal() as session:
        row = (
            session.query(Customer)
            .filter(Customer.customer_id == customer_id)
            .first()
        )
        if row is None:
            raise ValueError(f"Customer '{customer_id}' not found in database.")
        return {
            "customer_id": row.customer_id,
            "gender": row.gender,
            "senior_citizen": row.senior_citizen,
            "partner": row.partner,
            "dependents": row.dependents,
            "tenure_months": row.tenure_months,
            "contract": row.contract,
            "paperless_billing": row.paperless_billing,
            "payment_method": row.payment_method,
            "phone_service": row.phone_service,
            "multiple_lines": row.multiple_lines,
            "internet_service": row.internet_service,
            "online_security": row.online_security,
            "online_backup": row.online_backup,
            "device_protection": row.device_protection,
            "tech_support": row.tech_support,
            "streaming_tv": row.streaming_tv,
            "streaming_movies": row.streaming_movies,
            "monthly_charges": row.monthly_charges,
            "total_charges": row.total_charges,
            "active_addon_count": row.active_addon_count,
            "charge_per_service": row.charge_per_service,
            "avg_monthly_spend_ratio": row.avg_monthly_spend_ratio,
            "is_month_to_month": row.is_month_to_month,
            "has_tech_protection": row.has_tech_protection,
            "autopay_enabled": row.autopay_enabled,
        }


def get_customer_tickets(customer_id: str) -> list[dict[str, Any]]:
    """Parameterized read-only query returning support tickets for a customer."""
    with SessionLocal() as session:
        tickets = (
            session.query(SupportTicket)
            .filter(SupportTicket.customer_id == customer_id)
            .order_by(SupportTicket.created_at.desc())
            .all()
        )
        return [
            {
                "ticket_id": t.ticket_id,
                "created_at": t.created_at.isoformat(),
                "hours_open": t.hours_open,
                "status": t.status,
                "category": t.category,
                "description": t.description,
            }
            for t in tickets
        ]


@lru_cache(maxsize=1)
def _get_vectorstore() -> Chroma:
    """Initialize and cache persistent ChromaDB vector store backed by Gemini embeddings."""
    embeddings = GoogleGenerativeAIEmbeddings(
        model=DEFAULT_EMBEDDING_MODEL,
        google_api_key=get_gemini_api_key(),
    )
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_PERSIST_DIR,
    )


def _chunk_markdown_by_section(md_path: Path) -> list[Document]:
    """Split a Markdown playbook into coherent section-level Documents."""
    text = md_path.read_text(encoding="utf-8")
    sections = text.split("\n## ")
    docs: list[Document] = []
    title = sections[0].strip()

    for idx, section in enumerate(sections):
        content = section if idx == 0 else f"{title.splitlines()[0]}\n## {section}"
        content = content.strip()
        if content:
            docs.append(
                Document(
                    page_content=content,
                    metadata={"source": md_path.name, "section_index": idx},
                )
            )
    return docs


def ingest_playbook() -> int:
    """Idempotently ingest data/playbook/*.md into ChromaDB if the collection is empty."""
    try:
        vectorstore = _get_vectorstore()
    except RuntimeError as exc:
        logger.warning("Skipping ChromaDB playbook ingestion at startup: %s", exc)
        return 0

    existing = vectorstore._collection.count()
    if existing > 0:
        return existing

    docs: list[Document] = []
    for md_file in sorted(PLAYBOOK_DIR.glob("*.md")):
        docs.extend(_chunk_markdown_by_section(md_file))

    if docs:
        vectorstore.add_documents(docs)
    return len(docs)


def retrieve_playbook_policies(query: str, k: int = 4) -> list[str]:
    """Retrieve the top-k relevant Telecom retention policy chunks from ChromaDB."""
    ingest_playbook()
    vectorstore = _get_vectorstore()
    results = vectorstore.similarity_search(query, k=k)
    return [
        f"[{doc.metadata.get('source', 'playbook')}]\n{doc.page_content}"
        for doc in results
    ]


def get_langfuse_callbacks() -> list[Any]:
    """Return a Langfuse CallbackHandler if real keys are configured; otherwise empty list."""
    pk = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
    sk = os.getenv("LANGFUSE_SECRET_KEY", "").strip()
    if not pk or not sk or pk.startswith("pk-lf-...") or sk.startswith("sk-lf-..."):
        return []
    try:
        from langfuse.langchain import CallbackHandler

        return [CallbackHandler()]
    except Exception as exc:
        logger.warning("Langfuse callback unavailable (%s); continuing without tracing.", exc)
        return []
