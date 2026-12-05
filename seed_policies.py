"""Seed script to populate ChromaDB with sample college policy documents."""

from __future__ import annotations

import argparse
from collections import Counter

from dotenv import load_dotenv

from rag_store import CollegeRAGStore, SAMPLE_POLICY_DOCUMENTS


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(
        description="Seed ChromaDB with sample college policy documents and circulars."
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Clear the existing collection before seeding.",
    )
    args = parser.parse_args()

    store = CollegeRAGStore()
    if args.reset:
        store.reset_collection()
        print(f"Reset collection '{store.collection_name}'.")

    added = store.add_documents(SAMPLE_POLICY_DOCUMENTS)
    domain_counts = Counter(doc.domain for doc in SAMPLE_POLICY_DOCUMENTS)

    print(f"Seeded {added} policy chunks into '{store.collection_name}' at {store.persist_directory}")
    print("Domain breakdown:")
    for domain, count in sorted(domain_counts.items()):
        print(f"  - {domain}: {count} chunks")
    print(f"Total chunks in store: {store.count()}")


if __name__ == "__main__":
    main()
