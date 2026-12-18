"""Header-aware, per-document idempotent policy ingestion into Qdrant + calibration."""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import statistics
import sys
import uuid
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from fastembed import TextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointIdsList, PointStruct, VectorParams

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.config import get_settings
from app.rag import retrieve_policy_chunks

CHUNKING_VERSION = "chunking_v2"
SECTION_RE = re.compile(r"^##\s+(§(\d+)\s+(.+))$", re.MULTILINE)
TITLE_RE = re.compile(r"^#\s+(.+)$", re.MULTILINE)
EFFECTIVE_RE = re.compile(r"\*\*Effective Date:\*\*\s*(.+)")
CODE_RE = re.compile(r"\*\*Policy Code:\*\*\s*(.+)")

CALIBRATION_QUERIES: list[tuple[str, str]] = [
    ("answerable", "How many casual leaves do I get per year?"),
    ("answerable", "how many casul leaves do i get?"),
    ("answerable", "How do I reset my VPN password?"),
    ("answerable", "vpn passwrod reset steps"),
    ("answerable", "What is the work-from-home policy?"),
    ("answerable", "wfh hybrid office days rules"),
    ("unanswerable", "What's the company's sabbatical policy?"),
    ("unanswerable", "sabbatical leave eligibility"),
    ("unanswerable", "Do we get pet bereavement leave?"),
    ("unanswerable", "pet bereavement days off"),
    ("unanswerable", "What is the company stock option vesting schedule?"),
    ("unanswerable", "Who won the IPL match yesterday?"),
]


@dataclass(frozen=True)
class PolicyChunk:
    point_id: str
    doc: str
    doc_title: str
    policy_code: str
    effective_date: str
    section: str
    section_number: str
    section_title: str
    text: str
    doc_hash: str


def compute_doc_hash(file_path: Path, embedding_model: str) -> str:
    """Hash file contents + embedding model + chunking version for per-doc idempotency."""
    hasher = hashlib.sha256()
    hasher.update(f"{CHUNKING_VERSION}:{embedding_model}:{file_path.name}:".encode("utf-8"))
    hasher.update(file_path.read_bytes())
    return hasher.hexdigest()


def parse_policy_file(path: Path, embedding_model: str) -> list[PolicyChunk]:
    """Split a Markdown policy file into header-aware §-section chunks."""
    raw = path.read_text(encoding="utf-8")
    doc_hash = compute_doc_hash(path, embedding_model)

    title_match = TITLE_RE.search(raw)
    eff_match = EFFECTIVE_RE.search(raw)
    code_match = CODE_RE.search(raw)

    doc_title = title_match.group(1).strip() if title_match else path.stem
    effective_date = eff_match.group(1).strip() if eff_match else "unknown"
    policy_code = code_match.group(1).strip() if code_match else ""

    matches = list(SECTION_RE.finditer(raw))
    if not matches:
        chunk_text = f"{doc_title}\n{raw.strip()}"
        point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{path.name}:full"))
        return [
            PolicyChunk(
                point_id=point_id,
                doc=path.name,
                doc_title=doc_title,
                policy_code=policy_code,
                effective_date=effective_date,
                section="§1",
                section_number="§1",
                section_title=doc_title,
                text=chunk_text,
                doc_hash=doc_hash,
            )
        ]

    chunks: list[PolicyChunk] = []
    for idx, match in enumerate(matches):
        section_heading = match.group(1).strip()
        sec_num = f"§{match.group(2).strip()}"
        sec_title = match.group(3).strip()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw)
        body = raw[start:end].strip()
        chunk_text = f"{doc_title} - {section_heading}\n{body}"
        point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{path.name}:{section_heading}"))
        chunks.append(
            PolicyChunk(
                point_id=point_id,
                doc=path.name,
                doc_title=doc_title,
                policy_code=policy_code,
                effective_date=effective_date,
                section=section_heading,
                section_number=sec_num,
                section_title=sec_title,
                text=chunk_text,
                doc_hash=doc_hash,
            )
        )
    return chunks


def load_chunks_by_doc(policies_dir: Path, embedding_model: str) -> dict[str, list[PolicyChunk]]:
    """Load all policy Markdown files grouped by document filename."""
    files = sorted(policies_dir.glob("*.md"))
    if not files:
        raise FileNotFoundError(f"No policy Markdown files found in {policies_dir}")
    return {file_path.name: parse_policy_file(file_path, embedding_model) for file_path in files}


def print_chunk_stats(chunks_by_doc: dict[str, list[PolicyChunk]]) -> None:
    """Print per-document chunk counts and length distribution."""
    all_chunks = [c for doc_chunks in chunks_by_doc.values() for c in doc_chunks]
    lengths = [len(c.text) for c in all_chunks]
    print("\n=== Chunk Stats ===")
    for doc, doc_chunks in chunks_by_doc.items():
        doc_lens = [len(c.text) for c in doc_chunks]
        print(
            f"  {doc:<30} chunks={len(doc_chunks):<2} "
            f"chars=[min={min(doc_lens)}, max={max(doc_lens)}]"
        )
    print(
        f"Total: {len(chunks_by_doc)} docs, {len(all_chunks)} chunks | "
        f"min={min(lengths)}, median={int(statistics.median(lengths))}, max={max(lengths)} chars"
    )


def _fetch_existing_doc_state(client: QdrantClient, collection: str) -> dict[str, dict]:
    """Scroll collection payloads to track existing point IDs and doc hashes per document."""
    by_doc: dict[str, dict] = defaultdict(
        lambda: {"point_ids": set(), "doc_hash": None, "chunking_version": None, "embedding_model": None}
    )
    offset = None
    while True:
        points, next_offset = client.scroll(
            collection_name=collection,
            limit=100,
            offset=offset,
            with_payload=["doc", "doc_hash", "chunking_version", "embedding_model"],
            with_vectors=False,
        )
        for p in points:
            payload = p.payload or {}
            doc = str(payload.get("doc", ""))
            entry = by_doc[doc]
            entry["point_ids"].add(str(p.id))
            entry["doc_hash"] = payload.get("doc_hash")
            entry["chunking_version"] = payload.get("chunking_version")
            entry["embedding_model"] = payload.get("embedding_model")
        if next_offset is None:
            break
        offset = next_offset
    return dict(by_doc)


def ingest_policies(*, qdrant_url: str | None = None, force: bool = False) -> int:
    """Idempotently ingest policy chunks per document into Qdrant without wiping unchanged docs."""
    settings = get_settings()
    url = qdrant_url or settings.qdrant_url
    chunks_by_doc = load_chunks_by_doc(settings.policies_dir, settings.embedding_model)
    all_chunks = [c for doc_chunks in chunks_by_doc.values() for c in doc_chunks]

    client = QdrantClient(url=url)
    embedder: TextEmbedding | None = None

    def get_embedder() -> TextEmbedding:
        nonlocal embedder
        if embedder is None:
            embedder = TextEmbedding(model_name=settings.embedding_model)
        return embedder

    if not client.collection_exists(settings.qdrant_collection):
        probe_vec = next(iter(get_embedder().embed(["dimension probe"])))
        vector_size = len(probe_vec)
        client.create_collection(
            collection_name=settings.qdrant_collection,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )
        print(
            f"[ingest] Created collection '{settings.qdrant_collection}' "
            f"(metric=COSINE, dim={vector_size}, cache={os.environ.get('FASTEMBED_CACHE_PATH', 'default')})."
        )

    existing_by_doc = {} if force else _fetch_existing_doc_state(client, settings.qdrant_collection)

    # 1. Remove documents deleted from disk (or full stale IDs on force)
    deleted_ids: list[str] = []
    for doc, state in existing_by_doc.items():
        if doc not in chunks_by_doc:
            deleted_ids.extend(state["point_ids"])
    if deleted_ids:
        client.delete(
            collection_name=settings.qdrant_collection,
            points_selector=PointIdsList(points=deleted_ids),
            wait=True,
        )
        print(f"[ingest] Removed {len(deleted_ids)} chunks from deleted documents.")

    # 2. Upsert only new/changed documents & remove any deleted sections within them
    updated_docs = 0
    upserted_points = 0
    removed_stale_sections = 0

    for doc, doc_chunks in chunks_by_doc.items():
        current_ids = {c.point_id for c in doc_chunks}
        doc_hash = doc_chunks[0].doc_hash
        prev = existing_by_doc.get(doc)

        if (
            not force
            and prev is not None
            and prev["doc_hash"] == doc_hash
            and prev["chunking_version"] == CHUNKING_VERSION
            and prev["embedding_model"] == settings.embedding_model
            and prev["point_ids"] == current_ids
        ):
            continue

        vectors = [vec.tolist() for vec in get_embedder().embed([c.text for c in doc_chunks])]
        points = [
            PointStruct(
                id=chunk.point_id,
                vector=vector,
                payload={
                    "doc": chunk.doc,
                    "doc_title": chunk.doc_title,
                    "policy_code": chunk.policy_code,
                    "effective_date": chunk.effective_date,
                    "section": chunk.section,
                    "section_number": chunk.section_number,
                    "section_title": chunk.section_title,
                    "text": chunk.text,
                    "doc_hash": chunk.doc_hash,
                    "chunking_version": CHUNKING_VERSION,
                    "embedding_model": settings.embedding_model,
                },
            )
            for chunk, vector in zip(doc_chunks, vectors, strict=True)
        ]
        client.upsert(collection_name=settings.qdrant_collection, points=points, wait=True)
        updated_docs += 1
        upserted_points += len(points)

        if prev is not None:
            stale_ids = list(prev["point_ids"] - current_ids)
            if stale_ids:
                client.delete(
                    collection_name=settings.qdrant_collection,
                    points_selector=PointIdsList(points=stale_ids),
                    wait=True,
                )
                removed_stale_sections += len(stale_ids)

    if force:
        # Clean up any leftover points whose IDs are no longer in the corpus
        all_current_ids = {c.point_id for c in all_chunks}
        current_in_db = _fetch_existing_doc_state(client, settings.qdrant_collection)
        extra_ids = [
            pid for st in current_in_db.values() for pid in st["point_ids"] if pid not in all_current_ids
        ]
        if extra_ids:
            client.delete(
                collection_name=settings.qdrant_collection,
                points_selector=PointIdsList(points=extra_ids),
                wait=True,
            )
            removed_stale_sections += len(extra_ids)

    info = client.get_collection(settings.qdrant_collection)
    if updated_docs == 0 and not deleted_ids and removed_stale_sections == 0:
        print(
            f"[ingest] Nothing to do: all {len(chunks_by_doc)} docs ({info.points_count} chunks) are up to date."
        )
    else:
        print(
            f"[ingest] Updated {updated_docs} doc(s), upserted {upserted_points} chunk(s), "
            f"removed {removed_stale_sections} stale section chunk(s). "
            f"Collection total: {info.points_count} points."
        )
    return int(info.points_count or 0)


def run_calibration(*, qdrant_url: str | None = None) -> None:
    """Print raw cosine scores for answerable (incl. typos/paraphrases) vs. unanswerable queries."""
    settings = get_settings()
    url = qdrant_url or settings.qdrant_url
    answerable_scores: list[float] = []
    unanswerable_scores: list[float] = []

    print("\n=== RAG Similarity Calibration (metric=COSINE, score_threshold=0.0) ===")
    print(f"{'Type':<13} {'TopScore':<9} {'Top Match':<44} Query")
    print("-" * 112)
    for kind, query in CALIBRATION_QUERIES:
        res = retrieve_policy_chunks(query, top_k=3, score_threshold=0.0, qdrant_url=url)
        top_score = res.top_score or 0.0
        top_match = (
            f"{res.sources[0]['doc']} ({res.sources[0]['section']})"
            if res.sources
            else "none"
        )
        if len(top_match) > 42:
            top_match = top_match[:39] + "..."
        print(f"{kind:<13} {top_score:<9.4f} {top_match:<44} {query}")
        if kind == "answerable":
            answerable_scores.append(top_score)
        else:
            unanswerable_scores.append(top_score)

    min_ans = min(answerable_scores)
    max_unans = max(unanswerable_scores)
    midpoint = round((min_ans + max_unans) / 2.0, 4)
    gap = round(min_ans - max_unans, 4)
    print("-" * 112)
    print(
        f"Answerable min: {min_ans:.4f} | Unanswerable max: {max_unans:.4f} | "
        f"Gap: {gap:+.4f} | Suggested midpoint: {midpoint:.4f} "
        f"(configured RAG_SCORE_THRESHOLD={settings.rag_score_threshold:.4f})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest HR/IT policy docs into Qdrant.")
    parser.add_argument("--qdrant-url", default=None, help="Override QDRANT_URL.")
    parser.add_argument("--force", action="store_true", help="Force re-embedding all docs.")
    parser.add_argument("--stats", action="store_true", help="Print chunk length stats per document.")
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Print raw cosine scores for answerable vs. unanswerable queries.",
    )
    parser.add_argument(
        "--query",
        default=None,
        help="Run a single thresholded retrieve_policy_chunks() check.",
    )
    args = parser.parse_args()

    settings = get_settings()
    if args.stats:
        print_chunk_stats(load_chunks_by_doc(settings.policies_dir, settings.embedding_model))

    ingest_policies(qdrant_url=args.qdrant_url, force=args.force)
    if args.calibrate:
        run_calibration(qdrant_url=args.qdrant_url)
    if args.query:
        res = retrieve_policy_chunks(args.query, qdrant_url=args.qdrant_url)
        print(f"\nQuery: {args.query}")
        print(f"found={res.found} top_score={res.top_score} sources={res.sources}")
        print(res.formatted_context)


if __name__ == "__main__":
    main()
