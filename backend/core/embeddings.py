"""
SafeHer AI — Milestone 9
backend/core/embeddings.py

Semantic embedding service for incident descriptions, backed by
Sentence Transformers and persisted in pgvector.

Model
-----
  BAAI/bge-small-en-v1.5  — 384-dimensional English embeddings.
  Model name + version are recorded on every stored vector; embeddings
  from different models/versions are NEVER mixed — regenerate instead.

Safety rules
------------
  • Embeddings are derived metadata only — they never modify
    source_type, status, verification fields, SRI or routing weights.
  • Empty/whitespace descriptions produce no embedding.
  • Generation is idempotent per (report_id, model): re-running skips
    reports that already have a vector for the active model.

Public API
----------
EMBEDDING_MODEL, EMBEDDING_VERSION, EMBEDDING_DIM
get_model() -> SentenceTransformer (lazy singleton)
embed_texts(texts) -> list[list[float]]
preprocess(text) -> str
store_report_embeddings(conn, report_ids=None) -> int
"""

from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model identity — bump EMBEDDING_VERSION when the model artifact changes.
# ---------------------------------------------------------------------------
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_VERSION = "1.0"
EMBEDDING_DIM = 384

_model = None


def get_model():
    """Lazy-load the SentenceTransformer singleton."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        logger.info("Loading embedding model %s …", EMBEDDING_MODEL)
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def preprocess(text: str) -> str:
    """
    Consistent preprocessing: strip, collapse whitespace, lowercase.
    The original report text is never modified — this only affects the
    embedded representation.
    """
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    Embed a batch of descriptions.  Empty/invalid inputs yield a zero
    vector of EMBEDDING_DIM so positional alignment is preserved —
    callers should filter them out before storage.
    """
    if not texts:
        return []

    model = get_model()
    cleaned = [preprocess(t) for t in texts]
    valid_idx = [i for i, t in enumerate(cleaned) if t]

    results: list[list[float]] = [[0.0] * EMBEDDING_DIM for _ in texts]
    if valid_idx:
        vectors = model.encode(
            [cleaned[i] for i in valid_idx],
            normalize_embeddings=True,   # unit vectors → cosine = dot product
            show_progress_bar=False,
        )
        for i, vec in zip(valid_idx, vectors):
            results[i] = [float(x) for x in vec]
    return results


def store_report_embeddings(conn, report_ids: list[str] | None = None) -> int:
    """
    Generate and store embeddings for community_reports rows that do not
    yet have a vector for the ACTIVE model.  Idempotent: existing vectors
    for this model are skipped; vectors from other models are left alone
    (never mixed).

    Returns the number of newly stored embeddings.
    """
    with conn.cursor() as cur:
        if report_ids:
            cur.execute(
                """
                SELECT r.report_id::text, r.description
                FROM community_reports r
                LEFT JOIN report_embeddings e
                    ON  e.report_id       = r.report_id
                    AND e.embedding_model = %s
                WHERE r.report_id = ANY(%s::uuid[])
                  AND e.report_id IS NULL
                  AND r.description IS NOT NULL
                  AND btrim(r.description) <> '';
                """,
                (EMBEDDING_MODEL, [str(r) for r in report_ids]),
            )
        else:
            cur.execute(
                """
                SELECT r.report_id::text, r.description
                FROM community_reports r
                LEFT JOIN report_embeddings e
                    ON  e.report_id       = r.report_id
                    AND e.embedding_model = %s
                WHERE e.report_id IS NULL
                  AND r.description IS NOT NULL
                  AND btrim(r.description) <> '';
                """,
                (EMBEDDING_MODEL,),
            )
        rows = cur.fetchall()

    if not rows:
        logger.info("No reports need embeddings for model %s.", EMBEDDING_MODEL)
        return 0

    ids   = [r[0] for r in rows]
    texts = [r[1] for r in rows]
    vectors = embed_texts(texts)

    stored = 0
    with conn.cursor() as cur:
        for rid, vec in zip(ids, vectors):
            if not any(vec):      # all-zero → skipped/empty input
                continue
            vec_literal = "[" + ",".join(repr(float(x)) for x in vec) + "]"
            cur.execute(
                """
                INSERT INTO report_embeddings (
                    report_id, embedding, embedding_model,
                    embedding_version, created_at
                ) VALUES (%s, %s::vector, %s, %s, NOW())
                ON CONFLICT (report_id, embedding_model) DO NOTHING;
                """,
                (rid, vec_literal, EMBEDDING_MODEL, EMBEDDING_VERSION),
            )
            stored += cur.rowcount

    logger.info("Stored %d new embeddings (model %s).", stored, EMBEDDING_MODEL)
    return stored
