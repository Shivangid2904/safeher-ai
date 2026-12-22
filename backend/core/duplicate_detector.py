"""
SafeHer AI — Milestone 9
backend/core/duplicate_detector.py

Spatial-temporal-semantic duplicate CANDIDATE detection for
community_reports.

Pipeline
--------
  1. PostGIS prefilter: report pairs within `max_distance_m` (default 50 m),
     same category, canonical id ordering — only reports that HAVE an
     embedding for the active model participate.
  2. Temporal rule (per pair):
       - both incident_occurred_at present → diff on occurrence time
         (basis='occurrence_time')
       - otherwise → diff on created_at submission times
         (basis='submission_time', explicitly flagged — submission time is
         never silently treated as occurrence time)
     Pairs with |diff| > `max_time_diff_seconds` (default 2 h) are dropped.
  3. Semantic similarity: cosine similarity over pgvector embeddings,
     computed only for surviving pairs.  Pairs below
     `similarity_threshold` (default 0.85) are dropped.
  4. Survivors are persisted to duplicate_candidates as PENDING_REVIEW
     with human-readable `reasons`.  Re-detection refreshes metrics but
     NEVER resets a review decision.

Hard rules
----------
  • Detection only FLAGS candidates.  It never deletes, merges, changes
    status/provenance/credibility, or touches verification or routing.
  • Thresholds are candidate-generation heuristics, not proof of duplication.

Public API
----------
find_duplicate_candidates(conn, ...) -> list[dict]
record_duplicate_candidates(conn, candidates) -> int
DEFAULT_* constants
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

import numpy as np

from core.embeddings import EMBEDDING_MODEL, EMBEDDING_DIM

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configurable candidate-generation thresholds (NOT proof of duplication)
# ---------------------------------------------------------------------------
DEFAULT_MAX_DISTANCE_M = 50.0
DEFAULT_MAX_TIME_DIFF_SECONDS = 2 * 3600          # ~2 hours
DEFAULT_SIMILARITY_THRESHOLD = 0.85

_CANDIDATE_STATUSES = ("PENDING_REVIEW", "CONFIRMED_DUPLICATE", "NOT_DUPLICATE")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_vector(raw) -> np.ndarray:
    """pgvector returns '[0.1,0.2,...]' text — parse to float32 array."""
    if isinstance(raw, (list, tuple)):
        return np.asarray(raw, dtype=np.float32)
    text = str(raw).strip().strip("[]")
    return np.asarray(text.split(","), dtype=np.float32)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def _temporal_diff_seconds(a_occurred, a_created, b_occurred, b_created):
    """
    Return (diff_seconds, basis) or (None, None) when no usable timestamps.

    Occurrence time is preferred ONLY when BOTH reports have it; otherwise
    submission (created_at) times are used and the basis is flagged so the
    distinction is never lost.
    """
    if a_occurred is not None and b_occurred is not None:
        return abs((a_occurred - b_occurred).total_seconds()), "occurrence_time"
    if a_created is not None and b_created is not None:
        return abs((a_created - b_created).total_seconds()), "submission_time"
    return None, None


# ---------------------------------------------------------------------------
# Candidate generation
# ---------------------------------------------------------------------------

def _fetch_spatial_pairs(conn, max_distance_m: float) -> list[dict]:
    """
    PostGIS prefilter: same-category report pairs within max_distance_m
    that both have an embedding for the ACTIVE model.
    """
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                a.report_id::text  AS a_id,
                b.report_id::text  AS b_id,
                a.category         AS a_category,
                b.category         AS b_category,
                a.created_at       AS a_created,
                a.incident_occurred_at AS a_occurred,
                b.created_at       AS b_created,
                b.incident_occurred_at AS b_occurred,
                ST_Distance(a.geom::geography, b.geom::geography) AS dist_m
            FROM community_reports a
            JOIN community_reports b
                ON  a.category = b.category
                AND a.report_id < b.report_id
                AND ST_DWithin(a.geom::geography, b.geom::geography, %s)
            JOIN report_embeddings ea
                ON  ea.report_id = a.report_id
                AND ea.embedding_model = %s
            JOIN report_embeddings eb
                ON  eb.report_id = b.report_id
                AND eb.embedding_model = %s
            WHERE a.geom IS NOT NULL AND b.geom IS NOT NULL;
            """,
            (max_distance_m, EMBEDDING_MODEL, EMBEDDING_MODEL),
        )
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]


def _fetch_embeddings(conn, report_ids: list[str]) -> dict[str, np.ndarray]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT report_id::text, embedding
            FROM report_embeddings
            WHERE embedding_model = %s
              AND report_id = ANY(%s::uuid[]);
            """,
            (EMBEDDING_MODEL, report_ids),
        )
        return {rid: _parse_vector(vec) for rid, vec in cur.fetchall()}


def find_duplicate_candidates(
    conn,
    max_distance_m: float = DEFAULT_MAX_DISTANCE_M,
    max_time_diff_seconds: float = DEFAULT_MAX_TIME_DIFF_SECONDS,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
) -> list[dict]:
    """
    Generate duplicate CANDIDATE pairs.  Returns a list of dicts; does NOT
    write anything — call record_duplicate_candidates() to persist.
    """
    pairs = _fetch_spatial_pairs(conn, max_distance_m)
    if not pairs:
        return []

    all_ids = sorted({p["a_id"] for p in pairs} | {p["b_id"] for p in pairs})
    embeddings = _fetch_embeddings(conn, all_ids)

    candidates = []
    for p in pairs:
        a_id, b_id = p["a_id"], p["b_id"]
        vec_a, vec_b = embeddings.get(a_id), embeddings.get(b_id)
        if vec_a is None or vec_b is None:
            continue  # defensive — prefilter already requires embeddings
        if vec_a.shape[0] != EMBEDDING_DIM or vec_b.shape[0] != EMBEDDING_DIM:
            logger.warning(
                "Embedding dim mismatch for pair %s/%s — skipping", a_id, b_id
            )
            continue

        # ── temporal gate ────────────────────────────────────────────
        diff_s, basis = _temporal_diff_seconds(
            p["a_occurred"], p["a_created"], p["b_occurred"], p["b_created"]
        )
        if diff_s is None or diff_s > max_time_diff_seconds:
            continue

        # ── semantic gate ────────────────────────────────────────────
        similarity = _cosine(vec_a, vec_b)
        if similarity < similarity_threshold:
            continue

        reasons = [
            "same_category",
            f"within_{int(max_distance_m)}m",
            f"temporal_within_{int(max_time_diff_seconds / 3600)}h_{basis}",
            f"semantic_similarity_{similarity:.3f}",
        ]

        candidates.append({
            "report_a_id":          a_id,
            "report_b_id":          b_id,
            "category":             p["a_category"],
            "semantic_similarity":  round(similarity, 4),
            "spatial_distance_m":   round(float(p["dist_m"]), 2),
            "time_difference_seconds": (
                round(diff_s, 1) if diff_s is not None else None
            ),
            "temporal_basis":       basis,
            "category_compatible":  p["a_category"] == p["b_category"],
            "reasons":              reasons,
        })

    logger.info(
        "Duplicate detection: %d spatial pairs → %d candidates "
        "(thresholds: %.0fm / %ds / sim>=%.2f)",
        len(pairs), len(candidates),
        max_distance_m, max_time_diff_seconds, similarity_threshold,
    )
    return candidates


def record_duplicate_candidates(conn, candidates: list[dict]) -> int:
    """
    Persist candidates as PENDING_REVIEW.  Re-detection refreshes metrics
    and reasons but NEVER touches status/review fields of existing rows.
    Returns number of rows inserted or updated.
    """
    if not candidates:
        return 0

    written = 0
    with conn.cursor() as cur:
        for c in candidates:
            cur.execute(
                """
                INSERT INTO duplicate_candidates (
                    report_a_id, report_b_id,
                    semantic_similarity, spatial_distance_m,
                    time_difference_seconds, temporal_basis,
                    category_compatible, reasons, status
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'PENDING_REVIEW')
                ON CONFLICT (report_a_id, report_b_id) DO UPDATE SET
                    semantic_similarity      = EXCLUDED.semantic_similarity,
                    spatial_distance_m       = EXCLUDED.spatial_distance_m,
                    time_difference_seconds  = EXCLUDED.time_difference_seconds,
                    temporal_basis           = EXCLUDED.temporal_basis,
                    category_compatible      = EXCLUDED.category_compatible,
                    reasons                  = EXCLUDED.reasons;
                    -- status / reviewed_* intentionally untouched
                """,
                (
                    c["report_a_id"], c["report_b_id"],
                    c["semantic_similarity"], c["spatial_distance_m"],
                    c["time_difference_seconds"], c["temporal_basis"],
                    c["category_compatible"], json.dumps(c["reasons"]),
                ),
            )
            written += cur.rowcount
    return written
