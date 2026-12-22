"""
SafeHer AI — Milestone 9
backend/core/duplicate_review.py

Human review workflow for duplicate_candidates.

States: PENDING_REVIEW -> CONFIRMED_DUPLICATE | NOT_DUPLICATE

Hard rules
----------
  • A review decision NEVER merges reports, deletes reports, changes
    community_reports.status / source_type / credibility, or touches
    verification or routing eligibility.
  • No public HTTP endpoint exists — reviews happen through trusted
    internal tooling (scripts/review_duplicate.py).  The reviewer id is
    self-asserted text, same limitation as the M8-B verifier CLI.

Public API
----------
review_candidate(candidate_id, decision, reviewer_id, notes=None, conn=None)
list_pending_candidates(conn, limit=100) -> list[dict]
"""

from __future__ import annotations

import logging

from core.routing_service import get_db_connection

logger = logging.getLogger(__name__)

VALID_REVIEW_DECISIONS = {"CONFIRMED_DUPLICATE", "NOT_DUPLICATE"}
REVIEWABLE_STATUS = "PENDING_REVIEW"


class ReviewError(Exception):
    """Raised when a review decision violates the workflow rules."""


def review_candidate(
    candidate_id: str,
    decision: str,
    reviewer_id: str,
    notes: str | None = None,
    conn=None,
) -> dict:
    """
    Record a human review decision for a duplicate candidate.

    Only PENDING_REVIEW candidates can be decided; decided candidates are
    final (no re-review transitions implemented).
    """
    decision = str(decision).strip().upper()
    reviewer = str(reviewer_id).strip()

    if decision not in VALID_REVIEW_DECISIONS:
        raise ReviewError(
            f"Invalid decision '{decision}'. Must be one of "
            f"{sorted(VALID_REVIEW_DECISIONS)}."
        )
    if not reviewer:
        raise ReviewError("reviewer_id is required — reviews must be attributable.")

    own_conn = conn is None
    if own_conn:
        conn = get_db_connection()

    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT status
                FROM duplicate_candidates
                WHERE candidate_id = %s
                FOR UPDATE;
                """,
                (str(candidate_id),),
            )
            row = cur.fetchone()
            if row is None:
                raise ReviewError(f"Duplicate candidate {candidate_id} not found.")

            current = row[0]
            if current != REVIEWABLE_STATUS:
                raise ReviewError(
                    f"Invalid review transition: candidate is '{current}', "
                    f"only '{REVIEWABLE_STATUS}' candidates can be reviewed."
                )

            cur.execute(
                """
                UPDATE duplicate_candidates
                SET    status       = %s,
                       reviewed_at  = NOW(),
                       reviewed_by  = %s,
                       review_notes = %s
                WHERE  candidate_id = %s;
                """,
                (decision, reviewer, notes, str(candidate_id)),
            )

        if own_conn:
            conn.commit()

        logger.info(
            "Duplicate candidate %s → %s (reviewer=%s)",
            candidate_id, decision, reviewer,
        )
        return {
            "candidate_id": str(candidate_id),
            "status":       decision,
            "reviewed_by":  reviewer,
        }

    except Exception:
        if own_conn:
            conn.rollback()
        raise
    finally:
        if own_conn:
            conn.close()


def list_pending_candidates(conn, limit: int = 100) -> list[dict]:
    """Return PENDING_REVIEW candidates with both report summaries."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                dc.candidate_id::text,
                dc.report_a_id::text,
                dc.report_b_id::text,
                dc.semantic_similarity,
                dc.spatial_distance_m,
                dc.time_difference_seconds,
                dc.temporal_basis,
                dc.reasons,
                dc.created_at,
                a.category   AS a_category,
                a.description AS a_description,
                b.category   AS b_category,
                b.description AS b_description
            FROM duplicate_candidates dc
            JOIN community_reports a ON a.report_id = dc.report_a_id
            JOIN community_reports b ON b.report_id = dc.report_b_id
            WHERE dc.status = 'PENDING_REVIEW'
            ORDER BY dc.created_at DESC
            LIMIT %s;
            """,
            (limit,),
        )
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]
