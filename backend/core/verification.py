"""
SafeHer AI — Milestone 8-B
backend/core/verification.py

Controlled internal verification workflow for community_reports.

Design constraints (no moderator authentication exists yet):
  • NOT exposed via any public HTTP endpoint — call sites are trusted
    internal scripts/CLIs only (see scripts/verify_report.py).
  • A verification decision must come from an explicitly supplied
    verifier identifier; nothing is inferred or fabricated.
  • State machine: PENDING -> VERIFIED | REJECTED only.
    VERIFIED is additionally restricted to source_type='community' so
    synthetic/test/unknown rows can never become eligible community
    incidents through this workflow.
  • Runs inside a single transaction; the report row is locked FOR UPDATE.

Public API
----------
verify_report(report_id, decision, verifier_id, conn=None) -> dict
"""

from __future__ import annotations

import logging

from core.routing_service import get_db_connection

logger = logging.getLogger(__name__)

VALID_DECISIONS = {"VERIFIED", "REJECTED"}


class VerificationError(Exception):
    """Raised when a verification request violates the workflow rules."""


def verify_report(
    report_id: str,
    decision: str,
    verifier_id: str,
    conn=None,
) -> dict:
    """
    Apply a verification decision to a single report.

    Parameters
    ----------
    report_id : str
        UUID of the community_reports row.
    decision : str
        'VERIFIED' or 'REJECTED' (case-insensitive).
    verifier_id : str
        Identifier of the reviewer (e.g. 'moderator:shivangi'). Required —
        recorded verbatim in verified_by together with verified_at=NOW().
    conn : psycopg2 connection, optional
        Reuse an existing connection/transaction; when omitted a new
        connection is opened, committed on success and rolled back on error.

    Returns
    -------
    dict with report_id, status, verified_by.

    Raises
    ------
    VerificationError on invalid decision, missing verifier, unknown
    report, invalid state transition, or VERIFIED on non-community source.
    """
    decision   = str(decision).strip().upper()
    verifier   = str(verifier_id).strip()

    if decision not in VALID_DECISIONS:
        raise VerificationError(
            f"Invalid decision '{decision}'. Must be one of {sorted(VALID_DECISIONS)}."
        )
    if not verifier:
        raise VerificationError("verifier_id is required — verification must be attributable.")

    own_conn = conn is None
    if own_conn:
        conn = get_db_connection()

    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT status, source_type
                FROM community_reports
                WHERE report_id = %s
                FOR UPDATE;
                """,
                (str(report_id),),
            )
            row = cur.fetchone()

            if row is None:
                raise VerificationError(f"Report {report_id} not found.")

            current_status, source_type = row[0], row[1]

            if current_status != "PENDING":
                raise VerificationError(
                    f"Invalid state transition: report is '{current_status}', "
                    "only PENDING reports can be verified or rejected."
                )

            if decision == "VERIFIED" and source_type != "community":
                raise VerificationError(
                    f"Cannot mark source_type='{source_type}' report as VERIFIED "
                    "community incident — only community-sourced reports are eligible."
                )

            cur.execute(
                """
                UPDATE community_reports
                SET    status      = %s,
                       verified_at = NOW(),
                       verified_by = %s
                WHERE  report_id   = %s;
                """,
                (decision, verifier, str(report_id)),
            )

        if own_conn:
            conn.commit()

        logger.info(
            "Report %s → %s (verified_by=%s)", report_id, decision, verifier
        )
        return {
            "report_id":  str(report_id),
            "status":     decision,
            "verified_by": verifier,
        }

    except Exception:
        if own_conn:
            conn.rollback()
        raise
    finally:
        if own_conn:
            conn.close()
