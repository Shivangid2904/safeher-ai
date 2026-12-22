"""
SafeHer AI — Milestone 9
backend/scripts/review_duplicate.py

Internal CLI for the human duplicate-review workflow.

  --list    show PENDING_REVIEW candidates
  --candidate-id <uuid> --decision CONFIRMED_DUPLICATE|NOT_DUPLICATE
           --reviewer moderator:<name> [--notes "..."]

No public HTTP endpoint exists; reviewer identity is self-asserted
(same limitation as scripts/verify_report.py — no moderator auth yet).
A review decision NEVER merges/deletes reports or changes verification.

Usage:
    cd backend
    python scripts/review_duplicate.py --list
    python scripts/review_duplicate.py --candidate-id <uuid> \
        --decision CONFIRMED_DUPLICATE --reviewer moderator:shivangi
"""

import sys
import os
import argparse
import logging

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from dotenv import load_dotenv
load_dotenv()

from core.routing_service import get_db_connection
from core.duplicate_review import (
    review_candidate, list_pending_candidates, ReviewError,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def _list_pending() -> int:
    conn = get_db_connection()
    try:
        rows = list_pending_candidates(conn)
        if not rows:
            logger.info("No PENDING_REVIEW duplicate candidates.")
            return 0
        for r in rows:
            logger.info(
                "candidate=%s  sim=%.3f dist=%.1fm dt=%ss basis=%s reasons=%s",
                r["candidate_id"], r["semantic_similarity"],
                r["spatial_distance_m"], r["time_difference_seconds"],
                r["temporal_basis"], r["reasons"],
            )
            logger.info("    A[%s]: %s", r["a_category"], (r["a_description"] or "")[:90])
            logger.info("    B[%s]: %s", r["b_category"], (r["b_description"] or "")[:90])
        return 0
    finally:
        conn.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Review duplicate candidates.")
    parser.add_argument("--list", action="store_true", help="List pending candidates")
    parser.add_argument("--candidate-id")
    parser.add_argument("--decision",
                        choices=["CONFIRMED_DUPLICATE", "NOT_DUPLICATE"])
    parser.add_argument("--reviewer")
    parser.add_argument("--notes", default=None)
    args = parser.parse_args()

    if args.list:
        return _list_pending()

    if not (args.candidate_id and args.decision and args.reviewer):
        parser.error("review requires --candidate-id, --decision and --reviewer "
                     "(or use --list)")

    try:
        result = review_candidate(
            args.candidate_id, args.decision, args.reviewer, notes=args.notes
        )
    except ReviewError as exc:
        logger.error("Review refused: %s", exc)
        return 1

    logger.info("Done: %s", result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
