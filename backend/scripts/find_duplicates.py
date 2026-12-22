"""
SafeHer AI — Milestone 9
backend/scripts/find_duplicates.py

Run spatial-temporal-semantic duplicate detection and persist candidates
as PENDING_REVIEW.  Detection NEVER modifies reports — it only writes
candidate rows for human review.

Usage:
    cd backend
    python scripts/find_duplicates.py
    python scripts/find_duplicates.py --max-distance 50 --max-hours 2 --min-similarity 0.85
"""

import sys
import os
import argparse
import logging

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from dotenv import load_dotenv
load_dotenv()

from core.routing_service import get_db_connection
from core.duplicate_detector import (
    find_duplicate_candidates,
    record_duplicate_candidates,
    DEFAULT_MAX_DISTANCE_M,
    DEFAULT_MAX_TIME_DIFF_SECONDS,
    DEFAULT_SIMILARITY_THRESHOLD,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description="Detect duplicate report candidates.")
    parser.add_argument("--max-distance", type=float, default=DEFAULT_MAX_DISTANCE_M,
                        help="metres (default 50)")
    parser.add_argument("--max-hours", type=float,
                        default=DEFAULT_MAX_TIME_DIFF_SECONDS / 3600,
                        help="temporal window in hours (default 2)")
    parser.add_argument("--min-similarity", type=float,
                        default=DEFAULT_SIMILARITY_THRESHOLD,
                        help="cosine similarity threshold (default 0.85)")
    args = parser.parse_args()

    conn = get_db_connection()
    try:
        candidates = find_duplicate_candidates(
            conn,
            max_distance_m=args.max_distance,
            max_time_diff_seconds=args.max_hours * 3600,
            similarity_threshold=args.min_similarity,
        )
        written = record_duplicate_candidates(conn, candidates)
        conn.commit()
        logger.info("Persisted %d duplicate candidate(s) as PENDING_REVIEW.", written)
        for c in candidates[:20]:
            logger.info(
                "  %s ↔ %s  sim=%.3f dist=%.1fm dt=%ss cat=%s",
                c["report_a_id"][:8], c["report_b_id"][:8],
                c["semantic_similarity"], c["spatial_distance_m"],
                c["time_difference_seconds"], c["category"],
            )
        return 0
    except Exception as exc:
        conn.rollback()
        logger.exception("Duplicate detection failed: %s", exc)
        return 1
    finally:
        conn.close()


if __name__ == "__main__":
    sys.exit(main())
