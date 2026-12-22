"""
SafeHer AI — Milestone 9
backend/scripts/backfill_embeddings.py

Generate pgvector embeddings for all community_reports that lack one for
the active model (BAAI/bge-small-en-v1.5).  Idempotent — safe to re-run;
existing vectors for the active model are skipped.

Usage:
    cd backend
    python scripts/backfill_embeddings.py [report_id ...]
"""

import sys
import os
import logging

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from dotenv import load_dotenv
load_dotenv()

from core.routing_service import get_db_connection
from core.embeddings import store_report_embeddings, EMBEDDING_MODEL, EMBEDDING_VERSION

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def main() -> int:
    report_ids = sys.argv[1:] or None
    conn = get_db_connection()
    try:
        stored = store_report_embeddings(conn, report_ids=report_ids)
        conn.commit()
        logger.info(
            "Done. Stored %d embeddings (model=%s v%s).",
            stored, EMBEDDING_MODEL, EMBEDDING_VERSION,
        )
        return 0
    except Exception as exc:
        conn.rollback()
        logger.exception("Embedding backfill failed: %s", exc)
        return 1
    finally:
        conn.close()


if __name__ == "__main__":
    sys.exit(main())
