"""
SafeHer AI — Milestone 9
backend/scripts/create_incident_intelligence_tables.py

Idempotent migration creating the M9 incident-intelligence schema:

  • CREATE EXTENSION vector            — pgvector (requires the M9 image)
  • report_embeddings                  — per-report semantic vectors
  • duplicate_candidates               — human-reviewable duplicate pairs

Safe to run multiple times.  Rollback: see research/milestone_9_implementation_report.md
(drop the two tables + DROP EXTENSION vector; community_reports untouched).

Usage:
    cd backend
    python scripts/create_incident_intelligence_tables.py
"""

import sys
import os
import logging

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from dotenv import load_dotenv
load_dotenv()

from core.routing_service import get_db_connection
from core.embeddings import EMBEDDING_DIM

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def migrate() -> None:
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            logger.info("Ensuring pgvector extension…")
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")

            logger.info("Creating report_embeddings…")
            cur.execute(f"""
                CREATE TABLE IF NOT EXISTS report_embeddings (
                    report_id          UUID          NOT NULL
                        REFERENCES community_reports(report_id)
                        ON DELETE CASCADE,
                    embedding          vector({EMBEDDING_DIM}) NOT NULL,
                    embedding_model    VARCHAR(100)  NOT NULL,
                    embedding_version  VARCHAR(50),
                    created_at         TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
                    PRIMARY KEY (report_id, embedding_model)
                );
            """)

            logger.info("Creating duplicate_candidates…")
            cur.execute("""
                CREATE TABLE IF NOT EXISTS duplicate_candidates (
                    candidate_id           UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                    report_a_id            UUID NOT NULL
                        REFERENCES community_reports(report_id) ON DELETE CASCADE,
                    report_b_id            UUID NOT NULL
                        REFERENCES community_reports(report_id) ON DELETE CASCADE,
                    semantic_similarity    DOUBLE PRECISION,
                    spatial_distance_m     DOUBLE PRECISION,
                    time_difference_seconds DOUBLE PRECISION,
                    temporal_basis         VARCHAR(20),
                    category_compatible    BOOLEAN,
                    reasons                JSONB,
                    status                 VARCHAR(20) NOT NULL DEFAULT 'PENDING_REVIEW'
                        CHECK (status IN ('PENDING_REVIEW','CONFIRMED_DUPLICATE','NOT_DUPLICATE')),
                    created_at             TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    reviewed_at            TIMESTAMPTZ,
                    reviewed_by            VARCHAR(100),
                    review_notes           TEXT,
                    CHECK (report_a_id <> report_b_id),
                    UNIQUE (report_a_id, report_b_id)
                );
            """)

            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_dup_candidates_status
                    ON duplicate_candidates (status);
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_report_embeddings_model
                    ON report_embeddings (embedding_model);
            """)

            # ── verification ────────────────────────────────────────────
            cur.execute("""
                SELECT
                    (SELECT COUNT(*) FROM report_embeddings)      AS embeddings,
                    (SELECT COUNT(*) FROM duplicate_candidates)   AS candidates;
            """)
            emb_count, cand_count = cur.fetchone()

        conn.commit()
        logger.info("Migration complete: report_embeddings=%d, duplicate_candidates=%d",
                    emb_count, cand_count)

    except Exception as exc:
        conn.rollback()
        logger.exception("Migration failed — rolled back: %s", exc)
        raise
    finally:
        conn.close()


if __name__ == "__main__":
    migrate()
