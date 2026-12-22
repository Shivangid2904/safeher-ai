"""
SafeHer AI — Milestone 8-B
backend/scripts/verify_report.py

Internal CLI for the controlled report-verification workflow.

There is NO public HTTP verification endpoint — moderator authentication
does not exist yet.  This script is the only supported way to transition a
report out of PENDING until an authenticated moderation surface is built.

Usage:
    cd backend
    python scripts/verify_report.py <report_id> --decision VERIFIED --verifier moderator:<name>
    python scripts/verify_report.py <report_id> --decision REJECTED --verifier moderator:<name>
"""

import sys
import os
import argparse
import logging

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from dotenv import load_dotenv
load_dotenv()

from core.verification import verify_report, VerificationError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify or reject a community report (internal use only)."
    )
    parser.add_argument("report_id", help="UUID of the report to decide on")
    parser.add_argument(
        "--decision",
        required=True,
        choices=["VERIFIED", "REJECTED"],
        help="Verification decision",
    )
    parser.add_argument(
        "--verifier",
        required=True,
        help="Verifier identifier, e.g. 'moderator:shivangi'",
    )
    args = parser.parse_args()

    try:
        result = verify_report(args.report_id, args.decision, args.verifier)
    except VerificationError as exc:
        logger.error("Verification refused: %s", exc)
        return 1

    logger.info("Done: %s", result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
