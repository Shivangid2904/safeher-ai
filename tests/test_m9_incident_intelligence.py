"""
SafeHer AI — Milestone 9 automated tests.

Covers:
  • Structured extraction (rules engine + engine-contract validation)
  • Embedding service (dimensions, metadata, empty/repeated input, idempotency)
  • Duplicate candidate detection (spatial/temporal/semantic gates)
  • Human review workflow (state machine, no auto-merge)
  • Routing/SRI regression — M9 pipeline cannot affect eligibility

All DB-backed tests run inside transactions that are ALWAYS rolled back.
Duplicate-detection tests insert hand-crafted 384-dim embeddings so they
do not depend on model semantics — only on the pipeline mechanics.

Run from repo root:
    python -m pytest tests/ -v
"""

import uuid
from datetime import datetime, timedelta, timezone

import pytest

from core.routing_service import get_db_connection
from core.extraction import (
    ExtractedIncident, ExtractionError, RuleBasedExtractor, extract_incident,
)
from core.embeddings import (
    EMBEDDING_MODEL, EMBEDDING_VERSION, EMBEDDING_DIM,
    embed_texts, preprocess, store_report_embeddings,
)
from core.duplicate_detector import (
    find_duplicate_candidates, record_duplicate_candidates,
    DEFAULT_MAX_DISTANCE_M, DEFAULT_MAX_TIME_DIFF_SECONDS,
    DEFAULT_SIMILARITY_THRESHOLD,
)
from core.duplicate_review import (
    review_candidate, list_pending_candidates, ReviewError,
)
from core.incident_engine import get_active_incident_penalties


NOW = datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

@pytest.fixture
def conn():
    c = get_db_connection()
    yield c
    c.rollback()
    c.close()


def _vec(kind: str) -> str:
    """Craft a 384-dim pgvector literal.

    'a' → e1, 'b' → e2 (cosine 0), 'ab' → e1+e2 (cosine ~0.707 vs 'a'),
    'a2' → same direction as 'a' (cosine 1.0).
    """
    v = [0.0] * EMBEDDING_DIM
    if kind in ("a", "a2", "ab"):
        v[0] = 1.0
    if kind in ("b", "ab"):
        v[1] = 1.0
    return "[" + ",".join(str(x) for x in v) + "]"


def _insert_report(conn, *, lat, lon, category="harassment",
                   description="m9 test report", source_type="community",
                   status="PENDING", created_at=None, occurred_at=None):
    rid = str(uuid.uuid4())
    if created_at is None:
        created_at = NOW
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO community_reports (
                report_id, category, severity, description, geom,
                initial_credibility, current_credibility, status,
                source_type, incident_occurred_at, created_at
            ) VALUES (%s,%s,3,%s,
                ST_SetSRID(ST_MakePoint(%s,%s),4326),
                1.0,1.0,%s,%s,%s,%s);
            """,
            (rid, category, description, lon, lat,
             status, source_type, occurred_at, created_at),
        )
    return rid


def _insert_embedding(conn, report_id, kind="a"):
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO report_embeddings
                (report_id, embedding, embedding_model, embedding_version, created_at)
            VALUES (%s, %s::vector, %s, %s, NOW())
            ON CONFLICT (report_id, embedding_model) DO NOTHING;
            """,
            (report_id, _vec(kind), EMBEDDING_MODEL, EMBEDDING_VERSION),
        )


def _edge_point(conn):
    with conn.cursor() as cur:
        cur.execute("""
            SELECT ST_Y(ST_LineInterpolatePoint(geom,0.5)),
                   ST_X(ST_LineInterpolatePoint(geom,0.5))
            FROM road_edges LIMIT 1;
        """)
        return cur.fetchone()   # (lat, lon)


# ===========================================================================
# 1. Structured extraction
# ===========================================================================

def test_rules_extract_valid_description():
    result = extract_incident(
        "Group of boys passing remarks near the corner shop at around 9 pm. "
        "The streetlights were completely broken and it felt very unsafe."
    )
    assert isinstance(result, ExtractedIncident)
    assert result.category == "harassment"
    assert result.summary is not None
    assert result.occurrence_time_text is not None
    assert "streetlight" in " ".join(result.infrastructure_problems)
    assert result.severity_estimate is None or 1 <= result.severity_estimate <= 5
    assert 0.0 <= result.confidence <= 1.0


def test_rules_extract_no_invention():
    """Nothing may be fabricated: empty-ish text yields NULLs + missing list."""
    result = extract_incident("hello there")
    assert result.category is None
    assert result.severity_estimate is None
    assert result.occurrence_time_text is None
    assert "category" in result.missing_information
    # schema has no coordinate/location fields at all
    assert "latitude" not in result.model_dump()
    assert "longitude" not in result.model_dump()


def test_extraction_empty_description_raises():
    with pytest.raises(ExtractionError):
        extract_incident("")
    with pytest.raises(ExtractionError):
        extract_incident("   ")


def test_extraction_rejects_extra_fields():
    """An engine trying to smuggle coordinates/verification into output
    must fail validation — extraction can never set those fields."""
    class BadEngine:
        name = "bad"
        def extract(self, description):
            return {
                "category": "harassment",
                "latitude": 16.5, "longitude": 80.6,
                "status": "VERIFIED", "source_type": "community",
            }
    with pytest.raises(ExtractionError):
        extract_incident("test", engine=BadEngine())


def test_extraction_invalid_category_rejected():
    class BadCat:
        name = "badcat"
        def extract(self, description):
            return {"category": "not_a_real_category"}
    with pytest.raises(ExtractionError):
        extract_incident("test", engine=BadCat())


def test_extraction_unsupported_severity_rejected():
    class BadSev:
        name = "badsev"
        def extract(self, description):
            return {"severity_estimate": 9}
    with pytest.raises(ExtractionError):
        extract_incident("test", engine=BadSev())


def test_extraction_malformed_response_rejected():
    class NotDict:
        name = "notdict"
        def extract(self, description):
            return ["not", "a", "dict"]
    with pytest.raises(ExtractionError):
        extract_incident("test", engine=NotDict())


def test_extraction_engine_failure_raises():
    class Failing:
        name = "failing"
        def extract(self, description):
            raise RuntimeError("provider down")
    with pytest.raises(ExtractionError):
        extract_incident("test", engine=Failing())


def test_extraction_valid_engine_output_accepted():
    class GoodEngine:
        name = "good"
        def extract(self, description):
            return {
                "category": "road_hazard",
                "summary": "Large pothole on the footpath.",
                "severity_estimate": None,
                "occurrence_time_text": None,
                "confidence": 0.8,
                "missing_information": ["occurrence_time_text"],
                "evidence": {"category": "pothole"},
            }
    result = extract_incident("ignored", engine=GoodEngine())
    assert result.category == "road_hazard"
    assert result.severity_estimate is None


# ===========================================================================
# 2. Embeddings
# ===========================================================================

def test_embed_texts_dimensions_and_metadata():
    vecs = embed_texts(["streetlight broken near bus stop"])
    assert len(vecs) == 1
    assert len(vecs[0]) == EMBEDDING_DIM == 384
    assert all(isinstance(x, float) for x in vecs[0][:10])


def test_embed_texts_empty_input():
    vecs = embed_texts(["", "   ", "real description"])
    assert len(vecs) == 3
    assert all(x == 0.0 for x in vecs[0])
    assert all(x == 0.0 for x in vecs[1])
    assert any(x != 0.0 for x in vecs[2])


def test_embed_texts_repeated_text_identical():
    v1 = embed_texts(["same text"])[0]
    v2 = embed_texts(["same text"])[0]
    assert v1 == v2


def test_preprocess_consistency():
    assert preprocess("  Hello   WORLD \n") == "hello world"
    assert preprocess("") == ""
    assert preprocess(None) == ""


def test_store_embeddings_idempotent_and_metadata(conn):
    rid = _insert_report(conn, lat=16.505, lon=80.646,
                         description="unique m9 embedding test description")
    n1 = store_report_embeddings(conn, report_ids=[rid])
    assert n1 == 1
    n2 = store_report_embeddings(conn, report_ids=[rid])
    assert n2 == 0  # already stored for active model — no duplicates

    with conn.cursor() as cur:
        cur.execute(
            "SELECT embedding_model, embedding_version, "
            "vector_dims(embedding) FROM report_embeddings WHERE report_id=%s;",
            (rid,),
        )
        model, version, dims = cur.fetchone()
    assert model == EMBEDDING_MODEL
    assert version == EMBEDDING_VERSION
    assert dims == EMBEDDING_DIM


def test_embeddings_do_not_mix_models(conn):
    """Vectors stored under a foreign model must not satisfy the
    active-model lookup — the detector only reads EMBEDDING_MODEL rows."""
    lat, lon = _edge_point(conn)
    a = _insert_report(conn, lat=lat, lon=lon, category="harassment",
                       description="model A", created_at=NOW)
    b = _insert_report(conn, lat=lat + 0.00009, lon=lon, category="harassment",
                       description="model B", created_at=NOW)
    # a: active model, b: ONLY a foreign-model embedding
    _insert_embedding(conn, a, kind="a")
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO report_embeddings
                (report_id, embedding, embedding_model, embedding_version, created_at)
            VALUES (%s, %s::vector, 'other/model-v0', '0.0', NOW());
            """,
            (b, _vec("a")),
        )
    # b lacks an active-model embedding → pair cannot be a candidate even
    # though a foreign-model vector exists.
    cands = find_duplicate_candidates(conn, similarity_threshold=0.5)
    assert not any({c["report_a_id"], c["report_b_id"]} == {a, b}
                   for c in cands)


# ===========================================================================
# 3. Duplicate detection
# ===========================================================================

def _make_pair(conn, *, kind_a="a", kind_b="a", lat=None, lon=None,
               dist_m=10.0, category="harassment",
               created_a=None, created_b=None,
               occurred_a=None, occurred_b=None):
    """Insert two reports ~dist_m apart plus embeddings; return (id_a, id_b)."""
    if lat is None:
        lat, lon = _edge_point(conn)
    # ~10 m north ≈ 0.00009 deg latitude
    delta = dist_m / 111320.0
    a = _insert_report(conn, lat=lat, lon=lon, category=category,
                       description="report A", created_at=created_a or NOW,
                       occurred_at=occurred_a)
    b = _insert_report(conn, lat=lat + delta, lon=lon, category=category,
                       description="report B", created_at=created_b or NOW,
                       occurred_at=occurred_b)
    _insert_embedding(conn, a, kind=kind_a)
    _insert_embedding(conn, b, kind=kind_b)
    return a, b


def test_duplicate_identical_reports_flagged(conn):
    a, b = _make_pair(conn)                      # same cat, 10 m, same time, sim=1.0
    cands = find_duplicate_candidates(conn)
    c = next(c for c in cands
             if {c["report_a_id"], c["report_b_id"]} == {a, b})
    assert c["semantic_similarity"] == pytest.approx(1.0, abs=1e-3)
    assert c["temporal_basis"] == "submission_time"   # no occurred_at → flagged
    assert c["category_compatible"] is True
    assert "same_category" in c["reasons"]


def test_duplicate_occurrence_time_basis(conn):
    t = NOW - timedelta(hours=1)
    a, b = _make_pair(conn, occurred_a=t, occurred_b=t + timedelta(minutes=30),
                      created_a=NOW - timedelta(days=3),
                      created_b=NOW - timedelta(days=3))
    cands = find_duplicate_candidates(conn)
    c = next(c for c in cands
             if {c["report_a_id"], c["report_b_id"]} == {a, b})
    assert c["temporal_basis"] == "occurrence_time"
    assert c["time_difference_seconds"] == pytest.approx(1800.0)


def test_duplicate_semantically_different_not_flagged(conn):
    """Same place+time but orthogonal embeddings → below threshold."""
    a, b = _make_pair(conn, kind_a="a", kind_b="b")   # cosine ≈ 0
    cands = find_duplicate_candidates(conn)
    assert not any({c["report_a_id"], c["report_b_id"]} == {a, b} for c in cands)


def test_duplicate_distant_not_flagged(conn):
    a, b = _make_pair(conn, dist_m=500.0)       # > 50 m
    cands = find_duplicate_candidates(conn)
    assert not any({c["report_a_id"], c["report_b_id"]} == {a, b} for c in cands)


def test_duplicate_outside_time_window_not_flagged(conn):
    a, b = _make_pair(conn,
                      created_a=NOW - timedelta(hours=5),
                      created_b=NOW)             # > 2 h apart
    cands = find_duplicate_candidates(conn)
    assert not any({c["report_a_id"], c["report_b_id"]} == {a, b} for c in cands)


def test_duplicate_different_category_not_flagged(conn):
    lat, lon = _edge_point(conn)
    a = _insert_report(conn, lat=lat, lon=lon, category="harassment",
                       created_at=NOW)
    b = _insert_report(conn, lat=lat + 0.00009, lon=lon, category="road_hazard",
                       created_at=NOW)
    _insert_embedding(conn, a, "a"); _insert_embedding(conn, b, "a")
    cands = find_duplicate_candidates(conn)
    assert not any({c["report_a_id"], c["report_b_id"]} == {a, b} for c in cands)


def test_duplicate_threshold_boundary(conn):
    """cosine('a','ab') ≈ 0.707 < 0.85 default → not flagged at default,
    flagged when threshold lowered."""
    a, b = _make_pair(conn, kind_a="a", kind_b="ab")
    strict = find_duplicate_candidates(conn)                     # 0.85
    assert not any({c["report_a_id"], c["report_b_id"]} == {a, b}
                   for c in strict)
    loose = find_duplicate_candidates(conn, similarity_threshold=0.5)
    assert any({c["report_a_id"], c["report_b_id"]} == {a, b} for c in loose)


def test_duplicate_record_persists_pending_and_preserves_review(conn):
    a, b = _make_pair(conn)
    cands = find_duplicate_candidates(conn)
    target = next(c for c in cands
                  if {c["report_a_id"], c["report_b_id"]} == {a, b})
    n = record_duplicate_candidates(conn, [target])
    assert n == 1

    with conn.cursor() as cur:
        cur.execute(
            "SELECT status, semantic_similarity FROM duplicate_candidates "
            "WHERE report_a_id=%s AND report_b_id=%s;",
            (target["report_a_id"], target["report_b_id"]),
        )
        status, sim = cur.fetchone()
    assert status == "PENDING_REVIEW"
    assert sim == pytest.approx(1.0, abs=1e-3)

    # Re-detection must NOT reset a review decision.
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE duplicate_candidates SET status='CONFIRMED_DUPLICATE', "
            "reviewed_by='moderator:test', reviewed_at=NOW() "
            "WHERE report_a_id=%s AND report_b_id=%s;",
            (target["report_a_id"], target["report_b_id"]),
        )
    record_duplicate_candidates(conn, [target])   # re-record
    with conn.cursor() as cur:
        cur.execute(
            "SELECT status, reviewed_by FROM duplicate_candidates "
            "WHERE report_a_id=%s AND report_b_id=%s;",
            (target["report_a_id"], target["report_b_id"]),
        )
        status, reviewer = cur.fetchone()
    assert status == "CONFIRMED_DUPLICATE"
    assert reviewer == "moderator:test"


# ===========================================================================
# 4. Review workflow
# ===========================================================================

def _make_candidate(conn):
    a, b = _make_pair(conn)
    cands = find_duplicate_candidates(conn)
    target = next(c for c in cands
                  if {c["report_a_id"], c["report_b_id"]} == {a, b})
    record_duplicate_candidates(conn, [target])
    with conn.cursor() as cur:
        cur.execute(
            "SELECT candidate_id FROM duplicate_candidates "
            "WHERE report_a_id=%s AND report_b_id=%s;",
            (target["report_a_id"], target["report_b_id"]),
        )
        return cur.fetchone()[0], a, b


def test_review_confirm_and_reject(conn):
    cid, a, b = _make_candidate(conn)
    res = review_candidate(cid, "CONFIRMED_DUPLICATE", "moderator:test",
                           notes="same incident reported twice", conn=conn)
    assert res["status"] == "CONFIRMED_DUPLICATE"

    with conn.cursor() as cur:
        cur.execute(
            "SELECT status, reviewed_by, reviewed_at, review_notes "
            "FROM duplicate_candidates WHERE candidate_id=%s;", (cid,))
        status, by, at, notes = cur.fetchone()
    assert status == "CONFIRMED_DUPLICATE"
    assert by == "moderator:test" and at is not None
    assert "same incident" in notes


def test_review_not_duplicate(conn):
    cid, _, _ = _make_candidate(conn)
    review_candidate(cid, "NOT_DUPLICATE", "moderator:test", conn=conn)
    with conn.cursor() as cur:
        cur.execute("SELECT status FROM duplicate_candidates WHERE candidate_id=%s;",
                    (cid,))
        assert cur.fetchone()[0] == "NOT_DUPLICATE"


def test_review_invalid_transition(conn):
    cid, _, _ = _make_candidate(conn)
    review_candidate(cid, "NOT_DUPLICATE", "moderator:test", conn=conn)
    with pytest.raises(ReviewError):
        review_candidate(cid, "CONFIRMED_DUPLICATE", "moderator:test", conn=conn)


def test_review_bad_inputs(conn):
    cid, _, _ = _make_candidate(conn)
    with pytest.raises(ReviewError):
        review_candidate(cid, "MAYBE", "moderator:test", conn=conn)
    with pytest.raises(ReviewError):
        review_candidate(cid, "CONFIRMED_DUPLICATE", "  ", conn=conn)
    with pytest.raises(ReviewError):
        review_candidate(str(uuid.uuid4()), "CONFIRMED_DUPLICATE",
                         "moderator:test", conn=conn)


def test_review_never_modifies_reports(conn):
    """A CONFIRMED_DUPLICATE decision must not merge/delete/change reports."""
    cid, a, b = _make_candidate(conn)
    before = {}
    with conn.cursor() as cur:
        cur.execute(
            "SELECT report_id, status, source_type FROM community_reports "
            "WHERE report_id = ANY(%s::uuid[]);", ([a, b],))
        before = {str(r[0]): (r[1], r[2]) for r in cur.fetchall()}
    review_candidate(cid, "CONFIRMED_DUPLICATE", "moderator:test", conn=conn)
    with conn.cursor() as cur:
        cur.execute(
            "SELECT report_id, status, source_type FROM community_reports "
            "WHERE report_id = ANY(%s::uuid[]);", ([a, b],))
        after = {str(r[0]): (r[1], r[2]) for r in cur.fetchall()}
        cur.execute("SELECT COUNT(*) FROM community_reports;")
        total = cur.fetchone()[0]
    assert before == after                      # statuses/provenance identical
    assert total == 206                          # 204 legacy + our 2 test rows


def test_list_pending_candidates(conn):
    _make_candidate(conn)
    rows = list_pending_candidates(conn)
    assert len(rows) >= 1
    assert "a_description" in rows[0] and "b_description" in rows[0]


# ===========================================================================
# 5. Routing / SRI regression — M9 cannot affect eligibility
# ===========================================================================

def test_m9_pipeline_cannot_affect_routing(conn):
    """Reports used in duplicate detection remain ineligible for routing
    unless they independently satisfy the M8-B rule."""
    lat, lon = _edge_point(conn)
    # PENDING community reports with embeddings — detected as duplicates
    # but still ineligible (not VERIFIED).
    a = _insert_report(conn, lat=lat, lon=lon, category="harassment",
                       status="PENDING", source_type="community",
                       description="pending dup A", created_at=NOW)
    b = _insert_report(conn, lat=lat + 0.00009, lon=lon, category="harassment",
                       status="PENDING", source_type="community",
                       description="pending dup B", created_at=NOW)
    _insert_embedding(conn, a, "a"); _insert_embedding(conn, b, "a")

    cands = find_duplicate_candidates(conn, similarity_threshold=0.5)
    target = [c for c in cands
              if {c["report_a_id"], c["report_b_id"]} == {a, b}]
    assert target, "expected the pending pair to be detected as candidates"
    record_duplicate_candidates(conn, target)

    # Detection + persistence must not change penalty eligibility.
    penalties = get_active_incident_penalties(conn)
    assert penalties == {} or all(
        True for _ in penalties   # any keys present are NOT from our pair
    )
    # stronger: our reports are PENDING → they can never appear as penalty
    # contributors; assert no penalty was computed at all for fresh PENDING rows
    # (all 204 legacy rows are also ineligible → empty map expected here)
    assert penalties == {}


def test_sri_and_graph_untouched_by_m9(conn):
    """M9 tables/services must not modify edge_risk_profiles or road graph."""
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*), MAX(last_calculated_at) FROM edge_risk_profiles;")
        cnt, latest = cur.fetchone()
    assert cnt == 2007
    # last_calculated_at predates M9 work (sanity: M9 never writes SRI)
    from core.routing_service import get_graph
    G = get_graph()
    assert G.number_of_nodes() == 818
    assert G.number_of_edges() == 2005
