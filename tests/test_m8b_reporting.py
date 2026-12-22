"""
SafeHer AI — Milestone 8-B automated tests.

Covers:
  • Verified-only routing eligibility (source_type + status + 7-day window + 200 m)
  • Reporting API provenance handling and category normalisation
  • Internal verification workflow state machine
  • Response-shape regression for /api/reports*, /api/route, /api/route/analyze
  • Graph-cache immutability under incident processing

DB-backed tests run inside a transaction that is always rolled back —
the 204 existing demonstration rows are never modified.  API tests create
their own rows via POST /api/reports and delete them by report_id afterwards.

Run from repo root:
    python -m pytest tests/ -v
"""

import uuid
from datetime import datetime, timedelta, timezone

import pytest

from core.incident_engine import (
    ELIGIBLE_INCIDENTS_PREDICATE,
    calculate_decayed_penalty,
    get_active_incident_penalties,
)
from core.routing_service import get_db_connection
from api.reports import VALID_CATEGORIES, normalize_category


# ---------------------------------------------------------------------------
# Shared fixtures / helpers
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def client():
    """Flask test client (module-scoped: graph warm-up happens once)."""
    from app import create_app
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


@pytest.fixture
def conn():
    """DB connection whose transaction is ALWAYS rolled back at teardown."""
    c = get_db_connection()
    yield c
    c.rollback()
    c.close()


def _sample_edge_point(conn):
    """Return (u, v, lat, lon) for a point guaranteed on a real road edge."""
    with conn.cursor() as cur:
        cur.execute("""
            SELECT u, v,
                   ST_Y(ST_LineInterpolatePoint(geom, 0.5)),
                   ST_X(ST_LineInterpolatePoint(geom, 0.5))
            FROM road_edges
            LIMIT 1;
        """)
        u, v, lat, lon = cur.fetchone()
    return int(u), int(v), float(lat), float(lon)


def _insert_report(conn, *, source_type, status, lat, lon,
                   created_at=None, occurred_at=None,
                   category="harassment", description="pytest m8b report"):
    """Insert a report inside the current (rolled-back) transaction."""
    report_id = str(uuid.uuid4())
    if created_at is None:
        created_at = datetime.now(timezone.utc)
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO community_reports (
                report_id, category, severity, description, geom,
                initial_credibility, current_credibility, status,
                source_type, incident_occurred_at, created_at
            ) VALUES (
                %s, %s, 3, %s,
                ST_SetSRID(ST_MakePoint(%s, %s), 4326),
                1.0, 1.0, %s, %s, %s, %s
            );
            """,
            (report_id, category, description, lon, lat,
             status, source_type, occurred_at, created_at),
        )
    return report_id


NOW = datetime.now(timezone.utc)
OLD = NOW - timedelta(days=8)


# ---------------------------------------------------------------------------
# 1. Category normalisation (unit)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("raw,expected", [
    ("harassment", "harassment"),
    ("poor_lighting", "poor_lighting"),
    ("lighting_failure", "poor_lighting"),   # alias
    ("LIGHTING_FAILURE", "poor_lighting"),   # case-insensitive alias
    (" road_hazard ", "road_hazard"),        # trim + new category
    ("suspicious_activity", "suspicious_activity"),
    ("bogus", None),
    ("", None),
])
def test_normalize_category(raw, expected):
    assert normalize_category(raw) == expected


def test_valid_categories_include_road_hazard():
    assert "road_hazard" in VALID_CATEGORIES
    assert "poor_lighting" in VALID_CATEGORIES
    assert "lighting_failure" not in VALID_CATEGORIES  # alias, never stored


# ---------------------------------------------------------------------------
# 2. Routing eligibility matrix (integration, rolled back)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("source_type,status,created_at,expect_eligible", [
    ("synthetic", "PENDING",  NOW, False),
    ("synthetic", "VERIFIED", NOW, False),
    ("test",      "PENDING",  NOW, False),
    ("test",      "VERIFIED", NOW, False),
    ("unknown",   "PENDING",  NOW, False),
    ("unknown",   "VERIFIED", NOW, False),
    ("community", "PENDING",  NOW, False),
    ("community", "REJECTED", NOW, False),
    ("community", "VERIFIED", NOW, True),
    ("community", "VERIFIED", OLD, False),   # older than 7 days
])
def test_routing_eligibility_matrix(conn, source_type, status, created_at, expect_eligible):
    u, v, lat, lon = _sample_edge_point(conn)
    _insert_report(conn, source_type=source_type, status=status,
                   lat=lat, lon=lon, created_at=created_at)

    penalties = get_active_incident_penalties(conn)
    assert ((u, v) in penalties) is expect_eligible, (
        f"{source_type}/{status} age={created_at} → expected eligible={expect_eligible}"
    )


def test_eligibility_ignores_occurrence_time(conn):
    """Decay window keys off created_at (submission), not incident_occurred_at."""
    u, v, lat, lon = _sample_edge_point(conn)
    _insert_report(conn, source_type="community", status="VERIFIED",
                   lat=lat, lon=lon, created_at=NOW,
                   occurred_at=NOW - timedelta(days=30))
    penalties = get_active_incident_penalties(conn)
    assert (u, v) in penalties


def test_eligibility_respects_distance(conn):
    """A verified community report far outside the 200 m influence zone
    must not penalize the sampled edge."""
    u, v, lat, lon = _sample_edge_point(conn)
    _insert_report(conn, source_type="community", status="VERIFIED",
                   lat=16.60, lon=80.75, created_at=NOW)  # ~12 km away
    penalties = get_active_incident_penalties(conn)
    assert (u, v) not in penalties


def test_penalty_math_unchanged():
    """M8-B must not alter the distance/time-decay model."""
    assert calculate_decayed_penalty(25.0, 1.0) == 20.0     # <=50 m, fresh
    assert calculate_decayed_penalty(75.0, 1.0) == 12.0     # <=100 m
    assert calculate_decayed_penalty(150.0, 1.0) == 5.0     # <=200 m
    assert calculate_decayed_penalty(250.0, 1.0) == 0.0     # beyond range
    assert calculate_decayed_penalty(25.0, 48.0) == 14.0    # 0.7 decay
    assert calculate_decayed_penalty(25.0, 100.0) == 8.0    # 0.4 decay
    assert calculate_decayed_penalty(25.0, 200.0) == 0.0    # expired


def test_eligibility_predicate_contents():
    """Guard against accidental drift of the shared eligibility rule."""
    assert "source_type = 'community'" in ELIGIBLE_INCIDENTS_PREDICATE
    assert "status = 'VERIFIED'" in ELIGIBLE_INCIDENTS_PREDICATE
    assert "INTERVAL '7 days'" in ELIGIBLE_INCIDENTS_PREDICATE


# ---------------------------------------------------------------------------
# 3. Reporting API — provenance, categories, timestamps
# ---------------------------------------------------------------------------

def _base_payload(**over):
    payload = {
        "latitude": 16.5050,
        "longitude": 80.6460,
        "category": "harassment",
        "severity": 3,
        "description": "pytest m8b api report — safe to delete",
    }
    payload.update(over)
    return payload


def _post_and_cleanup(client, payload):
    """POST a report, yield response; always delete the created row."""
    resp = client.post("/api/reports", json=payload)
    rid = None
    if resp.status_code == 201:
        rid = resp.get_json().get("report_id")
    try:
        return resp
    finally:
        if rid:
            conn = get_db_connection()
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        "DELETE FROM community_reports WHERE report_id = %s;",
                        (rid,),
                    )
                conn.commit()
            finally:
                conn.close()


def _fetch_row(report_id):
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT category, status, source_type, verified_at, verified_by,
                       incident_occurred_at, initial_credibility, current_credibility
                FROM community_reports WHERE report_id = %s;
                """,
                (report_id,),
            )
            return cur.fetchone()
    finally:
        conn.close()


def test_api_valid_category_accepted(client):
    resp = _post_and_cleanup(client, _base_payload())
    assert resp.status_code == 201
    assert resp.get_json()["status"] == "PENDING"
    assert resp.get_json()["source_type"] == "community"


def test_api_lighting_failure_normalizes(client):
    resp = client.post("/api/reports", json=_base_payload(category="lighting_failure"))
    rid = resp.get_json()["report_id"] if resp.status_code == 201 else None
    try:
        assert resp.status_code == 201
        assert _fetch_row(rid)[0] == "poor_lighting"
    finally:
        if rid:
            conn = get_db_connection()
            with conn.cursor() as cur:
                cur.execute("DELETE FROM community_reports WHERE report_id=%s;", (rid,))
            conn.commit(); conn.close()


def test_api_road_hazard_accepted(client):
    resp = client.post("/api/reports", json=_base_payload(category="road_hazard"))
    rid = resp.get_json()["report_id"] if resp.status_code == 201 else None
    try:
        assert resp.status_code == 201
        assert _fetch_row(rid)[0] == "road_hazard"
    finally:
        if rid:
            conn = get_db_connection()
            with conn.cursor() as cur:
                cur.execute("DELETE FROM community_reports WHERE report_id=%s;", (rid,))
            conn.commit(); conn.close()


def test_api_invalid_category_rejected(client):
    resp = client.post("/api/reports", json=_base_payload(category="not_a_category"))
    assert resp.status_code == 400


def test_api_client_cannot_force_provenance_or_status(client):
    """Client-supplied source_type/status/verified_*/credibility are ignored —
    the server controls all of them."""
    resp = client.post("/api/reports", json=_base_payload(
        source_type="synthetic",
        status="VERIFIED",
        verified_by="attacker",
        verified_at="2026-01-01T00:00:00Z",
        initial_credibility=0.0,
        current_credibility=0.0,
    ))
    rid = resp.get_json()["report_id"] if resp.status_code == 201 else None
    try:
        assert resp.status_code == 201
        row = _fetch_row(rid)
        (category, status, source_type, verified_at,
         verified_by, occurred_at, init_cred, cur_cred) = row
        assert source_type == "community"
        assert status == "PENDING"
        assert verified_at is None and verified_by is None
        assert init_cred == 1.0 and cur_cred == 1.0
    finally:
        if rid:
            conn = get_db_connection()
            with conn.cursor() as cur:
                cur.execute("DELETE FROM community_reports WHERE report_id=%s;", (rid,))
            conn.commit(); conn.close()


def test_api_incident_occurred_at_accepted(client):
    resp = client.post("/api/reports", json=_base_payload(
        incident_occurred_at="2026-12-20T14:30:00+05:30"))
    rid = resp.get_json()["report_id"] if resp.status_code == 201 else None
    try:
        assert resp.status_code == 201
        occurred = _fetch_row(rid)[5]
        assert occurred is not None
        assert occurred.year == 2026 and occurred.month == 12 and occurred.day == 20
    finally:
        if rid:
            conn = get_db_connection()
            with conn.cursor() as cur:
                cur.execute("DELETE FROM community_reports WHERE report_id=%s;", (rid,))
            conn.commit(); conn.close()


def test_api_incident_occurred_at_future_rejected(client):
    future = (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()
    resp = client.post("/api/reports", json=_base_payload(incident_occurred_at=future))
    assert resp.status_code == 400


def test_api_incident_occurred_at_invalid_rejected(client):
    resp = client.post("/api/reports", json=_base_payload(incident_occurred_at="not-a-date"))
    assert resp.status_code == 400


# ---------------------------------------------------------------------------
# 4. Verification workflow (transaction rolled back)
# ---------------------------------------------------------------------------

def _insert_pending(conn, source_type="community", status="PENDING"):
    return _insert_report(conn, source_type=source_type, status=status,
                          lat=16.505, lon=80.646)


def _get_verification_fields(conn, report_id):
    with conn.cursor() as cur:
        cur.execute(
            "SELECT status, verified_at, verified_by FROM community_reports WHERE report_id=%s;",
            (report_id,),
        )
        return cur.fetchone()


def test_verify_report_happy_path(conn):
    from core.verification import verify_report
    rid = _insert_pending(conn)
    result = verify_report(rid, "VERIFIED", "moderator:test", conn=conn)
    assert result["status"] == "VERIFIED"
    status, verified_at, verified_by = _get_verification_fields(conn, rid)
    assert status == "VERIFIED"
    assert verified_at is not None
    assert verified_by == "moderator:test"


def test_verify_report_reject_path(conn):
    from core.verification import verify_report
    rid = _insert_pending(conn)
    verify_report(rid, "REJECTED", "moderator:test", conn=conn)
    status, verified_at, verified_by = _get_verification_fields(conn, rid)
    assert status == "REJECTED" and verified_at is not None


def test_verify_report_invalid_transition(conn):
    from core.verification import verify_report, VerificationError
    rid = _insert_pending(conn)
    verify_report(rid, "VERIFIED", "moderator:test", conn=conn)
    with pytest.raises(VerificationError):
        verify_report(rid, "REJECTED", "moderator:test", conn=conn)  # no longer PENDING


def test_verify_report_rejects_non_community_verified(conn):
    from core.verification import verify_report, VerificationError
    for st in ("synthetic", "test", "unknown"):
        rid = _insert_pending(conn, source_type=st)
        with pytest.raises(VerificationError):
            verify_report(rid, "VERIFIED", "moderator:test", conn=conn)
        # ...but REJECTED moderation is still allowed
        verify_report(rid, "REJECTED", "moderator:test", conn=conn)


def test_verify_report_bad_inputs(conn):
    from core.verification import verify_report, VerificationError
    rid = _insert_pending(conn)
    with pytest.raises(VerificationError):
        verify_report(rid, "MAYBE", "moderator:test", conn=conn)
    with pytest.raises(VerificationError):
        verify_report(rid, "VERIFIED", "  ", conn=conn)
    with pytest.raises(VerificationError):
        verify_report(str(uuid.uuid4()), "VERIFIED", "moderator:test", conn=conn)


def test_no_public_verification_endpoint(client):
    """No unauthenticated HTTP route may trigger verification.

    404 = no route; 405 = only the frontend static catch-all (GET) matched —
    in both cases no verification logic can run.
    """
    rid = str(uuid.uuid4())
    for path in (f"/api/reports/{rid}/verify", "/api/reports/verify",
                 "/api/verify", "/api/moderation/verify"):
        resp = client.post(path, json={"decision": "VERIFIED"})
        assert resp.status_code in (404, 405), (
            f"{path} unexpectedly exists ({resp.status_code})"
        )


# ---------------------------------------------------------------------------
# 5. Response-shape & engine regression
# ---------------------------------------------------------------------------

def test_reports_statistics_shape_compatible(client):
    resp = client.get("/api/reports/statistics")
    assert resp.status_code == 200
    data = resp.get_json()
    assert {"total_reports", "latest_report_timestamp",
            "reports_by_category", "reports_by_severity"} <= set(data.keys())
    # road_hazard now appears in category stats (value may be 0)
    assert "road_hazard" in data["reports_by_category"]
    assert data["total_reports"] == 204  # pre-existing rows untouched


def test_route_response_shape_compatible(client):
    resp = client.post("/api/route", json={
        "start_lat": 16.5055, "start_lon": 80.6460,
        "end_lat": 16.5075, "end_lon": 80.6500, "mode": "balanced",
    })
    assert resp.status_code == 200
    data = resp.get_json()
    for key in ("distance_meters", "node_count", "route_nodes",
                "average_route_risk", "effective_average_risk",
                "incident_reports_near_route", "high_risk_zones",
                "nearby_safe_havens", "geojson"):
        assert key in data, f"missing route key: {key}"


def test_route_analyze_response_shape_compatible(client):
    resp = client.post("/api/route/analyze", json={
        "start_lat": 16.5055, "start_lon": 80.6460,
        "end_lat": 16.5075, "end_lon": 80.6500, "mode": "safest",
    })
    assert resp.status_code == 200
    data = resp.get_json()
    assert "route" in data and "analysis" in data
    for key in ("safety_score", "safety_level", "confidence",
                "positive_factors", "negative_factors", "recommendations"):
        assert key in data["analysis"], f"missing analysis key: {key}"


def test_graph_cache_not_mutated_by_routing():
    """compute_shortest_path must never modify the cached NetworkX graph."""
    from core.routing_service import get_graph, compute_shortest_path
    G = get_graph()
    before = {(u, v): dict(d) for u, v, d in G.edges(data=True)}
    u, v = next(iter(G.edges()))
    compute_shortest_path(u, v, G, mode="safest")
    after = {(u, v): dict(d) for u, v, d in G.edges(data=True)}
    assert before == after
