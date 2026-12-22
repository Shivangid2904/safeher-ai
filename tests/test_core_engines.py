"""
SafeHer AI — freeze milestone: deterministic engine unit tests.

Pure-function coverage for the three stateless engines that had no direct
tests before the freeze:

  • core/sri_engine.calculate_edge_risk_profile  — deterministic SRI
  • core/safety_score.calculate_safety_score     — 0–100 route safety score
  • core/incident_engine.calculate_decayed_penalty — incident penalty math

No database, no network, no fixtures required — these are pure functions.

Run:  python -m pytest tests/test_core_engines.py -v
"""

import pytest

from core.sri_engine import calculate_edge_risk_profile
from core.safety_score import calculate_safety_score
from core.incident_engine import calculate_decayed_penalty


# ===========================================================================
# SRI — deterministic edge risk profile
# ===========================================================================

def test_sri_known_inputs_exact_score():
    """residential road, lit, 120 m segment, haven 200 m away.

    road_type_penalty(residential) + lighting 0 + length 5 - haven 15.
    (Penalty values verified against _ROAD_TYPE_PENALTIES table.)"""
    result = calculate_edge_risk_profile(
        road_type="residential", is_lit=True,
        road_length=120.0, distance_to_safe_haven=200.0,
    )
    attrs = result["risk_attributions"]
    assert attrs["lighting_penalty"] == 0.0
    assert attrs["road_length_penalty"] == pytest.approx(5.0)
    assert attrs["safe_haven_bonus"] == pytest.approx(15.0)
    assert result["sri_score"] == pytest.approx(
        attrs["road_type_penalty"] + 0.0 + 5.0 - 15.0
    )
    assert result["confidence_score"] == 1.0
    assert result["risk_category"] in ("LOW", "MODERATE", "HIGH", "CRITICAL")


def test_sri_missing_lighting_treated_as_unlit_penalty():
    """Documents existing behaviour: is_lit=None → 15.0 penalty, same as
    is_lit=False.  Missing OSM tags are NOT 'confirmed unlit' — this is a
    known data limitation, not a claim about the road."""
    none_result = calculate_edge_risk_profile(
        road_type="residential", is_lit=None,
        road_length=10.0, distance_to_safe_haven=None,
    )
    false_result = calculate_edge_risk_profile(
        road_type="residential", is_lit=False,
        road_length=10.0, distance_to_safe_haven=None,
    )
    assert none_result["risk_attributions"]["lighting_penalty"] == 15.0
    assert none_result["sri_score"] == false_result["sri_score"]


def test_sri_score_clamped_0_100():
    # Very safe: motorway + lit + short + haven adjacent → cannot go below 0
    safe = calculate_edge_risk_profile(
        road_type="motorway", is_lit=True,
        road_length=10.0, distance_to_safe_haven=50.0,
    )
    assert 0.0 <= safe["sri_score"] <= 100.0
    # Worst case still clamps at 100
    bad = calculate_edge_risk_profile(
        road_type="service", is_lit=False,
        road_length=2000.0, distance_to_safe_haven=None,
    )
    assert bad["sri_score"] <= 100.0
    assert bad["risk_category"] in ("LOW", "MODERATE", "HIGH", "CRITICAL")


def test_sri_category_boundaries():
    for score, expected in [
        (0.0, "LOW"), (25.0, "LOW"), (25.01, "MODERATE"),
        (50.0, "MODERATE"), (50.01, "HIGH"), (75.0, "HIGH"),
        (75.01, "CRITICAL"), (100.0, "CRITICAL"),
    ]:
        # Exercise the mapping via a synthetic profile is not possible
        # (score is computed), so verify indirectly through _risk_category.
        from core.sri_engine import _risk_category
        assert _risk_category(score) == expected


# ===========================================================================
# Incident penalty — distance tiers × time decay
# ===========================================================================

def test_penalty_distance_tiers():
    fresh = 1.0  # 1 hour old → full decay multiplier
    assert calculate_decayed_penalty(10.0, fresh) == pytest.approx(20.0)   # ≤50 m
    assert calculate_decayed_penalty(75.0, fresh) == pytest.approx(12.0)   # ≤100 m
    assert calculate_decayed_penalty(150.0, fresh) == pytest.approx(5.0)   # ≤200 m
    assert calculate_decayed_penalty(250.0, fresh) == 0.0                  # >200 m


def test_penalty_time_decay_steps():
    d = 10.0  # ≤50 m → base 20
    assert calculate_decayed_penalty(d, 1.0)   == pytest.approx(20.0)   # ≤24 h: 100%
    assert calculate_decayed_penalty(d, 48.0)  == pytest.approx(14.0)   # ≤72 h: 70%
    assert calculate_decayed_penalty(d, 100.0) == pytest.approx(8.0)    # ≤168 h: 40%
    assert calculate_decayed_penalty(d, 200.0) == 0.0                   # >7 d: expired


def test_penalty_boundary_values():
    assert calculate_decayed_penalty(50.0, 24.0) == pytest.approx(20.0)
    assert calculate_decayed_penalty(50.01, 1.0) == pytest.approx(12.0)
    assert calculate_decayed_penalty(100.0, 1.0) == pytest.approx(12.0)
    assert calculate_decayed_penalty(100.01, 1.0) == pytest.approx(5.0)
    assert calculate_decayed_penalty(200.0, 1.0) == pytest.approx(5.0)
    assert calculate_decayed_penalty(200.01, 1.0) == 0.0
    assert calculate_decayed_penalty(10.0, 24.01) == pytest.approx(14.0)
    assert calculate_decayed_penalty(10.0, 72.01) == pytest.approx(8.0)
    assert calculate_decayed_penalty(10.0, 168.01) == 0.0


# ===========================================================================
# Safety score — route-level 0–100 assessment
# ===========================================================================

def _features(**overrides):
    base = {
        "effective_average_risk":       30.0,
        "incident_reports_near_route":  0,
        "high_risk_zones":              0,
        "safe_havens_nearby":           2,
        "route_distance_m":             1000.0,
        "route_duration_min":           15.0,
        "is_night_route":               False,
        "edge_count":                   10,
    }
    base.update(overrides)
    return base


def test_safety_score_range_and_confidence():
    result = calculate_safety_score(_features())
    assert 0.0 <= result["safety_score"] <= 100.0
    assert result["safety_level"] in (
        "SAFE", "LOW RISK", "MODERATE", "HIGH RISK", "CRITICAL",
    )
    # Rule-based engine always reports fixed confidence
    assert result["confidence"] == pytest.approx(0.95)
    assert isinstance(result["positive_factors"], list)
    assert isinstance(result["negative_factors"], list)
    assert isinstance(result["recommendations"], list)


def test_safety_score_monotonic_in_incidents():
    """More nearby incidents must never increase the safety score."""
    clean   = calculate_safety_score(_features(incident_reports_near_route=0))["safety_score"]
    risky   = calculate_safety_score(_features(incident_reports_near_route=3))["safety_score"]
    worse   = calculate_safety_score(_features(
        incident_reports_near_route=3, high_risk_zones=2))["safety_score"]
    assert risky < clean
    assert worse < risky


def test_safety_score_clamps_at_bounds():
    perfect = calculate_safety_score(_features(
        effective_average_risk=0.0, safe_havens_nearby=10))
    assert perfect["safety_score"] <= 100.0
    terrible = calculate_safety_score(_features(
        effective_average_risk=100.0, incident_reports_near_route=50,
        high_risk_zones=50, safe_havens_nearby=0))
    assert terrible["safety_score"] >= 0.0
    assert terrible["safety_level"] == "CRITICAL"
