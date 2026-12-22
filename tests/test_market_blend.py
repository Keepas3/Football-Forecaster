"""Bookmaker odds mixed into locked forecasts: reading ESPN's price and the mix
itself (what a locked record keeps is in test_lock_due_predictions.py)."""

from __future__ import annotations

from dataclasses import replace

import pytest
from sqlalchemy import create_engine, inspect, text

from soccer_predictor.config import League
from soccer_predictor.ingest import espn_client, lineups
from soccer_predictor.model.market_blend import (
    MarketOdds,
    blend_outcomes,
    blended_scoreline,
    market_from_moneylines,
)
from soccer_predictor.model.scoreline_matrix import build_matrix
from soccer_predictor.storage.db import ensure_prediction_blend_column


def test_moneylines_become_probabilities_without_the_margin():
    market = market_from_moneylines("Book", 115, 245.0, 225)
    assert sum(market.outcomes) == pytest.approx(1.0)
    implied = [100 / 215, 100 / 345, 100 / 325]
    assert market.home == pytest.approx(implied[0] / sum(implied))
    favourite = market_from_moneylines("Book", -160, 300.0, 310)
    assert favourite.home > favourite.away


@pytest.mark.parametrize(
    "lines",
    [(None, 245, 225), ("OFF", 245, 225), (0, 245, 225), (True, 245, 225), (50, 245, 225), (500, 500, 500), (-400, -400, -400)],
)
def test_a_missing_or_impossible_price_is_no_price(lines):
    assert market_from_moneylines("Book", *lines) is None


def test_the_mix_is_half_and_half():
    assert blend_outcomes((0.6, 0.2, 0.2), (0.2, 0.3, 0.5)) == pytest.approx((0.4, 0.25, 0.35))
    assert blend_outcomes((0.6, 0.2, 0.2), (0.2, 0.3, 0.5), weight=0.0) == pytest.approx((0.6, 0.2, 0.2))


def test_the_scoreline_follows_the_mixed_outcome():
    matrix = build_matrix(2.0, 0.8, -0.05)
    home, away = blended_scoreline(matrix, (0.6, 0.25, 0.15))
    assert home > away
    home, away = blended_scoreline(matrix, (0.05, 0.15, 0.8))
    assert away > home


EPL = League(code="EPL", name="Premier League", seasons=["2627"])


def _summary(key="pickcenter", **lines):
    lines = {"homeTeamOdds": 115, "drawOdds": 245.0, "awayTeamOdds": 225, **lines}
    return {key: [{"provider": {"name": "DraftKings"}, **{k: {"moneyLine": v} for k, v in lines.items()}}]}


def test_espn_odds_are_read_from_either_key():
    for key in ("pickcenter", "odds"):
        market = espn_client._parse_market_odds(_summary(key))
        assert market.provider == "DraftKings" and market.home > market.draw
    assert espn_client._parse_market_odds({}) is None
    assert espn_client._parse_market_odds({"pickcenter": [None, {"provider": {}}]}) is None


def _detail(state, home="Arsenal", away="Aston Villa", odds=MarketOdds("Book", 0.5, 0.3, 0.2)):
    detail = espn_client.parse_match_detail(
        "1",
        {
            "header": {
                "competitions": [
                    {
                        "status": {"type": {"state": state}},
                        "competitors": [
                            {"homeAway": "home", "team": {"id": "1", "displayName": home}},
                            {"homeAway": "away", "team": {"id": "2", "displayName": away}},
                        ],
                    }
                ]
            }
        },
    )
    detail.odds = odds
    return detail


def test_odds_are_given_for_our_home_and_away_sides(monkeypatch):
    league = replace(EPL, espn_league_slug="eng.1")
    monkeypatch.setattr(espn_client, "fetch_match_detail", lambda *a, **k: _detail("pre"))
    assert lineups.fetch_market_odds(league, "1", "Arsenal", "Aston Villa").home == 0.5
    assert lineups.fetch_market_odds(league, "1", "Aston Villa", "Arsenal").home == 0.2  # sides swapped


def test_a_price_from_a_match_under_way_is_never_used(monkeypatch):
    league = replace(EPL, espn_league_slug="eng.1")
    monkeypatch.setattr(espn_client, "fetch_match_detail", lambda *a, **k: _detail("in"))
    assert lineups.fetch_market_odds(league, "1", "Arsenal", "Aston Villa") is None


def test_an_old_database_gains_the_column_once():
    engine = create_engine("sqlite:///:memory:", future=True)
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE prediction_records (id INTEGER PRIMARY KEY)"))
    assert ensure_prediction_blend_column(engine) is True
    assert ensure_prediction_blend_column(engine) is False
    assert "blend_json" in {c["name"] for c in inspect(engine).get_columns("prediction_records")}
