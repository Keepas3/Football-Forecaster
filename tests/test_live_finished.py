"""Recently finished matches on the LIVE NOW banner: kept (with the final
score, marked FT) for FINISHED_LINGER after the estimated end, then dropped."""

from __future__ import annotations

import datetime as dt
import threading
import time

import pytest
import requests
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from soccer_predictor.config import League
from soccer_predictor.dashboard.components import live_scores_banner_html
from soccer_predictor.ingest import espn_client, live_scores
from soccer_predictor.ingest.api_client import MissingApiKey
from soccer_predictor.storage.models import Base

NL = League(code="NL", name="UEFA Nations League", seasons=["2627"], data_source="espn", espn_league_slug="uefa.nations")
EPL = League(code="EPL", name="English Premier League", api_competition_id=2021, seasons=["2526"], csv_code="E0")

# Kickoff 18:45 UTC -> estimated end 21:00 -> kept until 00:30.
KICKOFF = dt.datetime(2026, 10, 4, 18, 45)
END = KICKOFF + live_scores.ESTIMATED_MATCH_LENGTH


@pytest.fixture
def session():
    engine = create_engine("sqlite:///:memory:", future=True)
    Base.metadata.create_all(engine)
    with Session(engine) as s:
        yield s


def _espn_match(state="post", completed=True, home="Greece", away="Germany", scores=(1, 2), kickoff=KICKOFF, clock=None):
    return espn_client.EspnMatch(
        espn_home_id="1",
        espn_away_id="2",
        home_name=home,
        away_name=away,
        date=kickoff.date(),
        kickoff_utc=kickoff,
        completed=completed,
        home_score=scores[0] if scores else None,
        away_score=scores[1] if scores else None,
        state=state,
        clock_label=clock,
    )


def _espn(monkeypatch, matches_by_day):
    monkeypatch.setattr(
        live_scores.espn_client, "fetch_day_matches", lambda slug, day, cache_ttl_seconds=None: matches_by_day.get(day, [])
    )


# --- the linger window -------------------------------------------------------------


def test_a_finished_match_is_kept_from_the_final_whistle_until_the_linger_runs_out():
    recently = live_scores._recently_finished
    assert not recently(KICKOFF, KICKOFF - dt.timedelta(minutes=1))  # not even started
    # A game that really ends 1h50 after kickoff, before the generous estimate: shown straight away,
    # not missing from the banner until the estimate catches up.
    assert recently(KICKOFF, KICKOFF + dt.timedelta(hours=1, minutes=52))
    assert recently(KICKOFF, END)
    assert recently(KICKOFF, END + live_scores.FINISHED_LINGER - dt.timedelta(minutes=1))
    assert not recently(KICKOFF, END + live_scores.FINISHED_LINGER)


def test_the_linger_is_three_to_four_hours():
    assert dt.timedelta(hours=3) <= live_scores.FINISHED_LINGER <= dt.timedelta(hours=4)


# --- ESPN --------------------------------------------------------------------------------


def test_espn_finished_match_shows_its_final_score_as_ft(monkeypatch):
    _espn(monkeypatch, {KICKOFF.date(): [_espn_match()]})

    [m] = live_scores.fetch_live_matches_espn(NL, now=END + dt.timedelta(hours=1))

    assert (m.home_score, m.away_score, m.clock_label, m.finished) == (1, 2, "FT", True)


def test_espn_finished_match_drops_off_after_the_linger(monkeypatch):
    _espn(monkeypatch, {KICKOFF.date(): [_espn_match()]})
    assert live_scores.fetch_live_matches_espn(NL, now=END + live_scores.FINISHED_LINGER + dt.timedelta(minutes=1)) == []


def test_espn_live_match_keeps_its_running_clock_and_is_not_finished(monkeypatch):
    live = _espn_match(state="in", completed=False, scores=(0, 1), clock="33'")
    _espn(monkeypatch, {KICKOFF.date(): [live]})

    [m] = live_scores.fetch_live_matches_espn(NL, now=KICKOFF + dt.timedelta(minutes=33))

    assert (m.clock_label, m.finished) == ("33'", False)


def test_espn_upcoming_and_postponed_matches_are_not_shown(monkeypatch):
    upcoming = _espn_match(state="pre", completed=False, scores=None)
    postponed = _espn_match(state="post", completed=False, scores=None, home="A", away="B")
    _espn(monkeypatch, {KICKOFF.date(): [upcoming, postponed]})
    assert live_scores.fetch_live_matches_espn(NL, now=END + dt.timedelta(hours=1)) == []


def test_espn_reads_yesterdays_scoreboard_for_a_match_that_straddles_midnight(monkeypatch):
    late = dt.datetime(2026, 10, 4, 22, 0)  # ends ~00:15 on the 5th
    _espn(monkeypatch, {late.date(): [_espn_match(kickoff=late)]})

    results = live_scores.fetch_live_matches_espn(NL, now=dt.datetime(2026, 10, 5, 1, 0))

    assert [m.clock_label for m in results] == ["FT"]


# --- football-data.org ------------------------------------------------------------------


def _fd_match(status="FINISHED", kickoff=KICKOFF, competition_id=2021, score=(3, 1)):
    return {
        "competition": {"id": competition_id},
        "homeTeam": {"name": "Arsenal FC"},
        "awayTeam": {"name": "Chelsea FC"},
        "score": {"fullTime": {"home": score[0], "away": score[1]}},
        "status": status,
        "utcDate": kickoff.isoformat() + "Z",
    }


def _fd(monkeypatch, matches):
    monkeypatch.setattr(live_scores, "load_leagues", lambda: {"EPL": EPL})
    monkeypatch.setattr(live_scores.api_client, "get", lambda *a, **k: {"matches": matches})


def test_football_data_finished_match_is_kept_with_its_final_score(session, monkeypatch):
    _fd(monkeypatch, [_fd_match()])

    [m] = live_scores.fetch_recent_finished_football_data_org(session, now=END + dt.timedelta(hours=1))

    assert (m.league_code, m.home_score, m.away_score, m.clock_label, m.finished) == ("EPL", 3, 1, "FT", True)


def test_football_data_old_untracked_or_unfinished_matches_are_left_out(session, monkeypatch):
    now = END + dt.timedelta(hours=1)
    old = _fd_match(kickoff=KICKOFF - dt.timedelta(days=1))
    untracked = _fd_match(competition_id=99999)
    live = _fd_match(status="IN_PLAY")
    _fd(monkeypatch, [old, untracked, live])
    assert live_scores.fetch_recent_finished_football_data_org(session, now=now) == []


@pytest.mark.parametrize("error", [MissingApiKey("no key"), requests.RequestException("down")])
def test_football_data_finished_fetch_degrades_to_empty(session, monkeypatch, error):
    monkeypatch.setattr(live_scores, "load_leagues", lambda: {"EPL": EPL})

    def boom(*a, **k):
        raise error

    monkeypatch.setattr(live_scores.api_client, "get", boom)
    assert live_scores.fetch_recent_finished_football_data_org(session) == []


# --- combined ----------------------------------------------------------------------------


def _lm(home, away, finished, kickoff=KICKOFF, league="NL"):
    return live_scores.LiveMatch(
        league_code=league,
        home_name=home,
        away_name=away,
        home_crest=None,
        away_crest=None,
        home_score=1,
        away_score=0,
        clock_label="FT" if finished else "50'",
        finished=finished,
        kickoff_utc=kickoff,
    )


def test_all_matches_lists_live_first_then_finished_most_recent_first(session, monkeypatch):
    monkeypatch.setattr(live_scores, "fetch_live_matches_football_data_org", lambda s, *a, **k: [])
    monkeypatch.setattr(live_scores, "fetch_recent_finished_football_data_org", lambda s, *a, **k: [])
    earlier = _lm("A", "B", True, kickoff=KICKOFF - dt.timedelta(hours=3))
    later = _lm("C", "D", True, kickoff=KICKOFF)
    live = _lm("E", "F", False)
    monkeypatch.setattr(live_scores, "fetch_live_matches_espn", lambda league: [earlier, later, live])

    results = live_scores.fetch_all_live_matches(session, {"NL": NL})

    assert [m.home_name for m in results] == ["E", "C", "A"]


def test_a_match_both_feeds_report_appears_once_as_finished(session, monkeypatch):
    # Around the final whistle a cached "live" copy and a "finished" copy can coexist.
    monkeypatch.setattr(live_scores, "fetch_live_matches_football_data_org", lambda s, *a, **k: [_lm("A", "B", False)])
    monkeypatch.setattr(live_scores, "fetch_recent_finished_football_data_org", lambda s, *a, **k: [_lm("A", "B", True)])

    results = live_scores.fetch_all_live_matches(session, {})

    assert [(m.home_name, m.finished) for m in results] == [("A", True)]


# --- banner markup -----------------------------------------------------------------------


def test_banner_shows_final_score_marked_ft_and_muted():
    markup = live_scores_banner_html([_lm("Greece", "Germany", True)], {"NL": NL})
    assert "Greece 1-0 Germany (FT)" in markup
    assert "opacity:0.7" in markup
    assert "FULL TIME" in markup and "LIVE NOW" not in markup


def test_banner_heading_says_live_now_whenever_something_is_in_progress():
    markup = live_scores_banner_html([_lm("A", "B", True), _lm("C", "D", False)], {"NL": NL})
    assert "LIVE NOW" in markup


def test_banner_without_a_score_reads_home_vs_away_with_no_empty_parentheses():
    m = live_scores.LiveMatch("NL", "Greece", "Germany", None, None, None, None, "")
    markup = live_scores_banner_html([m], {"NL": NL})
    assert "Greece vs Germany</a>" in markup
    assert "()" not in markup


def test_finished_matches_are_still_google_links():
    markup = live_scores_banner_html([_lm("Greece", "Germany", True)], {"NL": NL})
    assert 'href="https://www.google.com/search?q=Greece+vs+Germany+UEFA+Nations+League"' in markup


# --- the banner's network calls run side by side ---------------------------------------------

ESPN_LEAGUES = {
    code: League(code=code, name=code, seasons=["2627"], data_source="espn", espn_league_slug=slug)
    for code, slug in (("MLS", "usa.1"), ("NL", "uefa.nations"), ("ASIA", "afc.asian.cup"))
}


def test_fetch_all_waits_for_the_slowest_call_not_the_sum_and_keeps_db_work_on_the_main_thread(session, monkeypatch):
    delay = 0.3
    main_thread = threading.get_ident()
    resolved_on = []

    def slow_api_get(*args, **kwargs):
        time.sleep(delay)
        return {"matches": []}

    def slow_day_matches(*args, **kwargs):
        time.sleep(delay)
        return []

    def spy_resolve(session, api_name, league_code):
        resolved_on.append(threading.get_ident())
        return api_name, None

    monkeypatch.setattr(live_scores.api_client, "get", slow_api_get)
    monkeypatch.setattr(espn_client, "fetch_day_matches", slow_day_matches)
    monkeypatch.setattr(live_scores, "_resolve_display_name", spy_resolve)
    monkeypatch.setattr(live_scores, "load_leagues", lambda: {})

    started = time.perf_counter()
    live_scores.fetch_all_live_matches(session, ESPN_LEAGUES)
    elapsed = time.perf_counter() - started

    # 2 football-data calls + 3 leagues x 2 days = 8 calls; run one after another
    # that's 2.4s, side by side it's about the 0.6s of the slowest league.
    assert elapsed < delay * 4

    # Resolving team names uses the database session, which isn't thread-safe.
    payload_with_match = {
        "matches": [
            {
                "competition": {"id": 2021},
                "homeTeam": {"name": "A"},
                "awayTeam": {"name": "B"},
                "score": {"fullTime": {"home": 1, "away": 0}},
                "status": "IN_PLAY",
                "minute": 5,
            }
        ]
    }
    monkeypatch.setattr(live_scores.api_client, "get", lambda *a, **k: payload_with_match)
    monkeypatch.setattr(live_scores, "load_leagues", lambda: {"EPL": League(code="EPL", name="E", api_competition_id=2021, seasons=["2627"])})
    monkeypatch.setattr(espn_client, "fetch_day_matches", lambda *a, **k: [])
    live_scores.fetch_all_live_matches(session, {})
    assert resolved_on and set(resolved_on) == {main_thread}


def test_a_failing_feed_does_not_stop_the_others(session, monkeypatch):
    def broken_api_get(*args, **kwargs):
        raise requests.RequestException("down")

    live_espn = _lm("X", "Y", False)
    monkeypatch.setattr(live_scores.api_client, "get", broken_api_get)
    monkeypatch.setattr(live_scores, "fetch_live_matches_espn", lambda league: [live_espn] if league.code == "NL" else [])

    results = live_scores.fetch_all_live_matches(session, ESPN_LEAGUES)

    assert [m.home_name for m in results] == ["X"]


def test_rate_limiters_record_every_concurrent_caller():
    from soccer_predictor.ingest import api_client

    for limiter in (espn_client.RateLimiter(max_per_minute=100), api_client.RateLimiter(max_per_minute=100)):
        threads = [threading.Thread(target=limiter.wait) for _ in range(20)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert len(limiter._timestamps) == 20


# --- no gap between the live score and the final score ---------------------------------------

JUST_ENDED = KICKOFF + dt.timedelta(hours=1, minutes=52)  # a real final whistle, before the 2h15 estimate


def test_an_espn_match_shows_as_ft_the_moment_the_feed_says_it_ended(monkeypatch):
    _espn(monkeypatch, {KICKOFF.date(): [_espn_match()]})
    [m] = live_scores.fetch_live_matches_espn(NL, now=JUST_ENDED)
    assert (m.clock_label, m.finished) == ("FT", True)


def test_a_football_data_match_shows_as_ft_the_moment_the_feed_says_it_ended(session, monkeypatch):
    _fd(monkeypatch, [_fd_match()])
    [m] = live_scores.fetch_recent_finished_football_data_org(session, now=JUST_ENDED)
    assert (m.clock_label, m.finished) == ("FT", True)


@pytest.fixture(autouse=True)
def _forget_what_was_live():
    live_scores._previously_live = set()
    yield
    live_scores._previously_live = set()


def _feeds(monkeypatch, live, finished_cached, finished_fresh):
    """Stub the three football-data.org answers: live, finished from the cache, finished asked afresh."""
    asked_fresh = []
    monkeypatch.setattr(live_scores, "_football_data_live_payload", lambda: {"live": live})

    def finished_payload(now, cache_ttl_seconds=live_scores.FINISHED_CACHE_TTL_SECONDS):
        if cache_ttl_seconds == 0:
            asked_fresh.append(True)
            return {"finished": finished_fresh}
        return {"finished": finished_cached}

    monkeypatch.setattr(live_scores, "_football_data_finished_payload", finished_payload)
    monkeypatch.setattr(live_scores, "fetch_live_matches_football_data_org", lambda s, payload: payload["live"] if payload else [])
    monkeypatch.setattr(live_scores, "fetch_recent_finished_football_data_org", lambda s, now, payload: payload["finished"])
    return asked_fresh


def test_a_match_that_leaves_the_live_feed_is_looked_up_afresh_in_the_finished_feed(session, monkeypatch):
    _feeds(monkeypatch, live=[_lm("A", "B", False)], finished_cached=[], finished_fresh=[])
    live_scores.fetch_all_live_matches(session, {})  # A v B is on

    # Full time: gone from the live feed, but the finished feed is still the cached copy from before.
    asked_fresh = _feeds(monkeypatch, live=[], finished_cached=[], finished_fresh=[_lm("A", "B", True)])
    results = live_scores.fetch_all_live_matches(session, {})

    assert asked_fresh == [True]
    assert [(m.home_name, m.finished) for m in results] == [("A", True)]  # no gap on the banner


def test_the_finished_feed_is_not_asked_afresh_when_nothing_has_just_ended(session, monkeypatch):
    _feeds(monkeypatch, live=[_lm("A", "B", False)], finished_cached=[], finished_fresh=[])
    live_scores.fetch_all_live_matches(session, {})
    asked_fresh = _feeds(monkeypatch, live=[_lm("A", "B", False)], finished_cached=[], finished_fresh=[])
    live_scores.fetch_all_live_matches(session, {})
    assert asked_fresh == []


def test_a_failed_live_call_does_not_count_as_every_match_ending(session, monkeypatch):
    _feeds(monkeypatch, live=[_lm("A", "B", False)], finished_cached=[], finished_fresh=[])
    live_scores.fetch_all_live_matches(session, {})
    asked_fresh = _feeds(monkeypatch, live=[], finished_cached=[], finished_fresh=[])
    monkeypatch.setattr(live_scores, "_football_data_live_payload", lambda: None)
    live_scores.fetch_all_live_matches(session, {})
    assert asked_fresh == []
    assert live_scores._previously_live == {("NL", "A", "B")}  # still remembered for the next good answer


# --- ESPN fills in what football-data.org has not caught up with -----------------------------------

BL = League(code="BUNDESLIGA", name="Bundesliga", api_competition_id=2002, seasons=["2627"], espn_league_slug="ger.1")
SCHALKE_KICKOFF = dt.datetime(2026, 12, 6, 14, 30)


def _bundesliga_fixture(session, kickoff=SCHALKE_KICKOFF):
    from soccer_predictor.storage.models import Fixture, Team

    home, away = Team(canonical_name="Schalke 04", league_code="BUNDESLIGA"), Team(canonical_name="Dortmund", league_code="BUNDESLIGA")
    session.add_all([home, away])
    session.flush()
    session.add(Fixture(league_code="BUNDESLIGA", date=kickoff.date(), home_team_id=home.id, away_team_id=away.id,
                        status="TIMED", fetched_at=kickoff, kickoff_utc=kickoff))
    session.flush()


def _backfill(session, monkeypatch, espn_matches, now, known=frozenset()):
    monkeypatch.setattr(live_scores.espn_client, "fetch_day_matches", lambda slug, day, cache_ttl_seconds=None: espn_matches)
    return live_scores.fetch_espn_backfill(session, {"BUNDESLIGA": BL}, now, set(known))


def test_a_match_football_data_still_calls_not_started_shows_when_espn_says_it_is_on(session, monkeypatch):
    _bundesliga_fixture(session)
    on = _espn_match(state="in", completed=False, home="Schalke 04", away="Borussia Dortmund", scores=(0, 1),
                     kickoff=SCHALKE_KICKOFF, clock="21'")
    [m] = _backfill(session, monkeypatch, [on], SCHALKE_KICKOFF + dt.timedelta(minutes=21))
    # Our own names, not ESPN's, so it is the same match football-data.org will report later.
    assert (m.league_code, m.home_name, m.away_name, m.home_score, m.away_score) == ("BUNDESLIGA", "Schalke 04", "Dortmund", 0, 1)
    assert (m.clock_label, m.finished) == ("21'", False)


def test_it_also_shows_a_finished_match_football_data_has_not_marked_finished(session, monkeypatch):
    _bundesliga_fixture(session)
    done = _espn_match(state="post", completed=True, home="Schalke 04", away="Borussia Dortmund", scores=(1, 3), kickoff=SCHALKE_KICKOFF)
    [m] = _backfill(session, monkeypatch, [done], SCHALKE_KICKOFF + dt.timedelta(hours=2))
    assert (m.clock_label, m.finished, m.home_score, m.away_score) == ("FT", True, 1, 3)


def test_nothing_is_added_before_kickoff_for_a_match_already_reported_or_one_espn_has_not_started(session, monkeypatch):
    _bundesliga_fixture(session)
    on = _espn_match(state="in", completed=False, home="Schalke 04", away="Borussia Dortmund", scores=(0, 0), kickoff=SCHALKE_KICKOFF)
    assert _backfill(session, monkeypatch, [on], SCHALKE_KICKOFF - dt.timedelta(minutes=5)) == []  # not kicked off by the clock
    now = SCHALKE_KICKOFF + dt.timedelta(minutes=20)
    assert _backfill(session, monkeypatch, [on], now, known={("BUNDESLIGA", "Schalke 04", "Dortmund")}) == []  # already shown
    not_started = _espn_match(state="pre", completed=False, home="Schalke 04", away="Borussia Dortmund", scores=None, kickoff=SCHALKE_KICKOFF)
    assert _backfill(session, monkeypatch, [not_started], now) == []  # delayed: ESPN agrees it has not started
    other = _espn_match(state="in", completed=False, home="Freiburg", away="Mainz", scores=(0, 0), kickoff=SCHALKE_KICKOFF)
    assert _backfill(session, monkeypatch, [other], now) == []  # a different match


def test_the_banner_includes_the_espn_backfill(session, monkeypatch):
    _bundesliga_fixture(session)
    now = SCHALKE_KICKOFF + dt.timedelta(minutes=21)
    monkeypatch.setattr(live_scores, "_football_data_live_payload", lambda: {"matches": []})
    monkeypatch.setattr(live_scores, "_football_data_finished_payload", lambda *a, **k: {"matches": []})
    monkeypatch.setattr(live_scores, "load_leagues", lambda: {"BUNDESLIGA": BL})
    monkeypatch.setattr(live_scores.espn_client, "fetch_day_matches", lambda slug, day, cache_ttl_seconds=None: [
        _espn_match(state="in", completed=False, home="Schalke 04", away="Borussia Dortmund", scores=(0, 1), kickoff=SCHALKE_KICKOFF, clock="21'")])

    class _Now(dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return now.replace(tzinfo=tz)

    monkeypatch.setattr(live_scores.dt, "datetime", _Now)
    results = live_scores.fetch_all_live_matches(session, {"BUNDESLIGA": BL})
    assert [(m.home_name, m.away_name, m.clock_label) for m in results] == [("Schalke 04", "Dortmund", "21'")]
