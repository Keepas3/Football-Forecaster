"""Real live scores for matches currently in progress -- a display-time-
only fetch (never persisted to `matches`/`fixtures`) for the Leagues page's
top "LIVE NOW" banner, same pattern as Understat/ASA's current-season
stats: short-TTL disk cache, degrade to empty on any failure, never raises.

football-data.org's free tier is a hard 10 requests/minute
(ingest/api_client.py) -- the existing rule there is "the dashboard must
never trigger a live call per page render." This module is a deliberate,
narrow exception to that: ONE global call (no competition scoping) covers
every football-data.org-backed league at once, cached 30s and shared
across every concurrent viewer (Streamlit Cloud runs one process), so
repeated dashboard reruns during a live match stay far under budget.

Confirmed live (2026-09) our existing free key already has access to
`GET /matches?status=LIVE`. Confirmed via football-data.org's own docs:
`score.fullTime` is the ACTUAL RUNNING SCORE while a match is
IN_PLAY/PAUSED (0-0 at kickoff, updates as goals happen), not a final-
score-only field despite the name -- `minute`/`injuryTime` track elapsed
time.
"""

from __future__ import annotations

import datetime as dt
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import pandas as pd
import requests
from sqlalchemy.orm import Session

from soccer_predictor.config import League, load_leagues
from soccer_predictor.ingest import api_client, espn_client
from soccer_predictor.storage.repository import find_team_by_alias, fixtures_for_league, teams_for_league

LIVE_SCORE_CACHE_TTL_SECONDS = 30
# Finished results change far less than running scores; this keeps the
# extra football-data.org call (see fetch_recent_finished_football_data_org)
# to a handful per hour.
FINISHED_CACHE_TTL_SECONDS = 120
# No feed says when a match actually ended, so it is estimated as a generous
# fixed time after kickoff (90 min + halftime + stoppage; the same estimate
# the Leagues page's clock-based LIVE marker uses). A finished match is shown
# from the moment a feed reports it finished until FINISHED_LINGER after that
# estimated end, and drops off after that.
ESTIMATED_MATCH_LENGTH = dt.timedelta(hours=2, minutes=15)
FINISHED_LINGER = dt.timedelta(hours=3, minutes=30)


@dataclass
class LiveMatch:
    league_code: str
    home_name: str  # resolved to our canonical name when possible
    away_name: str
    home_crest: str | None
    away_crest: str | None
    # None when no score is known (the clock-based fallback banner).
    home_score: int | None
    away_score: int | None
    clock_label: str  # "63'", "HT", "45+2'", "Live" if unknown, or "FT" once finished
    finished: bool = False
    kickoff_utc: dt.datetime | None = None  # naive UTC
    # What the banner's link needs to open this match's detail page: ESPN's own
    # event id when the match came from ESPN, else the match's (UTC) date so the
    # page can find it on ESPN by team names.
    event_id: str | None = None
    match_date: dt.date | None = None


def _resolve_display_name(session: Session, api_name: str, league_code: str) -> tuple[str, str | None]:
    """Returns (display_name, crest_url) -- our own canonical name/crest via
    the existing team_aliases table (read-only, no writes) when resolvable,
    otherwise the raw API name with no crest. Never raises.
    """
    team = find_team_by_alias(session, api_name, source="api", league_code=league_code)
    if team is not None:
        return team.canonical_name, team.crest_url
    return api_name, None


def _utc_date(utc_date: str | None) -> dt.date | None:
    """The date part of football-data.org's `utcDate` ("2026-10-11T19:00:00Z")."""
    try:
        return dt.date.fromisoformat(utc_date[:10])
    except (TypeError, ValueError):
        return None


HALF_TIME_BREAK_MINUTES = 15


def estimated_minute_label(kickoff_utc: dt.datetime, now: dt.datetime) -> str | None:
    """The match minute worked out from the clock, for feeds that give none
    (football-data.org's free tier sends `minute: null` for matches in play):
    45 minutes, a ~15 minute interval, then the second half. Stoppage time
    isn't known, so it can be a few minutes out, and anything past 90 reads
    "90+'". None before kickoff."""
    elapsed = (now - kickoff_utc).total_seconds() / 60
    if elapsed < 0:
        return None
    if elapsed < 45:
        return f"{int(elapsed) + 1}'"
    if elapsed < 45 + HALF_TIME_BREAK_MINUTES:
        return "45+'"
    minute = 45 + int(elapsed - 45 - HALF_TIME_BREAK_MINUTES) + 1
    return f"{minute}'" if minute <= 90 else "90+'"


def _clock_label(
    status: str, minute, injury_time, kickoff_utc: dt.datetime | None = None, now: dt.datetime | None = None
) -> str:
    if status == "PAUSED":
        return "HT"
    if not isinstance(minute, int):
        if kickoff_utc is not None:
            now = now if now is not None else dt.datetime.now(dt.UTC).replace(tzinfo=None)
            estimate = estimated_minute_label(kickoff_utc, now)
            if estimate is not None:
                return estimate
        return "Live"
    if injury_time:
        return f"{minute}+{injury_time}'"
    return f"{minute}'"


def _utc_datetime(utc_date: str | None) -> dt.datetime | None:
    try:
        return dt.datetime.fromisoformat(utc_date.replace("Z", "+00:00")).replace(tzinfo=None)
    except (AttributeError, ValueError):
        return None


# "Not fetched yet" marker for the football-data.org parsers' `payload`
# argument -- None can't serve, since it already means "the fetch failed".
_UNFETCHED = object()


def _football_data_live_payload() -> dict | None:
    try:
        return api_client.get("/matches", params={"status": "LIVE"}, cache_ttl_seconds=LIVE_SCORE_CACHE_TTL_SECONDS)
    except (api_client.MissingApiKey, requests.RequestException):
        return None


def _football_data_finished_payload(
    now: dt.datetime, cache_ttl_seconds: int = FINISHED_CACHE_TTL_SECONDS
) -> dict | None:
    today = now.date()
    try:
        return api_client.get(
            "/matches",
            params={
                "status": "FINISHED",
                "dateFrom": (today - dt.timedelta(days=1)).isoformat(),
                "dateTo": (today + dt.timedelta(days=1)).isoformat(),
            },
            cache_ttl_seconds=cache_ttl_seconds,
        )
    except (api_client.MissingApiKey, requests.RequestException):
        return None


# The football-data.org matches the banner showed as live last time (league, home, away). The
# finished feed is cached for FINISHED_CACHE_TTL_SECONDS, longer than the live one, so at the final
# whistle a match can leave the live feed before the cached finished feed has it: one of these
# that is in neither feed makes the banner ask the finished feed afresh, once. The app runs in one
# process, so this is shared by every viewer.
_previously_live: set[tuple[str, str, str]] = set()


def _key(match: LiveMatch) -> tuple[str, str, str]:
    return (match.league_code, match.home_name, match.away_name)


def fetch_live_matches_football_data_org(session: Session, payload=_UNFETCHED) -> list[LiveMatch]:
    """One global call covers every football-data.org-backed league this
    app tracks at once. Empty list on any failure or when nothing's live.
    `payload` is the already-fetched response (see fetch_all_live_matches,
    which fetches it on a worker thread -- a session can't be shared across
    threads, so only the network call moves off the main one).
    """
    data = _football_data_live_payload() if payload is _UNFETCHED else payload
    if data is None:
        return []

    competition_id_to_league = {
        league.api_competition_id: league.code
        for league in load_leagues().values()
        if league.api_competition_id is not None
    }

    results = []
    for match in data.get("matches", []):
        try:
            league_code = competition_id_to_league.get(match["competition"]["id"])
            if league_code is None:
                continue  # a live match in a competition this app doesn't track

            home_name, home_crest = _resolve_display_name(session, match["homeTeam"]["name"], league_code)
            away_name, away_crest = _resolve_display_name(session, match["awayTeam"]["name"], league_code)
            full_time = match.get("score", {}).get("fullTime", {})

            results.append(
                LiveMatch(
                    league_code=league_code,
                    home_name=home_name,
                    away_name=away_name,
                    home_crest=home_crest,
                    away_crest=away_crest,
                    home_score=full_time.get("home") or 0,
                    away_score=full_time.get("away") or 0,
                    clock_label=_clock_label(
                        match.get("status", ""),
                        match.get("minute"),
                        match.get("injuryTime"),
                        kickoff_utc=_utc_datetime(match.get("utcDate")),
                    ),
                    match_date=_utc_date(match.get("utcDate")),
                )
            )
        except (KeyError, TypeError):
            continue
    return results


def _recently_finished(kickoff_utc: dt.datetime, now: dt.datetime) -> bool:
    """Kicked off, and ended (by the length estimate) no more than FINISHED_LINGER ago.

    Only ever asked about a match a feed already reports as finished, so there is no "has it
    ended yet" test: the estimate is deliberately generous (2h15), and a game that really ends
    1h50 after kickoff would otherwise drop off the banner -- gone from the live feed, not yet
    "recently finished" -- for the 20-odd minutes in between."""
    return kickoff_utc <= now < kickoff_utc + ESTIMATED_MATCH_LENGTH + FINISHED_LINGER


def fetch_recent_finished_football_data_org(
    session: Session, now: dt.datetime | None = None, payload=_UNFETCHED
) -> list[LiveMatch]:
    """Matches from the football-data.org competitions this app tracks that
    finished within the last FINISHED_LINGER -- kept on the banner as final
    scores. One global call over yesterday-today (a recent match can
    straddle UTC midnight), filtered to the linger window here. Empty list
    on any failure.
    """
    now = now if now is not None else dt.datetime.now(dt.UTC).replace(tzinfo=None)
    data = _football_data_finished_payload(now) if payload is _UNFETCHED else payload
    if data is None:
        return []

    competition_id_to_league = {
        league.api_competition_id: league.code
        for league in load_leagues().values()
        if league.api_competition_id is not None
    }

    results = []
    for match in data.get("matches", []):
        try:
            league_code = competition_id_to_league.get(match["competition"]["id"])
            if league_code is None or match.get("status") != "FINISHED":
                continue
            kickoff = dt.datetime.fromisoformat(match["utcDate"].replace("Z", "+00:00")).replace(tzinfo=None)
            full_time = match.get("score", {}).get("fullTime", {})
            if not _recently_finished(kickoff, now) or full_time.get("home") is None or full_time.get("away") is None:
                continue
            home_name, home_crest = _resolve_display_name(session, match["homeTeam"]["name"], league_code)
            away_name, away_crest = _resolve_display_name(session, match["awayTeam"]["name"], league_code)
            results.append(
                LiveMatch(
                    league_code=league_code,
                    home_name=home_name,
                    away_name=away_name,
                    home_crest=home_crest,
                    away_crest=away_crest,
                    home_score=full_time["home"],
                    away_score=full_time["away"],
                    clock_label="FT",
                    finished=True,
                    kickoff_utc=kickoff,
                    match_date=kickoff.date(),
                )
            )
        except (KeyError, TypeError, ValueError):
            continue
    return results


def fetch_live_matches_espn(league: League, now: dt.datetime | None = None) -> list[LiveMatch]:
    """Any data_source == "espn" league: matches in progress right now, plus
    ones that finished within the last FINISHED_LINGER (shown as "FT").
    Reads yesterday's and today's (UTC) scoreboards, since a recent match
    can straddle midnight.
    """
    now = now if now is not None else dt.datetime.now(dt.UTC).replace(tzinfo=None)
    # The scoreboard's normal 6h cache would freeze the banner on whatever
    # was live when it was first fetched (and miss every later kickoff).
    matches = []
    for day in (now.date() - dt.timedelta(days=1), now.date()):
        matches.extend(
            espn_client.fetch_day_matches(league.espn_league_slug, day, cache_ttl_seconds=LIVE_SCORE_CACHE_TTL_SECONDS)
        )

    results = []
    for match in matches:
        if match.home_score is None or match.away_score is None:
            continue
        is_live = match.state == "in"
        is_recent_final = (
            match.completed
            and match.state == "post"
            and match.kickoff_utc is not None
            and _recently_finished(match.kickoff_utc, now)
        )
        if not (is_live or is_recent_final):
            continue
        results.append(
            LiveMatch(
                league_code=league.code,
                home_name=match.home_name,
                away_name=match.away_name,
                home_crest=None,
                away_crest=None,
                home_score=match.home_score,
                away_score=match.away_score,
                clock_label=(match.clock_label or _clock_label("", None, None, match.kickoff_utc, now)) if is_live else "FT",
                finished=not is_live,
                kickoff_utc=match.kickoff_utc,
                event_id=match.event_id,
                match_date=match.date,
            )
        )
    return results


def fetch_espn_backfill(
    session: Session,
    leagues: dict[str, League],
    now: dt.datetime,
    known: set[tuple[str, str, str]],
) -> list[LiveMatch]:
    """Matches the football-data.org feeds have not caught up with, read from ESPN instead.

    football-data.org can still list a match as not started (or not yet finished) well after
    the whistle, so a game that is on shows on the Upcoming Matches table (which goes by the
    clock) but not here. For each stored fixture of a football-data.org league that has an ESPN
    scoreboard, and whose kickoff is within the window a match can be live or recently finished,
    and which is not already in `known` ((league, home, away) of what the other feeds gave),
    ESPN's scoreboard is asked. Names are our own, so that when football-data.org catches up the
    match is the same one and is not shown twice. Empty on any failure.
    """
    results: list[LiveMatch] = []
    for league in leagues.values():
        if league.data_source == "espn" or not league.espn_league_slug:
            continue
        try:
            fixtures = fixtures_for_league(session, league.code, now.date() - dt.timedelta(days=1), now.date())
            names = teams_for_league(session, league.code)
        except Exception:  # noqa: BLE001 -- the banner never fails because of a lookup
            continue
        for row in fixtures.itertuples(index=False):
            if pd.isna(row.kickoff_utc):
                continue
            kickoff = row.kickoff_utc.to_pydatetime().replace(tzinfo=None)
            if not _recently_finished(kickoff, now):  # not started, or too long ago
                continue
            home, away = names.get(row.home_team_id), names.get(row.away_team_id)
            if home is None or away is None or (league.code, home, away) in known:
                continue
            for match in espn_client.fetch_day_matches(
                league.espn_league_slug, row.date, cache_ttl_seconds=LIVE_SCORE_CACHE_TTL_SECONDS
            ):
                if (
                    min(espn_client._name_score(home, match.home_name), espn_client._name_score(away, match.away_name))
                    < espn_client.TEAM_NAME_FUZZY_THRESHOLD
                    or match.home_score is None
                    or match.away_score is None
                ):
                    continue
                live = match.state == "in"
                if not (live or (match.state == "post" and match.completed)):
                    continue
                _, home_crest = _resolve_display_name(session, home, league.code)
                _, away_crest = _resolve_display_name(session, away, league.code)
                results.append(
                    LiveMatch(
                        league_code=league.code,
                        home_name=home,
                        away_name=away,
                        home_crest=home_crest,
                        away_crest=away_crest,
                        home_score=match.home_score,
                        away_score=match.away_score,
                        clock_label=(match.clock_label or _clock_label("", None, None, kickoff, now)) if live else "FT",
                        finished=not live,
                        kickoff_utc=kickoff,
                        event_id=match.event_id,
                        match_date=match.date,
                    )
                )
                break
    return results


def fetch_all_live_matches(session: Session, leagues: dict[str, League]) -> list[LiveMatch]:
    """Everything the "LIVE NOW" banner shows, from both sources: matches in
    progress first, then recently finished ones (most recent first). A match
    both feeds briefly report (cached live and finished copies around the
    final whistle) appears once, as finished.
    """
    # Every network call is independent and each takes ~0.5-2.5s, so they run
    # side by side (the banner waits for the slowest one, not the sum). The
    # database work -- resolving team names -- stays on this thread.
    now = dt.datetime.now(dt.UTC).replace(tzinfo=None)
    espn_leagues = [league for league in leagues.values() if league.data_source == "espn"]
    with ThreadPoolExecutor(max_workers=2 + len(espn_leagues)) as pool:
        live_payload = pool.submit(_football_data_live_payload)
        finished_payload = pool.submit(_football_data_finished_payload, now)
        espn_futures = [pool.submit(fetch_live_matches_espn, league) for league in espn_leagues]
        live_data = live_payload.result()
        fd_live = fetch_live_matches_football_data_org(session, live_data)
        fd_finished = fetch_recent_finished_football_data_org(session, now, finished_payload.result())
        espn_results = [m for future in espn_futures for m in future.result()]

    global _previously_live
    if live_data is not None:  # a failed live call says nothing about what has ended
        live_keys = {_key(m) for m in fd_live}
        if _previously_live - live_keys - {_key(m) for m in fd_finished}:  # just ended, not in the cached finished feed yet
            fresh = _football_data_finished_payload(now, cache_ttl_seconds=0)
            if fresh is not None:
                fd_finished = fetch_recent_finished_football_data_org(session, now, fresh)
        _previously_live = live_keys
    results = fd_live + fd_finished + espn_results
    results.extend(fetch_espn_backfill(session, leagues, now, {_key(m) for m in results}))

    finished_keys = {(m.league_code, m.home_name, m.away_name) for m in results if m.finished}
    results = [m for m in results if m.finished or (m.league_code, m.home_name, m.away_name) not in finished_keys]
    live = [m for m in results if not m.finished]
    finished = sorted(
        (m for m in results if m.finished), key=lambda m: m.kickoff_utc or dt.datetime.min, reverse=True
    )
    return live + finished
