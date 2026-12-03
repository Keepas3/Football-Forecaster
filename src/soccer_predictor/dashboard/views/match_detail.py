"""One match's page: lineups with formation, team stats and a goals/cards/subs
timeline, from ESPN's match summary, plus a "More on Google" button. Works for
any league with an ESPN slug (config/leagues.yaml). Reached from the live
banner, a selected row on Team Detail's recent results, or the Leagues page's
upcoming matches.

URLs (see resolve_match):
    /match_detail?league=<code>&event=<ESPN event id>
    /match_detail?league=<code>&home_name=<name>&away_name=<name>&date=<YYYY-MM-DD>
    /match_detail?league=<code>&home=<team id>&away=<team id>&date=<YYYY-MM-DD>
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass

import pandas as pd
import streamlit as st

from soccer_predictor.config import League, load_leagues
from soccer_predictor.dashboard.goal_chart import goal_timeline_figure
from soccer_predictor.dashboard.pitch import PITCH_STAT_KEYS, pitch_svg
from soccer_predictor.ingest import espn_client
from soccer_predictor.ingest.espn_client import PLAYER_STAT_CHIPS, LineupPlayer, MatchDetail, TeamMatchInfo
from soccer_predictor.ingest.news import match_search_url
from soccer_predictor.ingest.top_players import normalize_name
from soccer_predictor.storage.db import session_scope
from soccer_predictor.prediction.service import load_latest_params, predict_fixture
from soccer_predictor.storage.repository import (
    espn_event_id_for_match,
    find_team_by_alias,
    match_exists,
    prediction_record_scoreline,
    team_by_espn_id,
    team_by_id,
    teams_for_league,
)

# Team stats worth showing, in order (ESPN's own stat names; the label shown
# is ESPN's, so a new wording from ESPN carries through).
TEAM_STAT_ORDER = [
    "possessionPct",
    "totalShots",
    "shotsOnTarget",
    "blockedShots",
    "wonCorners",
    "offsides",
    "foulsCommitted",
    "yellowCards",
    "redCards",
    "saves",
    "passPct",
    "accuratePasses",
    "totalPasses",
    "totalCrosses",
    "totalTackles",
    "interceptions",
    "totalClearance",
]
EVENT_ICON = {"goal": "⚽", "yellow": "🟨", "red": "🟥", "sub": "🔁"}

# A banner click is about a match under way or just finished, so the day's
# scoreboard it is looked up on must not be the 6h-old copy.
_NAME_LOOKUP_TTL_SECONDS = 120
# The page is public and its URL carries user-supplied text, so every lookup it
# can trigger is confined to matches that really exist (see resolve_match):
# without that, anyone could walk through dates or event ids and make the server
# fetch -- and store on disk -- an endless run of ESPN responses.
MAX_NAME_LENGTH = 80
# The live banner shows matches from yesterday and today (UTC); a link by team
# names is only ever made for those, so anything outside that is not ours.
NAME_LOOKUP_DAYS_BACK = 2
NAME_LOOKUP_DAYS_AHEAD = 1

_MARKDOWN_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+!|<>~$:-])")


def plain(text: str | None) -> str:
    """`text` with markdown stripped of its meaning, for Streamlit calls that
    render markdown (subheader, caption, markdown). Team names and venues come
    from the URL or an external feed; as written they could carry a link or an
    image into our page."""
    return _MARKDOWN_SPECIAL.sub(r"\\\1", text or "")


def _recent_event_ids(slug: str) -> set[str]:
    """ESPN event ids of the league's matches yesterday and today (UTC) -- the
    window the live banner links from. Read from the scoreboard the banner has
    just fetched, so this normally costs no request."""
    today = dt.datetime.now(dt.UTC).date()
    ids: set[str] = set()
    for day in (today - dt.timedelta(days=1), today):
        ids.update(
            m.event_id
            for m in espn_client.fetch_day_matches(slug, day, cache_ttl_seconds=_NAME_LOOKUP_TTL_SECONDS)
            if m.event_id
        )
    return ids


def _recent_enough_for_name_lookup(match_date: dt.date) -> bool:
    today = dt.datetime.now(dt.UTC).date()
    return today - dt.timedelta(days=NAME_LOOKUP_DAYS_BACK) <= match_date <= today + dt.timedelta(days=NAME_LOOKUP_DAYS_AHEAD)


def match_detail_query_params(
    league_code: str,
    home_id: int,
    away_id: int,
    date: dt.date,
    from_team_id: int | None = None,
    season: str | None = None,
) -> dict[str, str]:
    """The page's URL parameters. `from_team_id` (and the `season` that team's page
    was showing) is the team page the visitor came from, so Back can return there."""
    params = {"league": league_code, "home": str(home_id), "away": str(away_id), "date": date.isoformat()}
    if from_team_id is not None:
        params["team"] = str(from_team_id)
        if season:
            params["season"] = season
    return params


def _int_param(name: str) -> int | None:
    try:
        return int(st.query_params.get(name))
    except (TypeError, ValueError):
        return None


def _event_param() -> str | None:
    """ESPN's event id from the URL -- digits only, since it goes into a request."""
    raw = st.query_params.get("event", "")
    return raw if re.fullmatch(r"\d{1,12}", raw) else None


def _date_param() -> dt.date | None:
    try:
        return dt.date.fromisoformat(st.query_params.get("date", ""))
    except ValueError:
        return None


def _state_hint(match_date: dt.date) -> str:
    """Cache lifetime hint when ESPN's own state isn't known."""
    today = dt.datetime.now(dt.UTC).date()
    if match_date > today:
        return "pre"
    return "in" if match_date == today else "post"


_SINGULAR = {"goals": "goal", "own goals": "own goal", "assists": "assist", "shots": "shot", "saves": "save"}


def _stat_chip(name: str, value: int) -> str:
    label = PLAYER_STAT_CHIPS[name]
    return f"{value} {_SINGULAR.get(label, label) if value == 1 else label}"


def player_events_text(player: LineupPlayer) -> str:
    parts = [_stat_chip(name, value) for name, value in player.stats.items()]
    when = f" {player.sub_minute}" if player.sub_minute else ""
    if player.subbed_out:
        parts.append(f"subbed off{when}")
    if player.subbed_in and not player.starter:
        parts.append(f"came on{when}")
    return ", ".join(parts)


def lineup_frame(players: list[LineupPlayer]) -> pd.DataFrame:
    return pd.DataFrame(
        [{"#": p.jersey, "Player": p.name, "Pos": p.position, "Match": player_events_text(p)} for p in players],
        columns=["#", "Player", "Pos", "Match"],
    )


def team_stats_frame(detail: MatchDetail) -> pd.DataFrame:
    """One row per stat both teams report, ordered by TEAM_STAT_ORDER."""
    rows = []
    for name in TEAM_STAT_ORDER:
        home_stat, away_stat = detail.home.stats.get(name), detail.away.stats.get(name)
        if home_stat is None or away_stat is None:
            continue
        rows.append({detail.home.name: home_stat[1], "Stat": home_stat[0], detail.away.name: away_stat[1]})
    return pd.DataFrame(rows, columns=[detail.home.name, "Stat", detail.away.name])


# Stats where the lower number is the better one.
LOWER_IS_BETTER = {"foulsCommitted", "yellowCards", "redCards", "offsides"}
# Stats that say as much about being under pressure as about quality, so
# neither side is marked better.
NOT_COMPARED = {"saves", "totalClearance"}
BETTER_STYLE = "color: #2ea043; font-weight: 600"
WORSE_STYLE = "color: #f85149; font-weight: 600"
EQUAL_STYLE = "color: #8b949e"


def _number(text: str) -> float | None:
    try:
        return float(text.replace("%", "").strip())
    except (AttributeError, ValueError):
        return None


def compare_stat(stat_name: str, home_text: str, away_text: str) -> tuple[str | None, str | None]:
    """("better"|"worse"|"equal"|None, ...) for the home and away value of one
    stat: the stronger side is "better", the other "worse", a tie "equal". None
    for both when the stat isn't compared or a value isn't a number."""
    home, away = _number(home_text), _number(away_text)
    if stat_name in NOT_COMPARED or home is None or away is None:
        return None, None
    if home == away:
        return "equal", "equal"
    home_wins = home < away if stat_name in LOWER_IS_BETTER else home > away
    return ("better", "worse") if home_wins else ("worse", "better")


def team_stats_styled(detail: MatchDetail):
    """The team stats table with each team's number coloured green (the stronger
    side of that stat), red (the weaker) or grey (level)."""
    names, rows = [], []
    for name in TEAM_STAT_ORDER:
        home_stat, away_stat = detail.home.stats.get(name), detail.away.stats.get(name)
        if home_stat is None or away_stat is None:
            continue
        names.append(name)
        rows.append({detail.home.name: home_stat[1], "Stat": home_stat[0], detail.away.name: away_stat[1]})
    # The team names title two columns and come from ESPN: escaped for render_table.
    frame = pd.DataFrame(rows, columns=[detail.home.name, "Stat", detail.away.name]).rename(
        columns=lambda label: plain(str(label))
    )
    shade = {"better": BETTER_STYLE, "worse": WORSE_STYLE, "equal": EQUAL_STYLE, None: ""}

    def style(_: pd.DataFrame) -> pd.DataFrame:
        styles = pd.DataFrame("", index=frame.index, columns=frame.columns)
        for i, name in enumerate(names):
            home_result, away_result = compare_stat(name, rows[i][detail.home.name], rows[i][detail.away.name])
            styles.iloc[i, 0] = shade[home_result]
            styles.iloc[i, 2] = shade[away_result]
        return styles

    return frame.style.apply(style, axis=None)


def timeline_frame(detail: MatchDetail) -> pd.DataFrame:
    team_name = {detail.home.espn_id: detail.home.name, detail.away.espn_id: detail.away.name}
    return pd.DataFrame(
        [
            {
                "Min": e.minute,
                "Team": team_name.get(e.team_id, ""),
                "Event": f"{EVENT_ICON.get(e.kind, '')} {e.text}".strip(),
            }
            for e in detail.events
        ],
        columns=["Min", "Team", "Event"],
    )


# Each team's pitch is shown this wide (pixels); the column it sits in is about 450.
PITCH_WIDTH_PX = 360


def table_styler(data, one_line: tuple[str, ...] = ()):
    """`data` (a DataFrame or Styler) ready for st.table: index hidden, blanks
    empty, and all text escaped. `one_line` names short columns (a shirt number,
    a position such as "CD-L") whose cells must not wrap.

    st.table draws every cell and heading as markdown, so the text (player names
    and events come from ESPN) goes through plain(), as everywhere on this page;
    without it a "#" heading would vanish. Cell text is escaped here. Column
    titles are sent as they are, so a DataFrame's are escaped here too, while a
    Styler must come with its own already escaped (see team_stats_styled)."""
    if isinstance(data, pd.DataFrame):
        styler = data.rename(columns=lambda label: plain(str(label))).style
    else:
        styler = data
    styler = styler.hide(axis="index")
    if one_line:
        styler = styler.set_properties(subset=[plain(name) for name in one_line], **{"white-space": "nowrap"})
    return styler.format(lambda value: plain(value) if isinstance(value, str) else value, na_rep="")


def render_table(data, one_line: tuple[str, ...] = ()) -> None:
    """A table of the whole of `data` (a DataFrame or Styler). It is a plain page
    table, not st.dataframe: that one is drawn on a canvas, cuts long text such as
    "1 on target, 1 goal, 2 fouls" off at the cell edge, and on a phone can't be
    scrolled sideways or within itself. Here the text wraps, every row is shown
    and the page scrolls as usual."""
    st.table(table_styler(data, one_line))


def _render_lineup(team: TeamMatchInfo, page_params: dict[str, str] | None = None) -> None:
    render_team_name(team.name, page_params)
    if team.formation:
        st.caption(f"Formation {plain(team.formation)}")
    starters = [p for p in team.players if p.starter]
    bench = [p for p in team.players if not p.starter]
    pitch = pitch_svg(team)
    if pitch:
        st.image(pitch, width=PITCH_WIDTH_PX)  # an image, so the SVG can never run script
        if any(p.subbed_out or any(p.stats.get(k) for k in PITCH_STAT_KEYS) for p in starters):
            st.caption("Under each player: goals and assists outlined in green; own goals, cards and coming off outlined in red.")
    if starters:
        render_table(lineup_frame(starters), one_line=("#", "Pos"))
    if bench:
        st.caption("Substitutes")
        render_table(lineup_frame(bench), one_line=("#", "Pos"))


@dataclass
class ResolvedMatch:
    """What a match detail URL points at, before ESPN is asked for the detail."""

    home_name: str | None = None
    away_name: str | None = None
    home_crest: str | None = None
    away_crest: str | None = None
    match_date: dt.date | None = None
    event_id: str | None = None
    state: str = "in"  # cache lifetime hint only, see _state_hint
    home_team_id: int | None = None  # set when the link named our own teams
    away_team_id: int | None = None


def resolve_match(session, league: League) -> ResolvedMatch | None:
    """Works out which ESPN event the URL means. Three kinds of link exist:
    `event=<ESPN id>` (the live banner, for ESPN-sourced matches),
    `home_name`/`away_name`/`date` (the banner, for football-data.org
    matches) and `home`/`away` team ids with `date` (a row on Team Detail or
    the Leagues page). None when the URL names no match at all."""
    slug = league.espn_league_slug
    match_date = _date_param()
    event_id = _event_param()
    if event_id is not None:
        # Only a match the live banner could be linking to; any other number is
        # not a request we should make.
        if event_id not in _recent_event_ids(slug):
            return None
        return ResolvedMatch(event_id=event_id, match_date=match_date)

    home_id, away_id = _int_param("home"), _int_param("away")
    if home_id is not None and away_id is not None and match_date is not None:
        home, away = team_by_id(session, home_id), team_by_id(session, away_id)
        if home is None or away is None or not match_exists(session, league.code, match_date, home_id, away_id):
            return None
        resolved = ResolvedMatch(
            home_name=home.canonical_name,
            away_name=away.canonical_name,
            home_crest=home.crest_url,
            away_crest=away.crest_url,
            match_date=match_date,
            state=_state_hint(match_date),
            home_team_id=home_id,
            away_team_id=away_id,
        )
        resolved.event_id = espn_event_id_for_match(session, league.code, match_date, home_id, away_id)
        if resolved.event_id is None and home.espn_team_id is not None and away.espn_team_id is not None:
            found = espn_client.find_event_id(slug, match_date, str(home.espn_team_id), str(away.espn_team_id))
            if found is not None:
                resolved.event_id, resolved.state = found
        if resolved.event_id is None:
            found = espn_client.find_event_by_names(slug, match_date, resolved.home_name, resolved.away_name)
            if found is not None:
                resolved.event_id, resolved.state = found
        return resolved

    home_name, away_name = st.query_params.get("home_name", ""), st.query_params.get("away_name", "")
    if (
        home_name
        and away_name
        and len(home_name) <= MAX_NAME_LENGTH
        and len(away_name) <= MAX_NAME_LENGTH
        and match_date is not None
        and _recent_enough_for_name_lookup(match_date)
    ):
        found = espn_client.find_event_by_names(
            slug, match_date, home_name, away_name, cache_ttl_seconds=_NAME_LOOKUP_TTL_SECONDS
        )
        if found is None:
            return None  # the text in the URL is only ever shown once ESPN has confirmed such a match
        return ResolvedMatch(
            home_name=home_name, away_name=away_name, match_date=match_date, event_id=found[0], state=found[1]
        )
    return None


def _find_team(session, league: League, name: str | None, espn_id: str | None):
    """Our Team row for a side of the match: by ESPN's team id where we have
    one, else by name (exact, ignoring accents and case), else by a known alias."""
    if espn_id and espn_id.isdigit():
        team = team_by_espn_id(session, league.code, int(espn_id))
        if team is not None:
            return team
    if not name:
        return None
    wanted = normalize_name(name)
    for team_id, team_name in teams_for_league(session, league.code).items():
        if normalize_name(team_name) == wanted:
            return team_by_id(session, team_id)
    return find_team_by_alias(session, name, "api", league.code)


def match_teams(session, league: League, resolved: ResolvedMatch, detail: MatchDetail | None):
    """Our Team rows for the (home, away) sides of the match; None for a side we
    have no row for (a team from outside the competitions we store)."""
    home = team_by_id(session, resolved.home_team_id) if resolved.home_team_id else _find_team(
        session, league, resolved.home_name or (detail.home.name if detail else None), detail.home.espn_id if detail else None
    )
    away = team_by_id(session, resolved.away_team_id) if resolved.away_team_id else _find_team(
        session, league, resolved.away_name or (detail.away.name if detail else None), detail.away.espn_id if detail else None
    )
    return home, away


def team_page_params(team) -> dict[str, str] | None:
    """URL parameters for a team's own page (Team Detail), or None without a team."""
    if team is None:
        return None
    return {"league": team.league_code, "team": str(team.id)}


# Streamlit draws a page link at body-text size; the team names here are the
# page's headings, so size them like one. Static text, no data in it.
TEAM_LINK_CSS = (
    "<style>[data-testid='stPageLink'] p{font-size:1.6rem !important;font-weight:700 !important;line-height:1.25 !important}</style>"
)


def render_team_name(name: str | None, params: dict[str, str] | None, target=st) -> None:
    """A team's name that opens the team's page when we have one (full stats,
    squad and schedule, as from the Leagues page), plain text otherwise.
    `target` is the column or container to draw it in."""
    # Imported here, not at module level: navigation imports every view (this
    # one included), so a top-level import would be circular.
    from soccer_predictor.dashboard import navigation

    if params is None:
        target.markdown(f"**{plain(name)}**")
    else:
        target.page_link(navigation.team_detail_page(), label=f"**{plain(name)}**", query_params=params)


def predicted_scoreline(session, league: League, resolved: ResolvedMatch, detail: MatchDetail | None):
    """(home goals, away goals) our model predicted for this match, or None.
    The prediction locked in before kickoff when there is one (so a live or
    finished match shows what was forecast, not a figure that has since moved);
    otherwise the model's current top scoreline."""
    home, away = match_teams(session, league, resolved, detail)
    if home is None or away is None:
        return None
    date = resolved.match_date or (detail.match_date if detail else None) or dt.datetime.now(dt.UTC).date()
    locked_in = prediction_record_scoreline(session, league.code, date, home.id, away.id)
    if locked_in is not None:
        return locked_in
    params = load_latest_params(session, league.code)
    if params is None or home.id not in params.attack or away.id not in params.attack:
        return None
    prediction = predict_fixture(
        session, params, home.id, away.id, home.canonical_name, away.canonical_name, fixture_date=date
    )
    return prediction.top_scorelines[0][:2] if prediction.top_scorelines else None


def _render_header(
    detail: MatchDetail | None,
    resolved: ResolvedMatch,
    predicted: tuple[int, int] | None = None,
    team_params: tuple[dict[str, str] | None, dict[str, str] | None] = (None, None),
) -> None:
    home_name = resolved.home_name or (detail.home.name if detail else "Home")
    away_name = resolved.away_name or (detail.away.name if detail else "Away")
    home_crest = resolved.home_crest or (detail.home.logo if detail else None)
    away_crest = resolved.away_crest or (detail.away.logo if detail else None)
    cols = st.columns([3, 2, 3])
    for col, name, crest, params in (
        (cols[0], home_name, home_crest, team_params[0]),
        (cols[2], away_name, away_crest, team_params[1]),
    ):
        if crest:
            col.image(crest, width=64)
        render_team_name(name, params, col)
    if detail is not None and detail.home_score is not None and detail.away_score is not None:
        cols[1].markdown(f"## {detail.home_score} - {detail.away_score}")
    else:
        cols[1].markdown("## vs")
    if predicted is not None:
        cols[1].caption(f"Predicted score: {predicted[0]} - {predicted[1]}")
    if detail is not None:
        cols[1].caption(plain(detail.status_label))
    elif resolved.match_date is not None:
        cols[1].caption(resolved.match_date.strftime("%d %b %Y"))
    if detail is not None:
        place = ", ".join(x for x in (detail.venue, detail.city) if x)
        if detail.attendance:
            place += f" · attendance {detail.attendance:,}" if place else f"Attendance {detail.attendance:,}"
        if place:
            st.caption(plain(place))


LIVE_REFRESH_SECONDS = 30  # ESPN's live match data is cached for as long (espn_client)


def _fetch_detail(league, resolved: "ResolvedMatch"):
    if not resolved.event_id:
        return None
    return espn_client.fetch_match_detail(league.espn_league_slug, resolved.event_id, resolved.state)


def render() -> None:
    from soccer_predictor.dashboard import navigation

    st.html(TEAM_LINK_CSS)
    league = load_leagues().get(st.query_params.get("league", ""))
    if league is None or not league.espn_league_slug:
        st.info("Open a match from the live banner, a team's recent results or a league's upcoming matches.")
        if st.button("← Back to Leagues"):
            st.switch_page(navigation.home_page())
        st.stop()

    # Came from a team's page? Go back there, not to the league's page.
    with session_scope() as session:
        back_team = team_by_id(session, _int_param("team")) if _int_param("team") is not None else None
        # Any existing team: a team page can open a match from another competition it plays in
        # (e.g. a La Liga club's Champions League game), so the team need not be in this league.
        back_team_name = back_team.canonical_name if back_team else None
    if back_team_name is not None:
        if st.button(f"← Back to {plain(back_team_name)}"):
            back_params = {"league": league.code, "team": str(_int_param("team"))}
            if st.query_params.get("season"):
                back_params["season"] = st.query_params["season"]
            st.switch_page(navigation.team_detail_page(), query_params=back_params)
    elif st.button(f"← Back to {league.name}"):
        st.switch_page(navigation.home_page(), query_params={"league": league.code})

    with session_scope() as session:
        resolved = resolve_match(session, league)
    if resolved is None:
        st.info("That match couldn't be found. Live-banner links only work while the match is on the banner.")
        st.stop()

    first = _fetch_detail(league, resolved)
    live = resolved.state == "in" or (first is not None and first.state == "in")

    # While the match is on, the score, clock and tabs rerun on their own (a Streamlit fragment:
    # only this part, not the whole page), like the live banner does; otherwise once is enough.
    @st.fragment(run_every=LIVE_REFRESH_SECONDS if live else None)
    def _match_body() -> None:
        detail = _fetch_detail(league, resolved)
        with session_scope() as session:
            predicted = predicted_scoreline(session, league, resolved, detail)
            home_team, away_team = match_teams(session, league, resolved, detail)
            team_params = (team_page_params(home_team), team_page_params(away_team))
        _render_header(detail, resolved, predicted, team_params)

        home_name = resolved.home_name or (detail.home.name if detail else None)
        away_name = resolved.away_name or (detail.away.name if detail else None)
        if home_name and away_name:
            st.link_button("More on Google ↗", match_search_url(home_name, away_name, league.name))

        if detail is None:
            st.info("Match details aren't available from ESPN for this game right now. Try again shortly.")
            return

        lineups_tab, stats_tab, timeline_tab = st.tabs(["Lineups", "Team stats", "Timeline"])
        with lineups_tab:
            if detail.has_lineups:
                left, right = st.columns(2)
                with left:
                    _render_lineup(detail.home, team_params[0])
                with right:
                    _render_lineup(detail.away, team_params[1])
            else:
                st.caption("Lineups usually appear about an hour before kickoff.")
        with stats_tab:
            stats = team_stats_frame(detail)
            if stats.empty:
                st.caption("Team stats appear once the match is under way.")
            else:
                render_table(team_stats_styled(detail))
                st.caption("Green: stronger on that stat, red: weaker, grey: level. Fewer fouls, cards and offsides count as stronger.")
        with timeline_tab:
            timeline = timeline_frame(detail)
            if timeline.empty:
                st.caption("No goals, cards or substitutions yet.")
            else:
                figure = goal_timeline_figure(detail)
                if figure is not None:
                    st.plotly_chart(figure, use_container_width=True)
                    st.caption("Goals over time (hover a marker for the details). Squares are cards; substitutions are in the table below.")
                render_table(timeline, one_line=("Min",))
        st.caption("Match data via ESPN.")
        if live and detail is not None and detail.state == "in":
            st.caption(f"Updates every {LIVE_REFRESH_SECONDS} seconds while the match is on.")

    _match_body()
