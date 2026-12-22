"""Reusable table/chart builders for the Streamlit dashboard."""

from __future__ import annotations

import datetime as dt
import html
import re
import urllib.parse
from typing import NamedTuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from sqlalchemy.orm import Session

from soccer_predictor.config import League, TableZone, load_leagues, load_manual_captains, load_manual_star_players
from soccer_predictor.ingest import injuries as injuries_module
from soccer_predictor.ingest.news import fetch_news, match_search_url, search_news
from soccer_predictor.ingest.player_importance import resolve_current_attack_strength
from soccer_predictor.ingest.squad import fetch_squad_for_team
from soccer_predictor.model.current_form_adjustment import adjust_for_current_attack_form
from soccer_predictor.model.dixon_coles import DixonColesParams
from soccer_predictor.model.dixon_coles import tau as dixon_coles_tau
from soccer_predictor.model.markets import MatchPrediction
from soccer_predictor.model.results_form_adjustment import AVERAGE_POINTS_PER_MATCH, RESULTS_FORM_STRENGTH
from soccer_predictor.model.scoreline_matrix import DEFAULT_DISPERSION, build_matrix, marginal_pmf
from soccer_predictor.model.standings import FormGame, TeamStanding
from soccer_predictor.model.team_facts import HeadToHeadRecord, TeamFacts
from soccer_predictor.storage.repository import team_ids_in_season


def season_not_yet_scheduled(league: League, season: str, today: dt.date | None = None) -> bool:
    """True for a single_year (tournament-style) league's season that's
    still years away -- e.g. Euro 2028 while it's 2026 -- where
    football-data.org genuinely has nothing to sync yet (confirmed live: a
    404 from its matches endpoint), so suggesting `refresh_live_data.py`
    there would read as actionable but not actually fix anything. Domestic
    leagues (season_display="range") always have a continuously-running
    current season, so this never applies to them.

    `today` defaults to the real current date; overridable for tests.
    """
    if league.season_display != "single_year":
        return False
    today = today if today is not None else dt.date.today()
    return int(season) > today.year


def season_already_concluded(league: League, season: str, today: dt.date | None = None) -> bool:
    """True for a single_year (tournament-style) league's season that's
    already fully in the past -- e.g. browsing World Cup 1966 or Euro 1996
    -- where there's obviously nothing "upcoming" to load, so telling the
    user to run `refresh_live_data.py` (which only ever syncs the
    current/next tournament) would be actionable-looking but pointless.
    Domestic leagues (season_display="range") always have a continuously-
    running current season, so this never applies to them; the
    current/in-progress tournament year also doesn't count as concluded
    even with no fixtures in the next 14 days, since more could still be
    added as the tournament proceeds.

    `today` defaults to the real current date; overridable for tests.
    """
    if league.season_display != "single_year":
        return False
    today = today if today is not None else dt.date.today()
    return int(season) < today.year


def next_tournament_year(league: League) -> str | None:
    """The year of the upcoming edition for a tournament that only happens
    every few years (World Cup, Euros, Asian Cup), else None.

    The config keeps the upcoming edition as the last entry in `seasons`, so
    that's the one named. Annual single-year leagues (MLS) have one-year gaps
    between editions and are left unlabelled, as are range-style leagues."""
    if league.season_display != "single_year" or len(league.seasons) < 2:
        return None
    try:
        latest, previous = int(league.seasons[-1]), int(league.seasons[-2])
    except ValueError:
        return None
    return str(latest) if latest - previous > 1 else None


def league_option_label(league: League) -> str:
    """A League selectbox option's display text -- st.selectbox only ever
    renders plain text for its options (no <img>), so a country flag can
    only show up there as a unicode emoji, not the flag_url image used
    elsewhere (e.g. the header below the picker). Tournaments held every
    few years carry the year of their next edition, e.g. "FIFA World Cup 2030"."""
    name = league.name
    year = next_tournament_year(league)
    if year:
        name = f"{name} {year}"
    return f"{league.flag_emoji} {name}" if league.flag_emoji else name


# Windows has no flag emoji: a country's flag shows as its two letters ("ES") and England's, a
# tag sequence, as nothing useful. Twemoji's flags as a small web font (the country-flag-emoji-polyfill
# package, pinned) fill the gap; `unicode-range` limits it to the flag characters, so no other text
# ever uses it, and without it (offline) the picker falls back to the plain letters.
FLAG_FONT_URL = "https://cdn.jsdelivr.net/npm/country-flag-emoji-polyfill@0.1.8/dist/TwemojiCountryFlags.woff2"
FLAG_FONT_CSS = f"""
@font-face{{font-family:"Twemoji Country Flags";font-display:swap;
unicode-range:U+1F1E6-1F1FF,U+1F3F4,U+E0062-E007F;src:url("{FLAG_FONT_URL}") format("woff2");}}
[data-testid="stSelectbox"] input,[data-testid="stSelectboxVirtualDropdown"] [role="option"]
{{font-family:"Source Sans","Twemoji Country Flags",sans-serif;}}
"""


def inject_flag_font() -> None:
    """Let every League picker (a selectbox, so plain text only) draw its flag emoji on any system.
    Called once from the app entrypoint, so each page gets it."""
    st.html(f"<style>{FLAG_FONT_CSS}</style>")


# A shared session_state key (see timezone_selector) so picking a timezone
# in any one fixtures table applies to every other one too, rather than
# each table remembering its own independent choice.
TIMEZONE_CHOICES = {
    "Eastern (EST/EDT)": "America/New_York",
    "Central (CST/CDT)": "America/Chicago",
    "Mountain (MST/MDT)": "America/Denver",
    "Pacific (PST/PDT)": "America/Los_Angeles",
    "UTC": "UTC",
    "London (GMT/BST)": "Europe/London",
    "Central Europe (CET/CEST)": "Europe/Berlin",
}
DEFAULT_TIMEZONE_LABEL = "Eastern (EST/EDT)"
_TIMEZONE_SESSION_KEY = "display_timezone_label"
# The chosen zone also lives in the URL (`tz=Europe/London`): the links in the
# fixtures table reload the page, which starts a new session, and this is how the
# choice survives that.
TIMEZONE_QUERY_KEY = "tz"


def _timezone_label_from_url() -> str:
    zone = st.query_params.get(TIMEZONE_QUERY_KEY)
    return next((label for label, name in TIMEZONE_CHOICES.items() if name == zone), DEFAULT_TIMEZONE_LABEL)


def timezone_selector() -> ZoneInfo:
    """Renders a compact timezone picker and returns the chosen zone.

    Streamlit's dataframe grid has no per-cell click-to-edit -- this
    dropdown is the practical equivalent of "click a date to adjust it":
    one control, shared across every fixtures table via session_state, so
    changing it anywhere updates the displayed kickoff time everywhere.
    """
    st.session_state.setdefault(_TIMEZONE_SESSION_KEY, _timezone_label_from_url())
    label = st.selectbox(
        "Timezone", options=list(TIMEZONE_CHOICES.keys()), key=_TIMEZONE_SESSION_KEY
    )
    st.query_params[TIMEZONE_QUERY_KEY] = TIMEZONE_CHOICES[label]
    return ZoneInfo(TIMEZONE_CHOICES[label])


# A generous estimate (90 min + halftime + typical stoppage time) for how
# long a match lasts after kickoff. The fixtures tables have no per-match
# status, so "live" and "full time" in them are this clock-based guess; the
# LIVE NOW banner (ingest/live_scores.py) uses the same length for when a
# match is over.
LIVE_MATCH_WINDOW = dt.timedelta(hours=2, minutes=15)
# What the Kickoff column says once the match should be over -- and the
# fixture is still listed, i.e. its final score hasn't been synced yet.
FULL_TIME_LABEL = "🏁 FULL TIME"


def format_kickoff(
    kickoff_utc, fallback_date: dt.date, tz: ZoneInfo, now: dt.datetime | None = None
) -> str:
    """`kickoff_utc` is a naive-but-UTC datetime (or None/NaT for a fixture
    synced before this column existed) -- falls back to date-only display.

    Prefixes a "LIVE" marker when `now` (defaults to the real current time;
    overridable for tests) falls within LIVE_MATCH_WINDOW of kickoff, and a
    "FULL TIME" one from the end of that window on, so a match that is over
    but whose result hasn't been stored yet doesn't look like it is still to come.
    """
    if pd.isna(kickoff_utc):
        return fallback_date.strftime("%b %d, %Y")
    local = kickoff_utc.replace(tzinfo=ZoneInfo("UTC")).astimezone(tz)
    formatted = local.strftime("%b %d, %Y %I:%M %p %Z")

    now = now if now is not None else dt.datetime.now(dt.UTC).replace(tzinfo=None)
    if now < kickoff_utc:
        return formatted
    if now < kickoff_utc + LIVE_MATCH_WINDOW:
        return f"🔴 LIVE · {formatted}"
    return f"{FULL_TIME_LABEL} · {formatted}"


_LIVE_LABEL = "🔴 LIVE"
# Text of the standings table's link column (see next_match_links).
MATCH_LINK_DISPLAY_TEXT = "🔎 Search"


def selected_timezone() -> ZoneInfo:
    """The zone chosen in timezone_selector, without drawing another picker
    (for tables that only need to format dates in the user's zone)."""
    label = st.session_state.get(_TIMEZONE_SESSION_KEY) or _timezone_label_from_url()
    return ZoneInfo(TIMEZONE_CHOICES.get(label, TIMEZONE_CHOICES[DEFAULT_TIMEZONE_LABEL]))


def next_match_labels(
    fixtures_df: pd.DataFrame,
    team_names: dict[int, str],
    tz: ZoneInfo,
    now: dt.datetime | None = None,
) -> dict[int, str]:
    """Each team's "Next" cell for the standings table: its next opponent and
    when -- "Norway · Oct 06" (the date in `tz`, no time), or
    "Norway · 🔴 LIVE" while that match is in progress (within
    LIVE_MATCH_WINDOW of kickoff). `fixtures_df` needs date, home_team_id,
    away_team_id and kickoff_utc (see storage.repository.fixtures_for_league).

    A fixture whose kickoff is further back than the live window is treated
    as already played and skipped -- fixtures stay in the table until the
    next data refresh, and a finished game isn't anyone's "next" match.
    Teams with no upcoming fixture are absent.
    """
    now = now if now is not None else dt.datetime.now(dt.UTC).replace(tzinfo=None)
    labels: dict[int, str] = {}
    for row in sort_fixtures_by_kickoff(fixtures_df).itertuples(index=False):
        known_kickoff = not pd.isna(row.kickoff_utc)
        if known_kickoff and now >= row.kickoff_utc + LIVE_MATCH_WINDOW:
            continue
        if known_kickoff and row.kickoff_utc <= now:
            when = _LIVE_LABEL
        elif known_kickoff:
            when = row.kickoff_utc.replace(tzinfo=ZoneInfo("UTC")).astimezone(tz).strftime("%b %d")
        else:
            when = row.date.strftime("%b %d")
        for team_id, opponent_id in ((row.home_team_id, row.away_team_id), (row.away_team_id, row.home_team_id)):
            if team_id not in labels:
                labels[team_id] = f"{team_names.get(opponent_id, f'team#{opponent_id}')} · {when}"
    return labels


def next_match_links(
    fixtures_df: pd.DataFrame,
    team_names: dict[int, str],
    league_name: str,
    now: dt.datetime | None = None,
) -> dict[int, str]:
    """{team_id: Google-search URL} for each team's next match -- the one in
    progress right now or, failing that, the soonest upcoming one (the same
    match next_match_labels shows in "Next"; finished fixtures are skipped
    the same way). Teams with nothing scheduled have no entry. Backs the
    standings table's link column, a separate column rather than links
    inside "Next": a link column renders every cell as a link, including
    plain dates that go nowhere.
    """
    now = now if now is not None else dt.datetime.now(dt.UTC).replace(tzinfo=None)
    links: dict[int, str] = {}
    for row in sort_fixtures_by_kickoff(fixtures_df).itertuples(index=False):
        if not pd.isna(row.kickoff_utc) and now >= row.kickoff_utc + LIVE_MATCH_WINDOW:
            continue
        url = match_search_url(
            team_names.get(row.home_team_id, f"team#{row.home_team_id}"),
            team_names.get(row.away_team_id, f"team#{row.away_team_id}"),
            league_name,
        )
        links.setdefault(row.home_team_id, url)
        links.setdefault(row.away_team_id, url)
    return links


def sort_fixtures_by_kickoff(fixtures_df):
    """Upcoming fixtures in kickoff order: by date, then by kickoff time
    within a day (fixtures with no known kickoff time go last in their day).
    Sorting on `date` alone left same-day matches in arbitrary database
    order, so a 6:45pm game could sit above a noon one.
    """
    return fixtures_df.sort_values(["date", "kickoff_utc"], na_position="last", kind="stable")


# Wide enough for "🔴 LIVE NOW" at the banner's font size.
LIVE_LABEL_WIDTH = "6.5rem"


def live_match_detail_href(match) -> str | None:
    """In-app link to a live-banner match's detail page (views/match_detail.py):
    by ESPN's event id when the match came from ESPN, else by team names and
    date so the page can find it on ESPN. None when neither is known."""
    if getattr(match, "event_id", None):
        query = {"league": match.league_code, "event": match.event_id}
    elif getattr(match, "match_date", None):
        query = {
            "league": match.league_code,
            "home_name": match.home_name,
            "away_name": match.away_name,
            "date": match.match_date.isoformat(),
        }
    else:
        return None
    return "/match_detail?" + urllib.parse.urlencode(query, quote_via=urllib.parse.quote)


def live_scores_banner_html(live_matches: list, leagues: dict[str, League]) -> str:
    """The banner's markup: at most two rows however many matches there are
    (the first half of the matches on the top row, the rest below), each row
    scrolling sideways if it's still too long for the page. Matches in
    progress show their running score and clock; recently finished ones show
    the final score marked "FT" (slightly muted). With no score known (the
    clock-based fallback) it reads "Home vs Away". Every match links to its
    match detail page in this app (a Google search only if the match is too
    thinly identified for that) and carries its league's NAME -- not its flag emoji: the
    international competitions all share the UN flag, and Windows has no flag
    glyphs at all (it renders the two-letter code, "UN"). All text is
    HTML-escaped.
    """
    items = []
    for m in live_matches:
        league = leagues.get(m.league_code)
        league_name = league.name if league else m.league_code
        detail_href = live_match_detail_href(m)
        if detail_href is not None:
            # Same tab, like the standings' team links: the detail page is part of the app.
            link_attrs = f'href="{html.escape(detail_href)}" target="_self"'
        else:
            url = match_search_url(m.home_name, m.away_name, league_name)
            link_attrs = f'href="{html.escape(url)}" target="_blank" rel="noopener noreferrer"'
        if m.home_score is None or m.away_score is None:
            versus = f"{html.escape(m.home_name)} vs {html.escape(m.away_name)}"
        else:
            versus = (
                f"{html.escape(m.home_name)} {int(m.home_score)}-{int(m.away_score)} {html.escape(m.away_name)}"
            )
        clock = f" ({html.escape(str(m.clock_label))})" if m.clock_label else ""
        muted = "opacity:0.7;" if getattr(m, "finished", False) else ""
        # Inherits the banner's colour and only underlines on hover, so it
        # reads as the same text, not a block of blue links.
        items.append(
            f'<a {link_attrs} '
            f'class="live-match-link" style="color:inherit;text-decoration:none;white-space:nowrap;{muted}">'
            f"<b>{html.escape(league_name)}</b> {versus}{clock}</a>"
        )

    any_live = any(not getattr(m, "finished", False) for m in live_matches)
    heading = "🔴 <b>LIVE NOW</b>" if any_live else "🏁 <b>FULL TIME</b>"
    per_row = -(-len(items) // 2)  # ceil: the top row gets the extra match when odd
    rows = [items[:per_row], items[per_row:]]
    divider = '<span style="opacity:0.35;">|</span>'
    row_style = "display:flex;gap:12px;align-items:center;overflow-x:auto;white-space:nowrap;line-height:1.6;"
    row_html = []
    for i, row in enumerate(rows):
        if not row:
            continue
        # The second row gets an empty spacer the same width as the label, so
        # its matches line up under the first row's instead of under "LIVE NOW".
        label_style = f'display:inline-block;min-width:{LIVE_LABEL_WIDTH};white-space:nowrap;'
        label = f'<span style="{label_style}">{heading}</span>' if i == 0 else f'<span style="{label_style}"></span>'
        row_html.append(f'<div style="{row_style}">{label}{divider.join(f" {x} " for x in row)}</div>')
    hover_css = "<style>a.live-match-link:hover{text-decoration:underline !important;}</style>"
    return f'{hover_css}<div style="font-size:0.85rem;margin:0.25rem 0 0.5rem;">{"".join(row_html)}</div>'


def render_live_scores_banner(live_matches: list, leagues: dict[str, League]) -> None:
    """The Leagues page's top "LIVE NOW" banner, with REAL running scores
    and recent final scores -- see ingest/live_scores.py::fetch_all_live_matches.
    No-op for an empty list -- the caller falls back to the older
    kickoff-window guess in that case, not this function's job to know about
    that.
    """
    if not live_matches:
        return
    st.markdown(live_scores_banner_html(live_matches, leagues), unsafe_allow_html=True)


def _relative_time(published_at: dt.datetime, now: dt.datetime | None = None) -> str:
    now = now if now is not None else dt.datetime.now(dt.UTC)
    seconds = (now - published_at).total_seconds()
    if seconds < 60:
        return "just now"
    if seconds < 3600:
        return f"{int(seconds // 60)}m ago"
    if seconds < 86400:
        return f"{int(seconds // 3600)}h ago"
    return f"{int(seconds // 86400)}d ago"


def match_team_crest(title: str, crest_by_team_name: dict[str, str]) -> str | None:
    """Crest URL of the team a headline is about, by finding a team name in
    it ("Man City charges: ..." -> Man City's crest). The longest matching
    name wins so "Man City" isn't shadowed by a shorter name; None if no
    team is named (or the name differs, e.g. "Man Utd" vs "Man United").
    """
    lowered = title.casefold()
    best: tuple[str, str] | None = None
    for name, url in crest_by_team_name.items():
        if name.casefold() in lowered and (best is None or len(name) > len(best[0])):
            best = (name, url)
    return best[1] if best else None


_TICKER_STYLE = (
    "display:flex;gap:10px;align-items:center;overflow-x:auto;white-space:nowrap;"
    "padding:4px 0 6px;margin:0.25rem 0 0.5rem;scrollbar-width:thin;"
)
_TICKER_ITEM_STYLE = (
    "display:inline-flex;align-items:center;gap:7px;flex:0 0 auto;max-width:340px;"
    "padding:5px 10px;border:1px solid rgba(128,128,128,0.35);border-radius:8px;"
    "text-decoration:none;color:inherit;font-size:0.82rem;"
)


def news_ticker_html(
    articles: list,
    crest_by_team_name: dict[str, str] | None = None,
    default_icon: str | None = None,
    now: dt.datetime | None = None,
) -> str:
    """One slim, horizontally scrolling row of small headline chips (badge +
    truncated headline + a link arrow), each opening the article in a new tab
    -- the layout the Premier League's own site uses for its news strip.
    Hovering a chip shows the full headline, source and age.

    Everything here came from the web, so every value placed into the HTML is
    escaped (including attribute values) and links are only ever
    `https://` (ingest/news.py drops anything else). Returns "" for no articles.
    """
    if not articles:
        return ""
    crests = crest_by_team_name or {}
    chips = []
    for a in articles:
        icon_url = match_team_crest(a.title, crests) or default_icon
        icon = (
            f'<img src="{html.escape(icon_url, quote=True)}" '
            'style="height:20px;width:20px;object-fit:contain;flex:none;">'
            if icon_url
            else ""
        )
        tooltip = html.escape(f"{a.title} — {a.source}, {_relative_time(a.published_at, now)}", quote=True)
        chips.append(
            f'<a href="{html.escape(a.url, quote=True)}" target="_blank" rel="noopener noreferrer" '
            f'title="{tooltip}" style="{_TICKER_ITEM_STYLE}">{icon}'
            f'<span style="overflow:hidden;text-overflow:ellipsis;min-width:0;">{html.escape(a.title)}</span>'
            '<span style="opacity:0.6;flex:none;">↗</span></a>'
        )
    attribution = '<span style="opacity:0.5;font-size:0.7rem;flex:none;">via Google News</span>'
    return f'<div style="{_TICKER_STYLE}">' + "".join(chips) + attribution + "</div>"


def render_news_ticker(
    articles: list, crest_by_team_name: dict[str, str] | None = None, default_icon: str | None = None
) -> None:
    """The compact news strip (see news_ticker_html). Renders nothing at all
    when there are no articles (nothing recent, or ingest/news.py's fetch
    failed and returned []) -- the strip is meant to take almost no space, so
    an empty placeholder would just be clutter.
    """
    markup = news_ticker_html(articles, crest_by_team_name, default_icon)
    if markup:
        st.markdown(markup, unsafe_allow_html=True)


_RESULT_ROW_STYLE = (
    "display:flex;align-items:flex-start;gap:10px;padding:8px 0;"
    "border-bottom:1px solid rgba(128,128,128,0.25);"
)


def news_results_html(
    articles: list,
    crest_by_team_name: dict[str, str] | None = None,
    default_icon: str | None = None,
    now: dt.datetime | None = None,
) -> str:
    """Search results as a vertical list -- unlike the strip's truncated
    chips, each row shows the FULL headline (wrapping) with its source and
    age underneath, since someone searching wants to read what they found.
    Same escaping rules as news_ticker_html. Returns "" for no articles.
    """
    if not articles:
        return ""
    crests = crest_by_team_name or {}
    rows = []
    for a in articles:
        icon_url = match_team_crest(a.title, crests) or default_icon
        icon = (
            f'<img src="{html.escape(icon_url, quote=True)}" '
            'style="height:22px;width:22px;object-fit:contain;flex:none;margin-top:2px;">'
            if icon_url
            else '<span style="width:22px;flex:none;"></span>'
        )
        rows.append(
            f'<div style="{_RESULT_ROW_STYLE}">{icon}<div style="min-width:0;">'
            f'<a href="{html.escape(a.url, quote=True)}" target="_blank" rel="noopener noreferrer" '
            f'style="text-decoration:none;color:inherit;font-weight:600;">{html.escape(a.title)} '
            '<span style="opacity:0.6;">↗</span></a>'
            f'<div style="opacity:0.6;font-size:0.78rem;">{html.escape(a.source)} · '
            f"{_relative_time(a.published_at, now)}</div></div></div>"
        )
    return "<div>" + "".join(rows) + "</div>"


MAX_NEWS_SEARCHES_PER_SESSION = 30


def render_news_section(
    base_query: str,
    scope_key: str,
    crest_by_team_name: dict[str, str] | None = None,
    default_icon: str | None = None,
) -> None:
    """The league/team page's whole news area: the compact headline strip
    (newest few, see news_ticker_html) plus a search box underneath. Typing
    in the box (Enter to run) searches news within this page's scope -- see
    ingest/news.py::search_news -- and shows the matches below the strip.

    `scope_key` makes the text box's widget key unique per page/league/team
    so a search typed on one page doesn't carry over to another.
    """
    render_news_ticker(fetch_news(base_query), crest_by_team_name, default_icon)
    search_text = st.text_input(
        "Search news",
        key=f"news_search_{scope_key}",
        placeholder="Search news, e.g. 115 charges",
        label_visibility="collapsed",
    )
    if not search_text.strip():
        return
    # Per-session cap on different searches (repeats are free: they are cached).
    searched = st.session_state.setdefault("news_searches", set())
    if search_text not in searched and len(searched) >= MAX_NEWS_SEARCHES_PER_SESSION:
        st.caption("Search limit reached for this session - reload the page to search again.")
        return
    searched.add(search_text)
    results = search_news(base_query, search_text)
    markup = news_results_html(results, crest_by_team_name, default_icon)
    if markup:
        st.caption(f"{len(results)} result(s), newest first")
        st.markdown(markup, unsafe_allow_html=True)
    else:
        st.caption("No news found for that search.")


def youtube_search_url(home_name: str, away_name: str, match_date: dt.date) -> str:
    """A YouTube search-results link for one specific match -- no API key or
    network call, just a query built to reliably surface that match's real
    highlights near the top of YouTube's own results (home team first,
    since that's how highlight videos are usually titled).
    """
    query = f"{home_name} vs {away_name} {match_date.isoformat()} highlights"
    return f"https://www.youtube.com/results?search_query={urllib.parse.quote_plus(query)}"


def live_sync_requirement_note(league: League | None) -> str:
    """The parenthetical explaining what running refresh_live_data.py needs
    for this league -- football-data.org leagues need an API key; ESPN
    -backed leagues (data_source == "espn", e.g. MLS) need nothing at all.
    Returns "" (not a placeholder) so callers can splice it straight into a
    sentence without a leading space appearing for ESPN leagues. `league`
    may be None at some call sites (e.g. an unresolved league code) -- falls
    back to the football-data.org note in that case, same as this app's
    prior (pre-ESPN) behavior everywhere.
    """
    if league is not None and league.data_source == "espn":
        return ""
    return " (needs FOOTBALL_DATA_ORG_API_KEY in .env)"


_FORM_EMOJI = {"W": "🟩", "D": "⬜", "L": "🟥"}

# Colored square rather than a colored arrow glyph: reliably renders the
# same way everywhere (same trick as _FORM_EMOJI above), unlike arrow emoji
# whose color varies by platform/font and is never actually green or red.
ZONE_MARKER = {"qualify": "🟩", "playoff": "🟧", "relegation": "🟥"}

# Same three kinds as ZONE_MARKER's emoji legend, as text colors on the Pos
# number: qualify=green, playoff=amber, relegation=red.
_ZONE_TEXT_COLOR = {
    "qualify": "color: #2e7d32; font-weight: 700",
    "playoff": "color: #f9a825; font-weight: 700",
    "relegation": "color: #c62828; font-weight: 700",
}


def _zone_kind(pos: int, zones: list[TableZone]) -> str:
    for zone in zones:
        if zone.start <= pos <= zone.end:
            return zone.kind
    return ""


def _short_date(value) -> str:
    try:
        return f"{value:%b} {value.day}"
    except (TypeError, ValueError, AttributeError):
        return ""


def form_game_tooltip(game: FormGame, result: str) -> str:
    """Hover text for one form square: "Spain vs Argentina · Score 1-0 · Oct 5
    (Win)". Home team first, as the match was played."""
    word = {"W": "Win", "D": "Draw", "L": "Loss"}.get(result, "")
    parts = [f"{game.home_name} vs {game.away_name}", f"Score {game.home_goals}-{game.away_goals}"]
    date_text = _short_date(game.date)
    if date_text:
        parts.append(date_text)
    return " · ".join(parts) + (f" ({word})" if word else "")


def _safe_image_url(url: str | None) -> str | None:
    # Crest URLs come from third-party APIs: only ever load plain web images.
    return url if url and url.startswith(("https://", "http://")) else None


STANDINGS_TABLE_CSS = """<style>
.fb-table-wrap{overflow-x:auto;margin:0.25rem 0 1rem;}
table.fb-table{width:100%;border-collapse:collapse;font-size:0.85rem;}
table.fb-table th{font-weight:600;opacity:0.7;text-align:right;padding:6px 8px;border-bottom:1px solid rgba(128,128,128,0.35);white-space:nowrap;}
table.fb-table td{padding:5px 8px;border-bottom:1px solid rgba(128,128,128,0.18);text-align:right;white-space:nowrap;}
table.fb-table tr:hover td{background:rgba(128,128,128,0.10);}
table.fb-table .left{text-align:left;}
table.fb-table th[data-sort]{cursor:pointer;user-select:none;}
table.fb-table th[data-sort]:hover{opacity:1;}
table.fb-table th[aria-sort=ascending]::after{content:" ▲";font-size:0.7em;}
table.fb-table th[aria-sort=descending]::after{content:" ▼";font-size:0.7em;}
table.fb-table.compact th,table.fb-table.compact td{padding-left:5px;padding-right:5px;}
table.fb-table a.team{color:inherit;text-decoration:none;font-weight:600;}
table.fb-table a.team:hover{text-decoration:underline;}
table.fb-table a.player{color:inherit;font-weight:600;text-decoration:underline dotted;text-underline-offset:3px;}
table.fb-table a.player:hover,table.fb-table a.player.on{text-decoration:underline solid;}
table.fb-table a.club,table.fb-table a.profile{color:inherit;text-decoration:none;}
table.fb-table a.club:hover,table.fb-table a.profile:hover{text-decoration:underline;}
table.fb-table a.stat,table.fb-table a.injured{color:inherit;text-decoration:underline dotted;text-underline-offset:3px;}
table.fb-table a.stat:hover,table.fb-table a.stat.on,table.fb-table a.injured:hover,table.fb-table a.injured.on{text-decoration:underline solid;}
table.fb-table tr.selected td{background:rgba(128,128,128,0.20);}
table.fb-table a.search{text-decoration:none;white-space:nowrap;}
table.fb-table .form span,table.fb-table .form a{cursor:help;margin-right:1px;}
table.fb-table .form a{text-decoration:none;color:inherit;}
table.fb-table .form a{cursor:pointer;}
table.fb-table .form a:hover{filter:brightness(1.25);}
table.fb-table img.crest{height:18px;width:auto;vertical-align:middle;border-radius:2px;}
table.fb-table .impact{display:inline-block;width:3rem;height:6px;border-radius:3px;margin-right:6px;vertical-align:middle;overflow:hidden;background:rgba(128,128,128,0.25);}
table.fb-table .impact i{display:block;height:100%;background:var(--primary-color,#ff4b4b);}
</style>"""


# Points for a team's form score: what a win/draw is worth in the table, so
# sorting the Form column puts the best recent run first.
FORM_POINTS = {"W": 3, "D": 1, "L": 0}

# Columns that can be sorted: header -> (kind, direction of the first click).
# Pos and Team start ascending (1st first, A-Z); the stats start highest-first.
# Next and Search are not sortable.
SORTABLE_COLUMNS = {
    "Pos": ("num", "asc"),
    "Team": ("text", "asc"),
    "Pl": ("num", "desc"),
    "W": ("num", "desc"),
    "D": ("num", "desc"),
    "L": ("num", "desc"),
    "GF": ("num", "desc"),
    "GA": ("num", "desc"),
    "GD": ("num", "desc"),
    "Pts": ("num", "desc"),
    "Form": ("num", "desc"),
}

# Click-to-sort for the standings tables. A table in st.markdown can't carry a
# script, so this one small, STATIC script (it contains no data from the
# database or any API) is injected once per page with
# st.html(unsafe_allow_javascript=True) -- see inject_standings_sort. It listens
# on `document` rather than on each table, so it keeps working after Streamlit
# replaces the tables on a rerun. A header click cycles: first direction ->
# reversed -> back to the original order.
STANDINGS_SORT_JS = """
(function () {
  if (window.__fbSortInstalled) return;
  window.__fbSortInstalled = true;
  document.addEventListener('click', function (event) {
    var th = event.target.closest ? event.target.closest('table.fb-table th[data-sort]') : null;
    if (!th) return;
    var table = th.closest('table');
    var body = table.tBodies[0];
    var rows = Array.prototype.slice.call(body.rows);
    rows.forEach(function (row, i) { if (row.dataset.order === undefined) row.dataset.order = i; });

    var firstAsc = th.getAttribute('data-first') === 'asc';
    var first = firstAsc ? 'ascending' : 'descending';
    var second = firstAsc ? 'descending' : 'ascending';
    var current = th.getAttribute('aria-sort');
    var next = !current ? first : (current === first ? second : null);

    Array.prototype.forEach.call(table.querySelectorAll('th[aria-sort]'), function (other) {
      other.removeAttribute('aria-sort');
    });
    if (next) th.setAttribute('aria-sort', next);

    var column = th.cellIndex;
    var numeric = th.getAttribute('data-sort') === 'num';
    var sign = next === 'descending' ? -1 : 1;
    rows.sort(function (a, b) {
      var byOrder = a.dataset.order - b.dataset.order;
      if (!next) return byOrder;
      var x = a.cells[column].getAttribute('data-v');
      var y = b.cells[column].getAttribute('data-v');
      var result = numeric ? parseFloat(x) - parseFloat(y) : x.localeCompare(y);
      return result * sign || byOrder;
    });
    rows.forEach(function (row) { body.appendChild(row); });
  });
})();
"""


def inject_standings_sort() -> None:
    """Call once per page render, before drawing any standings table."""
    st.html(f"<script>{STANDINGS_SORT_JS}</script>", unsafe_allow_javascript=True)


def _form_square(game: FormGame, result: str, league_code: str, match_details: bool, season: str, tz_name: str) -> str:
    """One form square: with its hover text, and a link to the game's page when there is one."""
    title = html.escape(form_game_tooltip(game, result), quote=True)
    can_link = match_details and game.home_id is not None and game.away_id is not None and hasattr(game.date, "isoformat")
    if not can_link:
        return f'<span title="{title}">{_FORM_EMOJI[result]}</span>'
    href = (
        f"/match_detail?league={urllib.parse.quote(league_code)}&home={game.home_id}&away={game.away_id}"
        f"&date={game.date.isoformat()[:10]}"
    )
    if tz_name:
        href += f"&tz={urllib.parse.quote(tz_name, safe='/')}"
    return f'<a href="{html.escape(href)}" target="_self" title="{title}">{_FORM_EMOJI[result]}</a>'


def standings_table_html(
    standings: list[TeamStanding],
    crest_urls: dict[int, str],
    next_labels: dict[int, str],
    zones: list[TableZone] = (),
    match_links: dict[int, str] | None = None,
    league_code: str = "",
    name_filter: str = "",
    season: str = "",
    tz_name: str = "",
    match_details: bool = False,
) -> str:
    """A league table as HTML (a Streamlit dataframe can't put a tooltip on a
    single cell). Hovering a form square shows the game behind it -- "Spain vs
    Argentina · Score 1-0 · Oct 5 (Win)" -- and, when the competition has match
    pages (`match_details`), clicking it opens that game's page. The team name links to its page.

    Positions come from the full `standings` order, so filtering with
    `name_filter` (case-insensitive substring) keeps each team's real rank.
    `season` is added to each team link so Team Detail's Back button returns to
    the same season (the link reloads the page, which resets the picker); `tz_name`
    likewise carries the chosen display timezone.
    Everything from the database or an API is HTML-escaped.
    """
    needle = name_filter.casefold()
    body = []
    for pos, standing in enumerate(standings, start=1):
        if needle and needle not in standing.team_name.casefold():
            continue
        zone_style = _ZONE_TEXT_COLOR.get(_zone_kind(pos, zones), "")
        crest = _safe_image_url(crest_urls.get(standing.team_id))
        crest_html = f'<img class="crest" src="{html.escape(crest)}" alt="">' if crest else ""
        team_url = f"/team_detail?league={urllib.parse.quote(league_code)}&team={standing.team_id}"
        if season:
            team_url += f"&season={urllib.parse.quote(season)}"
        if tz_name:  # the team page shows kickoffs in the zone chosen here
            team_url += f"&tz={urllib.parse.quote(tz_name, safe='/')}"
        squares = "".join(
            _form_square(game, result, league_code, match_details, season, tz_name)
            for result, game in zip(standing.form, standing.form_games)
        )
        # Older callers/tests may give a form with no games: still show the squares.
        if not standing.form_games:
            squares = "".join(f"<span>{_FORM_EMOJI[r]}</span>" for r in standing.form)
        search_url = (match_links or {}).get(standing.team_id)
        search_html = (
            f'<a class="search" href="{html.escape(search_url)}" target="_blank" rel="noopener noreferrer">'
            f"{html.escape(MATCH_LINK_DISPLAY_TEXT)}</a>"
            if search_url
            else ""
        )
        form_score = sum(FORM_POINTS.get(result, 0) for result in standing.form)
        body.append(
            "<tr>"
            f'<td style="{zone_style}" data-v="{pos}">{pos}</td>'
            f'<td class="left">{crest_html}</td>'
            f'<td class="left" data-v="{html.escape(standing.team_name.casefold(), quote=True)}">'
            f'<a class="team" href="{html.escape(team_url)}" target="_self">{html.escape(standing.team_name)}</a></td>'
            f'<td data-v="{standing.played}">{standing.played}</td><td data-v="{standing.won}">{standing.won}</td>'
            f'<td data-v="{standing.drawn}">{standing.drawn}</td><td data-v="{standing.lost}">{standing.lost}</td>'
            f'<td data-v="{standing.goals_for}">{standing.goals_for}</td>'
            f'<td data-v="{standing.goals_against}">{standing.goals_against}</td>'
            f'<td data-v="{standing.goal_diff}">{standing.goal_diff}</td>'
            f'<td data-v="{standing.points}"><b>{standing.points}</b></td>'
            f'<td class="left form" data-v="{form_score}">{squares}</td>'
            f'<td class="left">{html.escape(next_labels.get(standing.team_id, ""))}</td>'
            f'<td class="left">{search_html}</td>'
            "</tr>"
        )

    headers = ["Pos", "", "Team", "Pl", "W", "D", "L", "GF", "GA", "GD", "Pts", "Form", "Next", "Search"]
    left = {"", "Team", "Form", "Next", "Search"}
    head_cells = []
    for h in headers:
        css = ' class="left"' if h in left else ""
        sort = SORTABLE_COLUMNS.get(h)
        sort_attrs = f' data-sort="{sort[0]}" data-first="{sort[1]}" title="Click to sort"' if sort else ""
        head_cells.append(f"<th{css}{sort_attrs}>{h}</th>")
    head = "".join(head_cells)
    return (
        f'{STANDINGS_TABLE_CSS}<div class="fb-table-wrap"><table class="fb-table">'
        f"<thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"
    )


class TableColumn(NamedTuple):
    """One column of sortable_table_html. `sort` is "num" or "text" for a column
    a header click sorts (None for one that cannot be), `first` the direction of
    the first click ("asc" | "desc"), `hint` the header's hover text."""

    label: str
    left: bool = False
    sort: str | None = None
    first: str = "desc"
    hint: str = ""


class TableCell(NamedTuple):
    """`markup` is already HTML-escaped; `value` is what a click on the header sorts by."""

    markup: str
    value: float | str | None = None


def sortable_table_html(
    columns: list[TableColumn], rows: list[list[TableCell]], compact: bool = False, selected: int | None = None
) -> str:
    """A click-to-sort table in the standings table's style (call
    inject_standings_sort() once on the page for the sorting). A cell with no
    sort value sorts as -1, so on a numeric column it comes after every real one
    when the biggest is shown first. `compact` tightens the cell padding for a
    table that has to fit in half a page. `selected` is the index in `rows` of
    the row to highlight."""
    head = []
    for column in columns:
        css = ' class="left"' if column.left else ""
        sort = (
            f' data-sort="{column.sort}" data-first="{column.first}" title="{html.escape(column.hint or "Click to sort", quote=True)}"'
            if column.sort
            else (f' title="{html.escape(column.hint, quote=True)}"' if column.hint else "")
        )
        head.append(f"<th{css}{sort}>{html.escape(column.label)}</th>")
    body = []
    for index, row in enumerate(rows):
        cells = []
        for column, cell in zip(columns, row):
            value = cell.value if cell.value is not None else (-1 if column.sort == "num" else "")
            data = f' data-v="{html.escape(str(value), quote=True)}"' if column.sort else ""
            css = ' class="left"' if column.left else ""
            cells.append(f"<td{css}{data}>{cell.markup}</td>")
        selected_class = ' class="selected"' if index == selected else ""
        body.append(f"<tr{selected_class}>{''.join(cells)}</tr>")
    return (
        f'{STANDINGS_TABLE_CSS}<div class="fb-table-wrap"><table class="fb-table{" compact" if compact else ""}">'
        f"<thead><tr>{''.join(head)}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"
    )


def _signed_number(value: float, places: int = 2) -> str:
    return f"{'+' if value >= 0 else '−'}{abs(value):.{places}f}"


LEADERBOARD_DEFENSE_COLUMN = "Defense (goals-conceded multiplier, lower is better)"

# The URL parameter that opens how one leaderboard figure is built, under the table:
# "<team id>-<attack|defense|net>". The figure's link reloads the Predictor with it set.
RATING_PARAM = "rating"
RATING_KINDS = ("attack", "defense", "net")


def rating_key(team_id: int, kind: str) -> str:
    return f"{team_id}-{kind}"


def parse_rating_key(text: str | None) -> tuple[int, str] | None:
    """(team id, "attack" | "defense" | "net") from a `rating` URL parameter, None if it isn't one."""
    try:
        team, kind = (text or "").split("-", 1)
        team_id = int(team)
    except ValueError:
        return None
    return (team_id, kind) if team_id > 0 and kind in RATING_KINDS else None


def team_page_href(league_code: str, team_id: int) -> str:
    return f"/team_detail?league={urllib.parse.quote(league_code)}&team={team_id}"


def page_link_start(league_code: str, tz_name: str = "", page_params: str = "") -> str:
    """The start of a link back to the Predictor ("?league=..."), carrying the page's timezone
    and `page_params` ("&name=value..." already URL-encoded) so they survive the reload."""
    tz_part = f"&tz={urllib.parse.quote(tz_name, safe='/')}" if tz_name else ""
    return f"?league={urllib.parse.quote(league_code)}{tz_part}{page_params}"


LEADERBOARD_COLUMNS = [
    TableColumn("#", sort="num", first="asc"),
    TableColumn("", left=True),  # the crest
    TableColumn("Team", left=True, sort="text", first="asc", hint="Click to sort; click a name for the team's page"),
    TableColumn(
        "Attack",
        sort="num",
        hint="Scoring strength, adjusted for this season's chances created. Higher is better. Click a figure to see how it is calculated",
    ),
    TableColumn(
        "Attack (results only)",
        sort="num",
        hint="The same rating from match results alone, before the adjustment. Click a figure to see how it is calculated",
    ),
    TableColumn(
        "Defense (lower is better)",
        sort="num",
        first="asc",
        hint="Goals conceded compared with an average team. Click a figure to see how it is calculated",
    ),
    TableColumn(
        "Net strength",
        sort="num",
        hint="Attack minus defense: the table is ranked by this. Click a figure to see how it is calculated",
    ),
]


def leaderboard_table_html(
    leaderboard: pd.DataFrame,
    league_code: str,
    crest_urls: dict[int, str],
    name_filter: str = "",
    tz_name: str = "",
    page_params: str = "",
    selected: tuple[int, str] | None = None,
) -> str:
    """The team-strength leaderboard (from leaderboard_dataframe) as a sortable
    HTML table. A team's name opens its page; each attack, defense and net strength
    figure reloads this page with `rating=` set, which shows how that figure is built
    under the table. Ranks come from the full leaderboard, so filtering with
    `name_filter` (case-insensitive substring) keeps each team's real rank.
    `selected` is the (team id, kind) whose workings are open: its row is marked, and
    so is the figure. `tz_name` and `page_params` ("&name=value..." already URL-encoded)
    travel in those links so the page's timezone and date range survive the reload.
    Everything from the database is HTML-escaped."""
    needle = name_filter.casefold()
    page_start = page_link_start(league_code, tz_name, page_params)

    def figure(team_id: int, kind: str, text: str, value: float) -> TableCell:
        href = f"{page_start}&{RATING_PARAM}={rating_key(team_id, kind)}"
        picked = " on" if selected == (team_id, kind) else ""
        link = (
            f'<a class="stat{picked}" href="{html.escape(href)}" target="_self" '
            f'title="How this is calculated">{text}</a>'
        )
        return TableCell(link, value)

    kept_rows = []
    selected_row = None
    for rank, row in enumerate(leaderboard.to_dict("records"), start=1):
        team, team_id = row["Team"], row["team_id"]
        if needle and needle not in team.casefold():
            continue
        if selected is not None and selected[0] == team_id:
            selected_row = len(kept_rows)
        crest = _safe_image_url(crest_urls.get(team_id))
        crest_html = f'<img class="crest" src="{html.escape(crest)}" alt="">' if crest else ""
        attack, results_only = row["Attack"], row["Attack (from results only)"]
        defense, net = row[LEADERBOARD_DEFENSE_COLUMN], row["Net strength"]
        kept_rows.append(
            [
                TableCell(str(rank), rank),
                TableCell(crest_html),
                TableCell(
                    f'<a class="team" href="{html.escape(team_page_href(league_code, team_id))}" '
                    f'target="_self">{html.escape(team)}</a>',
                    team.casefold(),
                ),
                figure(team_id, "attack", f"{attack:.2f}", attack),
                figure(team_id, "attack", f"{results_only:.2f}", results_only),
                figure(team_id, "defense", f"{defense:.2f}", defense),
                figure(team_id, "net", f"<b>{_signed_number(net)}</b>", net),
            ]
        )
    return sortable_table_html(LEADERBOARD_COLUMNS, kept_rows, selected=selected_row)


def leaderboard_dataframe(
    params: DixonColesParams, team_names: dict[int, str], team_ids: set[int] | None = None
) -> pd.DataFrame:
    """Includes a `team_id` column for callers that need to map a row back to
    a team (the leaderboard table links each name to its team page).

    The model also rates clubs from earlier seasons that have since left the
    league. `team_ids`, when it names at least two of the rated teams, limits
    the leaderboard to them (see current_season_leaderboard); otherwise every
    rated team is listed.

    "Attack" is current-form-adjusted (same
    ingest.player_importance.resolve_current_attack_strength /
    model.current_form_adjustment.adjust_for_current_attack_form used per-
    fixture in prediction.service.predict_fixture, applied here per team
    instead) -- identical to "Attack (from results only)" for any team with
    no current-season stats coverage (UCL, WC, EURO) or no real signal
    (early season, fetch failure). Net strength is sorted on the adjusted
    value, so the ranking itself reflects the current-form signal too, not
    just each fixture's own prediction.
    """
    listed = [team_id for team_id in params.attack if team_ids is None or team_id in team_ids]
    if team_ids is not None and len(listed) < 2:
        listed = list(params.attack)
    rows = []
    for team_id in listed:
        base_attack = params.attack[team_id]
        team_name = team_names.get(team_id, f"team#{team_id}")
        relative_xg_strength = resolve_current_attack_strength(team_name, params.league_code)
        adjusted_attack = adjust_for_current_attack_form(base_attack, relative_xg_strength)
        rows.append(
            {
                "team_id": team_id,
                "Team": team_name,
                "Attack": adjusted_attack,
                "Attack (from results only)": base_attack,
                LEADERBOARD_DEFENSE_COLUMN: params.defense[team_id],
                "Net strength": adjusted_attack - params.defense[team_id],
            }
        )
    return pd.DataFrame(rows).sort_values("Net strength", ascending=False).reset_index(drop=True)


def current_season_leaderboard(
    session: Session, league: League | None, params: DixonColesParams, team_names: dict[int, str]
) -> pd.DataFrame:
    """The leaderboard of the clubs in `league`'s current (latest configured) season:
    those with a result in it or a fixture still to play. A competition whose
    current edition has not started (the next World Cup) lists every rated team."""
    team_ids = (
        team_ids_in_season(session, league.code, str(league.seasons[-1]), dt.date.today()) if league is not None else None
    )
    return leaderboard_dataframe(params, team_names, team_ids)


# Plain-English headers for the model's probabilities (shown as 0-100 values,
# so the "%" in the header is the unit). Deliberately not "P(Home)"-style
# notation -- that read as math jargon to casual readers -- and not bare
# "Home"/"Away" either, which are already the team-name columns.
HOME_WIN_COLUMN = "Home win %"
DRAW_COLUMN = "Draw %"
AWAY_WIN_COLUMN = "Away win %"
OVER_2_5_COLUMN = "Over 2.5 goals %"
BTTS_COLUMN = "Both teams score %"


PERCENT_COLUMNS = (HOME_WIN_COLUMN, DRAW_COLUMN, AWAY_WIN_COLUMN, OVER_2_5_COLUMN, BTTS_COLUMN)


def fixture_percent_column_config() -> dict:
    """column_config for the five percentage columns above, two decimals --
    without it a pandas Styler-backed st.dataframe renders them as
    e.g. "64.000000". (style_fixture_predictions formats them too, which is
    what covers st.table and tables with no column_config.)
    """
    return {name: st.column_config.NumberColumn(format="%.2f") for name in PERCENT_COLUMNS}


def _as_percent(probability: float) -> float:
    return round(probability * 100, 2)


_MARKDOWN_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+!|<>~$:-])")


def _escape_markdown(text: str) -> str:
    """`text` with markdown stripped of its meaning, so names and news from
    outside render as plain text."""
    return _MARKDOWN_SPECIAL.sub(r"\\\1", text or "")


# Where the injuries table's pixels go: enough for every row without a tiny
# scroll window, up to a cap (a longer list scrolls inside the table instead).
INJURY_ROW_PX = 35
INJURY_HEADER_PX = 38
INJURY_TABLE_MAX_PX = 900


def table_height(rows: int) -> int:
    """Pixels for a dataframe that shows `rows` rows plus its header, up to a cap."""
    return min(INJURY_HEADER_PX + INJURY_ROW_PX * rows + 4, INJURY_TABLE_MAX_PX)


def injury_column_config() -> dict:
    """How the injuries table's columns are formatted (dashboard/injury_table.py's
    PLAYER_COLUMNS): shared by the Injuries tab and each team's page so they read alike."""
    return {
        "Chance of playing": st.column_config.NumberColumn(
            "Chance of playing", format="%d%%", help="How likely he is to play the next match."
        ),
        "Expected back": st.column_config.DateColumn(
            "Expected back",
            format="D MMM YYYY",
            help="Some feeds only say roughly when (\"mid-November\"); those show the middle of the month.",
        ),
        "Impact": st.column_config.ProgressColumn(
            "Impact",
            min_value=0.0,
            max_value=1.0,
            format="%.2f",
            help="How much the model discounts the team for him (an attacker lowers its attack, "
            "a defender or keeper raises the goals it concedes). A doubtful player counts for less.",
        ),
    }


def injury_source_note(league_code: str) -> str | None:
    """Where a league's automatic injury news comes from, or None if it has no
    source that needs crediting."""
    league = load_leagues().get(league_code)
    if league is not None and league.team_type == "national":
        return (
            "A player hurt or doubtful at his club (in the Premier League, La Liga, Bundesliga, Serie A, Ligue 1 or "
            "the Champions League) is also listed for his country, marked Club injury. Only players named in a "
            "recent World Cup or Euros squad are found, and these do not change the country's ratings or forecasts."
        )
    if league_code in injuries_module.BIWENGER_LEAGUES:
        return (
            "Automatic injury news for this competition comes from Biwenger's fantasy-football feed "
            "(unofficial, so it can lag the clubs' own announcements)."
        )
    if league_code in injuries_module.STARTING11_LEAGUES:
        return (
            "Automatic injury news for this league comes from starting11.com, read once a day "
            "(unofficial: it can lag the clubs' own announcements, and it gives no return dates)."
        )
    return None


PREDICTION_STATUS_NOTE = (
    "Early: made before the lineups are out, so it can still change. "
    "Locked: the final forecast, saved when the lineups are announced; the Track Record grades it. "
    "Locked forecasts mix in bookmaker odds."
)
STATUS_COLUMN = "Prediction"
LOCKED_LABEL = "🔒 Locked in"  # saved by the older rule, 48 hours before kickoff
LOCKED_LINEUP_LABEL = "🔒 Locked (lineup)"
LOCKED_NO_LINEUP_LABEL = "🔒 Locked (no lineup)"
EARLY_LABEL = "Early"


def locked_label(basis: str | None) -> str:
    """The status shown for a locked prediction, by what it was made from (the
    record's `basis`: "lineup", "early" for no usable lineup, None for the older rule)."""
    if basis == "lineup":
        return LOCKED_LINEUP_LABEL
    if basis == "early":
        return LOCKED_NO_LINEUP_LABEL
    return LOCKED_LABEL


def fixture_prediction_row(
    home_name: str, away_name: str, prediction: MatchPrediction, locked=None
) -> dict:
    """One upcoming-match row. `locked` is the prediction locked in for this
    match (storage.repository.LockedPrediction) once its lineup is out or kickoff
    is near, else None. A locked match shows the locked-in score and win/draw/
    loss figures -- the forecast that is graded on the Track Record -- and is
    marked "Locked" (with what it was made from); any other shows the model's
    current forecast, marked "Early", which can still change before the lineup."""
    top_home, top_away, _ = prediction.top_scorelines[0]
    home_win, draw, away_win = prediction.home_win, prediction.draw, prediction.away_win
    if locked is not None:
        top_home, top_away = locked.home_goals, locked.away_goals
        if None not in (locked.p_home, locked.p_draw, locked.p_away):
            home_win, draw, away_win = locked.p_home, locked.p_draw, locked.p_away
    return {
        "Home": home_name,
        "Away": away_name,
        HOME_WIN_COLUMN: _as_percent(home_win),
        DRAW_COLUMN: _as_percent(draw),
        AWAY_WIN_COLUMN: _as_percent(away_win),
        "Predicted score": f"{top_home}-{top_away}",
        STATUS_COLUMN: locked_label(locked.basis) if locked is not None else EARLY_LABEL,
        OVER_2_5_COLUMN: _as_percent(prediction.over_2_5),
        BTTS_COLUMN: _as_percent(prediction.both_teams_to_score),
        # Hidden (never in a display column_order): styling keys off these,
        # not the win/draw percentage columns -- see _predicted_outcome_styles.
        "_predicted_home_goals": top_home,
        "_predicted_away_goals": top_away,
    }


_WINNER_STYLE = "color: #2e7d32; font-weight: 600"  # green
_LOSER_STYLE = "color: #c62828"  # red
_DRAW_STYLE = "color: #9e9e9e"  # grey


def _predicted_outcome_styles(row: pd.Series) -> pd.Series:
    styles = pd.Series("", index=row.index)
    # Keyed off the same top scoreline shown in "Predicted score", not the
    # aggregate home-win/draw/away-win split -- the two can legitimately
    # disagree in a Poisson model (a win's probability mass is spread across
    # many scorelines, e.g. 2-1/2-0/3-1, while a draw concentrates on just a
    # few, e.g. 0-0/1-1 -- so "most likely single score" and "most likely
    # aggregate outcome" are different questions). Coloring off the same
    # number the column displays keeps the two from visually contradicting
    # each other.
    home_goals = row["_predicted_home_goals"]
    away_goals = row["_predicted_away_goals"]
    if pd.isna(home_goals) or pd.isna(away_goals):
        return styles  # a match from a competition with no model: nothing predicted, nothing coloured
    if home_goals > away_goals:
        home_style, away_style = _WINNER_STYLE, _LOSER_STYLE
    elif away_goals > home_goals:
        home_style, away_style = _LOSER_STYLE, _WINNER_STYLE
    else:
        home_style, away_style = _DRAW_STYLE, _DRAW_STYLE
    if "Home" in styles.index:
        styles["Home"] = home_style
    if "Away" in styles.index:
        styles["Away"] = away_style
    return styles


_RESULT_STYLE = {"W": _WINNER_STYLE, "D": _DRAW_STYLE, "L": _LOSER_STYLE}


def _result_style(row: pd.Series) -> pd.Series:
    styles = pd.Series("", index=row.index)
    if "Result" in styles.index:
        styles["Result"] = _RESULT_STYLE.get(row.get("Result", ""), "")
    return styles


def style_match_results(rows: list[dict]):
    """Colors a "Result" column of W/D/L values green/grey/red (same palette
    as style_fixture_predictions' predicted-outcome colors) -- shared by
    Team Detail's "Recent results" table and render_head_to_head's table,
    both of which use this exact W/D/L convention. Pass the returned Styler
    straight to st.dataframe in place of the plain list/DataFrame.
    """
    df = pd.DataFrame(rows)
    return df.style.apply(_result_style, axis=1)


def align_rows(rows: list[dict]) -> list[dict]:
    """Gives rows that don't all have the same keys the same columns (in the
    order first seen), blank where a row lacks one -- used when one table mixes
    matches that have a prediction with matches that don't."""
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    return [{column: row.get(column) for column in columns} for row in rows]


def fixture_columns_with_kickoff_first(row: dict) -> list[str]:
    """Column order for a fixture_prediction_row dict once "Kickoff" has
    been added: Kickoff first (then "Competition", on a team's page that mixes
    competitions), then everything else -- except any hidden `_`-prefixed key
    (see style_fixture_predictions), which never displays.
    """
    leading = ["Kickoff"] + (["Competition"] if "Competition" in row else [])
    return leading + [c for c in row if c not in leading and not c.startswith("_")]


_HIDDEN_FIXTURE_COLUMNS = ["_predicted_home_goals", "_predicted_away_goals"]


def style_fixture_predictions(rows: list[dict]):
    """Colors the Home/Away team names green (predicted winner), red
    (predicted loser), or grey (predicted draw) -- based on the same top
    scoreline shown in the "Predicted score" column. Needs the
    `_predicted_home_goals`/`_predicted_away_goals` keys from
    fixture_prediction_row; pass the returned Styler straight to
    st.dataframe/st.table in place of the plain list/DataFrame. The two
    hidden keys are hidden at the Styler level (`.hide(...)`), so this is
    safe to use with st.table too, which has no `column_order` of its own
    to exclude them with -- callers should still put "Kickoff" first via
    fixture_columns_with_kickoff_first() when calling st.dataframe, since
    hiding controls visibility, not column order.
    """
    df = pd.DataFrame(rows)
    styler = df.style.apply(_predicted_outcome_styles, axis=1)
    percent_columns = [c for c in PERCENT_COLUMNS if c in df.columns]
    if percent_columns:
        styler = styler.format("{:.2f}", subset=percent_columns, na_rep="-")
    present = [c for c in _HIDDEN_FIXTURE_COLUMNS if c in df.columns]
    if present:
        styler = styler.hide(axis="columns", subset=present)
    return styler


class FixtureRef(NamedTuple):
    """Which match a row of the upcoming-matches table is, for building its links."""

    home_id: int
    away_id: int
    home_name: str
    away_name: str
    date: dt.date
    # A team's page can list matches from several competitions: the competition this
    # match is in ("" = the table's own) and whether it has a match details page
    # (None = whatever the table says).
    league_code: str = ""
    match_details: bool | None = None


# The URL parameter that opens one fixture's prediction workings under the table, and a
# script that scrolls them into view (they sit below the table, and a page opened straight
# on them starts at the top). Static text, no data in it; it polls briefly because
# Streamlit draws the page in stages.
FIXTURE_PARAM = "fixture"
SCROLL_TO_BREAKDOWN_JS = """
(function () {
  var tries = 0;
  var timer = setInterval(function () {
    var target = document.querySelector('.st-key-fixture_breakdown');
    tries += 1;
    if (target) { target.scrollIntoView({block: 'start'}); clearInterval(timer); }
    else if (tries > 40) { clearInterval(timer); }
  }, 150);
})();
"""


# The same script for the panel under the leaderboard (see RATING_PARAM), and for each panel
# a margin that keeps its heading clear of Streamlit's fixed header when it is scrolled to.
SCROLL_TO_RATING_JS = SCROLL_TO_BREAKDOWN_JS.replace("fixture_breakdown", "rating_breakdown")
RATING_PANEL_CSS = ".st-key-rating_breakdown{scroll-margin-top:4.5rem;}"
FIXTURE_PANEL_CSS = ".st-key-fixture_breakdown{scroll-margin-top:4.5rem;}"

# A click on a table link that opens a panel under the table (a leaderboard figure, a
# predicted score) does it without reloading the page: the script types the link's value for
# the panel's URL parameter (plus the time, so clicking the same link again still counts as a
# change) into a hidden text box and presses Enter in it, which makes Streamlit rerun with it
# (see _apply_pick), then runs `scroll`, which scrolls to the panel once it is there. Anything but a
# plain left click (a new tab, say), or a page without the box, follows the link as usual. Like
# the sort script it listens on `document`, once per parameter.
_IN_PLACE_LINKS_JS = """
(function () {
  if (window.__fbInPlace_PARAM) return;
  window.__fbInPlace_PARAM = true;
  document.addEventListener('click', function (event) {
    var link = event.target.closest ? event.target.closest('SELECTOR') : null;
    if (!link || event.button !== 0 || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    var input = document.querySelector('.st-key-BOXKEY input');
    var value = new URL(link.getAttribute('href'), window.location.href).searchParams.get('PARAM');
    if (!input || !value) return;
    event.preventDefault();
    Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value').set.call(input, value + '@' + Date.now());
    input.dispatchEvent(new Event('input', {bubbles: true}));
    input.dispatchEvent(new KeyboardEvent('keydown', {key: 'Enter', code: 'Enter', keyCode: 13, which: 13, bubbles: true}));
SCROLL
  });
})();
"""


def _in_place_links_js(selector: str, param: str, box_key: str, scroll_js: str) -> str:
    script = _IN_PLACE_LINKS_JS.replace("SELECTOR", selector).replace("BOXKEY", box_key).replace("SCROLL", scroll_js)
    return script.replace("PARAM", param)  # last: `param` is also in the names above


def _inject_in_place_links(js: str, box_key: str) -> None:
    """Adds `js` to the page and draws the hidden text box (keyed `box_key`) that carries a
    click to Python. The script commits the box with an Enter key press rather than by focusing
    and leaving it: a browser that is not the active window sends no focus events."""
    hide = f".st-key-{box_key}{{position:absolute;left:-9999px;width:1px;height:1px;overflow:hidden;}}"
    st.html(f"<style>{hide}</style><script>{js}</script>", unsafe_allow_javascript=True)
    st.text_input("Show workings", key=box_key, label_visibility="collapsed")


def _apply_pick(box_key: str, param: str) -> None:
    """Turns a click typed into the box as "<value>@<time>" into URL parameter `param`, once per click."""
    picked = st.session_state.get(box_key) or ""
    if picked and picked != st.session_state.get(f"_{box_key}_applied"):
        st.session_state[f"_{box_key}_applied"] = picked
        st.query_params[param] = picked.rsplit("@", 1)[0]  # the time is last; the value may hold an "@"


RATING_PICK_KEY = "rating_pick"
RATING_LINKS_JS = _in_place_links_js("table.fb-table a.stat", RATING_PARAM, RATING_PICK_KEY, SCROLL_TO_RATING_JS)


def inject_rating_links() -> None:
    """Call once per page render, next to the leaderboard table: its figures open their
    workings in place."""
    _inject_in_place_links(RATING_LINKS_JS, RATING_PICK_KEY)


def apply_rating_pick() -> None:
    """Turns a click on a leaderboard figure into the `rating` URL parameter. Call early in the
    page's script, before reading the parameter."""
    _apply_pick(RATING_PICK_KEY, RATING_PARAM)


FIXTURE_PICK_KEY = "fixture_pick"
FIXTURE_LINKS_JS = _in_place_links_js("table.fb-fixtures a.score", FIXTURE_PARAM, FIXTURE_PICK_KEY, SCROLL_TO_BREAKDOWN_JS)


def inject_fixture_links() -> None:
    """Call once per page render, next to an upcoming-matches table: its predicted scores open
    how they were calculated in place."""
    _inject_in_place_links(FIXTURE_LINKS_JS, FIXTURE_PICK_KEY)


def apply_fixture_pick() -> None:
    """Turns a click on a predicted score into the `fixture` URL parameter. Call early in the
    page's script, before reading the parameter."""
    _apply_pick(FIXTURE_PICK_KEY, FIXTURE_PARAM)


# The Players page: a click on a player's name opens their stats under the table.
PLAYER_PARAM = "player"
SCROLL_TO_PLAYER_JS = SCROLL_TO_BREAKDOWN_JS.replace("fixture_breakdown", "player_detail")
PLAYER_PANEL_CSS = ".st-key-player_detail{scroll-margin-top:4.5rem;}"
PLAYER_PICK_KEY = "player_pick"
PLAYER_LINKS_JS = _in_place_links_js("table.fb-table a.player", PLAYER_PARAM, PLAYER_PICK_KEY, SCROLL_TO_PLAYER_JS)


def inject_player_links() -> None:
    """Call once per page render, next to a players table: a player's name opens their stats in place."""
    _inject_in_place_links(PLAYER_LINKS_JS, PLAYER_PICK_KEY)


def apply_player_pick() -> None:
    """Turns a click on a player's name into the `player` URL parameter. Call early in the
    page's script, before reading the parameter."""
    _apply_pick(PLAYER_PICK_KEY, PLAYER_PARAM)


# The Predictor's Injuries tab: a click on a team's "Players listed" figure opens who is out
# for that team under the table. The parameter is the team's id.
INJURY_PARAM = "injuries"
SCROLL_TO_INJURY_JS = SCROLL_TO_BREAKDOWN_JS.replace("fixture_breakdown", "injury_breakdown")
INJURY_PANEL_CSS = ".st-key-injury_breakdown{scroll-margin-top:4.5rem;}"
INJURY_PICK_KEY = "injury_pick"
INJURY_LINKS_JS = _in_place_links_js("table.fb-table a.injured", INJURY_PARAM, INJURY_PICK_KEY, SCROLL_TO_INJURY_JS)


def inject_injury_links() -> None:
    """Call once per page render, next to the team-impact table: a team's players-listed figure
    opens its injured players in place."""
    _inject_in_place_links(INJURY_LINKS_JS, INJURY_PICK_KEY)


def apply_injury_pick() -> None:
    """Turns a click on a players-listed figure into the `injuries` URL parameter. Call early in
    the page's script, before reading the parameter."""
    _apply_pick(INJURY_PICK_KEY, INJURY_PARAM)


def fixture_key(ref: FixtureRef) -> str:
    """The `fixture` URL parameter that selects a match: "<home id>-<away id>-<date>"."""
    return f"{ref.home_id}-{ref.away_id}-{ref.date.isoformat()}"


def parse_fixture_key(text: str | None) -> tuple[int, int, dt.date] | None:
    """(home id, away id, date) from a `fixture` URL parameter, None if it isn't one."""
    try:
        home, away, day = (text or "").split("-", 2)
        return int(home), int(away), dt.date.fromisoformat(day)
    except ValueError:
        return None


FIXTURES_TABLE_CSS = """<style>
.fb-fixtures-wrap{overflow-x:auto;margin:0.25rem 0 0.5rem;}
table.fb-fixtures{width:100%;border-collapse:collapse;font-size:0.85rem;}
table.fb-fixtures th{font-weight:600;opacity:0.7;text-align:left;padding:6px 8px;border-bottom:1px solid rgba(128,128,128,0.35);vertical-align:bottom;}
table.fb-fixtures td{padding:6px 8px;border-bottom:1px solid rgba(128,128,128,0.18);text-align:left;vertical-align:top;}
table.fb-fixtures th.num,table.fb-fixtures td.num{text-align:right;white-space:nowrap;}
table.fb-fixtures td.kick{min-width:7rem;}
table.fb-fixtures tr:hover td{background:rgba(128,128,128,0.10);}
table.fb-fixtures tr.selected td{background:rgba(128,128,128,0.20);}
table.fb-fixtures a{color:inherit;}
table.fb-fixtures a.team{text-decoration:none;font-weight:600;}
table.fb-fixtures a.team:hover,table.fb-fixtures a.kick:hover{text-decoration:underline;}
table.fb-fixtures a.kick{text-decoration:none;}
table.fb-fixtures a.score{white-space:nowrap;font-weight:600;text-decoration:underline dotted;}
table.fb-fixtures td.nw,table.fb-fixtures a.watch{white-space:nowrap;}
@media (max-width:640px){table.fb-fixtures{font-size:0.78rem;}table.fb-fixtures th,table.fb-fixtures td{padding:5px 4px;}table.fb-fixtures td.kick{min-width:5.5rem;}}
</style>"""


def _match_detail_href(league_code: str, ref: FixtureRef, team_id: int | None, season_part: str) -> str:
    """The match details page's URL for `ref`. On a team's page (`team_id`), the page's Back
    button returns to that team, in the season `season_part` ("&season=..." or "") names."""
    href = (
        f"/match_detail?league={urllib.parse.quote(league_code)}&home={ref.home_id}&away={ref.away_id}"
        f"&date={ref.date.isoformat()}"
    )
    if team_id is not None:
        href += f"&team={team_id}{season_part}"
    return href


def fixtures_table_html(
    rows: list[dict],
    refs: list[FixtureRef],
    league_code: str,
    season: str = "",
    tz_name: str = "",
    match_details: bool = False,
    selected: int | None = None,
    team_id: int | None = None,
    page_params: str = "",
) -> str:
    """The upcoming-matches table as HTML, so long names wrap (a Streamlit
    dataframe clips them) and cells can be links:
      * a team's name opens that team's page;
      * the kickoff opens the match's details page (`match_details`, for leagues
        that have one; a ref can say otherwise for its own match);
      * the predicted score reloads this page with `fixture=` set, which shows
        how that prediction was calculated under the table.
    `rows` are fixture_prediction_row dicts with a "Kickoff" added, `refs` say which
    match each one is, `selected` is the row whose details are open. `tz_name`
    travels in the links so the chosen timezone survives the page reload.
    `team_id` is set on a team's own page: it stays in the predicted-score links, and
    the match details page then has a Back button to this team.
    `page_params` ("&name=value..." already URL-encoded) is added to the predicted-score
    links only, the ones that reload this same page: it carries the page's own filters
    (the Predictor's date range) so the match still shows after the reload.
    Everything from the database or an API is HTML-escaped."""
    quoted_league = urllib.parse.quote(league_code)
    season_part = f"&season={urllib.parse.quote(season)}" if season else ""
    tz_part = f"&tz={urllib.parse.quote(tz_name, safe='/')}" if tz_name else ""
    extra = season_part + tz_part
    columns = fixture_columns_with_kickoff_first(rows[0])
    head = "".join(f'<th class="num">{html.escape(c)}</th>' if c in PERCENT_COLUMNS else f"<th>{html.escape(c)}</th>" for c in columns)
    body = []
    for index, (row, ref) in enumerate(zip(rows, refs)):
        home_goals, away_goals = row.get("_predicted_home_goals"), row.get("_predicted_away_goals")
        if pd.isna(home_goals) or pd.isna(away_goals):
            styles = ("", "")  # nothing predicted, nothing coloured
        elif home_goals > away_goals:
            styles = (_WINNER_STYLE, _LOSER_STYLE)
        elif away_goals > home_goals:
            styles = (_LOSER_STYLE, _WINNER_STYLE)
        else:
            styles = (_DRAW_STYLE, _DRAW_STYLE)
        # A match from another competition links to that competition's pages; the page's
        # season means nothing there, so it isn't carried over.
        row_league = ref.league_code or league_code
        quoted_row_league = urllib.parse.quote(row_league)
        row_extra = extra if row_league == league_code else tz_part
        row_match_details = match_details if ref.match_details is None else ref.match_details
        team_href = {
            "Home": f"/team_detail?league={quoted_row_league}&team={ref.home_id}{row_extra}",
            "Away": f"/team_detail?league={quoted_row_league}&team={ref.away_id}{row_extra}",
        }
        cells = []
        for column in columns:
            value = row.get(column)
            css = ' class="num"' if column in PERCENT_COLUMNS else ""
            if column == "Kickoff":
                text = html.escape(str(value))
                if row_match_details:
                    href = _match_detail_href(row_league, ref, team_id, season_part)
                    text = (
                        f'<a class="kick" href="{html.escape(href)}" target="_self" '
                        f'title="Match details">{text}</a>'
                    )
                css = ' class="kick"'
            elif column in ("Home", "Away"):
                style = styles[0] if column == "Home" else styles[1]
                text = (
                    f'<a class="team" href="{html.escape(team_href[column])}" target="_self" '
                    f'style="{style}">{html.escape(str(value))}</a>'
                )
            elif column == "Predicted score" and value is not None:
                team_part = f"&team={team_id}" if team_id is not None else ""
                href = (
                    f"?league={quoted_league}{team_part}{extra}{page_params}"
                    f"&{FIXTURE_PARAM}={urllib.parse.quote(fixture_key(ref))}"
                )
                text = (
                    f'<a class="score" href="{html.escape(href)}" target="_self" '
                    f'title="How this was predicted">{html.escape(str(value))}</a>'
                )
            elif column in PERCENT_COLUMNS:
                text = "-" if value is None or pd.isna(value) else f"{value:.2f}"
            else:
                text = "" if value is None else html.escape(str(value))
            cells.append(f"<td{css}>{text}</td>")
        selected_class = ' class="selected"' if index == selected else ""
        body.append(f"<tr{selected_class}>{''.join(cells)}</tr>")
    return (
        f'{FIXTURES_TABLE_CSS}<div class="fb-fixtures-wrap"><table class="fb-fixtures">'
        f"<thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"
    )


def results_table_html(rows: list[dict], refs: list[FixtureRef], team_id: int, season: str = "") -> str:
    """A team's "Recent results" as HTML, so long names wrap and cells can be links: every
    cell but the last opens that match's details page (lineups, team stats, timeline) -- for
    a match in a competition that has one (`FixtureRef.match_details`) -- and the "Watch"
    cell is a YouTube highlights search in a new tab. `rows` have "Date", "Opponent", "Score",
    "Result" (W/D/L, coloured), optionally "Competition", and "Watch" (the URL); `refs` say
    which match each is. `team_id` and `season` let the details page's Back button return to
    this team. Everything from the database or an API is HTML-escaped."""
    season_part = f"&season={urllib.parse.quote(season)}" if season else ""
    columns = [c for c in rows[0] if c != "Watch"]
    head = "".join(f"<th>{html.escape(c)}</th>" for c in columns) + "<th>Watch</th>"
    body = []
    for row, ref in zip(rows, refs):
        href = _match_detail_href(ref.league_code, ref, team_id, season_part) if ref.match_details else None
        cells = []
        for column in columns:
            text = html.escape(str(row.get(column, "")))
            style = _RESULT_STYLE.get(row.get("Result", ""), "") if column == "Result" else ""
            style_attr = f' style="{style}"' if style else ""
            if href is not None:
                text = (
                    f'<a class="kick" href="{html.escape(href)}" target="_self" title="Match details"'
                    f"{style_attr}>{text}</a>"
                )
            elif style:
                text = f"<span{style_attr}>{text}</span>"
            css = ' class="nw"' if column in ("Date", "Score", "Result") else ""
            cells.append(f"<td{css}>{text}</td>")
        watch = row.get("Watch")
        cells.append(
            f'<td><a class="watch" href="{html.escape(str(watch))}" target="_blank" rel="noopener noreferrer">'
            "▶ Highlights</a></td>"
            if watch
            else "<td></td>"
        )
        body.append(f"<tr>{''.join(cells)}</tr>")
    return (
        f'{FIXTURES_TABLE_CSS}<div class="fb-fixtures-wrap"><table class="fb-fixtures">'
        f"<thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"
    )


_SQUAD_REFERENCE_HEIGHT = 180  # fixed + scrollable, regardless of squad size


def _render_squad_reference(
    session: Session | None,
    league: League | None,
    home_team_id: int | None,
    home_name: str,
    away_team_id: int | None,
    away_name: str,
) -> None:
    if session is None or league is None or home_team_id is None or away_team_id is None:
        return
    home_squad = fetch_squad_for_team(session, league, home_team_id)
    away_squad = fetch_squad_for_team(session, league, away_team_id)
    if not home_squad and not away_squad:
        return

    st.caption(
        "Current squads (shown for reference - browsing this list has no effect; only players "
        "flagged injured/absent on Team Detail, or missing from an announced lineup, affect the "
        "calculation below):"
    )
    cols = st.columns(2)
    for col, name, squad in ((cols[0], home_name, home_squad), (cols[1], away_name, away_squad)):
        with col:
            st.markdown(f"**{name}**")
            if not squad:
                st.caption("No squad data loaded.")
                continue
            rows = [
                {"Name": p.name, "Position": p.position}
                for p in sorted(squad, key=lambda p: p.name)
            ]
            st.dataframe(rows, use_container_width=True, hide_index=True, height=_SQUAD_REFERENCE_HEIGHT)


def render_team_rating_breakdown(
    params: DixonColesParams, team_id: int, team_name: str, matches_df: pd.DataFrame
) -> None:
    """Explains where a team's standalone attack/defense rating comes from
    -- unlike render_prediction_breakdown's per-fixture lambda math, there's
    no standalone formula for one team's number: it's one solution of a
    joint optimization fit across the whole league at once. So this shows
    the fit's provenance (match count/recency) plus the team's own simple
    W-D-L/goals record from the same underlying results, as a sanity-check
    anchor for the fitted number rather than a derivation of it.
    """
    with st.expander(f"How {team_name}'s rating was calculated", expanded=False):
        st.write(
            f"Fit from **{params.n_matches:,} matches league-wide** (every team at once, not "
            f"just {team_name}), last fitted {params.fitted_at[:10]}. Recent results count for "
            f"more than old ones (time-decay rate ξ = {params.xi:.4f})."
        )
        st.write(
            "This is a joint statistical fit (Poisson/Dixon-Coles maximum likelihood), not a "
            "per-team formula - the optimizer solves for every team's attack/defense "
            "simultaneously so that, together, they best explain the actual final scores across "
            "every match in the league. There's no standalone equation that produces one team's "
            'number in isolation (see a fixture\'s "How this prediction was calculated" for how '
            "two teams' numbers are then combined to predict a specific match)."
        )

        if matches_df.empty:
            st.caption("No historical results on record for this team to compare against.")
            return

        played = len(matches_df)
        wins = draws = losses = goals_for = goals_against = 0
        for row in matches_df.itertuples(index=False):
            is_home = row.home_team_id == team_id
            scored = row.home_goals if is_home else row.away_goals
            conceded = row.away_goals if is_home else row.home_goals
            goals_for += scored
            goals_against += conceded
            if scored > conceded:
                wins += 1
            elif scored == conceded:
                draws += 1
            else:
                losses += 1

        st.write(
            f"**{team_name}'s actual record** (same underlying results the fit uses): "
            f"{played} played, {wins}W-{draws}D-{losses}L, {goals_for} scored "
            f"({goals_for / played:.2f}/game), {goals_against} conceded ({goals_against / played:.2f}/game)."
        )
        st.caption(
            f"Fitted Attack **{params.attack[team_id]:.3f}** / Defense **{params.defense[team_id]:.3f}** "
            "should broadly track these per-game averages - higher attack ≈ scores more than a "
            "league-average team, lower defense ≈ concedes fewer - but the fit also accounts for "
            "opponent strength and recency, so it won't match the raw average exactly."
        )


def render_team_facts(facts: TeamFacts, team_names: dict[int, str], league_name: str) -> None:
    """"Fun facts" computed purely from our own stored match history -- not
    from any API -- for the Team Info section: biggest win/loss on record,
    longest streaks, goal totals, and the most-played opponent.

    Deliberately scoped in the label to `league_name` (not "all-time"/"any
    competition") -- a team here only ever has one league's own results
    (see storage.models.Team's docstring: the same real-world club gets a
    separate row per competition), so e.g. Barcelona's La Liga page can
    never surface a Champions League result like the 2020 8-2 to Bayern --
    that lives under a different competition's data entirely, if we have it
    at all. Overclaiming "all-time" here would just relocate the same
    confusion, not fix it.
    """

    def _opponent_name(opponent_id: int) -> str:
        return team_names.get(opponent_id, f"team#{opponent_id}")

    def _describe(result) -> str:
        venue = "H" if result.is_home else "A"
        return f"{result.goals_for}-{result.goals_against} vs {_opponent_name(result.opponent_id)} ({venue}), {result.date}"

    st.write(
        f"**{league_name} record** (from {facts.total_matches:,} matches on record - this "
        f"league only, not cup/continental competitions this team has also played in): "
        f"{facts.total_goals_for:,} scored, {facts.total_goals_against:,} conceded."
    )
    cols = st.columns(2)
    with cols[0]:
        st.caption("Biggest win: " + (_describe(facts.biggest_win) if facts.biggest_win else "none on record"))
        st.caption(f"Longest win streak: {facts.longest_win_streak} matches")
    with cols[1]:
        st.caption("Biggest loss: " + (_describe(facts.biggest_loss) if facts.biggest_loss else "none on record"))
        st.caption(f"Longest unbeaten streak: {facts.longest_unbeaten_streak} matches")

    w, d, l = facts.most_played_opponent_record
    st.caption(
        f"Most-played opponent: {_opponent_name(facts.most_played_opponent_id)} "
        f"({facts.most_played_opponent_matches} matches, {w}W-{d}D-{l}L)"
    )


def render_star_players(players: list, top_n: int = 3) -> None:
    """Highlights the top scorers from a season's player-stats list --
    UnderstatPlayerStats (ingest/understat_client.py) or AsaPlayerStats
    (ingest/asa_client.py), neither of which has a .rating attribute, hence
    the getattr below -- as metric cards, e.g. Haaland's 22 goals for Man
    City, rather than making the user scan the full stats table for who
    actually stood out. No-op if nobody on the list has scored (some
    goalkeeper-heavy or stats-sparse rosters), since a "top scorer" of 0
    goals isn't a meaningful highlight.
    """
    top_scorers = sorted(players, key=lambda p: p.goals or 0, reverse=True)[:top_n]
    top_scorers = [p for p in top_scorers if (p.goals or 0) > 0]
    if not top_scorers:
        return

    st.markdown("**⭐ Top scorers this season**")
    cols = st.columns(len(top_scorers))
    for col, p in zip(cols, top_scorers):
        with col:
            st.metric(p.name, f"{p.goals} goals", f"{p.assists or 0} assists")
            detail = p.position
            rating = getattr(p, "rating", None)
            if rating:
                detail += f" · Rating {rating:.2f}"
            st.caption(detail)


def compute_top_scorer_and_assister(goals_and_assists: dict[str, tuple[int, int]]) -> tuple[str | None, str | None]:
    """The team's top goalscorer and top assist-provider for the season,
    from a resolve_team_goals_and_assists() result -- the literal top-1 by
    each stat (not a blended importance score). Either is None if nobody on
    the team has scored/assisted at all (e.g. no stats coverage, or a
    stats-sparse squad). Ties go to whichever name sorts first in the dict
    -- not worth a tiebreaker for a display badge.
    """
    scorers = [(name, g) for name, (g, a) in goals_and_assists.items() if g > 0]
    assisters = [(name, a) for name, (g, a) in goals_and_assists.items() if a > 0]
    top_scorer = max(scorers, key=lambda item: item[1])[0] if scorers else None
    top_assister = max(assisters, key=lambda item: item[1])[0] if assisters else None
    return top_scorer, top_assister


def render_player_badges(
    name: str,
    team_name: str,
    top_scorer: str | None = None,
    top_assister: str | None = None,
) -> str:
    """Prefixes `name` with a captain crown, star, and/or top-assister badge
    for display -- NOT related to render_star_players() above (that's an
    ephemeral "top-3 scorers in the currently-loaded stats table" highlight;
    this is a persistent badge). The star (⭐) is the team's season top
    scorer (from compute_top_scorer_and_assister(), already resolved to
    squad-name-space) OR anyone in config/star_players.yaml; a separate
    🎯 marks the team's top assist-provider, which can be the same player
    as the top scorer or a different one. `top_scorer`/`top_assister` are
    single names, not sets -- there's exactly one of each per team.

    Matches team name exactly and player name case-insensitively, mirroring
    prediction/service.py::get_injuries_for_team's manual-entry matching.
    """
    is_captain = any(
        c.team == team_name and c.player.lower() == name.lower() for c in load_manual_captains()
    )
    is_star = any(
        s.team == team_name and s.player.lower() == name.lower() for s in load_manual_star_players()
    ) or (top_scorer is not None and name.lower() == top_scorer.lower())
    is_top_assister = top_assister is not None and name.lower() == top_assister.lower()

    prefix = ("👑 " if is_captain else "") + ("⭐ " if is_star else "") + ("🎯 " if is_top_assister else "")
    return f"{prefix}{name}"


def render_head_to_head(h2h: HeadToHeadRecord, team_name: str, opponent_name: str) -> None:
    """Head-to-head record between `team_name` and one specific opponent --
    shown when a fixture row is clicked on Team Detail's own schedule, so
    "Man City vs Liverpool" surfaces their history against each other, not
    the generic prediction breakdown's league-wide numbers.
    """
    st.markdown(f"**{team_name} vs {opponent_name}: head-to-head**")
    st.write(
        f"{h2h.total_matches} meeting{'s' if h2h.total_matches != 1 else ''} on record - "
        f"**{h2h.wins}W-{h2h.draws}D-{h2h.losses}L**, {h2h.goals_for}-{h2h.goals_against} goals "
        f"(from {team_name}'s side)."
    )
    rows = []
    for m in h2h.recent_matches:
        home_name, away_name = (team_name, opponent_name) if m.is_home else (opponent_name, team_name)
        rows.append(
            {
                "Date": m.date,
                "Venue": "Home" if m.is_home else "Away",
                "Score": f"{m.goals_for}-{m.goals_against}",
                "Result": "W" if m.goal_diff > 0 else ("D" if m.goal_diff == 0 else "L"),
                "Watch": youtube_search_url(home_name, away_name, m.date),
            }
        )
    st.dataframe(
        style_match_results(rows),
        use_container_width=True,
        hide_index=True,
        column_config={"Watch": st.column_config.LinkColumn("Watch", display_text="▶ Highlights")},
    )


def _render_lineup_section(b, home_name: str, away_name: str) -> None:
    """Who is missing from each side's usual starting XI, when the XI is known
    (nothing when the forecast was made without one)."""
    if b.home_lineup_absences is None and b.away_lineup_absences is None:
        return
    st.markdown("**Starting lineup**")
    st.write(
        "The starting XIs are announced, so this forecast is made from who is actually playing "
        "instead of from the injury list. Each regular missing from his team's usual XI cuts the "
        "team's attack (or raises what it concedes) in proportion to his own weight, exactly as "
        "an injury to him would, at a strength fitted on past matches. A team whose usual XI is "
        "playing is not adjusted at all."
    )
    cols = st.columns(2)
    for col, name, absences in (
        (cols[0], home_name, b.home_lineup_absences),
        (cols[1], away_name, b.away_lineup_absences),
    ):
        with col:
            st.markdown(f"**{name}**")
            if absences is None:
                col.caption("Lineup not rated (no player stats for this club): injuries used instead.")
            elif not absences:
                col.write("The usual starting XI is playing: no adjustment.")
            else:
                col.table(
                    [
                        {
                            "Missing from the usual XI": a.name,
                            "Role": "Defense" if a.position == "defense" else "Attack",
                            "Weight": f"{a.weight:.2f}",
                        }
                        for a in sorted(absences, key=lambda a: -a.weight)
                    ]
                )


def _render_results_form_section(b, home_name: str, away_name: str) -> None:
    """Each side's last six results and the small rating change they cause (nothing
    for a league that does not use them)."""
    if b.home_results_form is None and b.away_results_form is None:
        return
    st.write(
        "Attack and goals conceded also move a little with each team's last six results, because "
        "the ratings above average a long history and are slow to notice a good or bad run. Every "
        f"point per match above or below the league average ({AVERAGE_POINTS_PER_MATCH:.2f}) moves "
        f"both by {RESULTS_FORM_STRENGTH:.0%}, so even a side with no points from six is rated only "
        f"about {RESULTS_FORM_STRENGTH * AVERAGE_POINTS_PER_MATCH:.0%} down. Measured on past matches "
        "this improves forecasts only slightly."
    )
    for name, form in ((home_name, b.home_results_form), (away_name, b.away_results_form)):
        if form is None:
            st.caption(f"{name}: fewer than six recent results, so no adjustment.")
        else:
            st.write(
                f"{name}: **{form.points} points from the last {form.matches} matches** "
                f"({form.points / form.matches:.2f} a match) → attack {form.shift:+.1%}, "
                f"goals conceded {1 / (1 + form.shift) - 1:+.1%}."
            )


def render_prediction_breakdown(
    prediction: MatchPrediction,
    home_name: str,
    away_name: str,
    session: Session | None = None,
    league: League | None = None,
    home_team_id: int | None = None,
    away_team_id: int | None = None,
) -> None:
    """Shows every number behind one prediction -- attack/defense ratings,
    the lambda (expected goals) formulas, the Poisson formula, the
    Dixon-Coles tau correction, and a fully worked example for the model's
    top scoreline -- so the actual math can be redone by hand, not just
    trusted as a black box. No-op if `prediction` has no breakdown attached
    (e.g. a league with no trained model never reaches this).

    Pass `session`/`league`/`home_team_id`/`away_team_id` to also show each
    team's current squad for reference -- attack/defense come entirely from
    historical TEAM match results, never from individual player data. The
    squad list itself is shown purely as context (see the "0." section
    below): browsing it has no effect. A player only matters to the
    calculation once they're actually flagged injured/absent (Team Detail's
    Injuries section, sourced from config/injuries.yaml, the live API, or
    chat notes) -- at which point their OWN stats size the adjustment (see
    injury_adjustment.adjust_strength / ingest.player_importance).
    """
    b = prediction.breakdown
    if b is None:
        return

    with st.expander(f"How this prediction was calculated: {home_name} vs {away_name}", expanded=True):
        st.markdown("**Where these ratings actually come from**")
        st.write(
            f"Attack/defense are fit **only from past match results** (final scores) - "
            f"{b.n_matches:,} matches across this whole league (every team at once, not just "
            f"{home_name}/{away_name}), last fitted {b.fitted_at[:10]}. This base rating never "
            f"looks at individual player data - only how many goals this team has scored and "
            f"conceded historically. Recent results count for more than old ones (time-decay rate "
            f"ξ = {b.xi:.4f})."
        )
        st.write(
            "Player data *does* feed into the adjusted numbers in step 1 below, but only for "
            "players who are missing. Before the lineups are out, that means whoever is flagged "
            "injured/absent on Team Detail's Injuries section - simply being on the squad has no "
            "effect. Once a team's starting XI is announced it takes over: whoever is missing "
            "from the team's usual XI counts as absent (injured, suspended or rested alike), and "
            "a flagged player who starts counts for nothing. Either way the *size* of the hit to "
            "the team's attack/defense is based on that player's own real goals/assists/minutes "
            "(and, when available, current-season xG/xA from Understat), not a flat guess - see "
            "Team Detail's Injuries section for each flagged player's computed weight."
        )
        if b.home_xg_relative_strength is not None or b.away_xg_relative_strength is not None:
            st.write(
                "Attack is also nudged (up to ±15%) by each team's own CURRENT-season attacking "
                "output (goals + xG-weighted assists from Understat/American Soccer Analysis, "
                "relative to their league's current average) - a team creating more/better chances "
                "than their long-run historical rating implies gets a small boost, an "
                "underperforming one gets a small cut. Attack-only: neither source has a "
                "defensive stat to adjust defense with. Not shown/applied for a league with no "
                "current-season stats coverage (e.g. UCL)."
            )
        _render_results_form_section(b, home_name, away_name)
        _render_squad_reference(session, league, home_team_id, home_name, away_team_id, away_name)
        _render_lineup_section(b, home_name, away_name)

        st.markdown("**1. Team strength going into this match**")
        cols = st.columns(2)
        for col, name, attack, base_attack, defense, base_defense in (
            (cols[0], f"{home_name} (home)", b.home_attack, b.base_home_attack, b.home_defense, b.base_home_defense),
            (cols[1], f"{away_name} (away)", b.away_attack, b.base_away_attack, b.away_defense, b.base_away_defense),
        ):
            with col:
                st.markdown(f"**{name}**")
                if attack != base_attack:
                    col.write(f"Attack: {base_attack:.3f} → **{attack:.3f}** (adjusted for injuries or lineup, form notes, recent results and current stats)")
                else:
                    col.write(f"Attack: **{attack:.3f}**")
                if defense != base_defense:
                    col.write(f"Defense: {base_defense:.3f} → **{defense:.3f}** (adjusted; lower = stronger)")
                else:
                    col.write(f"Defense: **{defense:.3f}** (lower = stronger)")
        st.caption(
            "Ratings are fitted from every past result: higher attack scores more goals, lower "
            "defense concedes fewer (it's a goals-conceded multiplier). See Team Detail's "
            '"Current rating" or Predictor\'s Team Strength Leaderboard tab.'
        )

        st.markdown("**2. Expected goals (λ) for this matchup**")
        st.latex(r"\lambda_{home} = \text{attack}_{home} \times \text{defense}_{away} \times \gamma")
        st.write(
            f"= {b.home_attack:.3f} × {b.away_defense:.3f} × {b.home_advantage:.3f} (home advantage γ) "
            f"= **{b.lambda_home:.3f} expected goals**"
        )
        st.latex(r"\lambda_{away} = \text{attack}_{away} \times \text{defense}_{home}")
        st.write(f"= {b.away_attack:.3f} × {b.home_defense:.3f} = **{b.lambda_away:.3f} expected goals**")

        st.markdown("**3. Goal probability for each possible scoreline**")
        st.latex(r"P(\text{goals} = k) = \frac{e^{-\lambda}\,\lambda^{k}}{k!}")
        st.write(
            "The Poisson formula above is the starting shape, but a plain Poisson pins the "
            "variance equal to the mean (λ) - real scorelines are more spread out than that, so "
            "genuine blowouts (5-0, etc.) come out rarer than they really are. This app widens "
            f"the tail with a negative binomial instead (same mean λ, more variance; dispersion = "
            f"{DEFAULT_DISPERSION:g} - lower would mean an even fatter tail), applied independently "
            "to home goals (using λ_home) and away goals (using λ_away), then multiplied together "
            "for the joint probability of every home-away combination (0-0, 1-0, 0-1, 1-1, 2-0, ...)."
        )

        st.markdown("**4. Dixon-Coles low-score correction (τ)**")
        st.write(
            f"Independent Poisson under-predicts low-scoring draws in real football, so four "
            f"scorelines get nudged by ρ = **{b.rho:.3f}** (fit from this league's actual results):"
        )
        st.table(
            [
                {"Scoreline": "0-0", "τ multiplier": f"1 − ρ = {1 - b.rho:.3f}"},
                {"Scoreline": "1-0", "τ multiplier": f"1 + ρ = {1 + b.rho:.3f}"},
                {"Scoreline": "0-1", "τ multiplier": f"1 + ρ = {1 + b.rho:.3f}"},
                {"Scoreline": "1-1", "τ multiplier": f"1 − ρ = {1 - b.rho:.3f}"},
                {"Scoreline": "any other scoreline", "τ multiplier": "1.0 (no adjustment)"},
            ]
        )

        st.markdown("**5. Worked example: the model's single most likely scoreline**")
        h, a, _ = prediction.top_scorelines[0]
        p_h = float(marginal_pmf(np.array([h]), b.lambda_home, DEFAULT_DISPERSION)[0])
        p_a = float(marginal_pmf(np.array([a]), b.lambda_away, DEFAULT_DISPERSION)[0])
        tau_val = float(dixon_coles_tau(np.array([h]), np.array([a]), b.rho)[0])
        raw_joint = p_h * p_a * tau_val
        matrix = build_matrix(b.lambda_home, b.lambda_away, b.rho)
        st.write(
            f"P({home_name} scores {h}) = negative-binomial(k={h}, mean=λ_home={b.lambda_home:.3f}, "
            f"dispersion={DEFAULT_DISPERSION:g}) = **{p_h:.4f}**"
        )
        st.write(
            f"P({away_name} scores {a}) = negative-binomial(k={a}, mean=λ_away={b.lambda_away:.3f}, "
            f"dispersion={DEFAULT_DISPERSION:g}) = **{p_a:.4f}**"
        )
        st.write(f"τ({h}-{a}, ρ={b.rho:.3f}) = **{tau_val:.3f}**")
        st.write(f"Joint (before normalizing) = {p_h:.4f} × {p_a:.4f} × {tau_val:.3f} = {raw_joint:.5f}")
        st.write(
            f"Every scoreline from 0-0 up to 10-10 is computed the same way, then all of them are "
            f"divided by their total so the full grid sums to 1. That gives this scoreline's final "
            f"probability: **{matrix[h, a]:.3f}** - the same number shown in the table's "
            f'"Predicted score" column ({h}-{a}).'
        )

        st.markdown("**6. Match outcome / totals markets**")
        st.write(
            "Home win / Draw / Away win are that same scoreline grid summed over every cell where "
            "home > away, home == away, or home < away respectively. Over/Under 2.5 sums every cell "
            "where total goals is above/below 2.5, and Both Teams To Score sums every cell where "
            "both sides scored at least once."
        )


def scoreline_chart(prediction: MatchPrediction, home_name: str, away_name: str) -> go.Figure:
    labels = [f"{h}-{a}" for h, a, _ in prediction.top_scorelines]
    probs = [p for _, _, p in prediction.top_scorelines]
    fig = go.Figure(go.Bar(x=labels, y=probs))
    fig.update_layout(
        title=f"Most likely scorelines: {home_name} vs {away_name}",
        xaxis_title="Scoreline",
        yaxis_title="Probability",
        yaxis_tickformat=".0%",
        height=320,
        margin=dict(t=40, b=20, l=20, r=20),
    )
    return fig
