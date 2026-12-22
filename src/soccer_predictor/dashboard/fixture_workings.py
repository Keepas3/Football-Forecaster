"""The panel under an upcoming-matches table that shows how one match's score was
predicted -- opened by the table's predicted-score link (Leagues page, and a team's
page), which names the match in the `fixture` URL parameter.
"""

from __future__ import annotations

import streamlit as st

from soccer_predictor.config import League
from soccer_predictor.dashboard.components import (
    FIXTURE_PANEL_CSS,
    FIXTURE_PARAM,
    SCROLL_TO_BREAKDOWN_JS,
    FixtureRef,
    render_head_to_head,
    render_prediction_breakdown,
)
from soccer_predictor.dashboard.views.match_detail import plain
from soccer_predictor.model.dixon_coles import DixonColesParams
from soccer_predictor.model.team_facts import compute_head_to_head
from soccer_predictor.prediction.service import predict_fixture
from soccer_predictor.prediction.tracking import stored_blend, stored_lineup
from soccer_predictor.storage.db import session_scope
from soccer_predictor.storage.repository import matches_for_team, prediction_record_for_match


def render_fixture_workings(ref: FixtureRef, params: DixonColesParams, league: League, close_key: str) -> None:
    """Head-to-head and the full Poisson/Dixon-Coles workings for `ref`, a match in
    `league` that `params` (that league's model) predicts, with a Close button that
    drops the `fixture` parameter again. The panel's own heading stays below Streamlit's
    fixed header when the page scrolls to it."""
    st.html(f"<style>{FIXTURE_PANEL_CSS}</style><script>{SCROLL_TO_BREAKDOWN_JS}</script>", unsafe_allow_javascript=True)
    with st.container(key="fixture_breakdown", border=True):
        st.markdown(f"#### How {plain(ref.home_name)} v {plain(ref.away_name)} was predicted")
        if st.button("Close", key=close_key):
            del st.query_params[FIXTURE_PARAM]
            st.rerun()
        with session_scope() as session:
            home_matches = matches_for_team(session, ref.home_id)
        h2h = compute_head_to_head(ref.home_id, ref.away_id, home_matches)
        if h2h is not None:
            render_head_to_head(h2h, ref.home_name, ref.away_name)
        else:
            st.caption(f"No history on record between {plain(ref.home_name)} and {plain(ref.away_name)} yet.")

        with session_scope() as session:
            record = prediction_record_for_match(session, league.code, ref.date, ref.home_id, ref.away_id)
            _render_blend(record, ref)
            # A match locked with its announced lineup is shown for that lineup.
            home_lineup, away_lineup = stored_lineup(record)
            prediction = predict_fixture(
                session,
                params,
                ref.home_id,
                ref.away_id,
                ref.home_name,
                ref.away_name,
                fixture_date=ref.date,
                home_lineup=home_lineup,
                away_lineup=away_lineup,
            )
            render_prediction_breakdown(
                prediction, ref.home_name, ref.away_name, session, league, ref.home_id, ref.away_id
            )


def _render_blend(record, ref: FixtureRef) -> None:
    """For a forecast locked with bookmaker odds mixed in: what the model and the
    odds each said, and the mix that was locked. The workings below it are the
    model's share alone."""
    blend = stored_blend(record)
    if blend is None:
        return
    st.markdown("**The locked forecast**")
    st.table(
        [
            {
                "": label,
                f"{ref.home_name} win": f"{probs[0]:.0%}",
                "Draw": f"{probs[1]:.0%}",
                f"{ref.away_name} win": f"{probs[2]:.0%}",
            }
            for label, probs in (
                ("This model", blend.model),
                ("Bookmaker odds", blend.market),
                ("Locked (the mix)", (record.p_home, record.p_draw, record.p_away)),
            )
        ]
    )
    st.caption(
        f"The locked score and percentages are {1 - blend.weight:.0%} this model and {blend.weight:.0%} "
        "bookmaker odds. The workings below are the model's own, so they differ from the locked figures."
    )
