# Football Match Predictor

A local, single-user Streamlit app that predicts football match outcomes
(win/draw/loss, over/under, correct score) using a
[Dixon-Coles](https://en.wikipedia.org/wiki/Dixon%E2%80%93Coles_model) model
(a Poisson goal model with a low-score correlation adjustment) fit on
historical results, adjusted for current injuries, recent results and team form.

## What it does

- **Predicts match outcomes** for every competition it follows: the Premier
  League, La Liga, Bundesliga, Serie A, Ligue 1, MLS, the UEFA Champions
  League, and the international tournaments (World Cup, European
  Championship, Nations League, Asian Cup). Each competition has its own
  fitted model, with rating settings (how fast old results fade, how hard
  thinly-played teams are pulled toward average) chosen by a walk-forward
  backtest rather than assumed. Each prediction shows the full probability
  breakdown (home win, draw, away win, over/under 2.5 goals, both teams to
  score, most likely scorelines) and the worked Poisson/Dixon-Coles math
  behind it.
- **Locks in a final forecast when the lineups are announced.** Until a
  match's starting XIs are out (about an hour before kickoff), its
  prediction is marked "Early": the model's forecast from the squads and
  the injury list, which can still change. When ESPN publishes the XIs, the
  forecast is made again from the players who are actually starting (anyone
  missing from a team's usual XI counts as absent, injured or rested alike;
  a flagged player who starts counts for nothing) and locked in as
  "Locked (lineup)". If no lineup appears by 20 minutes before kickoff, the
  early forecast is locked instead as "Locked (no lineup)", so every match
  is still graded. The same locking works for Champions League clubs and
  MLS; competitions with no player stats (World Cup, Euros, Nations League,
  Asian Cup) can only be locked as "no lineup".
- **Tracks its own accuracy.** The locked-in forecast is saved before the
  result is known and never changed. Once the real result comes in, it is
  graded as an exact score match, a correct win/draw/loss call with the
  wrong score, or wrong entirely. Running counters and a hit rate are shown
  in the Predictor page's sidebar, with a line for each kind of lock
  (lineup / no lineup / the older 48-hours-ahead rule, which locked
  forecasts before any lineup was known).
- **Shows live fixtures, results, and standings** for all of them, with the
  periodic tournaments (World Cup, European Championship, Asian Cup)
  presented as editions rather than a weekly season. The Champions League
  is trained on its 90-minute scores from 2011/12 on (extra time and
  shoot-out goals are not part of the model's goal process); seasons before
  2024/25 are training data only and never appear in the season picker.
- **Adjusts predictions for injuries**, from three merged sources: a manual
  YAML file (most trusted), a best-effort API fetch, and freeform notes
  typed into a chat tab that an AI parses into structured entries. Injuries
  reduce the injured player's team's attack or defense rating in proportion
  to how important that player actually is, based on their own real
  goals, assists, and minutes played. A missing regular costs a team 30%
  of his weight in attack and 10% in defense (the strengths the lineup
  backtest chose), and no list of injuries can move a rating by more than
  30% either way.
- **Nudges ratings for recent results.** The ratings average years of
  history, so they are slow to notice a bad or good run. In the five big
  European leagues and MLS, a team's points from its last six matches move
  its attack and goals conceded by 5% per point per match above or below
  average (at most about 8%). Tested on about 7,600 past matches this improves
  forecasts only slightly (see Known limitations).
- **Lets you search for any player** by name across an entire league (not
  just one team at a time), showing their current club, current-season
  expected goals and assists where available, and historical per-season
  stats on request.
- **Splits standings by conference** for leagues that are actually
  organized that way (MLS's Eastern and Western conferences), instead of
  forcing everything into one flat table.
- **Links match results to YouTube** search results for that specific
  fixture, so a past result can be watched directly from the dashboard.
- Runs entirely against a local SQLite database. The dashboard itself never
  makes a live network call on page load; it only reads what was already
  fetched and cached by the ingestion scripts.

## Data sources

- **football-data.co.uk**: historical match results (CSV) for the five CSV-
  backed domestic leagues. This is what the Dixon-Coles model is trained
  from for those leagues.
- **football-data.org**: live fixtures, current-season results, squads, and
  team/league emblems for every league except MLS.
- **ESPN's public site API** (undocumented, no key required): fixtures,
  results, squads, and multi-season historical results for MLS, which
  football-data.org does not cover at all.
- **openfootball/champions-league** (public domain text files on GitHub):
  Champions League results for 2011/12 to 2022/23, with the 90-minute score
  of every match. football-data.org's free tier only serves the competition
  from 2023/24, so this fills in the earlier training history
  (`ingest/ucl_archive.py`; downloads are cached under `data/cache/`).
- **Understat** (undocumented, no key required): historical and current-
  season goals/assists/xG/xA/shots/key passes/cards for the five European
  leagues it tracks, back to 2014. Used on the Players/Team Detail pages
  and to size injury adjustments more accurately than raw goals/assists
  alone. Understat has been down before (it served a maintenance page on
  2026-11-03), so the daily data refresh also saves each league's current
  season to `data/understat_snapshot/` (`scripts/save_understat_snapshot.py`),
  which is used when Understat does not answer and there is no disk cache.
- **American Soccer Analysis** (documented, no key required): the same
  role as Understat, for MLS specifically -- goals/assists/xG/xA/shots/key
  passes/points added, back to 2013.
- **Anthropic (Claude)**: parses freeform chat notes into structured
  injury or form entries. Optional; the rest of the app works without it.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env
```

Fill in `.env` with API keys. All are optional for the historical-data-only
workflow below; `FOOTBALL_DATA_ORG_API_KEY` is required for live fixtures
and chat notes on most leagues:

- `FOOTBALL_DATA_ORG_API_KEY`: free registration at https://www.football-data.org/client/register
- `ANTHROPIC_API_KEY`: required for the dashboard's "Notes" chat tab, get one at https://console.anthropic.com/settings/keys

MLS needs neither key for its live data; it uses ESPN's public API, which
requires no key at all. Understat and American Soccer Analysis (player
stats) are also both keyless.

If you're upgrading an existing database, run any migration scripts you
haven't run yet (each is safe to re-run): `uv run python scripts/migrate_chat_notes.py`,
`migrate_team_crest.py`, `migrate_api_football_team_id.py`,
`migrate_multi_league_teams.py`, `migrate_fixture_kickoff.py`,
`migrate_espn_team_id.py`, `migrate_team_conference.py`.

## Usage

1. **Download historical results and fit the model** (no API key needed
   for the five CSV-backed leagues; MLS needs its ESPN backfill, also
   keyless):

   ```bash
   uv run python scripts/fetch_historical_data.py EPL LALIGA BUNDESLIGA SERIEA LIGUE1 MLS
   uv run python scripts/run_training.py EPL LALIGA BUNDESLIGA SERIEA LIGUE1 MLS
   ```

   The training script prints a team strength leaderboard per league.
   Sanity-check that it roughly matches the real table before trusting
   predictions. Check `data/unmatched_teams.log` afterward; a team name
   that didn't resolve is logged there rather than silently guessed (see
   "Adding a league" below).

2. **Pull live fixtures and injuries** (needs API keys from `.env` for
   every league except MLS):

   ```bash
   uv run python scripts/refresh_live_data.py EPL
   ```

   This also fetches each team's crest and each league's emblem, and locks
   in the forecast of any match about to kick off whose lineup is out (see
   "Locking forecasts when lineups are announced" below) so accuracy can be
   tracked later.

3. **Launch the dashboard**:

   ```bash
   uv run streamlit run src/soccer_predictor/dashboard/app.py --server.address localhost
   ```

   The `--server.address localhost` flag matters. Streamlit's own default
   is to listen on every network interface, not just this machine.
   Without it, anyone else on the same Wi-Fi or LAN could open your
   dashboard in their own browser and use it, spending your API quota.
   This app has no login of its own.

For everyday use, just run step 3 on its own. The dashboard only ever reads
the local database; it never re-fetches or re-trains anything at startup,
so this is instant no matter how much history is in there. Steps 1 and 2
are for updating data, not something to re-run before every launch.

When you do want fresh data, scope steps 1 and 2 to the league(s) you're
actually using, the same way the examples above do. Running
`refresh_live_data.py` with no arguments syncs every configured league,
including UEFA Champions League (36 teams) and the World Cup (48 teams);
each team costs a rate-limited API call, so an all-leagues refresh can take
several minutes and isn't something to run routinely. Also run these as
separate commands rather than pasting several at once: a shell queues
pasted commands one after another, so a slow `refresh_live_data.py` run
silently delays `streamlit run` from starting, which looks like the
dashboard itself is hanging when it's really just next in line.

Re-run `run_training.py` whenever new results come in (roughly weekly).
The dashboard only reads the latest persisted fit; it never trains live.

### Dashboard pages

- **Leagues**: pick a league and season. Shows an upcoming-matches
  section (with predictions where a model exists) and a real league table
  computed straight from actual results, independent of the Dixon-Coles
  model. For MLS, the table splits into Eastern and Western Conference. A
  zone marker highlights Champions League/Concacaf Champions Cup
  qualification and relegation spots where that applies. Click a team's
  row to open Team Detail: crest, the model's attack/defense rating with
  its net strength and last results, a squad-strength section (the usual
  XI on a pitch beside a table of every player, showing what the model
  takes off the team's attack or defense when each one is missing),
  upcoming schedule with predictions, recent results (each linking to a
  YouTube search for that match), current squad, historical per-player
  stats, and injuries.
- **Players**: search for any player by name across a chosen league,
  without needing to know their club first, or type a club's name to list
  its whole squad. Shows the matched player's
  current club, position, age, current-season expected goals/assists
  where available, and historical per-season stats on request. The top
  players and the search results are sortable tables: a player's name opens
  their stats in a panel under the table (no page reload) and a club's name
  opens that team's page. The top-players table ends with each player's
  position (Goalkeeper, Defence, Midfield or Offence, as on a team's page),
  which sorts goalkeepers first. A Defenders and a Goalkeepers view rank the
  league's best by defensive actions, clean sheets, goals conceded, saves and
  goals prevented (Premier League, from the Fantasy Premier League feed) or by
  goals added and goals prevented (MLS, from American Soccer Analysis); other
  leagues have no free source for these and say so.
- **Predictor**: the original single-league workflow: a fixtures tab,
  a sortable attack/defense leaderboard of this season's clubs (a team's
  name opens its Team Detail page, and its attack, defense or net strength
  figure opens a panel under the table showing how that number is built),
  injuries tab (two sortable tables, one row per injured player and one per
  team with the model's ratings before and after; a team's name opens its
  page, a player's name opens their stats on the Players page, and a team's
  number of players listed opens who is out under the table; each player's
  position is Goalkeeper, Defence, Midfield or Offence where the feed says,
  else just Attack or Defence, which is all the rating model uses. MLS injuries
  get a finer one (Centre-back, Full-back, Defensive, Central or Attacking
  mid, Winger, Striker) from American Soccer Analysis, and an entry in
  `config/injuries.yaml` can name any of them, left and right included),
  and the chat notes tab.
  Its sidebar also shows the running prediction-accuracy counters
  described above. Reaching it via a `?league=` link pre-selects that
  league.
- **Privacy & Terms**: what the site does with a visitor's data (nothing is
  stored about visitors; an AI what-if note goes to Google's Gemini API; the
  browser loads flags and crests from a few other sites), that the forecasts
  are not betting advice, the terms of use, and the data sources' credits. Who
  runs the site and how to reach them
  come from `config/site.yaml` (blank until filled in; a blank value leaves
  its line off the page). Keep the page in step with the code: a new third
  party, a new kind of stored visitor data, or a new data source needs a line
  there (`tests/test_legal_page.py` checks the hosts known today).

## Chat notes (AI-assisted)

The "Notes" tab on the Predictor page lets you type freeform notes, for
example "Saka is injured, hamstring, about 3 weeks out" or "Arsenal have
been flat since the manager change", and an AI (Claude Haiku via the
Anthropic API) parses them into structured entries:

- **Player availability** (injury/suspension): adjusts the player's
  team's attack or defense rating the same way `config/injuries.yaml`
  does, but with an estimated return date. The adjustment automatically
  stops applying once a predicted fixture's date is past that return date.
- **Team form**: a much smaller nudge, explicitly labeled as speculative
  (`model/form_adjustment.py`, capped at plus or minus 15 percent), for
  notes that don't map to a specific player, with its own estimated
  expiry.

Nothing is saved or affects predictions until you review the parsed entry
in its card and click Save. The AI's output is never applied
automatically. Delete a note any time from the active chat-sourced notes
list, for example if a player recovers early or you made a mistake.

### AI what-if (open to every visitor)

The Predictor page's "AI notes" tab opens with a free what-if section that lets anyone try the same idea without
a password and without spending the owner's Anthropic credit. A visitor picks
an upcoming match from the next two weeks (which fills in the home and away
teams; changing either by hand turns it into a hypothetical pairing of any two
teams), types a note ("their keeper is injured and the team has been
struggling to score"), and a free Gemini model reads it. The tab then shows
the model's forecast with and without the note side by side (win/draw/loss,
over 2.5, both teams score, likely score, expected goals), with a slider per
adjustment to count less of what the AI inferred.

It is safe to leave open because nothing is saved: the adjustments live only
in that visitor's session, are applied to their on-screen numbers through the
same capped formulas (`prediction/service.py::predict_fixture`'s `extra_*`
arguments), and never reach other visitors, the locked-in forecasts or the
Track Record. The AI is held to extraction: fixed instructions, a response
schema, only the two teams in the chosen match accepted, at most three
availability and two form entries, and tighter strength caps than the Notes
chat. The free quota is protected by a per-visit cap and pause plus
site-wide per-minute and per-day windows (`dashboard/whatif_access.py`).

It is off until `GEMINI_API_KEY` is set (a free key from
[Google AI Studio](https://aistudio.google.com/apikey)); on Streamlit Cloud,
add it to the app's secrets. Google may use free-tier prompts to improve its
products, and the tab tells visitors so. `scripts/manual_test_whatif.py`
checks the real API by hand.

## Bookmaker odds in locked forecasts

Where ESPN lists a bookmaker's odds for a match, the locked forecast (and so
the Track Record) is half this model and half what the odds imply, with the
bookmaker's margin removed; the predicted score is re-picked to match. Early
forecasts, and matches with no odds listed, are the model's alone. On two
held-out seasons of the five big leagues (3,482 matches, market-average odds)
the model scored a ranked probability score of 0.2024, the mix 0.1984 and the
odds alone 0.1963 (lower is better). Each locked record keeps the model's and
the bookmaker's own figures, so the three can be compared on live matches:

```powershell
uv run python scripts/compare_blend.py
```

The weight is `MARKET_WEIGHT` in `src/soccer_predictor/model/market_blend.py`.

## Locking forecasts when lineups are announced

A match's final forecast is locked in when its starting lineups are published,
about an hour before kickoff (see "What it does" above). GitHub's own scheduler
runs hours late, so something outside GitHub has to start the
`.github/workflows/lock-lineups.yml` workflow about every ten minutes. Most of
those runs finish in seconds: the first step asks the committed database whether
any match is about to start with no final forecast
(`scripts/lock_due_check.py`) and stops if not. This repository is public, so
the runs cost nothing; if it is ever made private, ten-minute pings would use
up the free monthly minutes.

**Until you set this up, many matches go ungraded.** The scheduled refreshes also
try to lock whatever is due when they happen to run (every two to four hours, so
they only sometimes land in a match's last 90 minutes, and a refresh in the final
20 minutes locks it without a lineup, or with one that could not be rated); every match they miss stays "Early" and is
never graded. Set the pinger up when you publish this change.

One-time setup (about ten minutes, free):

1. **Create a GitHub token that can only start workflows.** GitHub, then
   Settings, Developer settings, Personal access tokens, Fine-grained tokens,
   Generate new token. Name it `lock-lineups pinger`; set the longest expiry
   offered and put the date in your calendar (the pings stop silently when it
   lapses); under Repository access choose "Only select repositories" and pick
   `Keepas3/Football-Forecaster`; under Repository permissions set **Actions**
   to "Read and write". Copy the token (shown once). Treat it like a password:
   it can start this repository's workflows, nothing more, and you can revoke
   it from the same page.
2. **Create the ping at [cron-job.org](https://cron-job.org)** (free account).
   Create cronjob with:
   - URL: `https://api.github.com/repos/Keepas3/Football-Forecaster/actions/workflows/lock-lineups.yml/dispatches`
   - Execution schedule: every 10 minutes (it may be limited to the hours
     matches are played, roughly 10:00 to 05:00 UTC).
   - Advanced, request method **POST**; request body `{"ref":"main"}`; headers
     (one per line): `Authorization: Bearer <your token>`,
     `Accept: application/vnd.github+json`,
     `X-GitHub-Api-Version: 2022-11-28`, `Content-Type: application/json`,
     `User-Agent: football-forecaster-pinger`.
   - GitHub answers `204 No Content` when it starts a run; cron-job.org counts
     that as success.
3. **Test it before the first match day.** After the workflow file is on
   `main`: on GitHub, Actions, Lock lineups, Run workflow (it will say nothing is
   due unless a match is within 95 minutes). Then save the cron-job.org job, run
   it once from its page (or wait for the next ten-minute mark) and check that
   its history shows a 204 and a new run appears under Actions.
4. **Watch the first real match day.** Within a few minutes of a lineup being
   published (the ESPN match page shows it), the match's row on the Leagues
   page should change from "Early" to "Locked (lineup)" after the site picks up
   the new commit.

To lock by hand, or to see what would happen:
`uv run python scripts/lock_lineups.py [LEAGUE ...]`.

## Adding a league

For a league backed by a football-data.co.uk CSV: add an entry to
`config/leagues.yaml` with its
[football-data.co.uk](https://www.football-data.co.uk/data.php) CSV code
and [football-data.org](https://www.football-data.org/documentation/api)
competition id, then seed `config/team_aliases.yaml` with that league's
clubs (canonical name, the CSV spelling, the API spelling, and the league
code). Unresolved names during ingestion are logged to
`data/unmatched_teams.log` instead of being silently guessed; check that
file after adding a league or after each promotion/relegation season and
fill in the missing aliases.

Every alias row's league field matters:
`ingest/team_mapper.py::seed_teams_and_aliases` only processes rows for the
league currently being seeded, so unrelated leagues' clubs never get
cross-tagged even though they all live in one file.

For a league with no football-data.co.uk CSV, there are two patterns
already in use, depending on whether football-data.org covers it:

- If football-data.org does cover it (as with the UEFA Champions League):
  omit `csv_code`, set `api_competition_id`, and team seeding happens
  automatically from the live API. Leave `trainable` unset (or false) for a
  competition with only the live feed; set it to `true` once enough history
  is stored to fit a model. The free tier serves only recent seasons, so
  older ones need another source: list them under `history_seasons` (training
  only, never shown in the season picker or standings) and add a parser like
  `ingest/ucl_archive.py`. Clubs that two sources spell differently get alias
  rows in `config/team_aliases.yaml` so each stays one team. Pick the
  `rating_decay_xi` / `rating_ridge` values with
  `uv run python scripts/tune_ratings.py <CODE>`, which scores a grid of them
  on seasons the model has not seen and compares the winner with the default
  settings and a no-skill guess on a holdout.
- If football-data.org doesn't cover it (as with MLS): set
  `data_source: espn` and `espn_league_slug` to that league's slug on
  ESPN's site, and everything (fixtures, results, squads, injuries, team
  seeding) routes through `ingest/espn_client.py` instead. Set
  `trainable: true` if enough historical match data is available to fit a
  real model from (verify this live before assuming it; ESPN's API is
  undocumented and coverage varies by sport and league).

## Dashboard structure

`dashboard/app.py` is a thin `st.navigation()`/`st.Page()` entrypoint;
`dashboard/navigation.py` builds the page objects; each page's actual
content is in `dashboard/views/{home,players,team_detail,predictor}.py`.
That directory is deliberately named `views/`, not `pages/`. Streamlit
reserves `pages/` for its own legacy auto-discovery and will inject extra
navigation entries if a directory with that exact name sits next to the
entrypoint script, even when navigation is being driven manually through
`st.Page`/`st.navigation`.

## Running tests

```bash
uv run pytest
```

## Known limitations

- **Team-name matching** across the CSV and API sources is ongoing manual
  upkeep (see `config/team_aliases.yaml` above), not a one-time fix.
- **Automatic injury detection covers only some competitions, all from
  unofficial sources**: the Premier League (the Fantasy Premier League
  feed), La Liga and the Champions League (Biwenger's fantasy-football
  feed, `ingest/biwenger_client.py`), and MLS, Bundesliga, Serie A and
  Ligue 1 (the injury pages of starting11.com, read once a day by
  `ingest/starting11_client.py`; it lists surnames only, with no return
  dates, and its "doubtful" is loose, so doubts are weighted lightly).
  None of these is documented or offered under a data licence, so they
  can change or be withdrawn, and the terms of both Biwenger and
  Starting 11 reserve their content (Starting 11 says its football data
  comes from a third-party provider), so check that this suits your use
  before deploying. Any other league has no automatic source --
  football-data.org has no injuries endpoint, and the API-Football
  integration this app used to have was removed once that account became
  permanently unusable, not just temporarily suspended.
  `config/injuries.yaml` (manual entry) and the AI chat notes tab are the
  real sources of injury data for those leagues; both always override
  anything an automatic source might otherwise supply.
- **A country's injuries are its players' club injuries, for display
  only.** The Nations League, World Cup, Euros and Asian Cup have no
  injury feed of their own. The daily refresh lists a club player who is
  hurt or doubtful (not suspended) under his country too, marked "Club
  injury" (`ingest/national_injuries.py`). Who plays for a country comes
  from football-data.org's World Cup and Euros squads, matched by the
  player id the club squad shares, so a player in neither squad, a country
  in neither tournament and MLS clubs are not found. These rows carry no
  weight: a country's ratings and forecasts do not change because of them.
- **The injury adjustment's magnitude is only indirectly validated**
  (`model/injury_adjustment.py`). Past injuries aren't stored, so it
  can't be backtested on the injury feed itself; its strengths are the
  ones `scripts/backtest_lineups.py` chose on real starting XIs, where
  the attack strength is well supported and the defense strength is a
  modest guess in a range the data can't separate. The lineup gain itself
  is small and not statistically certain.
- **The recent-results nudge is real but small**
  (`model/results_form_adjustment.py`). Walk-forward over 5,566 matches
  it improved the ranked probability score by about 0.0006 (95% interval
  0.0002 to 0.0010), and by a similar amount on 2,025 MLS matches it
  wasn't tuned on. It was not better in every league or season (Ligue 1
  and 2025-26 were slightly worse), and it overlaps a little with the
  current-season xG nudge, which can't be backtested. A whole run of
  bad results moves a forecast by a few percentage points, no more.
- **The form-note adjustment is more speculative still**
  (`model/form_adjustment.py`). Unlike the injury adjustment, even the
  existence of an effect from a general note not tied to a specific
  missing player is a guess, not just its size. Treat it as a small,
  capped nudge, not a modeled signal.
- **Chat note parsing costs a small amount per submission.** Each note is
  one live Anthropic API call, not cached or batched.
- **Emblems and crests require a live sync.** League emblems and team
  crests are sourced from football-data.org (or ESPN for MLS); without
  the relevant setup, or before the first `refresh_live_data.py` run, the
  dashboard falls back to a placeholder icon rather than erroring.
  Historical-only teams never picked up in a live sync stay
  placeholder-only.
- **football-data.org's free-tier rate limit** (10 requests/minute) is
  respected via on-disk caching in `data/cache/`. Don't delete that
  directory and immediately re-run refreshes in a loop. The limit is per
  key, and the deployed dashboard shares the key, so the scheduled
  refreshes cap themselves below it (`FOOTBALL_DATA_MAX_REQUESTS_PER_MINUTE`)
  and, with `FOOTBALL_DATA_WAIT_OUT_RATE_LIMIT=1`, wait out a 429 and retry
  rather than fail the run (the daily refresh failed on one for three days
  in November 2026). The dashboard never waits: a 429 there just means no
  data that time. Understat and
  American Soccer Analysis have no published rate limit, but are still
  called through a self-imposed courtesy limiter and disk cache, since
  both are undocumented/unofficial-ish endpoints that could change or
  start blocking heavy use without notice.
- **Historical player stats only cover 5 European leagues and MLS**
  (Understat and American Soccer Analysis respectively -- both genuinely
  cover the current season too, unlike a typical free-tier stats API).
  UCL/EURO/World Cup have no per-player stats source at all: they pull
  players from dozens of different domestic leagues each, and no free API
  with that cross-league scope was found.
- **The current in-progress season needs periodic re-fetching to stay
  current.** For CSV-backed leagues, football-data.co.uk updates the last
  season in each league's `seasons` list continuously as real games are
  played, so `scripts/fetch_historical_data.py` always re-downloads that
  one season's CSV (every earlier season is treated as concluded and only
  fetched once). That file is published a day or more after the games, so
  the refresh also takes each league's finished matches from football-data.org
  (one request a league) and the CSV later writes over the same rows. For
  MLS, the same applies through ESPN instead of a CSV.
  Re-run periodically, and `run_training.py` after, to pick up new results.
- **Prediction accuracy tracking only covers predictions made after the
  feature shipped.** A prediction is only graded if it was locked in as a
  forward snapshot before the match was played; there's no way to
  retroactively grade matches that were already finished before this
  feature existed, since no snapshot exists for them.
- **Lineups come from ESPN, which is unofficial.** The starting XI is read
  from ESPN's public match summary, which publishes it only when the club
  does, and could change or stop without notice; the app then simply keeps
  the early forecast. The usual XI each team is compared with comes from the
  season's player stats (Understat, or American Soccer Analysis for MLS),
  matched to ESPN's names, so a player whose name cannot be matched is left
  out rather than guessed. If those stats cannot be fetched (Understat down
  and no saved copy), a published lineup that cannot be compared with the
  usual XI is not locked at once: it waits until 20 minutes before kickoff,
  giving the stats time to come back, and is then locked as "Early" (leagues
  with no stats source at all are locked straight away). How strongly an absence counts was fitted by
  `scripts/backtest_lineups.py` on the 2026-27 matches played so far: the
  lineup helped only slightly (ranked probability score 0.2088 to 0.2072 on
  433 matches; better in four leagues, slightly worse in two) and the gain is
  within the noise, so treat it as a modest refinement, not a large edge.
  Re-run the backtest as more matches are played.
