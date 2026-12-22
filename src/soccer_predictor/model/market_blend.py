"""Mixes the model's win/draw/loss forecast with the bookmaker's.

Bookmaker odds carry information the ratings cannot (team news, motivation, what
the market knows), and on two held-out seasons of the five big leagues (3,482
matches) they beat this model clearly: ranked probability score 0.1963 for the
odds alone, 0.2024 for the model, 0.1984 for an equal mix (lower is better; right
result 53.5% / 52.0% / 53.2%). That test used market-average odds; the live odds
are one bookmaker's, from ESPN.

The mix is used for locked forecasts only, and the model's own figures are saved
beside it (prediction.tracking), so the two can be compared on live matches.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Half and half. Odds alone tested better still, but the forecast should remain this
# site's own; change it only with a fresh comparison (scripts/compare_blend.py).
MARKET_WEIGHT = 0.5

# A three-way price sums to a bit over 1 (the bookmaker's margin). Far outside that
# is not a real pre-match price.
_PLAUSIBLE_BOOK = (0.98, 1.30)


@dataclass(frozen=True)
class MarketOdds:
    """A bookmaker's home/draw/away probabilities, its margin removed."""

    provider: str
    home: float
    draw: float
    away: float

    @property
    def outcomes(self) -> tuple[float, float, float]:
        return self.home, self.draw, self.away

    def swapped(self) -> MarketOdds:
        return MarketOdds(self.provider, self.away, self.draw, self.home)


def _implied(moneyline) -> float | None:
    """The probability an American price stands for (+150 -> 0.4, -150 -> 0.6),
    margin included, or None if it is not a price."""
    if isinstance(moneyline, bool) or not isinstance(moneyline, (int, float)) or not abs(moneyline) >= 100:
        return None
    return 100 / (moneyline + 100) if moneyline > 0 else -moneyline / (100 - moneyline)


def market_from_moneylines(provider: str, home, draw, away) -> MarketOdds | None:
    """MarketOdds from three American moneyline prices, or None unless all three
    are there and together look like a real price."""
    implied = [_implied(line) for line in (home, draw, away)]
    if None in implied:
        return None
    book = sum(implied)
    if not _PLAUSIBLE_BOOK[0] <= book <= _PLAUSIBLE_BOOK[1]:
        return None
    return MarketOdds(provider, *(p / book for p in implied))


def blend_outcomes(
    model: tuple[float, float, float], market: tuple[float, float, float], weight: float = MARKET_WEIGHT
) -> tuple[float, float, float]:
    """(home, draw, away): `weight` of the market's, the rest the model's."""
    mixed = [(1 - weight) * m + weight * k for m, k in zip(model, market)]
    total = sum(mixed)
    return mixed[0] / total, mixed[1] / total, mixed[2] / total


def blended_scoreline(matrix: np.ndarray, outcomes: tuple[float, float, float]) -> tuple[int, int]:
    """The likeliest scoreline once the model's scoreline matrix is scaled so its
    home-win, draw and away-win totals equal `outcomes` -- so a locked score agrees
    with the locked percentages as far as a single score can."""
    home, away = np.indices(matrix.shape)
    scaled = matrix.copy()
    for mask, target in zip((home > away, home == away, home < away), outcomes):
        current = matrix[mask].sum()
        if current > 0:
            scaled[mask] *= target / current
    best = np.unravel_index(scaled.argmax(), scaled.shape)
    return int(best[0]), int(best[1])
