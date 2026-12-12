"""The home page must describe the platform as it actually is.

The Operations Research card sat at "Linear programming, transportation, efficiency (DEA) — in
development" through four releases that built eleven more models, and the psychometrics wing had no
card at all. Neither could fail a test, so neither was noticed. These tests make the home page a
thing that can be wrong, and therefore a thing that gets fixed.
"""
from __future__ import annotations

import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
APP = (ROOT / "app.py").read_text()
ARABIC = re.compile("[؀-ۿ]")


def _wings() -> list[str]:
    m = re.search(r"WINGS = \[(.*?)\]", APP, re.S)
    assert m, "the wing list moved"
    return [w.strip().strip("\"'") for w in m.group(1).replace("\n", " ").split(",") if w.strip()]


def _unbuilt() -> set[str]:
    """Wings whose own page is still a placeholder, read from app.py rather than hard-coded — so
    building one and forgetting its card is caught here instead of going unnoticed."""
    out = set()
    for m in re.finditer(r'elif page == "(\w+)":(.{0,400}?)(?=\nelif page ==|\Z)', APP, re.S):
        if "_coming_soon" in m.group(2):
            out.add(m.group(1))
    return out


def _cards() -> list[tuple[str, str, str]]:
    """(english title, english body, arabic body) for every card on the home page."""
    pat = re.compile(
        r'\("[^"]{1,4}", tr\("([^"]+)", "[^"]+"\),\s*\n\s*tr\((".*?")\s*,\s*\n?\s*(".*?")\)\)', re.S)
    out = []
    for m in pat.finditer(APP):
        en = " ".join(re.findall(r'"([^"]*)"', m.group(2)))
        ar = " ".join(re.findall(r'"([^"]*)"', m.group(3)))
        out.append((m.group(1), en, ar))
    return out


def test_every_built_wing_has_a_card_on_the_home_page():
    cards = _cards()
    assert len(cards) >= 14, f"only {len(cards)} cards were parsed — the card shape changed"
    unbuilt = _unbuilt()
    assert unbuilt, "no placeholder wing was detected — the _coming_soon pattern changed"
    wings = [w for w in _wings() if w != "home"]
    # a placeholder wing may carry a card that says so, or none at all; a built wing must have one
    assert len(cards) >= len(wings) - len(unbuilt), (
        f"{len(wings)} wings, {len(unbuilt)} of them placeholders, but only {len(cards)} cards — a "
        f"built wing is missing its card:\n  wings: {wings}\n  cards: {[c[0] for c in cards]}")


def test_a_card_says_planned_only_when_its_wing_really_is():
    """Both directions matter: an unbuilt wing must not over-promise, and a built one must not
    under-sell itself — the Operations Research card did the second for four releases."""
    # the Arabic marker has to be the whole phrase: "مخطط" alone also starts "مخططات الحقل"
    # (randomized field plans) and "مخطط الكميات" (quantilogram), which are features, not excuses
    ar_planned = ("مخطط لها",            # مخطط لها
                  "قيد التطوير")   # قيد التطوير
    planned = [t for t, en, ar in _cards()
               if "planned" in en.lower() or "in development" in en.lower()
               or "coming soon" in en.lower() or any(m in ar for m in ar_planned)]
    assert planned == ["Academy"], (
        "these cards claim their wing is unfinished — check each against its page: " + str(planned))


def test_every_card_describes_its_wing_in_both_languages():
    for title, en, ar in _cards():
        # Arabic says the same thing in fewer characters, so it gets its own floor rather than a
        # shared one that would push the Arabic side into padding
        en_floor, ar_floor = (70, 55) if title == "Academy" else (80, 65)
        assert len(en) > en_floor, f"{title}: the English description is {len(en)} characters — too thin"
        assert len(ar) > ar_floor, f"{title}: the Arabic description is {len(ar)} characters — too thin"
        assert ARABIC.search(ar), f"{title}: the Arabic side is not Arabic"
        assert not ARABIC.search(en), f"{title}: Arabic leaked into the English side"


@pytest.mark.parametrize("wing,must_mention", [
    ("Operations Research", ["linear", "game", "markov", "stochastic", "queue", "inventory",
                             "efficiency", "envelopment", "routing", "lot-sizing",
                             "network design", "agent-based", "cellular automata",
                             "causal-loop", "robust counterparts", "chance constraints",
                             "fuzzy programming", "differential evolution",
                             "particle swarm", "simulated annealing", "tabu search",
                             "nsga-ii", "function evaluations",
                             "bayesian optimisation", "gaussian processes", "surrogate",
                             "decision regret", "learning to branch"]),
    ("Project Appraisal & Finance", ["net present value", "internal rate of return",
                                     "modified rate of return", "benefit-cost ratio",
                                     "payback", "switching values", "shadow wage",
                                     "shadow exchange rate", "amortisation"]),
    ("Agricultural Markets & Farm Economics",
     ["asymmetry", "houck", "wolffram", "cointegration", "threshold", "chan", "bootstrap",
      "half-live", "law of one price", "ravallion", "parity bounds", "margin",
      "farmer's share", "seasonal", "moving seasonality", "terms of trade", "instability",
      "coppock", "break-even"]),
    ("International Trade & the Open Economy",
     ["gravity", "poisson", "pseudo-maximum likelihood", "zeros", "gold medal mistake",
      "adding-up property", "clustered", "balassa", "rsca", "lafay", "vollrath",
      "revealed specialisation", "intra-industry", "brülhart", "number equivalent",
      "gini-hirschman", "constant-market-share", "residual", "richardson",
      "marshall-lerner", "j-curve", "pass-through", "pricing to market", "dornbusch",
      "saddle path", "mundell-fleming", "trilemma", "heckscher-ohlin-vanek", "missing-trade"]),
    ("Input-Output & Social Accounting",
     ["leontief", "hawkins-simon", "power series", "multipliers", "type ii", "linkage",
      "ghosh", "key-sector", "extraction", "footprint", "conservation", "multi-regional",
      "pyatt-round", "coates", "ras", "structural decomposition"]),
    ("Index Numbers & Deflation", ["laspeyres", "paasche", "fisher", "törnqvist", "jevons",
                                   "time reversal", "factor reversal", "commensurability",
                                   "chain drift", "bortkiewicz", "deflating", "rebasing",
                                   "splicing"]),
    ("Inferential Statistics", ["manova", "sem", "power"]),
    ("Social & Psychological Statistics", ["reliability", "validity", "factor", "cluster"]),
])
def test_the_recently_extended_wings_mention_what_was_added(wing, must_mention):
    """A card that omits a whole release is how the Operations Research card went stale."""
    card = next((c for c in _cards() if c[0] == wing), None)
    assert card, f"no card titled {wing!r}"
    body = card[1].lower()
    missing = [m for m in must_mention if m not in body]
    assert not missing, f"the {wing} card does not mention: {', '.join(missing)}"


def test_the_card_order_follows_the_navigation_order():
    """Otherwise the home page and the sidebar disagree about what the platform contains."""
    titles = [c[0] for c in _cards()]
    wings = [w for w in _wings() if w not in {"home"} | (_unbuilt() - {"academy"})]
    assert titles[0] == "Data Hub" and wings[0] == "data_hub"
    assert titles[-1] == "Academy" and wings[-1] == "academy"
    assert titles.index("Operations Research") == wings.index("operations")
    assert titles.index("Social & Psychological Statistics") == wings.index("psychometrics")
