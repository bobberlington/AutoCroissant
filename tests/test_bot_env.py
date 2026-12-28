"""The bot's environment (requirements-bot.txt, the jetson's venv): main.py's import closure, lazy imports included,
never reaches the card toolchain, and every package it imports is pinned there."""
import re
import sys
from importlib.metadata import packages_distributions

from conftest import REPO
from scripts.gate import bot_closure, module_file

TOOLCHAIN = {"psd_tools", "scipy", "fontTools", "uharfbuzz", "freetype", "aggdraw", "Cython", "cython", "setuptools"}
TOOLCHAIN_DISTS = {"psd-tools", "scipy", "fonttools", "uharfbuzz", "freetype-py", "aggdraw", "cython", "setuptools"}
LOCAL = {"config", "commands"}                  # config.py is per machine (untracked); commands/ is a namespace


def _pins() -> dict:
    lines = [x.strip() for x in (REPO / "requirements-bot.txt").read_text(encoding="utf-8").splitlines()]
    pins = [x for x in lines if x and not x.startswith("#")]
    assert all(re.fullmatch(r"[A-Za-z0-9._-]+==[^=\s]+", x) for x in pins), "every line one name==version"
    return {re.sub(r"[-_.]+", "-", x.split("==")[0]).lower(): x.split("==")[1] for x in pins}


def test_the_bot_never_reaches_the_card_toolchain():
    chains, tops = bot_closure(REPO)
    tops = {top: where for top, where in tops.items()
            if top not in LOCAL and top not in sys.stdlib_module_names and not module_file(REPO, top)}
    assert "commands.card_grid" in chains                   # only reached lazily (query_card's grid)
    reached = {top: where for top, where in tops.items() if top in TOOLCHAIN}
    assert not reached, "the bot's closure imports the card toolchain:\n" + "\n".join(
        f"{top}: {where[0]}" for top, where in sorted(reached.items()))
    pins, dists = _pins(), packages_distributions()
    assert not set(pins) & TOOLCHAIN_DISTS and pins["davey"] == "0.1.7"
    for top, where in sorted(tops.items()):
        names = {re.sub(r"[-_.]+", "-", d).lower() for d in dists.get(top, [])}
        assert names & set(pins), f"{top} ({where[0]}): no requirements-bot.txt pin for {sorted(names) or 'it'}"
