"""
card_bake: the edit.js editsFile port (today's file round-trips byte-identically; node cross-check), and the driver on
Card sync's local clone (helpers.LocalCards: card_bake --local, the blobs the clone lacks from a fake GitHub by REST) for
the gates of EDIT_PIPELINE_DESIGN sections 5 and 11: duplicate, blob, classify, one commit B per run, the schedule gate
(pending), --dry-run, --card; the verdicts on the data branch (CARD_SYNC_VERDICTS.md: the data_branch fixture merges each
run's records as Card sync does). A real bake (a stat, and an ability with an FX layer) renders with the fork.
card-sync.yml's Pending edits line runs as written (card_bake.pending):
    ~/.venvs/ac-py314-fork/bin/python -m pytest -q -n auto tests/test_psd_edit.py tests/test_card_bake.py
"""
import contextlib
import json
import pickle
import re
import shutil
import textwrap
from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool
from dataclasses import replace
from datetime import timedelta
from io import BytesIO, StringIO
from os import environ
from pathlib import Path
from subprocess import run as run_process
from types import SimpleNamespace

import pytest

import commands.card_bake as cb
import commands.psd_edit as pe
from conftest import SITE_SRC, blob_sha_bytes as _sha
from helpers import ABOUT, AT, DOOMER, EDITS, FREEZER, SNACK, _card_files, _edits, files, github  # noqa: F401 (fixtures)


LIVE_EDITS = SITE_SRC / "site" / "Card Edits.json"
EDIT_JS = SITE_SRC / "site" / "assets" / "edit.js"
WORKFLOW = SITE_SRC / ".github" / "workflows" / "card-sync.yml"


# ========================
# Fixtures
# ========================
DB: list = []                                   # the test's data branch db/ (data_branch)


@pytest.fixture(autouse=True)
def data_branch(tmp_path, monkeypatch, request):
    """db/verdicts.json as Card sync keeps it: cb.run and cb.pending read it, and each run's records are merged after it
    (card_db.merge_verdicts: the refusals always, the landed part once its commit lands; never on a dry run). With the
    github fixture, --local is its clone."""
    from commands.card_db import merge_verdicts
    db = tmp_path / "db"
    DB[:] = [db]
    real_run, real_pending = cb.run, cb.pending
    clone = str(request.getfixturevalue("github").clone) if "github" in request.fixturenames else ""

    def run(**kwargs):
        text, commits = real_run(**{"verdicts": str(db / "verdicts.json"), "local": clone, **kwargs})
        out = tmp_path / cb.WORK_NAME / cb.VERDICTS_OUT
        if out.exists() and not kwargs.get("dry_run"):
            doc = json.loads(out.read_text(encoding="utf-8"))
            merge_verdicts(str(db), {**doc["cards"], **(doc["landed"] if commits else {})})
        return text, commits
    monkeypatch.setattr(cb, "run", run)

    def pending(repository=cb.CARD_REPO, head="", local=clone, verdicts=str(db / "verdicts.json")):
        return real_pending(repository, head, local, verdicts)
    monkeypatch.setattr(cb, "pending", pending)


def _edits_at(github, sha=None) -> dict:
    return json.loads(github.files_at(sha or github.head)[cb.EDITS_PATH].decode("utf-8"))


def _verdict(name: str):
    """A card's verdict on the data branch, or None."""
    path = DB[0] / "verdicts.json"
    cards = json.loads(path.read_text(encoding="utf-8"))["cards"] if path.exists() else {}
    return cards.get(cb.CardAuthors.key(name))


def _records(tmp_path) -> tuple:
    """The last run's verdicts.json and bake-events.json in the work dir."""
    work = tmp_path / cb.WORK_NAME
    return tuple(json.loads((work / name).read_text(encoding="utf-8")) for name in (cb.VERDICTS_OUT, cb.EVENTS_OUT))


# ========================
# The editsFile port
# ========================
def test_live_edits_file_round_trips_byte_identical():
    """S4's gate: today's site/Card Edits.json through the port, unchanged (read-only)."""
    text = LIVE_EDITS.read_text(encoding="utf-8")
    assert cb.dump_edits(json.loads(text)) == text


def test_dump_edits_layout():
    data = {"about": "x", "extra": [1, {"a": None}], "cards": {"b": {"hp": 1, "_by": "w"}, "A": {"note": "é \"q\"  "}}}
    assert cb.dump_edits(data) == ('{\n  "about": "x",\n  "extra": [1,{"a":null}],\n  "cards": {\n'
                                   '    "A": {"note":"é \\"q\\"  "},\n    "b": {"hp":1,"_by":"w"}\n  }\n}\n')
    assert cb.dump_edits({"about": "x", "cards": {}}) == '{\n  "about": "x",\n  "cards": {}\n}\n'


def _node(script_dir, text, ops, at="2026-10-20T00:00:00Z", by="tester") -> str:
    script = script_dir / "edits_file.mjs"
    script.write_text('import { readFileSync } from "node:fs";\n'
                      f'const {{ editsFile }} = await import({json.dumps(EDIT_JS.as_uri())});\n'
                      'const [text, ops, at, by] = JSON.parse(readFileSync(0, "utf-8"));\n'
                      'process.stdout.write(editsFile(text, ops, at, by));\n', encoding="utf-8")
    done = run_process(["node", str(script)], input=json.dumps([text, ops, at, by]), capture_output=True, text=True,
                       encoding="utf-8", timeout=60)
    assert done.returncode == 0, done.stderr
    return done.stdout


def test_dump_edits_matches_edit_js(tmp_path):
    """The sort order and stringify against editsFile itself (node): mixed case, punctuation, digits, accents, unicode."""
    cards = {"Zed": {"hp": 1}, "éclair": {"note": "ñ \"q\" \\ \t   \U0001f600"}, "Bobbery": {"series": "Mario"},
             "Bob-ulk": {"aliases": ["x", "y"], "hidden": True, "creatures": [{"hp": 1, "def": None}]},
             "P.A.N.D.A. Mk A": {"stars": 3, "_psd": {"state": "refused", "for": {"stars": 3}, "psd": "abcdef01", "reason": "x: y"}},
             "Panda": {"dup_of": ""}, "a b": {"note": "n"}, "ab": {"note": "n"}, "PoD12BAD": {"name": "B.A.D."},
             "PoD11ZOMG": {"name": "Z.O.M.G."}, "Mom's Knife": {"spd": 0}, "Moms Knife": {"spd": 1}, "10 Ten": {}, "9 Nine": {"hp": 9}}
    text = json.dumps({"about": ABOUT, "cards": cards}, indent=3, ensure_ascii=True)
    assert cb.dump_edits(json.loads(text)) == _node(tmp_path, text, [])


def test_rewrite_entry_rules():
    verdict = {"state": "refused", "for": {"stars": 2}, "psd": "abcdef01", "reason": "unsupported-card: stars: not yet", "at": AT}
    entry = {"stars": 2, "note": "n", "_by": "w", "_at": AT}
    assert cb.rewrite_entry(entry, (), verdict) == {"stars": 2, "note": "n", "_psd": verdict, "_by": "w", "_at": AT}
    assert cb.rewrite_entry({"hp": 8, "_by": "w", "_at": AT, "_psd": verdict}, ["hp"]) is None       # the entry goes whole
    assert cb.rewrite_entry({"hp": 8, "_by": "w"}, ["hp"], verdict, keep=True) == {"_psd": verdict}   # a flagged bake's verdict stays
    assert cb.rewrite_entry({"name": "X", "hp": 8, "_by": "w"}, ["hp"], None) == {"name": "X", "_by": "w"}   # name stays
    assert cb.rewrite_entry({"hp": 8, "flags": {"hand": ""}, "_by": "w"}, ["hp"]) == {"flags": {"hand": ""}, "_by": "w"}   # flags outlive a bake
    assert cb.psd_fields({"flags": {"hand": "why"}}) == {}                     # and never make one
    assert cb.rewrite_entry({"_psd": verdict, "hp": 8}, (), None) == {"hp": 8}                       # None removes _psd
    text = cb.dump_edits({"about": ABOUT, "cards": {"Mini_Doomer": {"hp": 8, "note": "n"}, "Other": {"hp": 1}}})
    assert cb.rewrite_edits(text, "mini doomer", ["hp"]) == cb.dump_edits({"about": ABOUT, "cards": {"Mini_Doomer": {"note": "n"}, "Other": {"hp": 1}}})
    assert cb.rewrite_edits(text, "mini doomer", ["spd"]) is None and cb.rewrite_edits(text, "nobody", ["hp"]) is None
    assert cb.rewrite_edits(text, "other", ["hp"]) == cb.dump_edits({"about": ABOUT, "cards": {"Mini_Doomer": {"hp": 8, "note": "n"}}})
    assert cb.psd_fields({"hp": 8, "spd": None, "name": "X", "series": "m"}) == {"hp": 8, "name": "X"}
    assert cb.psd_fields({"hp": 8, "creatures": [{"hp": 8, "def": 1}]}, ["hp"]) == {"creatures": [{"def": 1}]}   # _site: every creature
    parts = {"1": {"field": "name"}, "2": {"field": "ability"}}
    assert cb.psd_fields({"name": "X", "hp": 1, "parts": parts}, ["name"]) == {"hp": 1, "parts": {"2": {"field": "ability"}}}   # _site
    assert cb.psd_fields({"name": "X", "parts": {"1": parts["1"]}}, ["name"]) == {}


# ========================
# The driver on Card sync's clone
# ========================
def test_run_drops_redundant_and_writes_verdicts(github, tmp_path):
    """Pending edits -> one commit B on the clone's head, the checkout on it; origin and GitHub untouched; the small files
    from the clone, only the PSDs and PNGs by REST."""
    before = github.head
    lacks = run_process(["git", "-C", str(github.clone), "cat-file", "-e", _sha(github.files_at(before)[DOOMER])],
                        capture_output=True, env={**environ, "GIT_NO_LAZY_FETCH": "1"})
    assert lacks.returncode != 0                                                                # blobless: no PSD here
    text, commits = cb.run()
    assert len(commits) == 1 and github.head == commits[0]
    commit = github.commits[commits[0]]
    assert commit["message"] == "Card edits: 1 redundant" and commit["author"]["name"] == "AutoCroissant"
    assert [p["sha"] for p in commit["parents"]] == [before]                                     # one commit for the run
    assert _git(github.origin, "rev-parse", "main").strip() == before and not [m for m, _ in github.calls if m != "GET"]
    data = _edits_at(github)
    assert data["cards"]["Mini Doomer"] == {"note": "checked", "_by": "web", "_at": AT}          # hp dropped, no verdict
    assert data["cards"]["Beldam"] == EDITS["Beldam"]
    assert not any("_psd" in entry for entry in data["cards"].values())                         # verdicts live on data
    freezer = _verdict("The Freezer")
    assert freezer["state"] == "refused" and freezer["for"] == {"stars": 2} and freezer["psd"] == _sha(github.files_at(before)[FREEZER])[:8]
    assert freezer["reason"] == ("unsupported-card: stars: Field/2 Stars/The_Freezer.png is already there: the card can't "
                                 "move into 'Field/2 Stars'")
    assert freezer["at"].endswith("Z")
    assert _verdict("Nobody")["reason"] == "unsupported-card: no PSD in the card repo" and _verdict("Nobody")["psd"] == ""
    assert _verdict("A Snack")["reason"] == ("duplicate: numbered PNGs share the PSD: A_Snack2.png (tag the "
                                             "variant layers: PARTS_EDITOR.md §9)")
    assert _verdict("A Snack2")["reason"] == "duplicate: a numbered PNG exported from `Items/Heal/2 Stars/A_Snack.psd`"
    verdicts, events = _records(tmp_path)
    assert sorted(verdicts["cards"]) == ["a snack", "a snack2", "nobody", "the freezer"] and verdicts["landed"] == {}
    assert sorted(e["card"] for e in events["events"]) == ["A Snack", "A Snack2", "Nobody", "The Freezer"]
    assert {e["kind"] for e in events["events"]} == {"bake-refused"} and events["landed"] == []      # nothing printed
    raw = github.files_at(github.head)[cb.EDITS_PATH].decode("utf-8")
    assert raw == cb.dump_edits(json.loads(raw))                                                 # canonical layout
    assert github.files_at(github.head)[DOOMER] == github.files_at(before)[DOOMER]              # no pixels touched
    assert "## Redundant (dropped from the file) (1)" in text and "## Refused (4)" in text
    assert text.count(f"committed `{commits[0][:8]}`") == 1                                    # the report line per committed card
    assert "**Nothing baked.**" in text and f"One local commit: `{commits[0]}` Card edits: 1 redundant (not pushed)." in text
    assert f"- Local: `{github.clone}`" in text and "The checkout is on it." in text
    rest = sorted(route for _, route in github.calls)
    cards = [data for path, data in github.files_at(before).items() if path.startswith(("Auxiliary", "Field/1")) or path == SNACK]
    assert rest == sorted(f"git/blobs/{_sha(data)}" for data in cards)    # only what the clone lacks: A Snack's PSD too
    assert cb.pending() == []                                               # every PSD-kind edit has its final verdict

    # a rerun on the pipeline's own commit: the redundant field is gone, the verdicts are unchanged: nothing to commit
    text, commits = cb.run()
    assert commits == [] and "## Refused (4)" in text and "committed `" not in text and "One commit" not in text
    assert _records(tmp_path)[0]["cards"] == {} and _records(tmp_path)[1]["events"] == []      # told once

    # a human commit on top: the same
    github.commit(github.files_at(github.head), "web", "Website edit: something else")
    text, commits = cb.run()
    assert commits == [] and "## Refused (4)" in text and "committed `" not in text


def test_website_only_fields_never_bake(github, tmp_path):
    """`_site` (owner 10-25): its fields stay in the file, unbaked, with no verdict; the card's other fields bake as usual;
    unticked, the field is a normal PSD edit again."""
    files = github.files_at(github.head)
    entry = {"name": "Tiny Doomer", "hp": 9, "def": 2, "note": "checked", "_site": ["name", "hp"], "_by": "web", "_at": AT}
    files[cb.EDITS_PATH] = _edits({"Mini Doomer": entry})
    github.commit(files, "web", "Website edit: Mini Doomer")
    assert [c.fields for c in cb.select(cb.CardEdits.parse(files[cb.EDITS_PATH].decode()), cb.local_snapshot(cb.CARD_REPO, str(github.clone)))] == [{"def": 2}]
    text, commits = cb.run()
    assert len(commits) == 1 and "Card edits: 1 redundant" in github.commits[commits[0]]["message"]      # def 2 is printed
    assert _edits_at(github)["cards"]["Mini Doomer"] == {k: v for k, v in entry.items() if k != "def"}
    assert _verdict("Mini Doomer") is None and _records(tmp_path)[1]["landed"] == []
    assert cb.pending() == [] and cb.run()[1] == []                                     # nothing left to do
    files = github.files_at(github.head)
    files[cb.EDITS_PATH] = _edits({"Mini Doomer": {**entry, "_site": ["name"]}})        # hp unticked
    github.commit(files, "web", "Website edit: Mini Doomer")
    assert cb.pending() == ["Mini Doomer"] and [c.fields for c in cb._pending(cb.CARD_REPO, "", str(github.clone))[1]] == [{"hp": 9, "def": 2}]


def test_dry_run_commits_nothing(github, tmp_path):
    head = github.head
    text, commits = cb.run(dry_run=True)
    assert commits == [] and github.head == head and "(dry run)" in text and "not committed (dry run)" in text
    assert not [m for m, _ in github.calls if m != "GET"]
    work = tmp_path / cb.WORK_NAME
    staged = json.loads((work / "Card Edits.json").read_text(encoding="utf-8"))      # the one file the commit would hold
    assert staged["cards"]["Mini Doomer"] == {"note": "checked", "_by": "web", "_at": AT}
    assert "_psd" not in staged["cards"]["The Freezer"] and _verdict("The Freezer") is None   # a dry run records nothing
    assert _records(tmp_path)[0]["cards"]["the freezer"]["state"] == "refused"               # but its artifact says it
    assert "Would commit: Card edits: 1 redundant." in text
    assert (work / "report.md").read_text(encoding="utf-8") == text


def test_creature_one_bakes_and_website_only_fields(github):
    """The card's stats are creature 1's (owner 2026-10-26): its hp bakes and the entry's creatures list takes it for
    creature 1 (else the list's old value would show again), the others' stay; a list on bars not one per creature is
    website only: it stays in the entry, added to `_site`, no verdict (old rows refuse a stat past 10: owner 2026-11-08)."""
    files = github.files_at(github.head)
    files[cb.EDITS_PATH] = _edits({"Mini Doomer": {"hp": 6, "creatures": [{"hp": 7, "def": 1, "atk": 1, "spd": 1},
                                                                          {"hp": 2, "def": 2, "atk": 2, "spd": 2}],
                                                   "_by": "web", "_at": AT}})
    github.commit(files, "web", "Website edit: Mini Doomer")
    text, commits = cb.run(card="Mini Doomer")
    entry = _edits_at(github)["cards"]["Mini Doomer"]
    assert len(commits) == 1 and "hp" not in entry and entry["_site"] == ["creatures"]
    assert [c["hp"] for c in entry["creatures"]] == [6, 2] and "website only: creatures" in text


def _freezer_site(github):
    """The Freezer: stars 2 (refused: its move collides) beside hp 25 (past the rows: website only)."""
    files = github.files_at(github.head)
    files[cb.EDITS_PATH] = _edits({"The Freezer": {"stars": 2, "hp": 25, "_by": "web", "_at": AT}})
    github.commit(files, "web", "Website edit: The Freezer")


def test_website_only_field_lands_beside_a_refusal(github, tmp_path):
    """A refused card's website-only field still moves to `_site` (an edits-only commit: no PSD, no PNG); its verdict is
    for the rest, so it is final and a re-check tells nothing again (B1, 2026-10-26)."""
    _freezer_site(github)
    psd = github.files_at(github.head)[FREEZER]
    text, commits = cb.run()
    assert len(commits) == 1, text
    commit = github.commits[commits[0]]
    assert commit["message"] == "Card edits: 1 website only\n\n- The Freezer: website only: hp 25: the bar's one row prints up to 10"
    files = github.files_at(commits[0])
    assert files[FREEZER] == psd and files["Field/1 Stars/The_Freezer.png"] == github.files_at(commit["parents"][0]["sha"])["Field/1 Stars/The_Freezer.png"]
    assert _edits_at(github)["cards"]["The Freezer"] == {"stars": 2, "hp": 25, "_site": ["hp"], "_by": "web", "_at": AT}
    verdict = _verdict("The Freezer")
    assert verdict["state"] == "refused" and verdict["for"] == {"stars": 2} and verdict["reason"].startswith("unsupported-card: stars:")
    verdicts, events = _records(tmp_path)
    assert list(verdicts["cards"]) == ["the freezer"] and verdicts["landed"] == {} and events["landed"] == []
    assert [e["kind"] for e in events["events"]] == ["bake-refused"]
    assert "## Refused (1)" in text and f"website only: hp 25: the bar's one row prints up to 10; committed `{commits[0][:8]}`" in text
    assert cb.pending() == []                                                   # final: no re-bake loop
    text, commits = cb.run()                                                    # a dispatch re-checks it
    assert commits == [] and _records(tmp_path)[0]["cards"] == {} and _records(tmp_path)[1]["events"] == []


def test_shared_bars_and_moved_titles_are_remembered():
    """A creature 1 bake that changed a bar it shares (Pix's HP) updates those creatures in the list too; a title an
    earlier bake moved on (R4) is moved back first while its PSD is the one that bake left (review 2026-10-26)."""
    before = [{"hp": 6, "def": 4}, {"hp": 6, "def": 8}, {"hp": 6, "def": 2}]
    after = [{"hp": 3, "def": 4}, {"hp": 3, "def": 8}, {"hp": 3, "def": 2}]
    shared = cb.shared_creatures(before, after, {"hp": 3})
    assert shared == {2: {"hp": 3}, 3: {"hp": 3}} and cb.shared_creatures(before, before, {"def": 5}) == {}
    assert cb.shared_creatures(before, after, {"hp": 3}, [{}, {"hp": 9}]) == {3: {"hp": 3}}    # the editor's 9 stays
    entry = {"hp": 3, "creatures": [dict(c) for c in before], "_by": "web"}
    out = cb.rewrite_entry(entry, ["hp"], creature=[{"hp": 3}, *shared.values()])
    assert [c["hp"] for c in out["creatures"]] == [3, 3, 3] and [c["def"] for c in out["creatures"]] == [4, 8, 2]
    assert cb.rewrite_entry(entry, ["hp"], creature={"hp": 3})["creatures"][1]["hp"] == 6       # creature 1's alone
    baked = {"state": "baked", "psd": "abcdef12", "reason": "name 'Stay' -> 'Stay II'; overflow: name: moved +32 px to stay on the card"}
    assert cb.title_anchor(baked, "abcdef1234") == 32
    assert cb.title_anchor(baked, "99999999aa") == 0 and cb.title_anchor({**baked, "state": "refused"}, "abcdef1234") == 0
    fit = {**baked, cb.FIT: 0.8836}             # an Ability set smaller (r16): grown back first while the PSD is its
    assert cb.ability_fit(fit, "abcdef1234") == cb.ability_fit({**fit, "state": "refused"}, "abcdef1234") == 0.8836
    assert cb.ability_fit(fit, "99999999aa") == cb.ability_fit(baked, "abcdef1234") == 1.0
    assert cb.ability_fit({**fit, cb.FIT: 0.1}, "abcdef1234") == 1.0
    card = cb.Card("Stay", "stay", {"name": "Stay"}, "Creatures/Other/3 Stars/Stay.psd", "abcdef1234")
    boxes = [[236, 34, 964, 120]]                   # a title set smaller (r52) likewise, with the maker's boxes
    cb.remember(card, {**baked, cb.TITLE_FIT: 0.8836, cb.TITLE_WAS: boxes})
    assert (card.title_fit, card.title_was, card.ability_fit) == (0.8836, boxes, 1.0)
    cb.remember(card, {**baked, cb.TITLE_FIT: 0.8836})     # without them: the title as it is
    assert (card.title_fit, card.title_was) == (1.0, None)
    parts = {"12": [0.73, boxes], "13": [0.73, None], "14": [0.2, boxes]}    # a split title's parts (r4-2)
    cb.remember(card, {**baked, cb.TITLE_FITS: parts})
    assert card.title_fits == {"12": [0.73, boxes]}
    assert card.ability_fits == {}                  # a verdict from before it
    boxes = {"417": [0.73, False, 0], "4066": [0.61, True, -13], "9": [0.2, False, 0], "8": [0.8, False], "7": 0.8}
    cb.remember(card, {**baked, cb.ABILITY_FITS: boxes})     # stacked Ability boxes
    assert card.ability_fits == {"417": [0.73, False, 0], "4066": [0.61, True, -13]}
    assert cb.refusal_verdict(replace(card, refusal=cb.Refusal("error", "x")))[cb.ABILITY_FITS] == card.ability_fits
    cb.remember(card, {**baked, cb.ABILITY_MOVED: -6})     # an Ability moved across
    assert card.ability_moved == cb.refusal_verdict(replace(card, refusal=cb.Refusal("error", "x")))[cb.ABILITY_MOVED] == -6
    cb.remember(card, {**baked, "psd": "99999999", cb.TITLE_FITS: parts, cb.ABILITY_FITS: boxes, cb.ABILITY_MOVED: 6})
    assert card.title_fits == {} and card.ability_fits == {} and card.ability_moved == 0


def test_blob_gate(github):
    psd = _sha(github.files_at(github.head)[DOOMER])
    github.broken[psd] = b"not the PSD"
    text, commits = cb.run(card="Mini Doomer")
    assert "blob: blob %s hashes to" % psd[:8] in text
    assert commits == [] and _verdict("Mini Doomer")["reason"].startswith("blob: ")


def test_pending_is_the_schedule_gate(github):
    """pending: a PSD-kind edit without a refused verdict for exactly its values on the PSD blob the tree holds now."""
    assert cb.pending() == ["A Snack", "A Snack2", "Mini Doomer", "Nobody", "The Freezer"]     # nothing tried yet
    cb.run()
    assert cb.pending() == []
    files = github.files_at(github.head)
    data = json.loads(files[cb.EDITS_PATH].decode("utf-8"))
    data["cards"]["Beldam"]["series"] = "Paper Mario"                       # database-only: nothing to bake
    files[cb.EDITS_PATH] = cb.dump_edits(data).encode("utf-8")
    github.commit(files, "web", "Website edit: Beldam")
    assert cb.pending() == []
    data["cards"]["Nobody"]["hp"] = 4                                       # a refused value changed
    data["cards"]["Mini Doomer"]["atk"] = 2                                 # a new PSD field
    files[cb.EDITS_PATH] = cb.dump_edits(data).encode("utf-8")
    files[FREEZER] = files[FREEZER] + b"\0"                                 # a refused card's PSD changed
    github.commit(files, "web", "Website edit: Nobody, Mini Doomer; The Freezer's art")
    assert cb.pending() == ["Mini Doomer", "Nobody", "The Freezer"]
    from commands.card_db import merge_verdicts
    merge_verdicts(str(DB[0]), {"mini doomer": {"state": "baked", "for": {"atk": 2}, "psd": "01234567", "reason": "x", "at": AT}})
    assert "Mini Doomer" in cb.pending()                                    # only a refusal is final
    files[cb.EDITS_PATH] = b"not json"
    github.commit(files, "web", "Website edit: broken")
    with pytest.raises(ValueError):                                         # the gate step fails: Discord is told
        cb.pending()


def test_pending_run_skips_final_verdicts(github):
    """--pending (the schedule): a card whose refused verdict still holds is not looked at again; a dispatch re-checks it."""
    from commands.card_db import merge_verdicts
    cb.run()
    files = github.files_at(github.head)
    merge_verdicts(str(DB[0]), {"the freezer": {**_verdict("The Freezer"), "reason": "stars: changed by hand"}})   # a re-check would rewrite it
    github.calls.clear()
    text, commits = cb.run(pending_only=True)
    assert commits == [] and "4 with PSD fields, 4 refused before (not re-checked)" in text
    assert not [route for _, route in github.calls if route.startswith("git/blobs/") and route != "git/blobs/" + _sha(files[cb.EDITS_PATH])]
    text, commits = cb.run()
    assert commits == [] and "not re-checked" not in text                   # the dispatch rewrote The Freezer's verdict
    assert _verdict("The Freezer")["reason"] != "stars: changed by hand"


def test_a_printed_value_is_dropped_though_numbered_pngs_share_the_psd(github):
    """NME Stock: its name edit is what the PSD prints, but NME_Stock2.png shares the PSD. The redundancy check runs
    before the duplicate gate, so the value is dropped (no bake, no PNG needed) instead of refused for good; a refusal
    written before RULES is looked at again."""
    files = github.files_at(github.head)
    files[cb.EDITS_PATH] = _edits({"A Snack": {"hp": 5, "note": "n", "_by": "web", "_at": AT}})
    github.commit(files, "web", "Website edit: A Snack")
    text, commits = cb.run()
    assert len(commits) == 1 and "already on the card: hp" in text
    assert _edits_at(github)["cards"]["A Snack"] == {"note": "n", "_by": "web", "_at": AT}
    from commands.card_db import merge_verdicts
    data = _edits_at(github)
    old = {"state": "refused", "for": {"hp": 1}, "psd": _sha(files[SNACK])[:8], "reason": "duplicate: numbered PNGs "
           "share the PSD: A_Snack2.png", "at": AT}
    merge_verdicts(str(DB[0]), {"a snack": old})
    files = github.files_at(github.head)
    files[cb.EDITS_PATH] = _edits({**data["cards"], "A Snack": {"hp": 1, "_by": "web", "_at": AT}})
    github.commit(files, "web", "Website edit: A Snack")
    assert "A Snack" in cb.pending()                                            # no rules: looked at again
    cb.run()
    verdict = _verdict("A Snack")
    assert verdict["rules"] == cb.RULES and verdict["reason"].startswith("duplicate:") and "A Snack" not in cb.pending()


def test_commit_failure_is_reported_and_writes_nothing(github, tmp_path):
    """The run's commit is fenced: a local change in B's way fails it (B left unreferenced, the checkout as it was), a note,
    and the redundant card a try-again error; the refusals' verdicts need no commit (the data branch takes them); the
    report survives."""
    head, path = github.head, github.clone / cb.EDITS_PATH
    path.write_bytes(path.read_bytes() + b" ")
    text, commits = cb.run()
    assert commits == [] and "**Nothing committed: error: git merge in" in text and "left unreferenced)" in text
    data = _edits_at(github)
    assert data["cards"]["Mini Doomer"]["hp"] == 5 and _verdict("Mini Doomer") is None
    assert "error: git merge in" in text.split("## Errors", 1)[1] and "committed `" not in text
    assert _verdict("The Freezer")["state"] == "refused" and _records(tmp_path)[0]["landed"] == {}
    assert (tmp_path / cb.WORK_NAME / "report.md").read_text(encoding="utf-8") == text
    assert cb.pending() == ["Mini Doomer"]                                  # the redundant card again next run
    assert github.head == head and path.read_bytes().endswith(b"}\n ")


def test_main_exits_1_when_the_commit_fails_or_a_card_errors(github, monkeypatch):
    """A failure needs a person: main exits 1 (card-sync.yml then tells Discord); refusals alone exit 0."""
    err, local, path = StringIO(), ["--local", str(github.clone)], github.clone / cb.EDITS_PATH
    monkeypatch.setattr(cb, "stderr", err)
    kept = path.read_bytes()
    path.write_bytes(kept + b" ")                                           # in B's way
    assert cb.main(local) == 1 and "card_bake: Nothing committed: error: git merge in" in err.getvalue()
    path.write_bytes(kept)
    github.down.add(_sha(github.files_at(github.head)[DOOMER]))
    assert cb.main([*local, "--card", "Mini Doomer"]) == 1 and err.getvalue().endswith("card_bake: 1 card with an error: Mini Doomer\n")
    github.down.clear()
    err.truncate(0)
    assert cb.main(local) == 0 and cb.main(local) == 0 and err.getvalue() == ""   # 1 redundant committed, 4 refused; then nothing to do


class Inline:
    """ProcessPoolExecutor in this process (no real worker reaches the fake GitHub), cards through pickle as a worker's
    are. broken: the send a killed worker's pool dies at."""
    broken = 0

    def __init__(self, workers, initializer, initargs):
        initializer(*initargs)
        self.sent = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def submit(self, work, card):
        self.sent += 1
        future = Future()
        if self.broken and self.sent > self.broken:
            raise BrokenProcessPool("killed")
        if self.sent == self.broken:
            future.set_exception(BrokenProcessPool("killed"))
        else:
            future.set_result(pickle.loads(pickle.dumps(work(pickle.loads(pickle.dumps(card))))))
        return future


def _on_a_runner(monkeypatch, pool=Inline):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setattr(cb, "cpu_count", lambda: 2)
    monkeypatch.setattr(cb, "ProcessPoolExecutor", pool)


def _same_run(text: str) -> str:
    """A report but for its times and work dir."""
    return re.sub(r"\(\d+\.\d s\)|Took \d+ s|Work dir: .*", "", text)


def test_a_killed_worker_leaves_the_rest_for_the_next_run(github, monkeypatch):
    """In the pool a run reports as the loop does; a worker killed at the third card: it and those not sent are try-again
    errors (no verdict, pending, main exits 1), the two finished stand."""
    serial, _ = cb.run(dry_run=True)
    _on_a_runner(monkeypatch)
    assert _same_run(cb.run(dry_run=True)[0]) == _same_run(serial)
    monkeypatch.setattr(Inline, "broken", 3)
    report = cb.run_report(dry_run=True, local=str(github.clone))
    tried = [c.name for c in report.cards if c.refusal and c.refusal.code == "error"]
    assert tried == [c.name for c in report.cards[2:]] and len(tried) == 3 and all(c.transient for c in report.cards[2:])
    assert "its bake worker stopped (BrokenProcessPool)" in report.text and report.cards[0].refusal.code != "error"
    assert set(tried) <= set(cb.pending()) and cb.failure(report).startswith("3 cards with an error")
    assert set(json.loads((Path(report.work) / cb.VERDICTS_OUT).read_text())["cards"]).isdisjoint(c.key for c in report.cards[2:])


@pytest.mark.parametrize("pooled", [False, True])
def test_cap_leaves_the_rest_for_the_next_run(github, monkeypatch, pooled):
    """At most MAX_BAKES cards baked and none started after BUDGET: the rest are `capped`, no verdict, pending next run."""
    if pooled:
        _on_a_runner(monkeypatch)
    monkeypatch.setattr(cb, "BUDGET", timedelta(0))
    text, commits = cb.run()
    assert commits == [] and "## Next run (capped) (5)" in text and "- Capped: 5 cards wait for the next run" in text
    assert "## Refused" not in text and len(cb.pending()) == 5
    monkeypatch.setattr(cb, "BUDGET", timedelta(minutes=40))

    files = github.files_at(github.head)
    data = json.loads(files[cb.EDITS_PATH].decode("utf-8"))
    data["cards"]["Mini Doomer"]["hp"] = 8
    files[cb.EDITS_PATH] = cb.dump_edits(data).encode("utf-8")
    github.commit(files, "web", "Website edit: Mini Doomer")

    def apply_jobs(old_psd, old_png, rel, jobs, parsed, parser, new_dir, *args, **kwargs):
        paths = {}
        for ext in ("psd", "png"):
            paths[ext] = f"{new_dir}/new.{ext}"
            shutil.copy(old_psd if ext == "psd" else old_png, paths[ext])
        with open(paths["psd"], "ab") as fh:
            fh.write(b"\0")
        return SimpleNamespace(psd_path=paths["psd"], png_path=paths["png"], edits=[SimpleNamespace(field="hp", old=5, new=8)],
                               region=None, reparse={"card": {}, "validator": []}, fx=[], parity={}, flag_bytes=0,
                               changed_pixels=0)
    monkeypatch.setattr(pe, "apply_jobs", apply_jobs)
    monkeypatch.setattr(pe, "artifacts", lambda *args: {})
    monkeypatch.setattr(cb, "MAX_BAKES", 1)
    text, commits = cb.run()                                                # A Snack, A Snack2, Mini Doomer, then the cap
    assert len(commits) == 1 and github.commits[commits[0]]["message"].startswith("Card edits: 1 baked\n")
    assert "## Next run (capped) (2)" in text and "**Nobody**" in text.split("## Next run", 1)[1]
    assert cb.pending() == ["Nobody", "The Freezer"]


def test_font_verdict_is_retried_when_the_fonts_change(github, monkeypatch):
    """A `font` refusal carries MDW/Fonts' key: final while the fonts hold, pending once a font file is added or changed."""
    files = github.files_at(github.head)
    files["MDW/Fonts/Some Face.ttf"] = b"face"
    files["MDW/Fonts/stoogedings-src/x.svg"] = b"not installed"
    files[cb.EDITS_PATH] = _edits({"Mini Doomer": {"hp": 8, "_by": "web", "_at": AT}})
    github.commit(files, "web", "Website edit: Mini Doomer")
    monkeypatch.setattr(pe, "apply_jobs", lambda *args, **kwargs: (_ for _ in ()).throw(pe.Refused("font", "no Some Face")))
    text, commits = cb.run()
    verdict = _verdict("Mini Doomer")
    key = cb.local_snapshot(cb.CARD_REPO, str(github.clone)).fonts_key()
    assert commits == [] and verdict["reason"] == "font: no Some Face" and verdict["fonts"] == key and len(key) == 8
    assert cb.pending() == []
    files = github.files_at(github.head)
    files["MDW/Fonts/stoogedings-src/x.svg"] = b"changed, still not installed"
    github.commit(files, "web", "Fonts: source only")
    assert cb.pending() == []
    files["MDW/Fonts/Some Face.ttf"] = b"a fixed face"
    github.commit(files, "web", "Fonts: Some Face")
    assert cb.pending() == ["Mini Doomer"]


def test_pixel_miss_bakes(github, monkeypatch):
    """A box past the parity bar, under the floor, bakes (owner, 2026-10-23); no soft note in the commit (owner, 2026-11-07)."""
    files = github.files_at(github.head)
    files[cb.EDITS_PATH] = _edits({"Mini Doomer": {"hp": 8, "_by": "web", "_at": AT}})
    github.commit(files, "web", "Website edit: Mini Doomer")
    miss = {"bad_pct": 1.9725, "mean": 1.5955, "max": 217}

    def apply_jobs(old_psd, old_png, rel, jobs, parsed, parser, new_dir, *args, **kwargs):
        for ext, old in (("psd", old_psd), ("png", old_png)):
            shutil.copy(old, f"{new_dir}/new.{ext}")
        with open(f"{new_dir}/new.psd", "ab") as fh:
            fh.write(b"\0")
        return SimpleNamespace(psd_path=f"{new_dir}/new.psd", png_path=f"{new_dir}/new.png", edits=[SimpleNamespace(field="hp", old=5)],
                               region=None, reparse={"card": {}, "validator": []}, fx=[], parity={"hp": miss},
                               rerender={"hp": miss}, flag_bytes=2, changed_pixels=1)
    monkeypatch.setattr(pe, "apply_jobs", apply_jobs)
    monkeypatch.setattr(pe, "artifacts", lambda *args: {})
    text, commits = cb.run()
    assert len(commits) == 1 and github.commits[commits[0]]["message"] == "Card edits: 1 baked\n\n- Mini Doomer: hp 5 -> 8\n\nEdit-by: web"
    assert "parity hp 1.97% bad, mean 1.60; 2 flag bytes" in text.split("## Baked (1)", 1)[1]
    assert "Mini Doomer" not in _edits_at(github)["cards"]                  # baked: the entry goes whole


def test_fx_notes_reach_the_commit_and_the_verdict(github, clone, monkeypatch, tmp_path):
    """Review 2026-10-23: the FX layers an ability bake deleted, renamed or cut again are told in the commit line and in
    the website's verdict reason too, not only the run report; with no field left the verdict stays alone (review
    2026-10-24: the card page shows the flags)."""
    files = github.files_at(github.head)
    files[pe.STATUS_CHART] = (clone / pe.STATUS_CHART).read_bytes()
    files[cb.EDITS_PATH] = _edits({"Mini Doomer": {"ability": "Die.", "_by": "web", "_at": AT}})
    github.commit(files, "web", "Website edit: Mini Doomer")
    ok = {"bad_pct": 0.0, "mean": 0.5, "max": 7}
    note = "Ability FX: (BOT) deleted: its words left the ability"

    def apply_jobs(old_psd, old_png, rel, jobs, parsed, parser, new_dir, *args, **kwargs):
        for ext, old in (("psd", old_psd), ("png", old_png)):
            shutil.copy(old, f"{new_dir}/new.{ext}")
        with open(f"{new_dir}/new.psd", "ab") as fh:
            fh.write(b"\0")
        return SimpleNamespace(psd_path=f"{new_dir}/new.psd", png_path=f"{new_dir}/new.png",
                               edits=[SimpleNamespace(field="ability", old="Live.", new="Die.")], region=None, reparse={"card": {}, "validator": []}, fx=[], fx_notes=[note], parity={"ability": ok},
                               rerender={"ability": ok}, flag_bytes=0, changed_pixels=1)
    monkeypatch.setattr(pe, "apply_jobs", apply_jobs)
    monkeypatch.setattr(pe, "artifacts", lambda *args: {})
    text, commits = cb.run()
    assert commits, text
    said = f"ability 'Live.' -> 'Die.'; {note}"
    assert f"- Mini Doomer: {said}\n" in github.commits[commits[0]]["message"] + "\n"
    assert "Mini Doomer" not in _edits_at(github)["cards"] and _verdict("Mini Doomer")["reason"] == said
    assert text.count(note) == 1
    (baked,) = _records(tmp_path)[1]["landed"]                              # the changelog's baked event
    assert baked == {"kind": "baked", "card": "Mini Doomer", "fields": ["ability"], "reason": said,
                     "pngs": [DOOMER[:len(DOOMER) - 4] + ".png"]}


def test_an_ability_bake_says_its_words(monkeypatch):
    """The words an ability edit changed, whole, read from the layer's own text (its breaks and icon spellings are no
    change), and still there once a pool worker sent the card back."""
    def said(old, new):
        card = cb.Card("A", "a", {}, jobs={"ability": "the website's text"})
        card.baked = SimpleNamespace(edits=[pe.Edit("ability", old, new, [], [], None)])
        return cb._describe(cb._pooled(card))
    monkeypatch.setattr(cb, "bake_card", lambda **kw: None)
    old = "This ability cannot be copied.\x03(ENDT) Heal 2 HP to [dark:sticker] allies.\rAttacks hit all enemies on PF."
    assert said(old, old.replace("on PF.", "on the PF.")) == "ability 'on PF.' -> 'on the PF.'"
    assert said(old, "Every creature on the field loses its innate defense until the end of its next turn.") \
        == "ability rewritten: 'Every creature on the field loses its innate defense until…'"
    assert cb._describe(cb.Card("A", "a", {}, jobs={"ability": "x"})) == "ability"


def test_transient_errors_write_no_verdict(github):
    """A 5xx on a blob: reported under Errors, retried next run, never a verdict for the editor."""
    github.down.add(_sha(github.files_at(github.head)[DOOMER]))
    text, commits = cb.run(card="Mini Doomer")
    assert commits == [] and "## Errors (1)" in text and "HTTPError: 503" in text
    assert _verdict("Mini Doomer") is None
    github.down.clear()
    assert len(cb.run(card="Mini Doomer")[1]) == 1


def test_missing_runner_dependency_is_transient(github, monkeypatch):
    """A runner without scipy or the text extra fails inside apply_jobs with an ImportError: an error, never a verdict."""
    files = github.files_at(github.head)
    files[cb.EDITS_PATH] = _edits({"Mini Doomer": {"hp": 8, "_by": "web", "_at": AT}})
    github.commit(files, "web", "Website edit: Mini Doomer")

    def no_scipy(*args, **kwargs):
        raise ImportError("Gradient fills require: scipy")
    monkeypatch.setattr(pe, "apply_jobs", no_scipy)
    text, commits = cb.run(card="Mini Doomer")
    assert commits == [] and "## Errors (1)" in text and "ImportError: Gradient fills require: scipy" in text
    entry = _edits_at(github)["cards"]["Mini Doomer"]
    assert _verdict("Mini Doomer") is None and entry["hp"] == 8


def test_select_and_snapshot(github):
    snapshot = cb.local_snapshot(cb.CARD_REPO, str(github.clone))
    assert "creature template" not in snapshot.psds and snapshot.psds["mini doomer"] == DOOMER
    assert snapshot.png_for(DOOMER) == (DOOMER[:len(DOOMER) - 4] + ".png", [])
    assert snapshot.png_for(SNACK) == (SNACK[:len(SNACK) - 4] + ".png", ["Items/Heal/2 Stars/A_Snack2.png"])
    assert snapshot.duplicate_of("a snack2") == SNACK and snapshot.duplicate_of("nobody") == ""
    edits = cb.CardEdits.parse(github.files_at(github.head)[cb.EDITS_PATH].decode("utf-8"))
    cards = cb.select(edits, snapshot)
    assert [c.name for c in cards] == ["A Snack", "A Snack2", "Mini Doomer", "Nobody", "The Freezer"]    # the file's order
    assert cards[2].fields == {"hp": 5} and cards[3].rel == "" and cards[4].psd_sha == snapshot.sha(FREEZER)
    assert [c.name for c in cb.select(edits, snapshot, "a_snack")] == ["A Snack"]


@pytest.mark.oxipng
def test_bake_hp_lands_psd_png_and_file(github, tmp_path, monkeypatch):
    """One stat bake end to end: PSD + PNG + the file in one commit, the verdict beside the fields that stay; the PNG
    banded (_smaller: png_export.band, no oxipng)."""
    from psd_tools import PSDImage
    import commands.png_export as png_export
    made = []
    monkeypatch.setattr(png_export, "recompress",
                        lambda *a, _f=png_export.recompress, **k: made.append(_f(*a, **k)) or made[-1])
    files = github.files_at(github.head)
    files[cb.EDITS_PATH] = _edits({"Mini Doomer": {"hp": 8, "note": "checked", "_by": "web", "_at": AT}})
    github.commit(files, "web", "Website edit: Mini Doomer")
    text, commits = cb.run()
    assert len(commits) == 1 and github.commits[commits[0]]["message"] == "Card edits: 1 baked\n\n- Mini Doomer: hp 5 -> 8\n\nEdit-by: web"
    after = github.files_at(github.head)
    changed = sorted(p for p in after if after[p] != files.get(p))
    assert changed == [DOOMER[:len(DOOMER) - 4] + ".png", DOOMER, cb.EDITS_PATH]
    assert after[changed[0]] in made and png_export.banded(after[changed[0]])   # _smaller's file committed
    data = json.loads(after[cb.EDITS_PATH].decode("utf-8"))
    verdict = _verdict("Mini Doomer")                       # the entry keeps a field: its verdict stays (on data)
    assert data["cards"]["Mini Doomer"] == {"note": "checked", "_by": "web", "_at": AT}
    assert verdict["state"] == "baked" and verdict["for"] == {"hp": 8} and verdict["psd"] == _sha(after[DOOMER])[:8]
    assert verdict["reason"] == "hp 5 -> 8"
    work = tmp_path / cb.WORK_NAME / "Mini Doomer"
    saved = PSDImage.open(str(work / "new" / "Mini_Doomer.psd"))
    assert [r.visible for r in pe.template_rows(saved, "hp")] == [[8]] and (work / "new" / "Mini_Doomer.psd").read_bytes() == after[DOOMER]
    assert all((work / f"{name}.png").exists() for name in ("before", "after", "diff"))
    parse = json.loads((work / "parse.json").read_text(encoding="utf-8"))
    assert parse["old"]["hp"] == 5 and parse["new"]["hp"] == 8 and parse["validator"] == []
    assert "## Baked (1)" in text and "2 flag bytes" in text and f"committed `{commits[0][:8]}`" in text
    assert not (github.clone / DOOMER).exists() and not [m for m, _ in github.calls if m != "GET"]   # sparse: not checked out
    github.commit(github.files_at(github.head), "web", "Website edit: something else")
    text, commits = cb.run()                                 # the field is gone: nothing to look at
    assert commits == [] and "0 with PSD fields" in text


def test_a_bake_opens_each_psd_once(github, clone, monkeypatch):
    """One PSDImage.open per PSD file per bake: the old card's is shared by the parse,
    classify and apply_jobs, the saved card's by gate_bytes, the re-parse and the FX gates; the status chart's once.
    apply_jobs' copies (edit_copy) open the old card's bytes again (K-3). A stat and an ability edit (its FX layer
    deleted, the parser's every gate run)."""
    from collections import Counter
    from hashlib import sha1
    from os import PathLike
    from psd_tools import PSDImage
    files = github.files_at(github.head)
    files[pe.STATUS_CHART] = (clone / pe.STATUS_CHART).read_bytes()
    files[cb.EDITS_PATH] = _edits({"Mini Doomer": {"hp": 8, "ability": "Die.", "_by": "web", "_at": AT}})
    github.commit(files, "web", "Website edit: Mini Doomer")
    seen, copies, inner = Counter(), Counter(), PSDImage.open.__func__

    def counted(cls, fp, *args, **kwargs):
        if isinstance(fp, (str, bytes, PathLike)):
            with open(fp, "rb") as fh:
                seen[sha1(fh.read()).hexdigest()] += 1
        elif hasattr(fp, "getvalue"):
            copies[sha1(fp.getvalue()).hexdigest()] += 1
        else:
            seen[f"stream {id(fp)}"] += 1
        return inner(cls, fp, *args, **kwargs)
    monkeypatch.setattr(PSDImage, "open", classmethod(counted))
    text, commits = cb.run(card="Mini Doomer")
    assert len(commits) == 1, text
    assert github.commits[commits[0]]["message"].startswith("Card edits: 1 baked\n"), text
    after = github.files_at(github.head)
    assert after[DOOMER] != files[DOOMER], text            # the saved PSD's open is counted, not a refusal's
    assert seen == Counter({sha1(files[DOOMER]).hexdigest(): 1, sha1(after[DOOMER]).hexdigest(): 1,
                            sha1(files[pe.STATUS_CHART]).hexdigest(): 1}), text
    assert set(copies) == {sha1(files[DOOMER]).hexdigest()}, text


def test_a_card_refused_after_its_stars_names_both_refusals(github, monkeypatch):
    """Stars refused, then the card's last field (types, then hp) too: the card's verdict names both, the stars once."""
    def outside(edit):
        raise pe.Refused("region", f"{edit.field}: the card changes 9 pixels outside the edited box", edit.field)
    monkeypatch.setattr(pe, "gate_step", lambda old, new, edits, last: outside(edits[-1]))
    monkeypatch.setattr(pe, "gate_dirty", lambda old, new, edits, keep, icon, last, rest: outside(rest[0]))
    monkeypatch.setattr(pe, "set_stat", lambda *a, **k: (_ for _ in ()).throw(pe.Refused("unsupported-card", "hp: no stat row")))
    stars, types = (f"region: {f}: the card changes 9 pixels outside the edited box" for f in ("stars", "types"))
    for fields, last in (({"stars": 3, "types": ["wind", "light"]}, types), ({"stars": 3, "hp": 8}, "unsupported-card: hp: no stat row")):
        files = github.files_at(github.head)
        files[cb.EDITS_PATH] = _edits({"Mini Doomer": {**fields, "_by": "web", "_at": AT}})
        github.commit(files, "web", "Website edit: Mini Doomer")
        text, commits = cb.run()
        verdict = _verdict("Mini Doomer")
        assert (verdict["state"], verdict["for"], verdict["reason"]) == ("refused", fields, f"{last}; {stars}")
        assert "## Refused (1)" in text and text.count(stars) == 1


# ========================
# --local: the card sync's clone (one local commit B, nothing pushed)
# ========================
def _git(where, *args, env=None) -> str:
    done = run_process(["git", "-C", str(where), *args], capture_output=True, text=True, timeout=60,
                       env={**environ, "GIT_CONFIG_GLOBAL": "/dev/null", **(env or {})})
    assert done.returncode == 0, done.stderr
    return done.stdout


def _put(repo, files: dict) -> None:
    for path, data in files.items():
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_bytes(data)


def _commit_in(repo, message, author="web") -> str:
    who = {"GIT_AUTHOR_NAME": author, "GIT_AUTHOR_EMAIL": "w@x", "GIT_COMMITTER_NAME": author, "GIT_COMMITTER_EMAIL": "w@x"}
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message, env=who)
    return _git(repo, "rev-parse", "HEAD").strip()


def _files_in(repo, sha) -> dict:
    """{path: blob sha} at a commit."""
    out = {}
    for line in _git(repo, "ls-tree", "-r", sha).splitlines():
        meta, path = line.split("\t", 1)
        out[path] = meta.split()[2]
    return out


def test_local_head_the_clone_lacks_is_a_failed_run(github, monkeypatch):
    """--head main moved past the checkout: a report and exit 1, no B and no traceback (card-sync goes on from main)."""
    out, err, head = StringIO(), StringIO(), github.head
    monkeypatch.setattr(cb, "stderr", err)
    with contextlib.redirect_stdout(out):
        assert cb.main(["--local", str(github.clone), "--head", "f" * 40]) == 1
    out, err = out.getvalue(), err.getvalue()
    assert "**Nothing baked: git rev-parse in" in out and "card_bake: Nothing baked:" in err and "Traceback" not in out + err
    assert github.head == head


# ========================
# The Action's sparse copy
# ========================
def test_workflow_pending_edits_line_calls_pending(github, capsys, monkeypatch):
    """card-sync.yml's Pending edits line, run as written: the pending card names, one per line; its Leftover edits
    script (the chain's count)."""
    text = WORKFLOW.read_text(encoding="utf-8")
    code = re.search(r"Pending edits.*?python\" -c '([^']+)'", text, re.S).group(1)
    monkeypatch.setattr("sys.argv", ["-c", cb.CARD_REPO, github.head, str(github.clone), str(DB[0] / "verdicts.json")])
    exec(code, {})
    assert capsys.readouterr().out.splitlines() == ["A Snack", "A Snack2", "Mini Doomer", "Nobody", "The Freezer"]
    left = re.search(r"name: Leftover edits.*?<<'PY'\n(.*?)\n *PY\n", text, re.S).group(1)
    monkeypatch.setattr("sys.argv", ["-", cb.CARD_REPO, github.head, str(github.clone), str(DB[0]), str(DB[0] / "none.json")])
    exec(textwrap.dedent(left), {})
    assert capsys.readouterr().out.split() == ["5"]



# ========================
# Parts: one box per layer (docs/Finished/session-2026-10-26/PARTS_EDITOR.md §4, §11 cases 4 and 5)
# ========================
MIRACLE = "Creatures/Kirby/3 Stars/Miracle_Matter.psd"            # five Ability layers, padded ('\r    \r    Earth: ...')


def test_parts_bake_deletes_skips_and_keeps_photoshop_work(github, clone):
    """Miracle Matter: 1368 edited (only its record, its indent kept), 417 deleted (its record and story gone, the later
    TextIndex values one lower), 1366 changed in Photoshop since (wrong sha: skipped, kept in _psd.skipped), 1367 done in
    Photoshop (redundant), a layer gone; the derived ability leaves with the last ability part."""
    from psd_tools import PSDImage
    files = github.files_at(github.head)
    files.update({MIRACLE: (clone / MIRACLE).read_bytes(), MIRACLE[:-4] + ".png": (clone / (MIRACLE[:-4] + ".png")).read_bytes(),
                  pe.STATUS_CHART: (clone / pe.STATUS_CHART).read_bytes()})
    old = PSDImage.open(str(clone / MIRACLE))
    ids = {layer.layer_id: layer for layer in old.descendants()}
    psd8 = _sha(files[MIRACLE])[:8]

    def part(lyid, **kw):
        return {"field": "ability", **kw, "was": "x", "sha": pe.raw_sha(ids[lyid]) if lyid in ids else "0123abcd",
                "psd": psd8, "layer": "Text/Stat Txt/ability/Ability"}
    parts = {"1368": part(1368, text="Earth: 5/8/6/5 and heal 3 HP"), "417": part(417, delete=True),
             "1366": {**part(1366, text="Gains nothing."), "sha": "00000000"},
             "1367": {**part(1367, text="(1GCD) You may choose one of the following forms:"), "sha": "00000000"},
             "99999": part(99999, text="A layer remade in Photoshop.")}
    files[cb.EDITS_PATH] = _edits({"Miracle Matter": {"ability": "joined", "parts": parts, "_by": "web", "_at": AT}})
    github.commit(files, "web", "Website edit: Miracle Matter")
    text, commits = cb.run()
    assert len(commits) == 1, text
    message = github.commits[commits[0]]["message"]
    assert "- Miracle Matter: ability (3rd layer) 'Earth: 5/8/6/5 and heal 2 HP' -> 'Earth: 5/8/6/5 and heal 3 HP', " \
        "4th ability layer deleted; " in message, message
    assert "Miracle Matter" not in _edits_at(github)["cards"]  # the parts and the derived ability are out
    verdict = _verdict("Miracle Matter")                    # the flags stay (on data)
    assert verdict["parts"] == {"1366": "skipped", "1367": "redundant", "1368": "baked", "417": "deleted", "99999": "skipped"}
    assert verdict["skipped"]["1366"] == {"text": "Gains nothing.", "why": pe.CHANGED,
                                          "now": "This creature gains the type of whatever form it is in until the end of the turn."}
    assert verdict["skipped"]["99999"]["why"] == pe.GONE and "2 layers skipped" in verdict["reason"]
    from io import BytesIO
    new = PSDImage.open(BytesIO(github.files_at(github.head)[MIRACLE]))
    now = {layer.layer_id: layer for layer in new.descendants()}
    assert 417 not in now and now[1368].text == "\r    \r    Earth: 5/8/6/5 and heal 3 HP\r   "
    assert all(now[k].text == ids[k].text for k in (1366, 1367, 1369, 422))     # Photoshop's work stands
    assert len(pe.stories(new)) == len(pe.stories(old)) - 1 and pe.stale_stories(new) == []
    assert sorted(pe.story_index(layer) for layer in new.descendants() if layer.kind == "type") == list(range(9))
    report = "\n".join(line for line in text.splitlines() if "Miracle Matter" in line)
    assert "flag bytes" in report


def test_a_tagged_psd_bakes_each_picture_it_shows_in(github, clone, tmp_path):
    """§11 case 7 on A Snack tagged as §9 (the fixture script's tags, saved on a copy): the shared Ability writes all
    three PNGs; a 'Name #2' edit writes only A_Snack2.png, the others byte for byte; the pictures' entries lose their
    derived fields with the parts (but a website-only one), and are never baked on their own."""
    from psd_tools import PSDImage
    rel, pngs = _tagged_snack(github, clone, tmp_path)
    fixture = json.loads((Path(__file__).parent / "fixtures" / "parts" / "card_edits.parts.json").read_text("utf-8"))["cards"]
    ability = fixture["A Snack"]["parts"]["320"]
    for edit, changed in (({"A Snack": {"ability": ability["text"], "parts": {"320": ability}},
                            "A Snack2": {"ability": ability["text"]}, "A Snack3": {"ability": "Site", "_site": ["ability"]}}, pngs),
                          ({"A Snack": {"parts": {"1023": fixture["A Snack"]["parts"]["1023"]}},
                            "A Snack2": {"name": "Second Breakfast"}}, pngs[1:2])):
        before = github.files_at(github.head)
        before[cb.EDITS_PATH] = _edits({k: {**v, "_by": "web", "_at": AT} for k, v in edit.items()})
        github.commit(before, "web", "Website edit: A Snack")
        text, commits = cb.run()
        assert len(commits) == 1, text
        after = github.files_at(github.head)
        assert sorted(p for p in after if after[p] != before.get(p)) == sorted([rel, cb.EDITS_PATH, *changed]), text
        cards = _edits_at(github)["cards"]
        assert "A Snack2" not in cards and "A Snack" not in cards, cards
        assert cards.pop("A Snack3", {}).get("_site") == edit.get("A Snack3", {}).get("_site"), cards    # website only: kept
    saved = {layer.layer_id: layer for layer in PSDImage.open(str(tmp_path / "A_Snack.psd")).descendants()}
    from io import BytesIO
    new = {layer.layer_id: layer for layer in PSDImage.open(BytesIO(github.files_at(github.head)[rel])).descendants()}
    assert new[1023].text.startswith("Second\rBreakfast") and new[1023].name == "Name #2"
    assert {k: layer.visible for k, layer in new.items()} == {k: layer.visible for k, layer in saved.items()}


def test_a_printed_box_beside_numbered_pngs_leaves_the_others_told(github, clone, tmp_path, monkeypatch):
    """A Snack's title box done in Photoshop meanwhile, its Ability box changed there: both leave the entries with their
    derived name and ability, the Ability's text kept for Redo. All of `parts` was dropped untold and the next run baked
    the derived ability over Photoshop's."""
    from psd_tools import PSDImage
    _tagged_snack(github, clone, tmp_path)
    ids = {layer.layer_id: layer for layer in PSDImage.open(str(tmp_path / "A_Snack.psd")).descendants()}
    box = lambda field, text: {"field": field, "text": text, "was": "x", "sha": "00000000", "psd": "0123abcd", "layer": "x"}
    files = github.files_at(github.head)
    files[cb.EDITS_PATH] = _edits({
        "A Snack": {"series": "S", "ability": "Gains nothing.", "_by": "web", "_at": AT, "parts": {
            "1023": box("name", pe.part_text(None, ids[1023])), "320": box("ability", "Gains nothing.")}},
        "A Snack2": {"series": "S", "name": "Breakfast", "_by": "web", "_at": AT}})
    github.commit(files, "web", "Website edit: A Snack")
    monkeypatch.setattr(cb, "ability_fit", lambda verdict, sha, key=cb.FIT, least=0: 0.88 if key == cb.FIT else 1.0)
    text, commits = cb.run()
    assert len(commits) == 1, text
    cards = _edits_at(github)["cards"]
    assert [set(cards[name]) for name in ("A Snack", "A Snack2")] == [{"series", "_by", "_at"}] * 2 and cb.pending() == []
    verdict = _verdict("A Snack")
    assert verdict["parts"] == {"1023": "redundant", "320": "skipped"} and "1 layer skipped" in verdict["reason"]
    assert verdict[cb.FIT] == 0.88                                    # an earlier bake's scale stays remembered
    assert verdict["skipped"]["320"]["text"] == "Gains nothing." and verdict["skipped"]["320"]["why"] == pe.CHANGED


def _tagged_snack(github, clone, tmp_path) -> tuple:
    """A Snack tagged as §9 (the fixture script's tags, saved on a copy) with its three PNGs: (PSD path, [PNGs])."""
    import sys
    from psd_tools import PSDImage
    sys.path.insert(0, str(Path(__file__).parent / "fixtures" / "parts"))
    from make_fixtures import CARDS
    rel, _, tags = CARDS["a_snack_tagged"]
    psd = PSDImage.open(str(clone / rel))
    for layer in psd.descendants():
        if layer.layer_id in tags:
            layer.name = tags[layer.layer_id]
    psd.save(str(tmp_path / "A_Snack.psd"))
    pngs = [rel[:-4] + suffix + ".png" for suffix in ("", "2", "3")]
    files = github.files_at(github.head)
    files.update({rel: (tmp_path / "A_Snack.psd").read_bytes(), pe.STATUS_CHART: (clone / pe.STATUS_CHART).read_bytes(),
                  **{png: (clone / png).read_bytes() for png in pngs}})
    github.commit(files, "someone", "A Snack tagged")
    return rel, pngs


def test_a_picture_pages_colours_bake_as_that_picture(github, clone, tmp_path):
    """A colour on A Snack2's page (edit.js leaves colours on the picture's entry) bakes as picture 2: on its own title
    ('Name #2') only A_Snack2.png is written, on the shared Ability every picture's; baked, it leaves the entry."""
    from psd_tools import PSDImage
    rel, pngs = _tagged_snack(github, clone, tmp_path)
    for field, changed in (("name", pngs[1:2]), ("ability", pngs)):
        before = github.files_at(github.head)
        before[cb.EDITS_PATH] = _edits({"A Snack2": {"colors": [{"field": field, "color": "#e8312f"}], "_by": "web", "_at": AT}})
        github.commit(before, "web", "Website edit: A Snack2")
        text, commits = cb.run()
        assert len(commits) == 1, text
        after = github.files_at(github.head)
        assert sorted(p for p in after if after[p] != before.get(p)) == sorted([rel, cb.EDITS_PATH, *changed]), text
        assert "A Snack2" not in _edits_at(github)["cards"] and [(e["card"], e["pngs"]) for e in _records(tmp_path)[1]["landed"]] \
            == [("A Snack2", changed)], text
    titles = {layer.layer_id: layer for layer in PSDImage.open(BytesIO(after[rel])).descendants() if layer.layer_id in (327, 1023)}
    assert [pe._hex(pe._char_styles(titles[k])[0][0]) == "#e8312f" for k in (327, 1023)] == [False, True]


def _drawn_snack(github, clone, tmp_path, edit: dict, dup_edit: dict = {}) -> tuple:
    """Tagged A Snack whose picture 2 is Breakfast.png (dup_of A Snack: as Gust_of_Trees.png), with edit on the
    website: (PSD path, its stem, the duplicate's path)."""
    import sys
    from psd_tools import PSDImage
    sys.path.insert(0, str(Path(__file__).parent / "fixtures" / "parts"))
    from make_fixtures import CARDS
    rel, _, tags = CARDS["a_snack_tagged"]
    psd = PSDImage.open(str(clone / rel))
    for layer in psd.descendants():
        if layer.layer_id in tags:
            layer.name = tags[layer.layer_id]
    psd.save(str(tmp_path / "A_Snack.psd"))
    stem, dup = rel[:-4], rel.rsplit("/", 1)[0] + "/Breakfast.png"
    files = github.files_at(github.head)
    files.pop(stem + "2.png", None)
    files.update({rel: (tmp_path / "A_Snack.psd").read_bytes(), pe.STATUS_CHART: (clone / pe.STATUS_CHART).read_bytes(),
                  stem + ".png": (clone / (stem + ".png")).read_bytes(), dup: (clone / (stem + "2.png")).read_bytes(),
                  stem + "3.png": (clone / (stem + "3.png")).read_bytes()})
    files[cb.EDITS_PATH] = _edits({"Breakfast": {"dup_of": "A Snack", **dup_edit},
                                   "A Snack": {**edit, "_by": "web", "_at": AT}})
    github.commit(files, "web", "Website edit: A Snack")
    return rel, stem, dup


def test_a_drawn_duplicate_bakes_as_its_picture(github, clone, tmp_path):
    """Owner 11-09: picture 2 kept under a duplicate's own name (Breakfast.png, dup_of A Snack: as Gust_of_Trees.png) is
    picture 2: the shared Ability writes it as such, no A_Snack2.png made; its entry stays. A name edit beside it waits
    (pictures 2 and 3 print their own titles), then bakes alone into A_Snack.png only."""
    ability = json.loads((Path(__file__).parent / "fixtures" / "parts" / "card_edits.parts.json").read_text("utf-8")) \
        ["cards"]["A Snack"]["parts"]["320"]
    rel, stem, dup = _drawn_snack(github, clone, tmp_path,
                                  {"ability": ability["text"], "parts": {"320": ability}, "name": "A Snacks"})
    for changed, left in (([dup, stem + "3.png"], {"name": "A Snacks"}), ([], {})):
        before = github.files_at(github.head)
        text, commits = cb.run()
        assert len(commits) == 1, text
        after = github.files_at(github.head)
        assert sorted(p for p in after if after[p] != before.get(p)) == sorted([rel, cb.EDITS_PATH, stem + ".png", *changed]), text
        cards = _edits_at(github)["cards"]
        assert {k: v for k, v in cards.pop("A Snack", {}).items() if not k.startswith("_")} == left, text
        assert cards == {"Breakfast": {"dup_of": "A Snack"}} and stem + "2.png" not in after
        assert cb.pending() == (["A Snack"] if left else [])    # the name's wait is never final


def test_a_waiting_name_bakes_alone_once_the_rest_is_refused(github, clone, tmp_path):
    """The name set aside (OWN_TITLE) beside a field the bake refuses (hp: an item has no bar rows) bakes alone in the
    same run; the hp refusal is final on its own: nothing stays pending for ever."""
    rel, stem, _ = _drawn_snack(github, clone, tmp_path, {"name": "A Snacks", "hp": 3})
    before = github.files_at(github.head)
    text, commits = cb.run()
    assert len(commits) == 1, text
    after = github.files_at(github.head)
    assert sorted(p for p in after if after[p] != before.get(p)) == sorted([rel, cb.EDITS_PATH, stem + ".png"]), text
    assert {k: v for k, v in _edits_at(github)["cards"]["A Snack"].items() if not k.startswith("_")} == {"hp": 3}, text
    verdict = _verdict("A Snack")
    assert verdict["state"] == "refused" and verdict["for"] == {"hp": 3} and "own title" not in verdict["reason"], verdict
    assert cb.pending() == []


def test_a_duplicates_name_bakes_into_its_picture_alone(github, clone, tmp_path):
    """Owner 11-13: a duplicate's entry (Breakfast, its picture tagged 'Breakfast #2') bakes its name into Name #2 and
    Breakfast.png alone, under its own key; beside its PSD's entry's bake it waits a run (one card per file). Baked, the
    name leaves its entry: the data names the picture by its printed title (card_data: a full picture 2)."""
    from psd_tools import PSDImage
    rel, stem, dup = _drawn_snack(github, clone, tmp_path, {"name": "A Snacks"},
                                  {"name": "Second Breakfast", "_by": "web", "_at": AT})
    for changed, left, waits in (([stem + ".png"], {"name": "Second Breakfast"}, ["Breakfast"]), ([dup], {}, [])):
        before = github.files_at(github.head)
        text, commits = cb.run()
        assert len(commits) == 1, text
        after = github.files_at(github.head)
        assert sorted(p for p in after if after[p] != before.get(p)) == sorted([rel, cb.EDITS_PATH, *changed]), text
        cards = _edits_at(github)["cards"]
        assert "A Snack" not in cards and {k: v for k, v in cards["Breakfast"].items() if not k.startswith("_")} \
            == {**left, "dup_of": "A Snack"} and "_site" not in cards["Breakfast"], text
        assert cb.pending() == waits
    new = {layer.layer_id: layer for layer in PSDImage.open(BytesIO(after[rel])).descendants()}
    assert new[1023].text.startswith("Second") and new[1023].name == "Name #2"
    assert _verdict("Breakfast")["state"] == "baked"


def test_a_duplicates_colour_bakes_in_every_picture_showing_it(github, clone, tmp_path):
    """A drawn duplicate's colour (Breakfast's page) is found on its picture; on the shared Ability it writes every
    picture showing it, as A Snack's own would (a preview keeps to its picture)."""
    red = {"colors": [{"field": "ability", "color": "#e8312f"}], "_by": "web", "_at": AT}
    rel, stem, dup = _drawn_snack(github, clone, tmp_path, {}, red)
    before = github.files_at(github.head)
    text, commits = cb.run()
    assert len(commits) == 1, text
    after = github.files_at(github.head)
    assert sorted(p for p in after if after[p] != before.get(p)) == sorted([rel, cb.EDITS_PATH, stem + ".png", dup, stem + "3.png"]), text
    assert {k: v for k, v in _edits_at(github)["cards"]["Breakfast"].items() if not k.startswith("_")} == {"dup_of": "A Snack"}


def test_a_drawn_duplicates_derived_name_goes_with_its_psds_part(github, clone, tmp_path):
    """Owner 11-13 (a full picture 2): its title box edit lives in its PSD's entry, its derived name in its own (as A
    Snack2's); the PSD's bake writes Breakfast.png alone and takes both out; the derived name never bakes on its own."""
    part = json.loads((Path(__file__).parent / "fixtures" / "parts" / "card_edits.parts.json").read_text("utf-8")) \
        ["cards"]["A Snack"]["parts"]["1023"]
    rel, _, dup = _drawn_snack(github, clone, tmp_path, {"parts": {"1023": part}},
                               {"name": "Second Breakfast", "_by": "web", "_at": AT})
    before = github.files_at(github.head)
    assert [c.key for c in cb.select(cb.CardEdits.parse(before[cb.EDITS_PATH].decode()),
                                     cb.local_snapshot(cb.CARD_REPO, str(github.clone)))] == ["a snack"]
    text, commits = cb.run()
    assert len(commits) == 1, text
    after = github.files_at(github.head)
    assert sorted(p for p in after if after[p] != before.get(p)) == sorted([rel, cb.EDITS_PATH, dup]), text
    assert {k: {f: v for f, v in e.items() if not f.startswith("_")} for k, e in _edits_at(github)["cards"].items()} \
        == {"Breakfast": {"dup_of": "A Snack"}}, text
    assert cb.pending() == [] and _verdict("Breakfast") is None


def test_a_stars_edit_moves_a_card_starred_by_its_folder(github):
    """§11 case 8: The Freezer's stars 1 -> 3 move its PSD and PNG into "Field/3 Stars" (created, told): one commit adds
    them there and deletes them here; its printed star (a 'Patrick Star', no Stars group) is copied twice; the verdict
    says where, and the TTS decks listing its PNG by path follow (else the next save drops it from them)."""
    from psd_tools import PSDImage
    files = github.files_at(github.head)
    moved = {path: path.replace("1 Stars", "3 Stars") for path in (FREEZER, FREEZER[:-4] + ".png")}
    decks = {"decks": {"d1": {"rule": {"include": [FREEZER[:-4] + ".png", "Items/Zap.png"]}}}}
    files.update({cb.EDITS_PATH: _edits({"The Freezer": {"stars": 3, "_by": "web", "_at": AT}}),
                  cb.RULES_PATH: json.dumps(decks, indent=2).encode()})
    github.commit(files, "web", "Website edit: The Freezer")
    text, commits = cb.run()
    assert len(commits) == 1, text
    message = github.commits[commits[0]]["message"]
    assert message.startswith("Card edits: 1 baked\n\n- The Freezer: stars 1 -> 3 (moved to 3 Stars; created the folder "
                              "'Field/3 Stars')\n"), message
    after = github.files_at(github.head)
    assert all(old not in after and after[new] != files[old] for old, new in moved.items())   # moved and redrawn
    drawn = PSDImage.open(BytesIO(after[moved[FREEZER]])).descendants()
    assert sorted(layer.name for layer in drawn if "Patrick Star" in layer.name and layer.is_visible()) == [
        "Patrick Star", "Patrick Star copy", "Patrick Star copy 2"]
    verdict = _verdict("The Freezer")
    assert verdict["moved"] == "Field/3 Stars" and verdict["psd"] == _sha(after[moved[FREEZER]])[:8]
    assert json.loads(after[cb.RULES_PATH])["decks"]["d1"]["rule"]["include"] == [moved[FREEZER[:-4] + ".png"], "Items/Zap.png"]


def test_real_workers_share_the_work_dir_and_keep_one_name_one_card(github, clone, monkeypatch):
    """A runner's pool in real processes on a full clone: an added ability and a first type icon fetch the template, the
    chart and Types/ side by side. A Ghost's rename is refused, so Mini Doomer takes the name and The Freezer can't."""
    name = {"name": "Mini Destroyer", "_rename": True, "_by": "web", "_at": AT}
    added = {pe.ADD_ABILITY: {"field": "ability", "text": "Attacks inflict 1T Afraid."}}
    side = {**_card_files(clone, "Auxiliary/Minions/Warrior_Dee.psd"), **_card_files(clone, "Auxiliary/Minions/Bulborb Larva.psd"),
            **{path: (clone / path).read_bytes() for path in ("Types/fire.png", pe.STATUS_CHART, pe.template_for("creature"))},
            cb.EDITS_PATH: _edits({"A Ghost": name, "Warrior Dee": {"parts": added, "_by": "web", "_at": AT},
                                   "Bulborb Larva": {"types": ["fire"], "_by": "web", "_at": AT},
                                   "Mini Doomer": name, "The Freezer": name})}
    _put(github.origin, side)
    _commit_in(github.origin, "Website edit: test")
    _on_a_runner(monkeypatch, cb.ProcessPoolExecutor)
    report = cb.run_report(local=str(github.origin), dry_run=True)
    assert [(c.name, bool(c.baked), c.refusal and c.refusal.code) for c in report.cards] == [
        ("A Ghost", False, "unsupported-card"), ("Bulborb Larva", True, None), ("Mini Doomer", True, None),
        ("The Freezer", False, "unsupported-card"), ("Warrior Dee", True, None)]
    assert report.cards[2].renamed == "Mini Destroyer" and "another card of this run" in report.cards[3].refusal.why
    work = Path(report.work)
    assert [p.name for p in (work / "Types").iterdir()] == ["fire.png"] and len(list((work / "templates").iterdir())) == 1
    renamed = {}                                # a shared file shows up whole: at its rename, not while written
    monkeypatch.setattr(cb, "replace", lambda temp, path: renamed.update({path: Path(temp).read_bytes()}))
    cb._save(str(work / "Types" / "water.png"), b"whole")
    assert renamed == {str(work / "Types" / "water.png"): b"whole"} and not (work / "Types" / "water.png").exists()


def test_a_rename_bake_moves_the_files_and_everything_keyed_by_them(github):
    """The editor's "Also rename the card's files" (owner 10-25) on a scratch repo: Mini Doomer's name edit with
    `_rename` bakes the title and renames its PSD and PNG in B, with the files keyed by the card (its edits entry, the
    old name an alias, its authors line, creation date, ratings, the decks' rules); the Renamed trailers let the history
    follow the renamed and redrawn PSD as one card. The Freezer renamed to that name in the same run is refused."""
    from commands.card_history import GitIndex
    from conftest import blob_sha_bytes
    png, new = DOOMER[:len(DOOMER) - 4] + ".png", "Auxiliary/Minions/Mini_Destroyer"
    side = {cb.EDITS_PATH: _edits({"Mini Doomer": {"name": "Mini Destroyer", "_rename": True, "_by": "web", "_at": AT},
                                   "The Freezer": {"name": "Mini Destroyer", "_rename": True, "_by": "web", "_at": AT}}),
            cb.AUTHORS_PATH: b"[people]\nweb = Web\n\n[cards]\nMini Doomer = Chestnut\nThe Freezer = Web\n",
            cb.CREATED_PATH: _edits({"Mini Doomer": {"date": "2020-07-26", "from": "discord"}}),
            cb.RATINGS_PATH: _edits({"Mini Doomer": [{"date": "2023-04-28", "scale": "power", "value": 5, "by": "group",
                                                      "source": "TTS session"}]}),
            cb.RULES_PATH: json.dumps({"decks": {"d1": {"rule": {"include": [png]}, "card_list": [png]}}}, indent=2).encode()}
    _put(github.origin, side)
    _commit_in(github.origin, "Website edit: Mini Doomer")
    _git(github.clone, "pull", "-q", "--ff-only")
    for data in side.values():
        github.blobs[blob_sha_bytes(data)] = data                                # REST for what the sparse clone lacks
    text, (b,) = cb.run(local=str(github.clone))
    message = _git(github.clone, "log", "-1", "--format=%B", b)
    assert message.startswith("Card edits: 1 baked\n\n- Mini Doomer: name 'Mini Doomer' -> 'Mini Destroyer', renamed: Mini "
                              "Doomer -> Mini Destroyer"), message
    assert f"Renamed: {DOOMER} -> {new}.psd\nRenamed: {png} -> {new}.png" in message
    tree = _files_in(github.clone, b)
    assert DOOMER not in tree and png not in tree and {f"{new}.psd", f"{new}.png"} <= set(tree)
    show = lambda path: _git(github.clone, "show", f"{b}:{path}")
    entry = json.loads(show(cb.EDITS_PATH))["cards"]
    assert "another card of this run takes the name" in _verdict("The Freezer")["reason"]    # one name, one card
    assert entry.pop("The Freezer")["_rename"] and list(entry) == ["Mini Destroyer"] and entry["Mini Destroyer"]["aliases"] == ["Mini Doomer"]   # name baked, _rename gone
    assert entry["Mini Destroyer"]["_by"] == "AutoCroissant" and set(entry["Mini Destroyer"]) == {"aliases", "_by", "_at"}
    assert "Mini Destroyer = Chestnut\nThe Freezer = Web" in show(cb.AUTHORS_PATH)
    assert list(json.loads(show(cb.CREATED_PATH))["cards"]) == list(json.loads(show(cb.RATINGS_PATH))["cards"]) == ["Mini Destroyer"]
    assert json.loads(show(cb.RULES_PATH))["decks"]["d1"]["card_list"] == [f"{new}.png"]
    verdict = _verdict("Mini Destroyer")
    assert verdict["renamed"] == "Mini Destroyer" and verdict["psd"] == tree[f"{new}.psd"][:8] and _verdict("Mini Doomer") is None
    index = GitIndex.from_git(str(github.clone), b)
    assert index.renamed_from[f"{new}.psd"] == DOOMER and index.origin(f"{new}.png") == png


def test_a_batch_rename_takes_a_tagged_picture_along():
    """follow_renames (a batch's or the guards' rename, owner 11-11) of a card with a tagged second picture
    (All_Purpose_Medical_Kit2.png): both entries, authors lines, dates, ratings and decks paths take the new names, the
    old name the card's alias only, and the picture's dup_of follows its card."""
    old, new, kit = "Items/All_Purpose_Medical_Kit", "Items/All-Purpose_Medical_Kit", "All Purpose Medical Kit"
    relocated = {f"{old}{n}.{ext}": f"{new}{n}.{ext}" for n, ext in (("", "psd"), ("", "png"), ("2", "png"))}
    rating = [{"date": "2023-04-28", "scale": "power", "value": 5, "by": "group", "source": "TTS session"}]
    texts = {cb.EDITS_PATH: _edits({kit: {"series": "S", "_by": "web", "_at": AT},
                                    kit + "2": {"dup_of": kit, "_by": "web", "_at": AT}}).decode(),
             cb.AUTHORS_PATH: f"[cards]\n{kit} = Chestnut\n{kit}2 = Chestnut\n",
             cb.CREATED_PATH: _edits({kit: {"date": "2020-07-22", "from": "discord"}}).decode(),
             cb.RATINGS_PATH: _edits({kit + "2": rating}).decode(),
             cb.RULES_PATH: json.dumps({"decks": {"d": {"card_list": [f"{old}.png", f"{old}2.png"]}}})}
    sides = cb.follow_renames(texts, relocated)
    assert json.loads(sides[cb.EDITS_PATH])["cards"] == {
        "All-Purpose Medical Kit": {"series": "S", "aliases": [kit], "_bot": ["aliases"], "_by": "web", "_at": AT},
        "All-Purpose Medical Kit2": {"dup_of": "All-Purpose Medical Kit", "_by": "web", "_at": AT}}
    assert sides[cb.AUTHORS_PATH] == "[cards]\nAll-Purpose Medical Kit = Chestnut\nAll-Purpose Medical Kit2 = Chestnut\n"
    assert list(json.loads(sides[cb.CREATED_PATH])["cards"]) == ["All-Purpose Medical Kit"]
    assert json.loads(sides[cb.RATINGS_PATH])["cards"] == {"All-Purpose Medical Kit2": rating}
    assert json.loads(sides[cb.RULES_PATH])["decks"]["d"]["card_list"] == [f"{new}.png", f"{new}2.png"]


def test_a_path_only_rename_moves_the_files_keyed_by_path():
    """A rename keeping the card's name (cardfix2's 13 underscores, 11-13) still moves what is keyed by path: TTS/decks.json
    and this repo's ability_index.json (follow_renames), the decks in a bake's own rename too (_rename_share); nothing
    keyed by the name changes."""
    from commands import ability_place
    old, new = "Field/1 Stars/Keelhaul Key", "Field/1 Stars/Keelhaul_Key"
    relocated = {f"{old}.psd": f"{new}.psd", f"{old}.png": f"{new}.png"}
    decks = json.dumps({"decks": {"d": {"card_list": [f"{old}.png", "Field/1 Stars/Zap.png"]}}})
    texts = {cb.RULES_PATH: decks, cb.AUTHORS_PATH: "[cards]\nKeelhaul Key = Croissant\n",
             ability_place.INDEX_FILE: ability_place._index_text({f"{old}.psd": {"stats": None}, "Field/1 Stars/Zap.psd": {}})}
    sides = cb.follow_renames(texts, relocated)
    assert set(sides) == {cb.RULES_PATH, ability_place.INDEX_FILE}
    assert json.loads(sides[cb.RULES_PATH])["decks"]["d"]["card_list"] == [f"{new}.png", "Field/1 Stars/Zap.png"]
    assert json.loads(sides[ability_place.INDEX_FILE])["cards"] == {f"{new}.psd": {"stats": None}, "Field/1 Stars/Zap.psd": {}}
    card = SimpleNamespace(rename=True, relocated=relocated, renames={f"{old}.psd": "Keelhaul_Key.psd"}, dropped=[])
    side = cb._rename_share(card, cb.Share(card, {}, {}, lambda text: None)).side
    assert set(side) == {cb.RULES_PATH} and json.loads(side[cb.RULES_PATH](decks)) == json.loads(sides[cb.RULES_PATH])


def test_a_placed_titles_file_is_read_once_a_run():
    """vocabulary()'s linked: each placed title's file fetched once by sha (Gust of Wind's Name PSBs: 7 REST reads -> 2)."""
    path, data = "MDW/Linked/Gust_of_Wind - Name #1.psb", b"8BPS psb"
    snapshot = cb.Snapshot("", "", {}, {path: ("100644", _sha(data))})
    reads = []
    snapshot.fetch = lambda sha, path="": reads.append(sha) or data
    parser = cb.vocabulary(snapshot)
    assert [parser.linked(path) for _ in range(3)] == [data] * 3 and reads == [_sha(data)]
    assert parser.linked("MDW/Linked/gone.psb") is None and len(reads) == 1
