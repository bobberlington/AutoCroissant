"""tts_save: byte-identical serializer, _sync_decks and _fix_keys on a small forged save; the Action's env overrides."""
import importlib.util
from copy import deepcopy
from json import dumps, loads
from os import environ
from subprocess import run
from sys import executable

import pytest

import commands.repo_history as rh
import commands.tts_save as tts
from types import SimpleNamespace
from conftest import CLONE, REPO, SITE_SRC
from helpers import commit, git, put

RAW = tts.RAW
HEAL = "Items/Heal/2 Stars/"
A, B, C, X, GONE = HEAL + "A.png", HEAL + "B.png", HEAL + "C c.png", "Items/Other/X.png", HEAL + "Gone.png"
BACK = "MDW/cardback.png"


# ========================
# Serializer
# ========================
def test_serializer_round_trip_real_save():
    raw = (CLONE / tts.TTS_SAVE_PATH).read_bytes()
    assert tts._dump(loads(raw.decode("utf-8"))).encode("utf-8") == raw


def test_serializer_tts_style():
    assert tts._dump({"a": 1.0, "b": 1.00179122e-05, "c": [True, None], "d": {}, "e": [], "f": "é "}) == (
        '{\n  "a": 1.0,\n  "b": 1.00179122E-05,\n  "c": [\n    true,\n    null\n  ],\n  "d": {},\n  "e": [],\n'
        '  "f": "é\\u2028"\n}')


# ========================
# Forged save
# ========================
class Names:
    baked: dict = {}

    def of(self, path):
        return "Name of " + tts._stem(path)


@pytest.fixture
def repo(monkeypatch):
    """A real _Repo built without git: tree from a dict, B pinned through repo_history."""
    tree = {A: "ba", B: "bb", C: "bc", X: "bx", BACK: "bk", "Items/Heal/2 Stars/A.psd": "pa"}
    monkeypatch.setattr(rh, "_paths", {B: ("bb", "c0ffee1"), BACK: ("bk", "bac0001")})
    r = object.__new__(tts._Repo)
    r.clone = r.checkout = "/nonexistent"
    r.history, r.tree, r.head, r.source, r._at = True, tree, "head", "test", {}
    r.pngs = sorted(p for p in tree if p.endswith(".png"))
    r.by_blob = {b: [p] for p, b in tree.items()}
    r.by_lower = {p.lower(): p for p in tree}
    return r


def _card(guid, path, card_id, **extra):
    url = f"{RAW}main/{tts._encode(path)}"
    face = {"FaceURL": url, "BackURL": f"{RAW}main/{BACK}", "NumWidth": 1, "NumHeight": 1, "BackIsHidden": True}
    return {"GUID": guid, "Name": "CardCustom", "Nickname": tts._stem(path), "Description": "damage", "CardID": card_id,
            "CustomDeck": {str(card_id // 100): face}, "LuaScript": "print(1)", "Tags": ["x"], **extra}


def _deck(guid, cards):
    return {"GUID": guid, "Name": "Deck", "Nickname": guid, "ContainedObjects": cards,
            "DeckIDs": [c["CardID"] for c in cards],
            "CustomDeck": {k: v for c in cards for k, v in c["CustomDeck"].items()}}


@pytest.fixture
def save():
    heal = _deck("aaaaaa", [_card("000001", A, 100), _card("000002", X, 200), _card("000003", GONE, 300)])
    return {"ObjectStates": [heal, _deck("bbbbbb", [_card("000004", A, 400)]),
                             _deck("cccccc", [_card("000005", A, 500)]), _deck("dddddd", [_card("000006", A, 600)])]}


RULES = {"decks": {
    "aaaaaa": {"rule": {"kind": "items", "folders": [HEAL + "*.png"], "count": 1}, "odd_counts": {C: 2}, "back": BACK},
    "cccccc": {"rule": {"kind": "items", "folders": [HEAL + "*.png"], "count": 1, "partial": True}},
    "dddddd": {"rule": {"kind": "items", "folders": ["Nowhere/*.png"], "count": 1}}}}


def test_sync_decks(save, repo):
    report = tts._Report()
    untouched = deepcopy(save["ObjectStates"][1:])
    tts._sync_decks(save, RULES, repo, Names(), report)
    deck = save["ObjectStates"][0]
    cards = deck["ContainedObjects"]
    assert [tts._face_path(c) for c in cards] == [A, GONE, B, C, C]      # X left (outside the rule), gone image kept
    new = cards[2:]
    assert [c["Nickname"] for c in new] == ["Name of B", "Name of C c", "Name of C c"]
    assert new[0]["CardID"] == 700 and new[1]["CardID"] == new[2]["CardID"] == 800   # after the highest id (6)
    assert len({c["GUID"] for c in cards}) == 5 and all(len(c["GUID"]) == 6 for c in new)
    assert all(c["Description"] == "" and c["LuaScript"] == "" and "Tags" not in c for c in new)
    assert new[0]["CustomDeck"]["7"]["FaceURL"] == f"{RAW}c0ffee1/Items/Heal/2%20Stars/B.png"     # pinned
    assert new[1]["CustomDeck"]["8"]["FaceURL"] == f"{RAW}main/Items/Heal/2%20Stars/C%20c.png"
    assert new[0]["CustomDeck"]["7"]["BackURL"] == f"{RAW}bac0001/{BACK}"
    assert sorted(deck["CustomDeck"]) == ["1", "3", "7", "8"]
    assert deck["DeckIDs"] == [c["CardID"] for c in cards]
    assert report.unpinned == {C}
    assert [(n, p, k) for _, added in report.added for n, p, k in added] == [("Name of B", B, 1), ("Name of C c", C, 2)]
    assert [(n, p, k) for _, removed in report.removed for n, p, k in removed] == [("X", X, 1)]
    assert save["ObjectStates"][1:] == untouched                          # no rule, hand-picked, matches nothing
    assert any("no rule" in x for x in report.left) and any("hand-picked" in x for x in report.left)
    assert any("matches no repo image" in x for x in report.errors)

    again = deepcopy(save)
    tts._sync_decks(again, RULES, repo, Names(), tts._Report())
    assert again == save                                                  # complete now: nothing to do


def test_sync_decks_keeps_non_png_and_skips_bad_entries(save, repo):
    jpg = HEAL + "J.jpg"
    repo.tree[jpg] = "bj"
    deck = save["ObjectStates"][0]
    deck["ContainedObjects"].append(_card("000007", jpg, 700))
    rules = deepcopy(RULES)
    rules["decks"]["bbbbbb"] = {"rule": "oops"}                           # malformed: only its own deck is skipped
    before = deepcopy(save["ObjectStates"][1])
    report = tts._Report()
    tts._sync_decks(save, rules, repo, Names(), report)
    assert jpg in [tts._face_path(c) for c in deck["ContainedObjects"]]   # rules only cover PNGs: never removed
    assert [(n, p, k) for _, removed in report.removed for n, p, k in removed] == [("X", X, 1)]
    assert save["ObjectStates"][1] == before and any("bad entry" in x for x in report.errors)
    with pytest.raises(ValueError):
        tts._decks([])


def test_pin_links_reports_pinned_and_repinned(repo):
    """Links on main are 'Links pinned', links on an older sha 'Links re-pinned (changed files)' (UPD-3); the global
    script's live-data links stay on main."""
    tile = {"Name": "Custom_Tile", "CustomImage": {"ImageURL": f"{RAW}main/{tts._encode(B)}",
                                                   "ImageSecondaryURL": f"{RAW}0dd0001/{BACK}"}}
    lua = f'local PAGES = "{RAW}main/{tts._encode(B)}"'
    save = {"ObjectStates": [tile], "LuaScript": lua}
    report = tts._Report()
    tts._pin_links(save, repo, report)
    assert tile["CustomImage"] == {"ImageURL": f"{RAW}c0ffee1/Items/Heal/2%20Stars/B.png",
                                   "ImageSecondaryURL": f"{RAW}bac0001/{BACK}"}
    assert save["LuaScript"] == lua
    text = tts._render(report, [])
    assert f"## Links pinned (1)\n- `{B}`: main -> `c0ffee1` (1 link)" in text
    assert f"## Links re-pinned (changed files) (1)\n- `{BACK}`: `0dd0001` -> `bac0001` (1 link)" in text
    assert tts._commit_message(report) == "TTS save: 2 links pinned"


def test_update_writes_commit_subject(save, repo, tmp_path, monkeypatch):
    """A changed save gets <stem>.message.txt, _commit_message's line, for card-sync.yml's commit (UPD-2)."""
    names = Names()
    names.source, names.site = "test", {}
    monkeypatch.setattr(tts, "_Repo", lambda errors: repo)
    monkeypatch.setattr(tts, "_Names", lambda repo, errors, stats_path="", baked="": names)
    monkeypatch.setattr(tts, "_load_rules", lambda repo, errors: (RULES, "test"))
    path = tmp_path / "save.json"
    path.write_text(tts._dump(save), encoding="utf-8")
    text, report = tts._update(str(path))
    message = tmp_path / "save.message.txt"
    assert report.changed and message.read_text(encoding="utf-8") == tts._commit_message(report) + "\n"
    assert tts._commit_message(report) == "TTS save: 12 links pinned, 2 cards added, 1 card removed"
    assert (tmp_path / "save.report.md").read_text(encoding="utf-8") == text
    message.unlink()
    _, again = tts._update(str(path))
    assert not again.changed and not message.exists()                    # nothing changed: no subject


def test_fix_keys(repo):
    shown = {"FaceURL": f"{RAW}main/{tts._encode(A)}"}
    own = {"FaceURL": f"{RAW}main/{tts._encode(B)}"}
    stale = {"GUID": "e1", "Name": "Card", "Nickname": "A", "CardID": 500, "CustomDeck": {"9": own}}
    fine = {"GUID": "e2", "Name": "Card", "Nickname": "A", "CardID": 500, "CustomDeck": {"5": shown}}
    loose = {"GUID": "e3", "Name": "CardCustom", "Nickname": "B", "CardID": 700, "CustomDeck": {"3": own}}
    deck = {"GUID": "dk", "Name": "Deck", "CustomDeck": {"5": shown}, "ContainedObjects": [stale, fine]}
    other = {"GUID": "o1", "Name": "Custom_Model", "CardID": 100, "CustomDeck": {"9": own}}
    save = {"ObjectStates": [deck, loose, other]}
    report = tts._Report()
    tts._fix_keys(save, report)
    assert stale["CustomDeck"] == {"5": shown} and fine["CustomDeck"] == {"5": shown}   # the deck's entry wins
    assert loose["CustomDeck"] == {"7": own} and other["CustomDeck"] == {"9": own}
    assert report.stale == ["`e1` A: 9 -> 5; own face differed, the deck's kept", "`e3` B: 3 -> 7"]


# ========================
# Environment overrides
# ========================
def _paths(env: dict) -> list:
    code = "import global_config as g; print(g.LOCAL_DIR_LOC); print(g.HISTORY_CLONE)"
    return run([executable, "-c", code], cwd=REPO, env=env, capture_output=True, text=True, check=True).stdout.split("\n")[:2]


def test_env_overrides_for_the_action():
    """TTSCardMaker's card-sync.yml points the checkout and the history clone elsewhere through the environment."""
    env = {k: v for k, v in environ.items() if not k.startswith("AUTOCROISSANT_")}
    assert _paths(env) == ["~/Desktop/TTSCardMaker", "~/Documents/TTSCardMaker-history.git"]
    env.update(AUTOCROISSANT_LOCAL_DIR="/work/cards", AUTOCROISSANT_HISTORY_CLONE="/work/history.git")
    assert _paths(env) == ["/work/cards", "/work/history.git"]


# ========================
# Card Edits.json: read from site/
# ========================
def _checkout(tmp_path, **layouts):
    root = tmp_path / "checkout"
    for folder, name in layouts.items():
        (root / folder).mkdir(parents=True, exist_ok=True)
        (root / folder / "Card Edits.json").write_text(dumps({"cards": {"A": {"name": name}}}), encoding="utf-8")
    return str(root)


def test_names_read_card_edits_from_site(repo, tmp_path):
    assert tts.EDITS_PATH == "site/Card Edits.json"
    repo.checkout = _checkout(tmp_path, site="Alpha on the site")
    names = tts._Names(repo, [])                                      # no card data: Card Edits.json, file stems
    assert names.known(A) == "Alpha on the site" and names.of(B) == "B"
    repo.checkout = str(tmp_path / "empty")
    assert tts._Names(repo, []).known(A) is None


# ========================
# Empty decks, add_new_since, team fields
# ========================
def test_sync_decks_fills_an_empty_deck(save, repo):
    """An empty deck with a counted rule is filled from another deck's card, at its own Transform, keys after DeckIDs."""
    empty = {"GUID": "ffffff", "Name": "Deck", "Transform": {"posX": 9.0, "scaleX": 2.0}, "Nickname": "Heals",
             "DeckIDs": [], "LuaScript": "", "ContainedObjects": []}
    save["ObjectStates"][0]["ContainedObjects"][0]["Memo"] = "team note"
    save["ObjectStates"].append({"GUID": "bag001", "Name": "Bag", "ContainedObjects": [empty]})
    rules = {"decks": {"ffffff": {"rule": {"kind": "items", "folders": [HEAL + "*.png"], "count": 1}, "back": BACK}}}
    report = tts._Report()
    tts._sync_decks(save, rules, repo, Names(), report)
    cards = empty["ContainedObjects"]
    assert [tts._face_path(c) for c in cards] == [A, B, C]
    assert all(c["Transform"] == {"posX": 9.0, "scaleX": 2.0} for c in cards)
    assert all(c["Description"] == "" and c["LuaScript"] == "" and "Tags" not in c and "Memo" not in c for c in cards)
    assert empty["DeckIDs"] == [c["CardID"] for c in cards] == [700, 800, 900]
    assert list(empty)[list(empty).index("DeckIDs") + 1] == "CustomDeck" and sorted(empty["CustomDeck"]) == ["7", "8", "9"]
    assert all(c["CustomDeck"][str(c["CardID"] // 100)]["BackURL"] == f"{RAW}bac0001/{BACK}" for c in cards)
    assert report.added and not any("ffffff" in x for x in report.left)


def test_new_cards_reach_full_and_developer_decks(repo):
    """A new card joins the complete deck and, once, the hand-picked add_new_since deck; an old missing one only the
    complete deck; the hand-picked deck never loses cards."""
    full = _deck("aaaaaa", [_card("000001", A, 100)])
    dev = _deck("bbbbbb", [_card("000002", A, 200), _card("000003", X, 300)])
    save = {"ObjectStates": [full, dev]}
    repo.carried = lambda sha: {A, B} if sha == "base" else None      # B was in the save at base, C is new
    rules = {"decks": {
        "aaaaaa": {"rule": {"kind": "items", "folders": [HEAL + "*.png"], "count": 1}},
        "bbbbbb": {"rule": {"kind": "items", "folders": [HEAL + "*.png"], "count": 1, "partial": True,
                            "add_new_since": "base"}}}}
    report = tts._Report()
    tts._sync_decks(save, rules, repo, Names(), report)
    assert [tts._face_path(c) for c in full["ContainedObjects"]] == [A, B, C]
    assert [tts._face_path(c) for c in dev["ContainedObjects"]] == [A, X, C]
    assert dev["ContainedObjects"][2]["CardID"] == full["ContainedObjects"][2]["CardID"]   # one key per image
    assert [(p, k) for _, added in report.new for _, p, k in added] == [(C, 1)]
    assert "New cards added (hand-picked decks, add_new_since) (1)" in tts._render(report, [])
    again = deepcopy(save)
    tts._sync_decks(again, rules, repo, Names(), tts._Report())
    assert again == save
    repo.carried = lambda sha: None                                   # that save unreadable: deck left alone
    report = tts._Report()
    tts._sync_decks(deepcopy(save), rules, repo, Names(), report)
    assert any("can't be read" in x for x in report.errors)


def test_star_move_changes_developer_deck(repo):
    """A card moved to other stars leaves its add_new_since deck for the one covering it, object and fields kept."""
    three, four = "Items/Heal/3 Stars/", "Items/Heal/4 Stars/"
    moved = four + "M.png"
    repo.tree[moved] = repo.tree[three + "K.png"] = repo.tree[four + "L.png"] = "bm"
    repo.pngs = sorted(p for p in repo.tree if p.endswith(".png"))
    card = _card("000002", moved, 200, Transform={"posX": 1.0}, GMNotes="team")
    dev3 = _deck("aaaaaa", [_card("000001", three + "K.png", 100), card])
    dev4 = _deck("bbbbbb", [_card("000003", four + "L.png", 300, Transform={"posX": 4.0})])
    save = {"ObjectStates": [dev3, dev4]}
    repo.carried = lambda sha: set(repo.pngs)                         # nothing new
    rule = {"kind": "items", "count": 1, "partial": True, "add_new_since": "base"}
    rules = {"decks": {"aaaaaa": {"rule": {**rule, "folders": [three + "*.png"]}},
                       "bbbbbb": {"rule": {**rule, "folders": [four + "*.png"]}}}}
    report = tts._Report()
    tts._sync_decks(save, rules, repo, Names(), report)
    assert [c["GUID"] for c in dev3["ContainedObjects"]] == ["000001"] and dev3["DeckIDs"] == [100]
    assert sorted(dev3["CustomDeck"]) == ["1"] and sorted(dev4["CustomDeck"]) == ["2", "3"]
    assert dev4["ContainedObjects"][1] is card and dev4["DeckIDs"] == [300, 200]
    assert card["Transform"] == {"posX": 4.0} and card["GMNotes"] == "team" and card["Description"] == "damage"
    assert len(report.moved) == 1 and "1 card moved" in tts._commit_message(report)
    again = deepcopy(save)
    tts._sync_decks(again, rules, repo, Names(), tts._Report())
    assert again == save


def test_star_move_changes_the_versions_deck_at_its_copies(repo):
    """A hand-picked card without add_new_since moves within its version (`where`) at the target's copies: two become one,
    one becomes two (the added one's team fields empty); the other version's deck stays."""
    one, two = "Items/Heal/1 Stars/", "Items/Heal/2 Stars/"
    up, down = two + "Up.png", one + "Down.png"
    repo.tree.update({p: "b" + p for p in (one + "K.png", up, down)})
    repo.pngs = sorted(p for p in repo.tree if p.endswith(".png"))
    ups = [_card("000002", up, 200, GMNotes="team"), _card("000003", up, 200)]
    lone = _card("000005", down, 200)                                 # its key is Up's in the other deck
    simple1 = _deck("aaaaaa", [_card("000001", one + "K.png", 100), *ups])
    simple2 = _deck("bbbbbb", [_card("000004", A, 400), lone])
    base2 = _deck("cccccc", [_card("000006", A, 500)])
    save = {"ObjectStates": [simple1, simple2, base2]}
    before, rule = deepcopy(base2), {"kind": "items", "partial": True}
    rules = {"decks": {"aaaaaa": {"where": "Simple", "rule": {**rule, "count": 2, "folders": [one + "*.png"]}},
                       "bbbbbb": {"where": "Simple", "rule": {**rule, "count": 1, "folders": [two + "*.png"]}},
                       "cccccc": {"where": "Baseline", "rule": {**rule, "count": 1, "folders": [two + "*.png"]}}}}
    report = tts._Report()
    tts._sync_decks(save, rules, repo, Names(), report)
    assert [c["GUID"] for c in simple2["ContainedObjects"]] == ["000004", "000002"]
    assert simple2["ContainedObjects"][1] is ups[0] and ups[0]["GMNotes"] == "team" and ups[0]["Description"] == "damage"
    assert [tts._face_path(c) for c in simple1["ContainedObjects"]] == [one + "K.png", down, down]
    assert simple1["ContainedObjects"][1] is lone and lone["Description"] == "damage"
    added = simple1["ContainedObjects"][2]
    assert added["GUID"] not in ("000005", "000002") and added["Description"] == "" and "Tags" not in added
    for deck in (simple1, simple2):
        assert deck["DeckIDs"] == [c["CardID"] for c in deck["ContainedObjects"]]
        assert deck["CustomDeck"] == {k: v for c in deck["ContainedObjects"] for k, v in c["CustomDeck"].items()}
    assert base2 == before
    assert [line.split("`: ")[1] for line in report.moved] == ["`aaaaaa` aaaaaa x2 -> `bbbbbb` bbbbbb",
                                                               "`bbbbbb` bbbbbb -> `aaaaaa` aaaaaa x2"]
    again = deepcopy(save)
    tts._sync_decks(again, rules, repo, Names(), tts._Report())
    assert again == save


STAR_MOVE_LEAVES_HAND_PICKED_CARDS_CASES = ["other folder", "excluded", "rule matches nothing", "save unreadable",
                                            "no deck of its version"]


def test_star_move_leaves_hand_picked_cards(repo):
    """Only a card whose stars changed moves: one from another folder or excluded by the rule stays, and so does every
    card of a deck whose rule matches nothing or whose since save can't be read, or whose version has no such deck."""
    for case in STAR_MOVE_LEAVES_HAND_PICKED_CARDS_CASES:
        three, four, fire = "Items/Heal/3 Stars/", "Items/Heal/4 Stars/", "Items/Fire/4 Stars/"
        for p in (three + "K.png", four + "L.png", four + "M.png", fire + "F.png"):
            repo.tree[p] = "b" + p
        if case == "rule matches nothing":
            del repo.tree[three + "K.png"]
        repo.pngs = sorted(p for p in repo.tree if p.endswith(".png"))
        repo.carried = lambda sha: set(repo.pngs) if sha == "base" else None
        picked = fire + "F.png" if case == "other folder" else four + "M.png"
        rule = {"kind": "items", "count": 1, "partial": True, "add_new_since": "base"}
        rule3 = {**rule, "folders": [three + "*.png"]}
        if case == "excluded":
            rule3.update(folders=["Items/Heal/*/*.png"], exclude=[picked])
        if case == "save unreadable":
            rule3["add_new_since"] = "gone"
        if case == "no deck of its version":
            del rule3["add_new_since"]
        dev3 = _deck("aaaaaa", [_card("000001", three + "K.png", 100), _card("000002", picked, 200)])
        save = {"ObjectStates": [dev3, _deck("bbbbbb", [_card("000003", four + "L.png", 300)]),
                                 _deck("cccccc", [_card("000004", fire + "F.png", 400)])]}
        where = "Baseline" if case == "no deck of its version" else "Developer"
        rules = {"decks": {"aaaaaa": {"rule": rule3, "where": where},
                           "bbbbbb": {"rule": {**rule, "folders": [four + "*.png"]}, "where": "Developer"},
                           "cccccc": {"rule": {**rule, "folders": [fire + "*.png"]}, "where": "Developer"}}}
        report = tts._Report()
        tts._sync_decks(save, rules, repo, Names(), report)
        assert picked in [tts._face_path(c) for c in dev3["ContainedObjects"]] and report.moved == []


def test_carried_follows_renames(tmp_path, monkeypatch):
    """The save's cards at a commit, carried to today's paths through a rename (by blob)."""
    git = lambda *a: run(["git", "-C", str(tmp_path), *a], check=True, capture_output=True)
    git("init", "-q", "-b", tts.CARD_BRANCH)
    git("config", "user.email", "t@t"), git("config", "user.name", "t")
    (tmp_path / "TTS").mkdir()
    (tmp_path / "Old").mkdir()
    (tmp_path / "Old" / "Moved.png").write_bytes(b"moved")
    (tmp_path / "Old" / "Kept.png").write_bytes(b"kept")
    save = {"ObjectStates": [_deck("aaaaaa", [_card("000001", "Old/Moved.png", 100), _card("000002", "Old/Kept.png", 200)])]}
    (tmp_path / tts.TTS_SAVE_PATH).write_text(dumps(save), encoding="utf-8")
    git("add", "-A"), git("commit", "-q", "-m", "base")
    base = git("rev-parse", "HEAD").stdout.decode().strip()
    (tmp_path / "New").mkdir()
    git("mv", "Old/Moved.png", "New/Moved.png")
    (tmp_path / "New" / "Fresh.png").write_bytes(b"fresh")
    git("add", "-A"), git("commit", "-q", "-m", "move")
    monkeypatch.setattr(tts, "HISTORY_CLONE", str(tmp_path))
    monkeypatch.setattr(tts, "LOCAL_DIR_LOC", "/nonexistent")
    monkeypatch.setattr(tts, "refresh", lambda: True)
    repo = tts._Repo([])
    assert repo.carried(base) == {"Old/Moved.png", "New/Moved.png", "Old/Kept.png"}
    assert repo.carried("0" * 40) is None


def test_last_seen_newest_holder(tmp_path):
    """Gone paths -> the newest commit that had them, blob then: past a merge dropping a file main redrew (TREESAME to
    its other parent) and a file deleted twice; one at the head is the head's, one never there is left out."""
    git = lambda *a: run(["git", "-C", str(tmp_path), *a], check=True, capture_output=True).stdout.decode().strip()
    put = lambda name, data: ((tmp_path / name).write_bytes(data), git("add", name))
    blob = lambda data: run(["git", "hash-object", "--stdin"], input=data, capture_output=True).stdout.decode().strip()
    git("init", "-q", "-b", tts.CARD_BRANCH)
    git("config", "user.email", "t@t"), git("config", "user.name", "t")
    put("P.png", b"p1"), put("Q.png", b"q1"), put("K.png", b"k"), git("commit", "-q", "-m", "base")
    git("checkout", "-q", "-b", "side"), git("rm", "-q", "P.png"), git("commit", "-q", "-m", "side drops P")
    git("checkout", "-q", tts.CARD_BRANCH), put("P.png", b"p2"), git("commit", "-q", "-m", "P redrawn")
    redrawn = git("rev-parse", "HEAD")
    merge = git("commit-tree", "side^{tree}", "-p", "HEAD", "-p", "side", "-m", "merge")
    git("reset", "-q", "--hard", merge), git("rm", "-q", "Q.png"), git("commit", "-q", "-m", "Q gone")
    put("Q.png", b"q2"), git("commit", "-q", "-m", "Q back")
    back = git("rev-parse", "HEAD")
    git("rm", "-q", "Q.png"), git("commit", "-q", "-m", "Q gone again")
    repo = object.__new__(tts._Repo)
    repo.clone = str(tmp_path)
    assert repo.last_seen(["K.png", "Never.png", "P.png", "Q.png"]) == {
        "K.png": (git("rev-parse", "HEAD"), blob(b"k")), "P.png": (redrawn, blob(b"p2")), "Q.png": (back, blob(b"q2"))}


def test_update_leaves_team_fields(save, repo, tmp_path, monkeypatch):
    """An existing card's Description (role tags too), GMNotes, Memo, Tags and scripts stay, repo links in them too."""
    card = save["ObjectStates"][0]["ContainedObjects"][0]
    card.update(Description="Tank damage", GMNotes=f"see {RAW}main/{tts._encode(B)}", Memo="m", LuaScript="x()")
    kept = {k: deepcopy(card.get(k)) for k in tts.TEAM_FIELDS}
    names = Names()
    names.source, names.site = "test", {}
    monkeypatch.setattr(tts, "_Repo", lambda errors: repo)
    monkeypatch.setattr(tts, "_Names", lambda repo, errors, stats_path="", baked="": names)
    monkeypatch.setattr(tts, "_load_rules", lambda repo, errors: (RULES, "test"))
    path = tmp_path / "save.json"
    path.write_text(tts._dump(save), encoding="utf-8")
    text, report = tts._update(str(path))
    after = loads(path.read_text(encoding="utf-8"))["ObjectStates"][0]["ContainedObjects"][0]
    assert report.changed and {k: after.get(k) for k in tts.TEAM_FIELDS} == kept
    assert "role tags" not in text


# ========================
# --names: a card data build's stats.json
# ========================
def test_db_names_follow_build_site(tmp_path):
    """cards.json's rule from stats.json: the printed title (under an edited name), a duplicate PNG's display name,
    an unparsed PSD's file stem; a PNG beside no data and no PSD keeps its stem too."""
    import commands.card_db as cdb
    import commands.card_models as cm
    stats = {
        "Mini Doomer": cm.CardInfo(name="Mini Doomer", card_type="minion", path="Auxiliary/Minions/Mini_Doomer.psd",
                                   display_name="Mini Doomer!", parsed_values={"name": "Mini Doomer?"}, parser_version=2),
        "A Snack": cm.CardInfo(name="A Snack", card_type="item", path="Items/Food/A_Snack.psd", display_name="A Snack"),
        "A Snack2": cm.CardInfo(name="A Snack2", card_type="item", path="Items/Food/A_Snack.psd", display_name="Breakfast",
                                duplicate_of="A Snack"),
        "Elsewhere": cm.CardInfo(name="Elsewhere", card_type="item", path="Items/Old/Elsewhere.psd"),
    }
    (tmp_path / "stats.json").write_text(cdb.stats_text(stats), encoding="utf-8")
    tree = {p: "0" * 40 for p in ("Auxiliary/Minions/Mini_Doomer.psd", "Auxiliary/Minions/Mini_Doomer.png",
                                  "Items/Food/A_Snack.psd", "Items/Food/A_Snack.png", "Items/Food/A_Snack2.png",
                                  "Items/New/New_Card.psd", "Items/New/New_Card.png", "Items/Loose/Loose_One.png",
                                  "Items/Moved/Elsewhere.png", "MDW/cardback.png")}
    assert tts.db_names(str(tmp_path / "stats.json"), tree) == {
        "Auxiliary/Minions/Mini_Doomer.png": "Mini Doomer?",
        "Items/Food/A_Snack.png": "A Snack", "Items/Food/A_Snack2.png": "Breakfast", "Items/New/New_Card.png": "New Card",
        "Items/Loose/Loose_One.png": "Loose One", "Items/Moved/Elsewhere.png": "Elsewhere"}



def test_db_names_variant_pictures(tmp_path):
    """Each variant picture names its own PNG (NameN.png, build_site's png_for), marked a duplicate or not (data from
    before 10-25); picture 1 keeps its title."""
    import commands.card_db as cdb
    import commands.card_models as cm
    psd = "Items/Heal/2 Stars/A_Snack.psd"

    def pic(name, n, title, dup=None):
        return cm.CardInfo(name=name, card_type="item", path=psd, display_name=title, variant=n,
                           variant_of=None if n == 1 else "A Snack", duplicate_of=dup)
    stats = {"A Snack": pic("A Snack", 1, "A snack"), "A Snack2": pic("A Snack2", 2, "Breakfast"),
             "A Snack3": pic("A Snack3", 3, "Supper", "A Snack")}
    (tmp_path / "stats.json").write_text(cdb.stats_text(stats), encoding="utf-8")
    pngs = [psd[:-4] + n + ".png" for n in ("", "2", "3")]
    tree = {p: "0" * 40 for p in [psd, *pngs]}
    assert tts.db_names(str(tmp_path / "stats.json"), tree) == dict(zip(pngs, ("A snack", "Breakfast", "Supper")))


def test_names_changed_by_newer_data(tmp_path):
    """card-sync.yml's watcher (Grapes 11-19): a newer stats.json moving a Nickname counts, one under a Card Edits.json
    name doesn't; an unread file raises."""
    import commands.card_db as cdb
    import commands.card_models as cm
    co, grapes, snack = tmp_path / "co", "Items/Heal/2 Stars/Grapes", "Items/Food/A_Snack"
    co.mkdir()
    git(co, "init", "-q")
    for rel in (grapes + ".psd", grapes + ".png", snack + ".psd", snack + ".png"):
        put(co, rel, b"x")
    put(co, "site/Card Edits.json", dumps({"cards": {"A Snack": {"name": "Snack on the site"}}}).encode())
    commit(co, "t", 1)

    def stats(name, grape, snacked):
        path = tmp_path / name
        path.write_text(cdb.stats_text({
            "Grapes": cm.CardInfo(name="Grapes", card_type="item", path=grapes + ".psd", display_name=grape),
            "A Snack": cm.CardInfo(name="A Snack", card_type="item", path=snack + ".psd", display_name=snacked)}),
            encoding="utf-8")
        return str(path)
    old, new = stats("old.json", "GRAPES Grapes", "A Snack"), stats("new.json", None, "A Snack!")
    assert tts.names_changed(old, new, str(co)) == [grapes + ".png"]
    assert tts.names_changed(old, old, str(co)) == []
    with pytest.raises(ValueError):
        tts.names_changed(old, str(tmp_path / "gone.json"), str(co))


def test_names_the_bake_took_win_over_the_data(tmp_path):
    """card-sync.yml's --baked (11-07: 14 baked titles old in the save for 5 h): a name the Bake took out of Card
    Edits.json since main names its card over the data's old title; none taken or an unread commit: as before."""
    import commands.card_db as cdb
    import commands.card_models as cm
    co, cab, snack = tmp_path / "co", "Items/Heal/2 Stars/Cabbage", "Items/Food/A_Snack"
    co.mkdir()
    git(co, "init", "-q")
    for rel in (cab + ".psd", cab + ".png", snack + ".psd", snack + ".png"):
        put(co, rel, b"x")
    site = {"A Snack": {"name": "Snack on the site"}}
    put(co, "site/Card Edits.json", dumps({"cards": {**site, "Cabbage": {"name": "Cabbage", "hp": 3}}}).encode())
    main = commit(co, "t", 1)
    put(co, "site/Card Edits.json", dumps({"cards": site}).encode())
    commit(co, "t", 2)                                  # B: the Bake took Cabbage's name and HP
    stats = tmp_path / "stats.json"
    stats.write_text(cdb.stats_text({
        "Cabbage": cm.CardInfo(name="Cabbage", card_type="item", path=cab + ".psd", display_name="CABBAGE"),
        "A Snack": cm.CardInfo(name="A Snack", card_type="item", path=snack + ".psd")}), encoding="utf-8")
    tree = tts._ls_tree(str(co), "HEAD")
    repo = SimpleNamespace(checkout=str(co), tree=tree, by_lower={p.lower(): p for p in tree})

    def names(baked):
        errors = []
        got = tts._Names(repo, errors, str(stats), baked)
        return got.of(cab + ".png"), got.of(snack + ".png"), errors
    assert names("") == ("CABBAGE", "Snack on the site", [])
    assert names(main) == ("Cabbage", "Snack on the site", [])
    assert names("HEAD") == names("0" * 40) == names("")


def test_pin_links_follow_a_moved_and_redrawn_card(repo, monkeypatch):
    """PARTS_EDITOR.md §4.12 (§11 case 8): a stars edit moves a card into another "N Stars" folder and redraws its stars
    (a new blob): its links follow the one file of that card key under the same top folder."""
    moved = B.replace("2 Stars", "1 Stars")
    monkeypatch.setattr(repo, "last_seen", lambda paths: {}, raising=False)
    monkeypatch.setattr(repo, "blobs_at", lambda sha, paths: {p: None for p in paths}, raising=False)
    tile = {"Name": "Custom_Tile", "CustomImage": {"ImageURL": f"{RAW}main/{tts._encode(moved)}"}}
    report = tts._Report()
    tts._pin_links({"ObjectStates": [tile]}, repo, report)
    assert tile["CustomImage"]["ImageURL"] == f"{RAW}c0ffee1/{tts._encode(B)}" and report.renamed == {moved: (B, 1)}


def test_global_script_is_its_file(tmp_path):
    """The save's global script is TTS/Global.lua byte for byte (owner 10-30: never edited in the save; the UI left
    alone), its live links on main too, whatever the save held (12-28: TTS 2.0 asks each host again about a changed
    script); a second run changes nothing; no file leaves the script."""
    text = f'-- “new”\nlocal PAGES_URL = "{tts.RAW}main/TTS/Rulebook/pages.json"\n'
    put(tmp_path, "TTS/Global.lua", text.encode())
    save = {"LuaScript": '-- old\nlocal resizeTargets = {\n    ["Big"] = true,\n}\n', "XmlUI": ""}
    repo = SimpleNamespace(checkout=str(tmp_path))
    for changes in (1, 0):
        report = tts._Report()
        tts._global_script(save, repo, report)
        assert save == {"LuaScript": text, "XmlUI": ""} and len(report.script) == changes
    tts._global_script(save, SimpleNamespace(checkout=str(tmp_path / "none")), tts._Report())
    assert save["LuaScript"] == text


# ========================
# TTS checks (TTSCardMaker TTS/checks)
# ========================
def test_tts_checks_take_ac_main_unless_told(tmp_path, monkeypatch):
    """updater_idempotent's code (checks_env.copy_bot): AUTOCROISSANT unset = AC main as committed, fetched each run (not
    a checkout's working tree); set = that tree."""
    path = SITE_SRC / "TTS" / "checks" / "checks_env.py"
    spec = importlib.util.spec_from_file_location("checks_env", path)
    env = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(env)
    ac = tmp_path / "ac"
    run(["git", "init", "-q", "-b", "main", str(ac)], check=True)
    for rel in ("global_config.py", "commands/tts_save.py", "commands/x.py"):
        put(ac, rel, b"main")
    commit(ac, "a", 1)
    monkeypatch.setattr(env, "BOT_REPO_URL", ac.as_uri())
    monkeypatch.setattr(env, "HISTORY", str(tmp_path / "cache" / "history.git"))
    monkeypatch.setattr(env, "BOT", "")
    got = lambda d, rel: (tmp_path / d / rel).read_bytes()     # noqa: E731
    assert env.copy_bot(str(tmp_path / "a")).startswith("AutoCroissant main ")
    assert [got("a", r) for r in ("global_config.py", "commands/tts_save.py", "commands/x.py")] == [b"main"] * 3
    put(ac, "commands/x.py", b"main 2")
    commit(ac, "a", 2)
    put(ac, "commands/tts_save.py", b"tree")                      # uncommitted
    env.copy_bot(str(tmp_path / "b"))
    assert got("b", "commands/x.py") == b"main 2" and got("b", "commands/tts_save.py") == b"main"
    monkeypatch.setattr(env, "BOT", str(ac))
    assert env.copy_bot(str(tmp_path / "c")) == str(ac) and got("c", "commands/tts_save.py") == b"tree"


def test_tts_checks_run_a_part_again_on_bash_eintr(tmp_path, monkeypatch):
    """run_all: a card_sync_steps part that failed printing macOS bash 3.2's EINTR runs once more, both outputs kept;
    another failure, or another check with it, does not."""
    path = SITE_SRC / "TTS" / "checks" / "run_all.py"
    monkeypatch.syspath_prepend(str(path.parent))                # run_all's own insert goes with it
    spec = importlib.util.spec_from_file_location("run_all", path)
    ra = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ra)
    eintr = "FAIL data gate\nbash: line 55: echo: write error: Interrupted system call\n"
    results = []

    def fake(cmd, **kw):
        code, out = results.pop(0)
        return SimpleNamespace(returncode=code, stdout=out, stderr="")
    monkeypatch.setattr(ra, "subprocess", SimpleNamespace(run=fake, TimeoutExpired=TimeoutError))
    monkeypatch.setattr(ra, "OUT", str(tmp_path))
    part = ("card_sync_steps.py", "plans", "gate")
    results[:] = [(1, eintr), (0, "all passed\n")]
    code, text, _, note = ra.run(part, "save.json")
    assert (code, note, results) == (0, ", run again: bash EINTR", [])
    assert (tmp_path / "card_sync_steps_plans.txt").read_text() == text and eintr in text and text.endswith("all passed\n")
    for check, first in ((part, "FAIL data gate: go=false\n"), (("lua_mock.py",), eintr)):
        results[:] = [(1, first), (0, "")]
        code, _, _, note = ra.run(check, "save.json")
        assert (code, note, len(results)) == (1, "", 1)
