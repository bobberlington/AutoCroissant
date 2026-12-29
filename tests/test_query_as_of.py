"""/query as_of:<date>: the card at the end of that day in TIMEZONE, from fake histories (old_stats, then the current card;
archived cards from their tag)."""
from collections import defaultdict
from datetime import date, datetime
from types import SimpleNamespace

import pytest

import commands.card_models as cm
import commands.query_card as qc
import commands.utils as utils
from global_config import SITE_URL, TIMEZONE

BETHANY = "Creatures/Isaac/4 Stars/Tainted_Bethany"
ZOEY = "Creatures/Other/5 Stars/ZOEY!!!!!"


def _at(*when) -> float:
    return datetime(*when, tzinfo=TIMEZONE).timestamp()


def _card(name, path, when, ability, blob=None, hp=7, **kw):
    return cm.CardInfo(name=name, card_type="creature", path=f"{path}.psd", timestamp=when, ability=ability, stars=4,
                       stats=cm.CardStats(hp, 4, 5, 5), blob_sha=blob, **kw)


def _bethany():
    """Tainted Bethany's shape on 2026-10-22: 4 old versions (the last two in the same second), then the current card."""
    old = [_card("Tainted Bethany", BETHANY, _at(2026, 1, 30, 16, 5, 18), "First text.", hp=6),
           _card("Tainted Bethany", BETHANY, _at(2026, 2, 7, 20, 0, 34), "Second text."),
           _card("Tainted Bethany", BETHANY, _at(2026, 10, 19, 16, 57, 41), "Third text."),
           _card("Tainted Bethany", BETHANY, _at(2026, 10, 19, 16, 57, 41), "Fourth text.", blob="c" * 40)]
    return old, _card("Tainted Bethany", BETHANY, _at(2026, 10, 21, 22, 39, 53), "Current text.", blob="d" * 40)


def _zoey(**tag):
    old = [_card("ZOEY!!!!!", ZOEY, _at(2026, 1, 30, 22, 40, 50), "Zoey before."),
           _card("ZOEY!!!!!", ZOEY, _at(2026, 2, 7, 20, 11, 26), "Zoey last.")]
    if tag:
        old[1].archived = {"at": _at(2026, 6, 18, 10, 0), "path": f"{ZOEY}.psd", "blob": None, "commit": None, **tag}
    return old


@pytest.fixture
def db(monkeypatch):
    """Bethany listed with history, ZOEY!!!!! archived (PNG gone), a duplicate of Bethany and a type icon PNG."""
    old, current = _bethany()
    repo = qc.card_repo
    monkeypatch.setattr(repo, "git_files", {"tainted_bethany.png": f"{BETHANY}.png", "bethany_copy.png": "Extra/Bethany_Copy.png",
                                            "fire.png": "Types/Fire.png"})
    monkeypatch.setattr(repo, "site_ids", {"tainted_bethany.png": ("tainted-bethany", "")})
    monkeypatch.setattr(repo, "ambiguous_names", {})
    monkeypatch.setattr(repo, "match_ratio", 0.6)
    monkeypatch.setattr(repo, "get_card_url", lambda name: f"https://img/{name}")
    copy = _card("Bethany Copy", BETHANY, current.timestamp, "Current text.", blob="d" * 40,    # its original's PSD
                 duplicate_of="Tainted Bethany")
    monkeypatch.setattr(cm.stats_db, "stats", {"Tainted Bethany": current, "Bethany Copy": copy})
    monkeypatch.setattr(cm.stats_db, "old_stats", defaultdict(list, {"Tainted Bethany": old,
                                                                     "ZOEY!!!!!": _zoey(commit="35adb383" + "0" * 32)}))


def _ask(query, as_of):
    utils.dispatch_queue.clear()
    qc.query_name(SimpleNamespace(), query, as_of)
    return [kw for _, kw in utils.dispatch_queue]


def _texts(query, as_of):
    """Each message's text, or its embed's picture."""
    return [kw["embed"].image.url if kw.get("embed") else kw["content"] for kw in _ask(query, as_of)]


HEAD = f"(end of day, {TIMEZONE.key}): "


# ========================
# Dates
# ========================
def test_a_date_is_the_end_of_that_day_in_the_timezone():
    day, end, why = qc.parse_as_of(" 2026-02-01 ", date(2026, 10, 22))
    assert (day, why) == (date(2026, 2, 1), "") and end == _at(2026, 2, 2)
    assert qc.parse_as_of("2026-3-8", date(2026, 10, 22))[1] == _at(2026, 3, 9)        # spring forward: a 23-hour day
    assert qc.parse_as_of("2026-10-22", date(2026, 10, 22))[2] == ""                   # today is allowed


INVALID_DATES_ARE_ANSWERED_PLAINLY_CASES = ["2026-02-30", "2026-13-01", "02/01/2026", "yesterday", "2026-02-01T10:00", "0000-01-01"]


def test_invalid_dates_are_answered_plainly():
    for text in INVALID_DATES_ARE_ANSWERED_PLAINLY_CASES:
        day, end, why = qc.parse_as_of(text, date(2026, 10, 22))
        assert day is None and why == "That isn't a date: use YYYY-MM-DD, e.g. 2026-02-01."


def test_the_latest_version_not_after_the_date():
    cards = [SimpleNamespace(timestamp=t) for t in (10.0, 20.0, 20.0, 30.0)]
    assert [qc.version_at(cards, end) for end in (5.0, 10.0, 10.5, 20.5, 31.0)] == [None, None, 0, 2, 3]


# ========================
# Replies
# ========================
def test_an_old_version_shows_its_data_and_dates(db):
    sent = _ask("Tainted Bethany", "2026-02-01")
    assert len(sent) == 1
    text = sent[0]["content"]
    assert text.startswith(f"**Tainted Bethany** as of 2026-02-01 {HEAD}version 1 of 5, from 2026-01-30 (date approximate) "
                           "until 2026-02-07.\n" + qc.AS_OF_EDITS_NOTE + "\n```")
    assert "ability: First text." in text and "hp: 6" in text and "Current text." not in text and "https://img/" not in text
    assert sent[0]["links"] == [("Card page", f"{SITE_URL}/c/tainted-bethany/")]


def test_an_old_version_says_what_its_reading_could_not_know(db):
    """card_history.unknown's fields say unknown (types read before parser 2, an ability its parse found no layer for,
    stats it read none of); a later reading's types show."""
    old = cm.stats_db.old_stats["Tainted Bethany"]
    old[0].types, old[0].ability, old[0].problems = ["fire"], None, ["NO ABILITY LAYER", "NO STATS FOUND: no bars read"]
    old[1].types, old[1].parser_version = ["dark"], 2
    first = _texts("Tainted Bethany", "2026-02-01")[0]
    assert "types: unknown (read before parser 2, 2026-10-21)" in first and "fire" not in first
    assert "ability: unknown (no ability layer)" in first
    assert "stats: unknown (no stats found)" in first and "hp: " not in first
    assert "\ntypes: dark\n" in _texts("Tainted Bethany", "2026-02-07")[0]


def test_the_current_card_posts_its_image(db):
    assert _texts("Tainted Bethany", "2026-10-21") == [
        f"**Tainted Bethany** as of 2026-10-21 {HEAD}the current card (version 5 of 5), from 2026-10-21.\n{qc.AS_OF_EDITS_NOTE}",
        "https://img/tainted_bethany.png"]


def test_the_current_card_from_its_carried_start(db):
    """Its last old version had the same data (dropped): the current card answers from that version's date."""
    current = cm.stats_db.stats["Tainted Bethany"]
    current.version = {"from": _at(2026, 10, 19, 16, 57, 41), "from_commit": None, "cause": "legacy", "legacy": False}
    cm.stats_db.old_stats["Tainted Bethany"].pop()
    assert _texts("Tainted Bethany", "2026-10-20")[0].startswith(
        f"**Tainted Bethany** as of 2026-10-20 {HEAD}the current card (version 4 of 4), from 2026-10-19.")
    assert "version 2 of 4, from 2026-02-07 (date approximate) until 2026-10-19." in _texts("Tainted Bethany", "2026-02-07")[0]


def test_archived_after_its_archive(db):
    """Found by name though its PNG is gone; the reply says when and in which commit the PSD was deleted."""
    sent = _ask("ZOEY!!!!!", "2026-07-01")
    assert len(sent) == 1 and sent[0]["links"] is None
    text = sent[0]["content"]
    assert text.startswith(f"**ZOEY!!!!!** as of 2026-07-01 {HEAD}archived on 2026-06-18 (PSD deleted in 35adb38). "
                           "Its last version (version 2 of 2), from 2026-02-07 (date approximate):\n")
    assert "ability: Zoey last." in text


def test_a_duplicate_shows_its_originals_history(db):
    text = _texts("Bethany Copy", "2026-02-10")[0]
    assert text.startswith(f"**Bethany Copy** (same card as Tainted Bethany) as of 2026-02-10 {HEAD}version 2 of 5, ")
    assert "ability: Second text." in text


def test_heads_name_the_printed_titles_as_query(db):
    """The card and its original by their printed titles (Red Bloon, not PoD01Red Bloon), as /query's embed."""
    cm.stats_db.stats["Tainted Bethany"].display_name = "TAINTED BETHANY"
    cm.stats_db.stats["Bethany Copy"].display_name = "Bethany's Copy"
    assert _texts("Tainted Bethany", "2026-02-01")[0].startswith(f"**TAINTED BETHANY** as of 2026-02-01 {HEAD}version 1 ")
    assert _texts("Bethany Copy", "2026-02-10")[0].startswith(
        f"**Bethany's Copy** (same card as TAINTED BETHANY) as of 2026-02-10 {HEAD}version 2 of 5, ")


def test_a_variant_picture_goes_back_through_its_picture_1(db, tmp_path, monkeypatch):
    """Picture 2 of Bethany's PSD with no history of its own: older dates answer from picture 1's (owner 10-25), with its
    own PNG of that day (Stubborn Queen's button opened Stubborn King)."""
    current = cm.stats_db.stats["Tainted Bethany"]
    cm.stats_db.stats["Bethany Two"] = _card("Bethany Two", BETHANY, current.timestamp, "Current text.", blob="d" * 40,
                                             variant=2, variant_of="Tainted Bethany", duplicate_of="Tainted Bethany")
    qc.card_repo.git_files["bethany_two.png"] = "Creatures/Isaac/4 Stars/Bethany_Two.png"
    text = _texts("Bethany Two", "2026-02-10")[0]
    assert text.startswith(f"**Bethany Two** (same card as Tainted Bethany) as of 2026-02-10 {HEAD}version 2 of 5, ")
    assert "ability: Second text." in text
    assert _texts("Bethany Two", "2026-10-21")[0].startswith(
        f"**Bethany Two** as of 2026-10-21 {HEAD}the current card (version 5 of 5)")
    _clone(tmp_path, monkeypatch, [(_at(2026, 2, 1), {f"{BETHANY}.png": b"1",
                                                      "Creatures/Isaac/4 Stars/Bethany_Two.png": b"2"})])
    assert _texts("Bethany Two", "2026-02-10")[0].endswith("/Bethany_Two.png")


def test_a_renamed_card_goes_back_through_its_old_names(db):
    """Versions under names renamed into the card (a case-only rename, a chain of two), by start, as the website."""
    def renamed(name, path, when, to):
        old = _card(name, path, _at(*when), f"{name} text.")
        old.archived = {"at": _at(2026, 11, 11), "path": f"{path}.psd", "blob": None, "commit": "b" * 40, "renamed_to": to}
        return [old]
    omori, panda = "Creatures/Omori/5 Stars/Omori", "Creatures/Pandas/3 Stars/PANDA_Mk_A"
    cm.stats_db.stats.update({"Omori": _card("Omori", omori, _at(2026, 11, 11, 12), "Now."),
                              "PANDA Mk A": _card("PANDA Mk A", panda, _at(2026, 11, 11, 12), "Now.")})
    cm.stats_db.old_stats.update({"omori": renamed("omori", omori.lower(), (2025, 4, 3), "Omori"),
                                  "P.A.N.D.A. Mk A": renamed("P.A.N.D.A. Mk A", "x/B", (2025, 9, 2), "PANDA Mk A"),
                                  "P.A.N.D.A Mk A": renamed("P.A.N.D.A Mk A", "x/A", (2025, 3, 22), "P.A.N.D.A. Mk A")})
    qc.card_repo.git_files.update({"omori.png": f"{omori}.png", "panda_mk_a.png": f"{panda}.png"})
    for query in ("Omori", "omori"):
        assert "Omori** as of 2025-06-01 " + HEAD + "version 1 of 2, from 2025-04-03" in _texts(query, "2025-06-01")[0]
    assert "omori text." in _texts("Omori", "2025-06-01")[0]
    assert "P.A.N.D.A Mk A text." in _texts("PANDA Mk A", "2025-06-01")[0]
    assert f"{HEAD}version 2 of 3, from 2025-09-02" in _texts("PANDA Mk A", "2025-10-01")[0]


def test_no_as_of_is_the_plain_query(db):
    assert _texts("Tainted Bethany", None) == ["https://img/tainted_bethany.png"]
    assert _texts("Tainted Bethany", "  ") == ["https://img/tainted_bethany.png"]


# ========================
# Help and describe strings
# ========================
def test_a_png_named_in_another_case_finds_its_card(db, monkeypatch):
    """omori.psd's card is "omori", its PNG Omori.png: /query and as_of find the card (they said no stored data)."""
    monkeypatch.setitem(qc.card_repo.git_files, "omori.png", "Creatures/Omori/5 Stars/Omori.png")
    omori = _card("omori", "Creatures/Omori/5 Stars/omori", _at(2026, 10, 21, 22, 57, 50), "Death counter.")
    monkeypatch.setitem(cm.stats_db.stats, "omori", omori)
    assert qc._stats_card("omori.png") is omori and qc.history_match("omori") == ("omori.png", "omori")
    assert "**omori** as of 2026-10-22 " in _texts("omori", "2026-10-22")[0]   # once: no stored card data


def test_a_renamed_name_finds_its_card_of_today(db, monkeypatch):
    """ZOEY!!!!! renamed to Z!!!!!: as_of for ZOEY!!!!! is Z!!!!!'s, as /query, with or without an alias zoey!!!!! ->
    Z!!!!!'s PNG; before the rename it is ZOEY's version, among Z!!!!!'s."""
    cm.stats_db.old_stats["ZOEY!!!!!"][1].archived["renamed_to"] = "Z!!!!!"
    z = "Creatures/Other/5 Stars/Z!!!!!"
    monkeypatch.setitem(cm.stats_db.stats, "Z!!!!!", _card("Z!!!!!", z, _at(2026, 6, 18, 12), "Z now."))
    monkeypatch.setitem(qc.card_repo.git_files, "z!!!!!.png", f"{z}.png")
    assert qc.history_match("ZOEY!!!!!") == ("z!!!!!.png", "Z!!!!!")
    monkeypatch.setitem(qc.card_repo.git_files, "zoey!!!!!.png", f"{z}.png")
    assert qc.history_match("ZOEY!!!!!") == ("zoey!!!!!.png", "Z!!!!!")
    text = _texts("ZOEY!!!!!", "2026-03-01")[0]
    assert text.startswith(f"**Z!!!!!** as of 2026-03-01 {HEAD}version 2 of 3, from 2026-02-07 (date approximate) "
                           "until 2026-06-18.") and "ability: Zoey last." in text


def test_a_printed_title_it_was_renamed_from_is_the_current_card(db, monkeypatch):
    """PANDA Mk A prints P.A.N.D.A. Mk A, its name before the rename: after it that title is the current card (it said
    archived, its last version, 11-19)."""
    panda = "Creatures/Pandas/3 Stars/PANDA_Mk_A"
    old = _card("P.A.N.D.A. Mk A", panda, _at(2025, 9, 2), "Old text.")
    old.archived = {"at": _at(2026, 11, 11), "path": f"{panda}.psd", "blob": None, "commit": "b" * 40,
                    "renamed_to": "PANDA Mk A"}
    monkeypatch.setitem(cm.stats_db.old_stats, "P.A.N.D.A. Mk A", [old])
    monkeypatch.setitem(cm.stats_db.stats, "PANDA Mk A", _card("PANDA Mk A", panda, _at(2026, 11, 11, 12), "Now.",
                                                               blob="e" * 40, display_name="P.A.N.D.A. Mk A"))
    qc.card_repo.git_files.update({"panda_mk_a.png": f"{panda}.png", "p.a.n.d.a._mk_a.png": f"{panda}.png"})
    assert _texts("P.A.N.D.A. Mk A", "2026-11-18")[0].startswith(
        f"**P.A.N.D.A. Mk A** as of 2026-11-18 {HEAD}the current card (version 2 of 2), from 2026-11-11.")


# ========================
# The image of that day
# ========================
def _png_clone(tmp_path, monkeypatch, path, times):
    """A bare clone of a card repo whose PNG at path changed at each of times; the bot's history clone."""
    return _clone(tmp_path, monkeypatch, [(at, {path: b"png %d" % i}) for i, at in enumerate(times)])


def _clone(tmp_path, monkeypatch, steps):
    """A bare clone of a card repo, a commit per (time, {path: bytes, or None: deleted}); the bot's history clone."""
    import os
    import subprocess
    import commands.repo_history as rh
    repo, shas = tmp_path / "cards", []
    repo.mkdir()

    def git(*args, at=None):
        stamp = {} if at is None else {"GIT_AUTHOR_DATE": f"@{int(at)} +0000", "GIT_COMMITTER_DATE": f"@{int(at)} +0000"}
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True,
                              env={**os.environ, "GIT_AUTHOR_NAME": "a", "GIT_AUTHOR_EMAIL": "a@x",
                                   "GIT_COMMITTER_NAME": "a", "GIT_COMMITTER_EMAIL": "a@x", **stamp}).stdout
    git("init", "-q", "-b", "main")
    for at, files in steps:
        for path, data in files.items():
            if data is None:
                (repo / path).unlink()
            else:
                (repo / path).parent.mkdir(parents=True, exist_ok=True)
                (repo / path).write_bytes(data)
        git("add", "-A")
        git("commit", "-q", "-m", "png", at=at)
        shas.append(git("rev-parse", "HEAD").strip())
    subprocess.run(["git", "clone", "-q", "--bare", str(repo), str(tmp_path / "history.git")], check=True,
                   capture_output=True)
    monkeypatch.setattr(rh, "HISTORY_CLONE", str(tmp_path / "history.git"))
    return shas


def test_the_image_of_that_day(db, tmp_path, monkeypatch):
    """Hiveblood: the current card's start carried back to 2026-02 while its PNG was re-rendered 2026-10-22. as_of a
    day in between posts the PNG of that day (pinned to its commit), after the re-render today's; an old version posts
    and links its own image of that day. Without the history clone a carried day says today's image is shown."""
    current = cm.stats_db.stats["Tainted Bethany"]
    current.version = {"from": _at(2026, 2, 7, 21, 0), "from_commit": None, "cause": "legacy", "legacy": False}
    cm.stats_db.old_stats["Tainted Bethany"][1:] = []
    assert _ask("Tainted Bethany", "2026-06-01")[0]["content"].endswith("Image: today's (that day's is not known).")
    first, second = _png_clone(tmp_path, monkeypatch, f"{BETHANY}.png", [_at(2026, 1, 30, 17), _at(2026, 10, 22, 7)])
    sent = _ask("Tainted Bethany", "2026-06-01")
    assert sent[0]["content"].endswith("the current card (version 2 of 2), from 2026-02-07.\n"
                                       f"{qc.AS_OF_EDITS_NOTE}\nImage: as of 2026-01-30 (it has changed since).")
    png = BETHANY.replace(" ", "%20") + ".png"
    assert sent[1]["embed"].image.url == f"https://raw.githubusercontent.com/{qc.card_repo.repository}/{first}/{png}"
    assert _texts("Tainted Bethany", "2026-10-22")[1:] == ["https://img/tainted_bethany.png"]
    assert "Image:" not in _ask("Tainted Bethany", "2026-10-22")[0]["content"]
    old = _ask("Tainted Bethany", "2026-02-01")[0]
    assert old["links"][1] == ("Image (2026-01-30)", f"https://raw.githubusercontent.com/{qc.card_repo.repository}/"
                                                     f"{first}/{png}")
    assert (old["embed"].title, old["embed"].image.url) == ("Tainted Bethany", old["links"][1][1])
    import commands.repo_history as rh
    import subprocess
    work = tmp_path / "cards"                                              # deleted later: never the deleting commit
    subprocess.run(["git", "-C", str(work), "rm", "-q", f"{BETHANY}.png"], check=True)
    subprocess.run(["git", "-C", str(work), "-c", "user.name=a", "-c", "user.email=a@x", "commit", "-q", "-m", "gone"],
                   check=True, env={**__import__("os").environ, "GIT_COMMITTER_DATE": f"@{int(_at(2026, 10, 22, 8))} +0000"})
    subprocess.run(["git", "-C", str(tmp_path / "history.git"), "fetch", "-q", str(work), "+main:main"], check=True)
    assert rh.commit_before(qc.card_repo.repository, f"{BETHANY}.png", _at(2026, 10, 23))[0] == second


def test_the_image_of_that_day_under_its_old_name(db, tmp_path, monkeypatch):
    """White Defender (11-13): its files renamed inside its current version; the picture of that day is the old path's."""
    from urllib.parse import quote
    current = cm.stats_db.stats["Tainted Bethany"]
    current.version = {"from": _at(2026, 2, 7, 21, 0), "from_commit": None, "cause": "legacy", "legacy": False}
    old, now = f"{BETHANY}.png".replace("d_B", "d B"), f"{BETHANY}.png"
    shas = _clone(tmp_path, monkeypatch, [(_at(2026, 1, 30), {old: b"1"}), (_at(2026, 10, 1), {old: b"2"}),
                                          (_at(2026, 10, 10), {old: None, now: b"2"})])
    sent = _ask("Tainted Bethany", "2026-06-01")
    assert sent[0]["content"].endswith("Image: as of 2026-01-30 (it has changed since).")
    assert sent[1]["embed"].image.url == f"https://raw.githubusercontent.com/{qc.card_repo.repository}/{shas[0]}/{quote(old)}"
    monkeypatch.setitem(qc.card_repo.blobs, now, "d8263ee9860594d2806b0dfd1bfd17528b0ba2a4")   # git's blob of b"2"
    assert "Image:" not in _ask("Tainted Bethany", "2026-10-05")[0]["content"]   # only renamed since


def test_a_day_before_its_versions_posts_that_days_picture(db, tmp_path, monkeypatch):
    """Halo's PNG was in the repo before its oldest stored version: that day's PNG (pinned) and its Card page, not just
    'no stored version' (11-19); after a case-only rename (11-11's name batch), the PNG beside its oldest version."""
    first, _ = _png_clone(tmp_path, monkeypatch, f"{BETHANY}.png", [_at(2025, 12, 1, 12), _at(2026, 10, 22, 7)])
    sent = _ask("Tainted Bethany", "2025-12-15")
    assert sent[0]["content"] == (f"**Tainted Bethany** as of 2025-12-15 {HEAD}no stored card data is that old; the oldest "
                                  "is from 2026-01-30 (date approximate). Its picture that day (from 2025-12-01):")
    png = BETHANY.replace(" ", "%20") + ".png"
    assert sent[1]["embed"].image.url == f"https://raw.githubusercontent.com/{qc.card_repo.repository}/{first}/{png}"
    assert sent[1]["links"] == [("Card page", f"{SITE_URL}/c/tainted-bethany/")]
    monkeypatch.setitem(qc.card_repo.git_files, "tainted_bethany.png", f"{BETHANY.lower()}.png")
    assert _texts("Tainted Bethany", "2025-12-15")[1] == sent[1]["embed"].image.url


def test_a_day_before_any_picture_keeps_the_sentence_with_its_page(db, tmp_path, monkeypatch):
    """Before its first PNG commit (or with no history clone): the sentence, its Created date and the Card page; an
    archived card keeps the sentence alone."""
    cm.stats_db.stats["Tainted Bethany"].created = {"date": "2019-05-13"}
    text = (f"**Tainted Bethany** as of 2025-06-01 {HEAD}no stored version is that old; the oldest is from 2026-01-30 "
            "(date approximate). Created 2019-05-13.")
    page = [("Card page", f"{SITE_URL}/c/tainted-bethany/")]
    assert [(s["content"], s["links"]) for s in _ask("Tainted Bethany", "2025-06-01")] == [(text, page)]
    _png_clone(tmp_path, monkeypatch, f"{BETHANY}.png", [_at(2025, 12, 1, 12)])
    assert [(s["content"], s["links"]) for s in _ask("Tainted Bethany", "2025-06-01")] == [(text, page)]
    assert [(s["content"], s.get("links")) for s in _ask("ZOEY!!!!!", "2025-06-01")] == [
        (f"**ZOEY!!!!!** as of 2025-06-01 {HEAD}no stored version is that old; the oldest is from 2026-01-30 "
         "(date approximate).", None)]


def test_a_day_before_its_versions_never_posts_a_missing_file(db, tmp_path, monkeypatch):
    """Slugcat (11-20): its PNG today was deleted (the card moved, 7f1cc313) before its oldest version and came back
    later. Each day posts the file there that day, never one deleted by then; other callers keep the older picture."""
    import commands.repo_history as rh
    from urllib.parse import quote
    today, moved = "Creatures/Isaac/3 Stars/Tainted_Bethany.png", f"{BETHANY}.png"
    monkeypatch.setitem(qc.card_repo.git_files, "tainted_bethany.png", today)
    shas = _clone(tmp_path, monkeypatch, [(_at(2025, 6, 1), {today: b"0"}), (_at(2025, 8, 1), {today: None}),
                                          (_at(2025, 10, 1), {today: b"2"}), (_at(2025, 12, 1), {today: None, moved: b"3"}),
                                          (_at(2026, 10, 22), {today: b"4", moved: None})])
    url = lambda i, path: f"https://raw.githubusercontent.com/{qc.card_repo.repository}/{shas[i]}/{quote(path)}"
    assert _texts("Tainted Bethany", "2025-07-01")[1] == url(0, today)
    assert _texts("Tainted Bethany", "2025-10-15")[1] == url(2, today)
    assert _texts("Tainted Bethany", "2025-12-15")[1] == url(3, moved)
    assert _texts("Tainted Bethany", "2025-09-01") == [f"**Tainted Bethany** as of 2025-09-01 {HEAD}no stored version is "
                                                      "that old; the oldest is from 2026-01-30 (date approximate)."]
    assert rh.commit_before(qc.card_repo.repository, today, _at(2025, 9, 2))[0] == shas[0]
    assert rh.commit_before(qc.card_repo.repository, today, _at(2025, 9, 2), present=True) is None
