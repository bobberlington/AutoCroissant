"""
psd_edit and psd_regions: the edit pipeline's stat toggle, text edits, delta merge and gates (EDIT_PIPELINE_DESIGN
sections 5, 6, 10; steps S2 and S3). The fixture is the real card repo (MDW/Templates/Creature_Template.psd is 30 MB,
too big to ship): tests that need a PSD read it from the clone. Renders and text edits use the
fork's text engine (conftest.use_fork: $AC_PSD_TOOLS_SRC, else the installed fork):
    ~/.venvs/ac-py314-fork/bin/python -m pytest -q -n auto tests/test_psd_edit.py
"""
import json
from collections import Counter
from dataclasses import replace
from io import BytesIO
from os import environ
from pathlib import Path
from re import search
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from psd_tools import PSDImage
from psd_tools.constants import Tag
from psd_tools.psd import engine_data

import commands.psd_edit as pe
from commands import ability_place, font_check
from commands.card_models import card_name
from commands.psd_regions import badge_layers, clip, comp_bars, comp_row, fx_pad, regions, stat_rows
from conftest import BADGED, PLAIN_DOOMER, at_rev, card_blob, painted
from helpers import MINI_DOOMER, _card, _typo_fix, parser, stale_copy  # noqa: F401 (parser: a fixture)

PRE_SWEEP = "1c717c8b"     # TTSCardMaker main before the badge sweep re-made some test cards

# ========================
# Configuration
# ========================
VOCAB = Path(__file__).resolve().parent / "goldens" / "_vocab.json"
HIVE = "Field/4 Stars/The_Hive.psd"                                # stoogedings badges, no overlay over the ability
MORPHO = "Auxiliary/Creatures/Morpho_Knight.psd"                  # badge runs, chart words and unstyled words on FX layers
HP_ROW = (360, 1200, 1173, 1284)                                   # its hp row: the digits' mask union
METTATON = "Auxiliary/Creatures/Mettaton_EX.psd"                  # a GradientOverlay on one digit per row (Atk: on hidden 6)
GREEN_MAGE = "Creatures/Everhood/4 Stars/Green_Mage.psd"          # fixed 2026-10-23: atk 6, its bars on the canvas
OFF_CANVAS_MAGE = "45cf8746^"   # Green Mage before its bars moved onto the card (atk 10: no digit visible, hidden 7 styled)
SHELL_SHOCK = "Auxiliary/Status Effects/Debuffs/3 Stars/Shell_Shock.psd"
MISMATCHED_SHOCK = "8af07bcd^"  # Shell_Shock before its re-save: its PNG another session's than its preview
PURE_VESSEL = "Creatures/Hollow Knight/5 Stars/Pure_Vessel.psd"   # digit masks start on the canvas and reach past it
AZAMOTH_KING = "Creatures/ROTMG/5 Stars/Azamoth_the_Forgotten_King.psd"   # its title split over 2 layers
ANUBISATH = "Auxiliary/Minions/Anubisath_Guardian.psd"            # left-aligned title 11 px short of the first star
NAMED = ("Creatures/World Of Warcraft/5 Stars/The_Lich_King.psd",)   # Text/Name + one visible Text/Ability, fonts in MDW/Fonts
CANNON = "Creatures/FTL/5 Stars/Royal_Eradicator_Main_Cannon.psd"  # atk 12 on idea 13's two rows (gone 11-12); hp 9 styled
GASOLINE = "Items/Support/2 Stars/Gasoline.psd"                    # layer effects (OuterGlow): an lfx2 block
RED_BLOON = "Auxiliary/Minions/PoD01Red_Bloon.psd"                 # PNG exported raw (unconverted) from a non-sRGB profile
BLOCK_HOPPER = "Creatures/Mario/2 Stars/Block_Hopper.psd"          # the same, its rows 18% bad when converted
BONE = "Creatures/Kirby/4 Stars/Wham_Bam_Bone.psd"                 # its title layer is named after the card
VIRUS = "Creatures/Kirby/3 Stars/Computer_Virus.psd"               # its Name layer sits at the root
MARX = "Creatures/Kirby/5 Stars/Marx.psd"                          # its Ability sits at the root, 'Ability FX: Glued' over it
EDEN = "Creatures/Isaac/2 Stars/Tainted_Eden.psd"                  # 'Name copy' and 'Name copy 2' print the title again
SOMETHING = "Creatures/Omori/3 Stars/SOMETHING.psd"                # two offset copies print the ability again
AFRAID = "Auxiliary/Status Effects/Debuffs/2 Stars/Afraid.psd"     # no Text group: its title is the top-level layer 'Afraid'
JAWSUM = "Creatures/Omori/3 Stars/Mr_Jawsum.psd"                   # no Text group: its title 'Group 3/Group 2/Mr. Jawsum'
SOUL_MASTER = "Creatures/Hollow Knight/4 Stars/Soul_Master.psd"    # its title 'Soul Master' sits beside the Text group
PAPYRUS = "Creatures/Undertale/3 Stars/Papyrus.psd"                # its title layer 'Text/The Great Papyrus' is named after its text
SANS = "Creatures/Undertale/5 Stars/Sans.psd"                      # likewise 'Text/snas.'
LORIAN = "Auxiliary/Minions/Lorian.psd"                            # smart objects with smart filters
KNIGHT = "Creatures/Everhood/2 Stars/Knight_Lost_A_Lot.psd"        # 'Knight', 'Lost', 'A', 'Lot' stacked: two in the title region
SPAWN = "Auxiliary/Minions/Spawn_of_the_Forbidden_One.psd"     # white underlined line 1, a purple line 2 led by a badge
PIZZA = "Creatures/Other/3 Stars/Pizza.psd"                        # three lines in three colours, each after a badge
COLOURED = "7fd2aa30"       # Pizza after the badges re-run: its first badge 18.66 pt, the others 32 (one badge size)
STYLED = ["Become Back Money", "Blazing", "Condemned", "Contracted", "Corrupted Blood", "Curse", "Cursed Inferno", "Frozen",
          "Frozen In Time", "Glued", "Hemorrhaging", "Hexed", "Infected", "Spirit Flame", "Withering"]   # the chart's styled statuses
TEXT_RECORD = ["blocks", "channels", "rect"]                       # what a text edit may change on its layer record
STAT_RECORD = ["blocks", "flags"]                                  # a toggled digit whose effect block moved
GLOW = 18                                                          # the chart's OuterGlow reach (fx_pad) on 13 of the 15


def _fills(layer) -> list:
    return [(layer.text[s:e], tuple(round(v, 3) for v in f)) for s, e, f in pe.run_fills(layer)]


def _ink(layer, psd) -> np.ndarray:
    """A layer's ink (alpha > 0.5) placed on the canvas."""
    out = np.zeros((psd.height, psd.width), bool)
    x0, y0, x1, y1 = layer.bbox
    out[y0:y1, x0:x1] = layer.numpy("shape")[..., 0] > 0.5
    return out


def _record(name, flags=b"\x08", channels=((-1, 10), (0, 10), (1, 10), (2, 10)), blocks=(), rect=(0, 0, 1, 1)) -> dict:
    """A layer_records() fingerprint."""
    return {"name": name, "flags": flags, "rect": rect, "channels": tuple(channels), "mask": b"", "blend": (0, 255, 0),
            "blocks": tuple(blocks)}


# ========================
# Fixtures
# ========================
@pytest.fixture(scope="module")
def chart(clone):
    path = clone / pe.STATUS_CHART
    return pe.status_fills(PSDImage.open(str(path)))


def _plain(clone, tmp_path) -> tuple:
    """Mini Doomer without its badge layer (PLAIN_DOOMER, the version ability edits were proven on): PSD and PNG paths."""
    out = tmp_path / "plain"
    out.mkdir(exist_ok=True)
    paths = []
    for ext in (".psd", ".png"):
        rel = MINI_DOOMER[:len(MINI_DOOMER) - 4] + ext
        (out / Path(rel).name).write_bytes(at_rev(clone, PLAIN_DOOMER, rel))
        paths.append(str(out / Path(rel).name))
    return tuple(paths)


def flagged(notes: list, pattern: str) -> str:
    """The note matching pattern (re.search): a content problem baked and told (owner 2026-10-24); fails naming them."""
    hit = [note for note in notes if search(pattern, note)]
    assert hit, notes
    return hit[0]


def _bake(clone, parser, rel, jobs, tmp_path, chart=None, paths=None):
    psd, png = paths or _card(clone, rel)
    parsed = pe.parse_card(parser, psd, rel)
    assert pe.classify(parsed, jobs, PSDImage.open(psd)).jobs == jobs
    return parsed, pe.apply_jobs(psd, png, rel, jobs, parsed, parser, str(tmp_path), str(clone / pe.FONTS_DIR), chart)


# ========================
# Pure functions (any psd-tools)
# ========================
def test_parity_bar():
    """The owner's bar (2026-10-22): mean |diff| <= 2.0 (was 1.0), at most 0.5% of pixels past 24. Missing it is told, not
    refused (2026-10-23); only past the floor, more than 25% of the region's pixels past 24, is a render broken."""
    assert (pe.PARITY_MEAN_MAX, pe.PARITY_BAD_MAX, pe.PARITY_THRESH, pe.PARITY_FLOOR) == (2.0, 0.5, 24, 25.0)
    assert pe._within_bar({"bad_pct": 0.5, "mean": 2.0, "max": 200})
    assert not pe._within_bar({"bad_pct": 0.0, "mean": 2.01, "max": 7})
    assert not pe._within_bar({"bad_pct": 0.51, "mean": 0.5, "max": 7})
    assert not pe._past_floor({"bad_pct": 25.0, "mean": 90.0, "max": 255})
    assert pe._past_floor({"bad_pct": 25.01, "mean": 1.0, "max": 30})


def test_own_pixels():
    """The blank-render check's pixels (review 2026-10-23): the merge's replaced pixels no other edit's region reaches;
    all of them when the others cover the region."""
    replaced = np.zeros((10, 20), bool)
    replaced[0:2, 0:2] = True                                               # another edit's change, in the overlap
    region = (100, 50, 120, 60)
    assert not pe.own_pixels(replaced, region, [(90, 40, 105, 55)]).any()
    assert pe.own_pixels(replaced, region, [(110, 55, 130, 70), (0, 0, 10, 10)]).sum() == 4    # no overlap there
    replaced[9, 19] = True
    assert pe.own_pixels(replaced, region, [(90, 40, 105, 55)]).sum() == 1
    assert pe.own_pixels(replaced, region, [(0, 0, 200, 200)]).sum() == 5   # covered: every replaced pixel counts


def test_pixel_compares_match_numpy():
    """The fast compares give the old expressions' answers: whole canvases, window slices, RGB, partly see-through."""
    rng = np.random.default_rng(7)
    a = rng.integers(0, 256, (30, 40, 4), np.uint8)
    b = a.copy()
    b[rng.random((30, 40)) < 0.3, rng.integers(0, 4)] ^= 1
    for x, y in ((a, b), (a[3:20, 5:31], b[3:20, 5:31]), (a[::2, ::3], b[::2, ::3]), (a[..., :3], b[..., :3])):
        assert np.array_equal(pe._px_differ(x, y), (x != y).any(axis=2))
    for mode in ("RGBA", "RGB"):
        x, y = Image.fromarray(a).convert(mode), Image.fromarray(b[::-1].copy()).convert(mode)
        old = np.abs(pe._flat(x).astype(np.int16) - pe._flat(y).astype(np.int16)).max(axis=2)
        assert np.array_equal(pe._px_diff(x, y), old) and pe._px_diff(x, y).dtype == np.uint8


def test_below_box(monkeypatch):
    """A new last line with letters below the box is found (Photoshop hides it: Croissant); an empty or undrawn one never
    (Sumo Panda), nor one the old layout had below already; point text has no box."""
    line = lambda text, y: SimpleNamespace(text=text, y=y, drawn=True)
    monkeypatch.setattr("psd_tools.composite.text.layout.frame", lambda model: (0, 0, 100, 50))
    keep = SimpleNamespace(model=None, layout=SimpleNamespace(lines=[line("Attack.", 40)]))
    assert not pe.below_box(keep, [line("Attack.", 40), line("", 60)])
    assert pe.below_box(keep, [line("Attack", 40), line("now.", 60)])
    assert not pe.below_box(keep, [line("Attack now.", 40), SimpleNamespace(text="Go.", y=60, drawn=False)])
    assert not pe.below_box(keep, [line("Attack", 50), line("now.", 50.0000001)])
    was = SimpleNamespace(model=None, layout=SimpleNamespace(lines=[line("Your", 40), line("ability", 60)]))
    assert not pe.below_box(was, [line("Attack", 40), line("now.", 60)])
    monkeypatch.setattr("psd_tools.composite.text.layout.frame", lambda model: None)
    assert not pe.below_box(keep, [line("Attack", 40), line("now.", 60)])


def test_clip():
    assert clip((-5, -5, 2000, 10), 1200, 2400) == (0, 0, 1200, 10)


def test_normalize_ability_matches_the_parser():
    layer = "Has stats -2 .\x03(BOT) Die .  \r"
    site = "Has stats -2.\n(BOT) Die."
    assert pe.normalize_ability(layer) == pe.normalize_ability(site) == "Has stats -2.\n(BOT) Die."
    assert pe.normalize_ability("﻿\"Gain\t1 \nhp .\"\n") == "Gain 1 \nhp." and pe.normalize_ability("") == ""
    assert pe.normalize_ability("A\n  \nB") == "A\nB"           # a line of blanks: psd_parser._process_abilities
    assert not pe._part_same("+100% Lifesteal .", "+100% Lifesteal.", None)     # a part's own characters count
    assert not pe._part_same('"Hi"', "Hi", None) and pe._part_same("a\r\tb ", "a\n b", None)
    assert pe.collapse(" Shooting\rStar ") == "Shooting Star" and pe.collapse(None) == ""


def test_apostrophes_read_and_bake_straight():
    """Owner 2026-10-25: ' always. The data straightens a card's text (a title then equal to its name is none), an edit
    differing only by curly apostrophes is redundant, and the bake writes straight ones."""
    from commands.card_models import CardInfo, straighten_card
    card = CardInfo("Papa's Cookie", "item", ability="It’s mine.", display_name="Papa’s Cookie", note="n")
    assert straighten_card(card) and (card.ability, card.display_name, card.note) == ("It's mine.", None, "n")
    assert not straighten_card(card)
    parsed = {"card": {"ability": "It’s mine.", "display_name": "Papa’s Cookie"}}
    assert pe.classify(parsed, {"ability": "It's mine.", "name": "Papa's Cookie"}).redundant == ["ability", "name"]
    assert pe.normalize_ability("Don’t.") == "Don't."


def test_typed_marks_plain_only_where_the_font_lacks_them(clone, parser, chart):
    """Owner D13 (2026-11-15): a typed \u2014 \u2013 \u2026 \u201c \u201d its font has no glyph for bakes plain (- ... "),
    never a box; one its font has stays. Morpho Knight's ability font has all but \u2013, its title's lacks \u2014;
    PoD04 Zebra Bloon's Oetztype has none. The read-back gates (and idempotence's classify) compare marks as plain,
    the redundancy checks do not."""
    fonts_dir = str(clone / pe.FONTS_DIR)
    psd = PSDImage.open(_card(clone, MORPHO)[0])
    old = pe.normalize_ability(pe.ability_layer(psd).text)
    edit = pe.set_text_layer(psd, "ability", old + " Heal 1\u20132 HP \u2014 \u201ctwice\u201d\u2026", fonts_dir, chart,
                             parser=parser)
    assert edit.new.endswith(" Heal 1-2 HP \u2014 \u201ctwice\u201d\u2026") and not any("glyph" in n for n in edit.notes)
    title = pe.name_layer(psd, "Morpho Knight")
    edit = pe.set_text_layer(psd, "name", title.text + " \u2014 II", fonts_dir, parser=parser)
    assert edit.new.endswith(" - II") and not any("glyph" in n for n in edit.notes), edit.notes
    psd = PSDImage.open(_card(clone, "Auxiliary/Minions/PoD04Zebra_Bloon.psd")[0])
    layer = pe.ability_layer(psd)
    typed = layer.text + " Then\u2026 \u201cPop\u201d."
    assert pe.plain_typed(layer, "ability", layer.text, typed, fonts_dir) == layer.text + ' Then... "Pop".'
    assert pe.plain_typed(layer, "ability", layer.text, layer.text + " Pop.", fonts_dir) == layer.text + " Pop."
    assert pe._part_same("a \u2014 \u201cb\u201d", 'a - "b"', None, True) and not pe._part_same("a \u2014 b", "a - b", None)
    assert pe.classify({"card": {"ability": "Hit - run."}}, {"ability": "Hit \u2014 run."}).jobs == {"ability": "Hit \u2014 run."}
    assert pe.classify({"card": {"ability": "Hit - run."}}, {"ability": "Hit \u2014 run."}, marks=True).redundant == ["ability"]


def test_typed_letters_its_font_cant_draw_take_the_cards_font(clone, parser, chart):
    """Owner D15 rest (2026-11-17): a typed character its font can't draw (no glyph, or an empty one) is set in the font
    the layer prints it in, else another layer's, else Myriad Pro, never a box or a gap; letters typed after a stray run
    take the body font, characters only the stray font draws stay in it. The Structure: MechanicalFREE has no digits or
    punctuation, its own in IRONMANOFWAR002NCV. Only plain letters (set as the body's) pass a font on: Battle Spear's
    Chiller '%' (Belisa plumilla manual's is empty) and Minecraft Panda's Minecraftia '\u221e' are scaled or shifted
    (x31 review)."""
    fonts_dir = str(clone / pe.FONTS_DIR)

    def typed(rel, edit_of, at):                # {character from at on: its font} after the edit
        psd = PSDImage.open(_card(clone, rel)[0])
        layer = pe.ability_layer(psd)
        edit = pe.set_text_layer(psd, "ability", edit_of(pe.normalize_ability(layer.text)), fonts_dir, chart, parser=parser)
        assert not any("glyph" in n for n in edit.notes), edit.notes
        runs, i = pe._run_fonts(layer), layer.text.rindex(at)
        return {c: runs[j] for j, c in enumerate(layer.text[i:i + len(at)], i) if not c.isspace()}
    structure, iron = "Field/4 Stars/The_Structure.psd", "IRONMANOFWAR002NCV"
    assert typed(structure, lambda t: t.replace("by 1 bar", "by 3 bar"), "3") == {"3": iron}   # the card's digit font
    assert typed(structure, lambda t: t + "\nGain 3 SP.", "Gain 3 SP.") == {**dict.fromkeys("GainSP", "MechanicalFREE"),
                                                                           "3": iron, ".": iron}
    assert typed("Auxiliary/Items/Battle_Spear.psd", lambda t: t + "\nGain 50% more.", "Gain 50% more.") == {
        **dict.fromkeys("Gain50more.", "Belisaplumillamanual"), "%": pe.MGP_FONT}
    panda = "Creatures/Pandas/2 Stars/Minecraft_Panda.psd"   # '2' typed into its shifted run stays; a typed one: Myriad
    assert typed(panda, lambda t: t.replace("\u221eT", "2T"), "2T") == {"2": "Minecraftia-Regular", "T": "Minecraft"}
    assert typed(panda, lambda t: t + "\nGain \u221eT Calm.", "\u221eT Calm.")["\u221e"] == pe.MGP_FONT
    old, new = "do one:\rx", "do ONE:!\rx"      # a ':' typed again in place (Wickerbottom's Times): its own font
    again = pe.retyped(old, new, pe.edit_parts(old, new, *pe._edit_range(old, new)), ["B"] * 6 + ["T", "B", "B", "B"])
    assert again.get(6) == "T" and 7 not in again
    fonts = pe.font_map(fonts_dir)                # an empty em dash is lacked too (D13 sets it plain), its '-' drawn
    assert pe._lacks(fonts, "Belisaplumillamanual", "\u2014") and not pe._lacks(fonts, "Belisaplumillamanual", "-")


def test_keep_ends_puts_back_blank_first_and_last_paragraphs():
    """The website and Discord trim an ability's ends: the layer's blank first and last paragraphs come back (PoD10BFB)."""
    old = "\r(1GCD)(2U) Intercept.\r(2CD) Summon."
    assert pe.keep_ends(old, "(1GCD)(2U) Intercept.\r(2CD) Summon!") == "\r(1GCD)(2U) Intercept.\r(2CD) Summon!"
    assert pe.keep_ends(" \r\x03 Hit.  \r\r", "Hit hard.") == " \r\x03Hit hard.\r\r"     # the paragraphs, not the indent
    assert pe.keep_ends("Hit.  ", "Hit hard.") == "Hit hard." and pe.keep_ends("Hit.", "Hit hard.") == "Hit hard."
    assert pe.keep_ends(old, "\rAlready.") == "\rAlready." and pe.keep_ends("\r", "New.") == "New."
    assert pe.keep_ends(old, "") == ""


def test_new_fx_tells_a_status_word_the_jsx_cannot_name():
    """BUG 2 review: status_spans reads "Blazing" in "2Blazing" (a digit touches it), Effect Layers.jsx's phrase "Blazing"
    only whole words when there are any: beside a whole-word one, no name reaches it, so new_fx tells it and gives it no
    layer of its own; alone, "Blazing" names it."""
    blazing = pe.StatusColor("Blazing", (1.0, 0.5, 0.0), True)
    chart = {"blazing": blazing}
    text = "Inflict 2Blazing, then Blazing."
    told = []
    assert pe.new_fx(text, pe.status_spans(text, chart, []), [], lambda code, why: told.append(f"{code}: {why}")) == \
        [("Blazing", [(23, 30)], blazing)]
    assert len(told) == 1 and told[0].startswith("styled-word: '2Blazing,': Effect Layers.jsx cannot name"), told
    flag = lambda code, why: None       # noqa: E731
    assert pe.new_fx(text, pe.status_spans(text, chart, []), [(8, 16)], flag) == [("Blazing", [(23, 30)], blazing)]
    assert pe.new_fx("Inflict 2Blazing.", pe.status_spans("Inflict 2Blazing.", chart, []), [], flag) == \
        [("Blazing", [(9, 16)], blazing)]


def test_gate_bytes_pairs_fx_records(monkeypatch):
    """An ability edit's records: the old FX layer gone, the new one come with the chart's bytes, the overlay's one flag byte,
    the text record's channels; anything undeclared refuses."""
    glow = (b"lfx2", b"chart-block")
    files = {"old": [_record("Text"), _record("Ability", channels=((-1, 5), (0, 5), (1, 5), (2, 5))),
                     _record("Ability FX: Frozen", blocks=[glow]), _record("Blazing")],
             "new": [_record("Text"), _record("Ability"), _record("Ability FX: Blazing", blocks=[glow]), _record("Blazing", flags=b"\x0a")]}
    monkeypatch.setattr(pe, "layer_records", lambda path: [dict(r) for r in files[path]])
    edit = pe.Edit("ability", "a", "b", [], [1], None, hidden=[3], fx=[("Ability FX: Blazing", {b"lfx2": b"chart-block"})],
                   dropped=["Ability FX: Frozen"])
    records, flag_bytes, block_bytes = pe.gate_bytes("old", "new", [edit])
    assert records == [(1, "Ability", ["channels"]), (2, "Ability FX: Frozen", ["removed"]), (2, "Ability FX: Blazing", ["added"]),
                       (3, "Blazing", ["flags"])]
    assert (flag_bytes, block_bytes) == (1, len(b"chart-block"))
    files["new"][2] = _record("Ability FX: Blazing", blocks=[(b"lfx2", b"other")])
    with pytest.raises(pe.Refused, match="not the declared pixel layer"):
        pe.gate_bytes("old", "new", [edit])
    files["new"][2] = _record("Ability FX: Blazing", blocks=[glow], channels=((0, 10), (1, 10), (2, 10)))   # no transparency
    with pytest.raises(pe.Refused, match="not the declared pixel layer"):
        pe.gate_bytes("old", "new", [edit])
    files["new"][2] = _record("Ability FX: Blazing", blocks=[glow])
    files["new"].append(_record("Stray"))
    with pytest.raises(pe.Refused, match="layer count"):
        pe.gate_bytes("old", "new", [edit])
    files["new"].pop()
    with pytest.raises(pe.Refused, match="changed blocks, flags, name"):      # an undeclared drop pairs the old FX with Blazing
        pe.gate_bytes("old", "new", [pe.Edit("ability", "a", "b", [], [1], None, hidden=[3], fx=edit.fx)])
    with pytest.raises(pe.Refused, match="declared removed or added is not"):
        pe.gate_bytes("old", "new", [pe.Edit("ability", "a", "b", [], [1], None, hidden=[3], fx=edit.fx,
                                             dropped=["Ability FX: Frozen", "Ability FX: Glued"])])
    files["new"][3] = _record("Blazing", flags=b"\x08")                        # the overlay did not hide
    with pytest.raises(pe.Refused, match="did not change"):
        pe.gate_bytes("old", "new", [edit])
    placed = [(Tag.SMART_OBJECT_LAYER_DATA1.value, b"x")]
    files.update(old=[_record("2", blocks=placed)], new=[_record("2", blocks=placed)])  # a bar digit shown, not on file
    bar = [(0, {"flags": True, "name": None, "move": (0, 0), "mask": (0, 0), "blocks": {}})]
    with pytest.raises(pe.Refused, match="the def bar's smart object '2': the edit showed or hid it, but the saved "
                                         "file did not; "):
        pe.gate_bytes("old", "new", [pe.Edit("def", 0, 5, [], [], None, bar=bar)])


def test_gate_bytes_keeps_a_rebuilt_fx_records_style(monkeypatch):
    """Owner q6: an FX layer cut again keeps its own style. Its record may change rect and channels (and its unicode name
    when renamed); an effect block, its blending or opacity changed refuses, whatever the chart says. This pins the
    rebuilt record's (index, old name, name) and what may change (the pre-q6 gate refused these too); the q6 guards are
    test_noop_ability_bake_keeps_an_l7_fx_layers_own_style and test_rebuilt_fx_layer_keeps_its_own_style."""
    frozen = "Ability FX: Frozen"
    own = [(b"lfx2", b"own-glow"), (b"luni", b"Frozen")]
    files = {"old": [_record("Ability"), _record(frozen, blocks=own)],
             "new": [_record("Ability"), _record(frozen, blocks=own, rect=(0, 5, 1, 6), channels=((-1, 9), (0, 9), (1, 9), (2, 9)))]}
    monkeypatch.setattr(pe, "layer_records", lambda path: [dict(r) for r in files[path]])
    edit = pe.Edit("ability", "a", "b", [], [0], None, rebuilt=[(1, frozen, frozen)])
    assert pe.gate_bytes("old", "new", [edit]) == ([(1, frozen, ["channels", "rect"])], 0, 0)
    files["new"][1] = _record(frozen, blocks=[(b"lfx2", b"chart-glow"), (b"luni", b"Frozen")])
    with pytest.raises(pe.Refused, match="is not the declared rebuild: blocks lfx2"):
        pe.gate_bytes("old", "new", [edit])
    files["new"][1] = {**_record(frozen, blocks=own), "blend": (0, 200, 0)}
    with pytest.raises(pe.Refused, match="changed blend"):
        pe.gate_bytes("old", "new", [edit])
    files["new"][1] = _record(frozen, blocks=[(b"lfx2", b"chart-glow"), (b"luni", b"Frozen")])    # a chart status word's
    styled = pe.Edit("ability", "a", "b", [], [0], None, restyled=[(1, {b"lfx2": b"chart-glow"})])   # (owner 2026-11-07)
    assert pe.gate_bytes("old", "new", [styled])[0] == [(1, frozen, ["blocks"])]
    styled.restyled = [(1, {b"lfx2": b"other-glow"})]
    with pytest.raises(pe.Refused, match="effect blocks not the chart's"):
        pe.gate_bytes("old", "new", [styled])


def test_classify_table():
    parsed = {"card": {"type": "minion", "hp": 5, "def": 2, "atk": 5, "spd": 5, "ability": "Die.\n(BOT) Live."}}
    out = pe.classify(parsed, {"hp": 8, "def": 2, "atk": 11, "spd": None, "stars": 3, "types": ["fire"],
                               "ability": "Die.\n(BOT) Live. ", "name": "X", "note": "n", "series": "mario",
                               "creatures": [{"hp": 1}], "hidden": True})
    assert out.jobs == {"hp": 8}
    assert out.redundant == ["def", "ability"]
    assert [(r.code, r.why.split(":")[0]) for r in out.refusals] == [("unsupported-card", "stars"), ("unsupported-card", "types"),
                                                                     ("unsupported-card", "no PSD to find the title layer in")]
    assert out.site == {"atk": "atk 11: the bar's one row prints up to 10"}     # past what the row prints: website only
    assert pe.classify(parsed, {"ability": "Die.\n(BOT) Die."}).jobs == {"ability": "Die.\n(BOT) Die."}
    assert pe.shown_name(parsed) == "" and pe.shown_name({"card": {"display_name": "Y"}}) == "Y"
    with pytest.raises(ValueError):                                 # not a stat: the card's "error", not stat>10
        pe.classify(parsed, {"hp": -1})


def test_merge_png_is_a_pixel_delta():
    png = Image.new("RGBA", (10, 10), (10, 20, 30, 255))
    base = Image.new("RGBA", (4, 4), (10, 20, 30, 255))
    render = base.copy()
    render.putpixel((1, 1), (200, 0, 0, 255))
    render.putpixel((3, 2), (0, 200, 0, 255))
    base.putpixel((0, 0), (11, 20, 30, 255))                  # baseline noise: the render agrees, so the PNG keeps its pixel
    render.putpixel((0, 0), (11, 20, 30, 255))
    merged, changed = pe.merge_png(png, base, render, (2, 2, 6, 6))
    assert changed.shape == (4, 4) and changed.sum() == 2 and merged.mode == "RGBA" and merged.size == (10, 10)
    assert merged.getpixel((3, 3)) == (200, 0, 0, 255) and merged.getpixel((5, 4)) == (0, 200, 0, 255)
    assert merged.getpixel((2, 2)) == (10, 20, 30, 255)
    with pytest.raises(pe.Refused) as refused:
        pe.merge_png(png.convert("P"), base, render, (2, 2, 6, 6))
    assert refused.value.code == "shape"


def test_merge_png_carries_the_pngs_offset():
    """A PNG drawn some levels off the fork around the edit (Pandora's gradient): the pixels a removed icon uncovers take
    that offset, no ghost; noise or no offset: the plain delta."""
    base = np.full((60, 60, 4), 255, np.uint8)
    base[..., :3] = (40, 60, 80)
    base[20:40, 20:40, :3] = 200                                 # the old icon
    render = base.copy()
    render[20:40, 20:40, :3] = (40, 60, 80)                      # removed
    region = (5, 5, 65, 65)

    def merged(png_region):
        png = np.zeros((70, 70, 3), np.uint8)
        png[5:65, 5:65] = png_region[..., :3]
        out, changed = pe.merge_png(Image.fromarray(png), Image.fromarray(base), Image.fromarray(render), region)
        assert changed.sum() == 400
        return [np.asarray(out)[35, 35].tolist(), np.asarray(out)[15, 15].tolist()]

    off = base.astype(np.int16) + (8, 0, -6, 0)
    assert merged(off.astype(np.uint8)) == [[48, 60, 74], [48, 60, 74]]       # no seam with the PNG's own pixels
    assert merged(base) == [[40, 60, 80], [40, 60, 80]]
    noise = off + np.random.default_rng(1).integers(-9, 10, off.shape) * (1, 1, 1, 0)
    assert merged(noise.astype(np.uint8))[0] == [40, 60, 80]


def test_save_png_keeps_the_official_colour_chunks(tmp_path):
    """The merged PNG carries Photoshop's iCCP, gAMA, cHRM and pHYs chunks: only pixels change."""
    from PIL.PngImagePlugin import PngInfo
    chunks = PngInfo()
    chunks.add(b"gAMA", (45455).to_bytes(4, "big"))
    chunks.add(b"cHRM", b"".join(v.to_bytes(4, "big") for v in (31270, 32900, 64000, 33000, 30000, 60000, 15000, 6000)))
    official = tmp_path / "official.png"
    Image.new("RGBA", (4, 4), (1, 2, 3, 255)).save(official, pnginfo=chunks, icc_profile=b"not really a profile", dpi=(72.009, 72.009))
    like = Image.open(official)
    pe.save_png(Image.new("RGBA", (4, 4), (9, 9, 9, 255)), str(tmp_path / "merged.png"), like)
    out = Image.open(tmp_path / "merged.png")
    assert out.info["gamma"] == like.info["gamma"] == 0.45455 and out.info["chromaticity"] == like.info["chromaticity"]
    assert out.info["icc_profile"] == b"not really a profile" and out.info["dpi"] == like.info["dpi"]
    assert out.getpixel((0, 0)) == (9, 9, 9, 255)
    pe.save_png(Image.new("RGBA", (4, 4)), str(tmp_path / "plain.png"), Image.new("RGBA", (4, 4)))   # no chunks: none added
    assert Image.open(tmp_path / "plain.png").info == {}


# ========================
# Layer shapes (the clone, any psd-tools)
# ========================
ALT_TEMPLATE = ("1289718e", "MDW/Templates/Alt_Creature_Template.psd")   # layer-comp stat bars, all at "5"
ALT_PHOTOSHOP = {"hp": (3, (605, 1200, 1173, 1284)), "def": (7, (928, 1326, 1173, 1410)),   # Photoshop's save of
                 "atk": (10, (0, 0, 0, 0)), "spd": (0, (360, 1578, 1173, 1662))}            # these comps: each dark's box


def test_alt_template_bars(clone, parser, tmp_path):
    """The Alt template's bars (one smart object per stat, its layer comp the value) parse, are "template" bars to the
    details, and bake: each comp set, its dark drawn where Photoshop draws it, nothing else changed; past 10 refuses."""
    from commands.psd_details import _stats
    rev, rel = ALT_TEMPLATE
    path, card_rel = tmp_path / "Alt_Test.psd", "Creatures/Other/5 Stars/Alt_Test.psd"
    path.write_bytes(at_rev(clone, rev, rel))
    psd = PSDImage.open(str(path))
    parsed = pe.parse_card(parser, str(path), card_rel, psd)
    assert [parsed["card"][stat] for stat in pe.STAT_FIELDS] == [5] * 4
    assert set(_stats(psd).values()) == {"template"}
    edits = [pe.set_stat(psd, parsed, stat, value) for stat, (value, _) in ALT_PHOTOSHOP.items()]
    saved = str(tmp_path / "new.psd")
    psd.save(saved, update_preview=False)
    changed = pe.gate_bytes(str(path), saved, edits)[0]
    assert sorted(name for _, name, _ in changed) == ["Attack", "Defense", "Health", "Speed"]
    new = PSDImage.open(saved)
    card = pe.parse_card(parser, saved, card_rel, new)
    assert {stat: card["card"][stat] for stat in ALT_PHOTOSHOP} == {stat: v for stat, (v, _) in ALT_PHOTOSHOP.items()}
    assert {stat: tuple(rows[0][0].bbox) for stat, rows in comp_bars(new).items()} == \
        {stat: box for stat, (_, box) in ALT_PHOTOSHOP.items()}
    with pytest.raises(pe.Refused, match="stat>10"):
        pe.set_stat(new, card, "hp", 11)
    twice = []                                  # each picture's bake of a tagged card makes these layers (Stubborn King)
    for n in range(2):
        again = PSDImage.open(str(path))
        pe.set_stat(again, parsed, "hp", 3)
        again.save(str(tmp_path / f"again{n}.psd"), update_preview=False)
        twice.append(pe.layer_records(str(tmp_path / f"again{n}.psd")))
    assert twice[0] == twice[1]
    plan = pe.classify(card, {"hp": 9, "def": 11}, new)          # up to the bar's top comp; past it website only
    assert plan.jobs == {"hp": 9} and plan.site == {"def": "def 11: the bar's layer comps show up to 10"}


TWO_CREATURES = "03aa189be7367cf39388ba3a1a7bad2c812261d6"    # MDW/Templates/2_Creature_Template.psd's blob: all at "5"
TWIN_MARKERS = "20af844f4c0ce39824c7a0963bb701cbe91b491a"     # Twin_Emperors.psd since 11-11: opacity-0 "10" markers


def test_creature_bars(clone, parser, tmp_path):
    """The 2 creature template: a bar per creature reads exactly, the `creatures` field bakes every creature, the shared
    HP bar moves both; what the bars can't print is website only."""
    from commands.psd_details import _creature_bars, _stats
    data = card_blob(clone, TWO_CREATURES)
    path, rel = tmp_path / "Two.psd", "Creatures/Other/5 Stars/Two.psd"
    path.write_bytes(data)
    psd = PSDImage.open(str(path))
    parsed = pe.parse_card(parser, str(path), rel, psd)
    five = dict.fromkeys(pe.STAT_FIELDS, 5)
    assert parsed["card"]["creatures"] == [five, five] and not parsed["card"].get("problem")
    assert _stats(psd)["def"] == "creatures" and _creature_bars(psd) == {"count": 2, "shared": ["hp"]}
    assert comp_row(psd, "hp", 2)[0][0].name == "Shared Health" and comp_row(psd, "def", 2)[0][0].parent.name == "Creature 2"
    plan = pe.classify(parsed, {"atk": 2, "creatures": [{**five, "atk": 2}, {**five, "hp": 7, "def": 13}]}, psd)
    assert plan.jobs == {"atk": 2, "creatures": [{"hp": 7}, {"hp": 7, "def": 13}]}
    edits = [pe.set_stat(psd, parsed, "atk", 2), *pe.set_creatures(psd, parsed, plan.jobs["creatures"])]
    assert edits[1].old == [{"hp": 5}, {"hp": 5, "def": 5}]
    saved = str(tmp_path / "new.psd")
    psd.save(saved, update_preview=False)
    assert sorted(name for _, name, _ in pe.gate_bytes(str(path), saved, edits)[0]) == ["Attack", "Defense", "Shared Health"]
    new = PSDImage.open(saved)
    card = pe.parse_card(parser, saved, rel, new)
    assert card["card"]["creatures"] == [{**five, "hp": 7, "atk": 2}, {**five, "hp": 7, "def": 13}] and card["card"]["hp"] == 7
    assert pe._creatures_after(parsed["card"]["creatures"], card["card"]["creatures"], {"atk": 2}, plan.jobs["creatures"]) \
        == card["card"]["creatures"]
    assert pe.classify(card, {"creatures": card["card"]["creatures"]}, new).redundant == ["creatures"]
    site = lambda *wanted: pe.classify(card, {"creatures": list(wanted)}, new).site["creatures"]
    assert "one value, not [8, 9]" in site({"hp": 8}, {"hp": 9}) and "up to 20" in site({}, {"def": 21})
    assert "no value" in site({"def": None}, {})
    assert "bar per creature" in site({}, {}, {})


def test_creature_rows(clone, parser, tmp_path):
    """Digit rows per creature (Pix): creatures 2 and 3 bake on their own rows, a change on the shared HP mask moves all
    three; an empty row of creature 2's beside creature 1's is a full bar (Twin Emperors' DEF, 4 before 2026-11-08)."""
    from commands.psd_details import _creature_bars
    rel = "Creatures/Kirby/3 Stars/Pix.psd"
    path, _ = _card(clone, rel)
    psd = PSDImage.open(path)
    parsed = pe.parse_card(parser, path, rel, psd)
    was = parsed["card"]["creatures"]
    wanted = [was[0], {**was[1], "def": was[1]["def"] - 1}, {**was[2], "atk": was[2]["atk"] - 1, "spd": 10}]
    plan = pe.classify(parsed, {"creatures": wanted}, psd)
    assert plan.jobs == {"creatures": [{}, {"def": wanted[1]["def"]}, {"atk": wanted[2]["atk"], "spd": 10}]}
    assert pe.classify(parsed, {"creatures": [was[0], {**was[1], "hp": 3}, was[2]]}, psd).jobs == \
        {"creatures": [{"hp": 3}] * 3} and _creature_bars(psd) == {"count": 3, "shared": ["hp"]}
    edits = pe.set_creatures(psd, parsed, plan.jobs["creatures"])
    saved = str(tmp_path / "new.psd")
    psd.save(saved, update_preview=False)
    pe.gate_bytes(path, saved, edits)
    card = pe.parse_card(parser, saved, rel, PSDImage.open(saved))["card"]
    assert card["creatures"] == wanted and card["def"] == was[0]["def"] and {e.field for e in edits} == {"creatures"}
    rel = "Creatures/World Of Warcraft/4 Stars/Twin_Emperors.psd"
    path, _ = _card(clone, rel)
    psd = PSDImage.open(path)
    assert pe.parse_card(parser, path, rel, psd)["card"]["creatures"][1]["def"] == 10
    assert [group.name for group, _, _ in pe.bar_rows(psd, "def", 2)[0]] == ["2"] and _creature_bars(psd)["shared"] == ["hp"]
    path = tmp_path / "te.psd"                  # its rows' opacity-0 "10" markers stay on: two rows of creature 2
    path.write_bytes(card_blob(clone, TWIN_MARKERS))     # emptied by hand later still read two creatures
    psd = PSDImage.open(str(path))
    parsed = pe.parse_card(parser, str(path), rel, psd)
    was = parsed["card"]["creatures"]
    pe.set_creatures(psd, parsed, [{**was[0], "atk": 2}, {**was[1], "def": 3}])
    for group in (group for stat in ("atk", "spd") for group, _, _ in stat_rows(psd)[stat] if group.name == "2"):
        for layer in group:
            layer.visible = layer.visible and layer.name.strip() == "10"
    psd.save(saved, update_preview=False)
    assert pe.parse_card(parser, saved, rel, PSDImage.open(saved))["card"]["creatures"] == \
        [{**was[0], "atk": 2}, {**was[1], "def": 3, "atk": 10, "spd": 10}]


def test_hard_edged(tmp_path):
    """Pixel art resizes nearest, its colours kept; a soft edge, many colours or smooth shading stays smooth."""
    rng = np.random.default_rng(1)
    art = np.zeros((16, 16, 4), np.uint8)
    art[..., :3], art[4:12, 4:12, 3] = (250, 240, 20), 255
    assert pe.hard_edged(art) and pe.hard_edged(np.kron(art, np.ones((20, 20, 1), np.uint8)))
    soft = art.copy()
    soft[3, 4:12, 3] = 100
    assert not pe.hard_edged(soft)
    many = np.dstack([rng.integers(0, 255, (32, 32, 3), np.uint8), np.full((32, 32), 255, np.uint8)])
    assert not pe.hard_edged(many)
    shaded = rng.integers(0, 4, (300, 300, 4), np.uint8) * 60
    shaded[..., 3] = 255
    assert not pe.hard_edged(shaded)
    icon = tmp_path / "Art.png"
    Image.fromarray(art).save(icon)
    image, _, _, quad = pe._icon_image(str(icon), (0, 0, 100, 100))
    assert quad == [-50, -50, 150, -50, 150, 150, -50, 150]          # the whole file, where a link to it draws these pixels
    assert set(np.asarray(image)[..., 3].ravel()) == {255}
    assert len(np.unique(np.asarray(image).reshape(-1, 4), axis=0)) == 1


def test_resized_bar_mode(clone, tmp_path):
    """A resized bar draws nearest (no in-between alpha, as Photoshop redraws it), unless its stored pixels show bicubic;
    pixels stored for another box tell nothing."""
    from psd_tools.api.layers import TypeLayer
    path = tmp_path / "alt.psd"
    path.write_bytes(at_rev(clone, *ALT_TEMPLATE))
    layer = comp_bars(PSDImage.open(str(path)))["hp"][0][0]
    corners = (355.0, 1190.0, 1176.0, 1190.0, 1176.0, 1289.0, 355.0, 1289.0)     # its placed transform resized
    for key in [key for key in pe.PLACED if key in layer.tagged_blocks]:
        data = layer.tagged_blocks.get_data(key)
        if data is not None and key in pe.PLACED[2:]:
            data.transform = corners
        for name in (b"Trnf", b"nonAffineTransform") if data is not None and key in pe.PLACED[:2] else ():
            for value, new in zip(data.data.get(name, ()), corners):
                value.value = new
    layer._psd.mark_updated()
    assert pe.stored_mode(layer) is None
    alpha = pe.comp_render(layer, 3)[0][..., 3]
    assert not ((alpha > 0.01) & (alpha < 0.99)).any()
    for mode in (Image.BICUBIC, Image.NEAREST):
        TypeLayer._store_raster(layer, *pe.comp_render(layer, 5, mode))
        layer._invalidate_bbox()
        assert pe.stored_mode(layer) == mode


def test_display_profile_bar_draws_raw(clone, tmp_path):
    """A template bar's pixel layers in Croissant's 'Display' profile (Empress Bulblax, his 11-11, guards' pass) draw
    their raw values, as Photoshop stored them (converted to sRGB: 9 levels off)."""
    rel = "Creatures/Other/3 Stars/Empress Bulblax.psd"
    path = tmp_path / Path(rel).name
    path.write_bytes(at_rev(clone, "518b4486b762313bfbba3a8c7695707e4279b1c2", rel))
    layer = comp_bars(PSDImage.open(str(path)))["hp"][0][0]
    assert not pe.comp_custom(layer)
    assert pe._comp_off(layer, None) < 2


ISAAC_BARS = "77733fc93579d5fd30513b3e2df9d5540cddfa2f"     # Croissant's Isaac bars (cc68ac36, 647aa0d1), guards' pass


def test_isaac_bars_draw_as_photoshop(clone, parser, tmp_path, monkeypatch):
    """Croissant's Isaac bars (a knockout group's moved mask, Transparency Shapes Layer off, nested smart objects) draw
    as Photoshop stored them: Tainted Isaac's HP at 6 from a document saved at 10, Clot Black's with no last applied
    comp, Tainted Magdalene's deep knockout with the shapes layer on; a set_comp edit gates and reads; a bar drawn
    otherwise than stored is refused, and so is every bar on a fork that cannot draw knockout; capped at 10 even when
    its art fills the box (Uumuu's)."""
    def placed(rgba, where, box):
        out = np.zeros((box[3] - box[1], box[2] - box[0], 4), np.float32)
        out[where[1] - box[1]:where[3] - box[1], where[0] - box[0]:where[2] - box[0]] = rgba
        return np.concatenate([out[..., :3] * out[..., 3:], out[..., 3:]], axis=2) * 255
    for rel in ("Creatures/Isaac/3 Stars/Tainted_Isaac.psd", "Auxiliary/Minions/Clot_Black.psd",
                "Creatures/Isaac/3 Stars/Tainted_Magdalene.psd"):
        path = tmp_path / Path(rel).name
        path.write_bytes(at_rev(clone, ISAAC_BARS, rel))
        layer, value, box = comp_bars(PSDImage.open(str(path)))["hp"][0]
        drawn = placed(*pe.comp_render(layer, value), box)
        assert np.abs(drawn - placed(layer.numpy(), tuple(layer.bbox), box)).max() <= 2, rel
    rel = "Creatures/Isaac/3 Stars/Tainted_Isaac.psd"
    path = str(tmp_path / Path(rel).name)
    psd = PSDImage.open(path)
    from psd_tools.api.layers import TypeLayer
    monkeypatch.setattr(pe, "art_fill", lambda psd, box: 0.977)
    assert pe.stat_caps(psd) == {stat: [10] for stat in pe.STAT_FIELDS}
    layer, value, _ = comp_bars(PSDImage.open(path))["hp"][0]
    rgba, where = pe.comp_render(layer, value)
    TypeLayer._store_raster(layer, rgba * np.float32([0.9, 1, 1, 1]), where)     # stored otherwise (an effect)
    with pytest.raises(pe.Refused, match="otherwise than Photoshop"):
        pe.comp_render(layer, 4)
    edit = pe.set_comp(psd, pe.parse_card(parser, path, rel, psd), "hp", 4)
    saved = str(tmp_path / "new.psd")
    psd.save(saved, update_preview=False)
    pe.gate_bytes(path, saved, [edit])
    assert pe.parse_card(parser, saved, rel, PSDImage.open(saved))["card"]["hp"] == 4
    import commands.psd_links as pl
    monkeypatch.setattr(pl, "fork_draws_knockout", lambda: False)
    with pytest.raises(pe.Refused, match="cannot draw 'Group 2''s knockout"):
        pe.comp_render(comp_bars(PSDImage.open(path))["hp"][0][0], 4)


NO_COMP_APPLIED = "cb26aca2f52767a2d8c680a85a3d5ad26e576d08"     # Croissant's 11-12 bars (fff77760), guards' pass


def test_bars_with_no_comp_applied_last(clone, parser, tmp_path):
    """A bar whose document has no comp applied last reads its saved state from the cmls' trailing entry: Pandanoko's
    (a shape's sliding pixel mask, every comp's -1 px vector mask) on the template's path and Retro Kirby's (every
    comp's FXRefPoint) on comp_document's set a stat that re-parses; stored otherwise, either is refused."""
    from psd_tools.api.layers import TypeLayer
    for rel, stat in (("Creatures/Pandas/2 Stars/Pandanoko.psd", "hp"),
                      ("Creatures/Kirby/3 Stars/Retro_Kirby.psd", "atk")):
        path = str(tmp_path / Path(rel).name)
        Path(path).write_bytes(at_rev(clone, NO_COMP_APPLIED, rel))
        psd = PSDImage.open(path)
        assert pe.comp_custom(comp_bars(psd)[stat][0][0]) == (stat == "atk")
        edit = pe.set_comp(psd, pe.parse_card(parser, path, rel, psd), stat, 3)
        saved = str(tmp_path / "new.psd")
        psd.save(saved, update_preview=False)
        pe.gate_bytes(path, saved, [edit])
        assert pe.parse_card(parser, saved, rel, PSDImage.open(saved))["card"][stat] == 3, rel
        layer, value, _ = comp_bars(PSDImage.open(path))[stat][0]
        rgba, where = pe.comp_render(layer, value)
        TypeLayer._store_raster(layer, rgba * np.float32([1, 1, 1, 0.9]), where)
        with pytest.raises(pe.Refused, match="otherwise than Photoshop"):
            pe.comp_render(layer, 3)


BABA = ("2746abaa00679647b385787c4bb4e384b135ad87", "Creatures/Other/5 Stars/Baba.psd")


def test_bars_printing_their_value_bake(clone, parser, tmp_path):
    """Baba's bars spell 'HEALTH IS GREEN AND IS 6' (a '6' text layer in each row): a stat edit sets the comp and the
    row's digit, centred in its cell as it was, two digits too; nothing else changes (owner 11-13)."""
    path, saved = str(tmp_path / "Baba.psd"), str(tmp_path / "new.psd")
    Path(path).write_bytes(card_blob(clone, BABA[0]))
    for value in (8, 20):
        psd = PSDImage.open(path)
        edit = pe.set_comp(psd, pe.parse_card(parser, path, BABA[1], psd), "hp", value, fonts_dir=str(clone / pe.FONTS_DIR))
        digit = edit.layers[1]
        assert digit.text == str(value) and abs(sum(digit.bbox[0::2]) / 2 - 808.5) <= 3 and digit.bbox[2] < 847
        psd.save(saved, update_preview=False)
        assert [name for _, name, _ in pe.gate_bytes(path, saved, [edit])[0]] == ["6", "Health"]
        assert pe.gate_stories(PSDImage.open(path), PSDImage.open(saved), edit.stories) == edit.stories
        assert pe.parse_card(parser, saved, BABA[1], PSDImage.open(saved))["card"]["hp"] == value


ZEMER = ("a2d3064be84eebb4b9dc4cbf6cf5090ea1d5a48f", "Creatures/Hollow Knight/5 Stars/Ze'mer.psd")


def test_comps_move_layers_and_set_opacity(clone):
    """comp_document applies a comp's moves and opacity as Photoshop 2023 does (its layer states after each comp,
    allbars 2026-11-12): Ze'mer's flowers move (alpha as stored at every shown comp; its group bevel passes the check
    from fork cards-20261112d); Puzzled Cat's Speed comp 10 lists no opacity for 'Group 1 copy' (100%), comp 9 33%."""
    from psd_tools.constants import Resource

    def alpha(rgba, where, box):
        out = np.zeros((box[3] - box[1], box[2] - box[0]), np.float32)
        out[where[1] - box[1]:where[3] - box[1], where[0] - box[0]:where[2] - box[0]] = rgba[..., 3]
        return out * 255
    for layer, value, box in (bars[0] for bars in comp_bars(PSDImage.open(BytesIO(at_rev(clone, *ZEMER)))).values()):
        drawn = alpha(*pe.comp_render(layer, value), box)
        assert np.abs(drawn - alpha(layer.numpy(), layer.bbox, box)).max() <= 2, layer.name
    psd = PSDImage.open(BytesIO(at_rev(clone, NO_COMP_APPLIED, "Creatures/Other/3 Stars/Puzzled_Cat.psd")))
    layer = comp_bars(psd)["spd"][0][0]
    for value, opacity in ((10, 255), (9, 84)):
        pe.comp_render(layer, value)
        doc = PSDImage.open(BytesIO(layer.smart_object.data))
        comps = doc.image_resources.get_data(Resource.LAYER_COMPS)
        want = next(int(c[b"compID"]) for c in comps[b"list"] if str(c[b"Nm  "].value).strip("\x00 ") == str(value))
        pe.comp_document(layer, doc, comps, want, int(comps[b"lastAppliedComp"]))
        assert next(inner for inner in doc if inner.name == "Group 1 copy").opacity == opacity


CROISSANT_BARS = {"cf80568654aa0785af7de45a698d36a0e73c8c6b": "Creatures/Everhood/5 Stars/Chris_&_Jordi.psd",
                  "90b2f475f6dd704dc92f6ae5ff835b0bfcb63554": "Creatures/Other/3 Stars/Pizza.psd"}  # his 11-11, guards' pass


def test_croissants_bars_read_by_their_rows(clone, parser, tmp_path):
    """Chris & Jordi's four bars are all named Health ("Health copy 2" on the Attack row; they added up to hp 26) and
    Pizza's lie in 'Group 1', in no bars group (no stats): each reads as its row's label says, and an Attack edit sets
    the Attack row's bar."""
    from commands.card_checks import swapped
    found = {}
    for rev, rel in CROISSANT_BARS.items():
        path = str(tmp_path / Path(rel).name)
        Path(path).write_bytes(at_rev(clone, rev, rel))
        psd = PSDImage.open(path)
        found[rel] = {k: [(layer.name, v) for layer, v, _ in bars] for k, bars in comp_bars(psd).items()}
        assert swapped(psd) == []
        parsed = pe.parse_card(parser, path, rel, psd)
        assert pe.set_comp(psd, parsed, "atk", 8).layers[0].name == found[rel]["atk"][0][0]
        saved = str(tmp_path / "new.psd")
        psd.save(saved, update_preview=False)
        stats = [parsed["card"][s] for s in pe.STAT_FIELDS]
        assert [pe.parse_card(parser, saved, rel, PSDImage.open(saved))["card"][s] for s in pe.STAT_FIELDS] == \
            stats[:2] + [8] + stats[3:], rel
        found[rel]["stats"] = stats
    assert found == {
        "Creatures/Everhood/5 Stars/Chris_&_Jordi.psd": {"hp": [("Health", 7)], "def": [("Health copy", 6)],
                                                         "atk": [("Health copy 2", 7)], "spd": [("Health copy 3", 6)],
                                                         "stats": [7, 6, 7, 6]},
        "Creatures/Other/3 Stars/Pizza.psd": {"hp": [("Health", 6)], "def": [("Defense copy", 4)],
                                              "atk": [("Attack copy", 4)], "spd": [("Speed copy", 4)], "stats": [6, 4, 4, 4]}}


def test_regions_and_rows_on_mini_doomer(clone, parser):
    path = _card(clone, MINI_DOOMER)[0]
    psd = PSDImage.open(path)
    found = regions(psd, ["wind", "light", "defensive_minion"])
    stars, icons, inline = badge_layers(psd, ["wind", "light", "defensive_minion"])
    assert [tuple(s.bbox) for s in stars] == found["stars"] and len(icons) == 3 and inline == []
    parsed = pe.parse_card(parser, path, MINI_DOOMER)
    with pytest.raises(pe.Refused) as refused:
        pe.set_stat(psd, parsed, "hp", 11)
    assert refused.value.code == "stat>10"
    with pytest.raises(ValueError):
        pe.set_stat(psd, parsed, "hp", -1)
    assert found["stat_hp"] == [(359, 1199, 1174, 1285)] and found["stat_spd"] == [(359, 1577, 1174, 1663)]
    assert found["name"] == [(300, 23, 899, 114)]
    assert len(found["types"]) == 3 and len(found["stars"]) == 2
    assert {k: [d for _, d, _ in rows] for k, rows in stat_rows(psd).items()} == {"hp": [[5]], "def": [[2]], "atk": [[5]], "spd": [[5]]}
    row, = pe.template_rows(psd, "hp")
    assert row.group.name == "Hp Dark" and sorted(row.digits) == sorted(map(str, range(10))) and row.visible == [5]


def test_non_template_rows_and_titles_refuse(clone):
    cannon = PSDImage.open(_card(clone, CANNON)[0])
    with pytest.raises(pe.Refused, match="2 bar rows"):                      # idea 13's Top and Bottom (gone 2026-11-12)
        pe.template_rows(cannon, "atk")
    twins = PSDImage.open(_card(clone, "Creatures/World Of Warcraft/4 Stars/Twin_Emperors.psd")[0])
    with pytest.raises(pe.Refused) as refused:
        pe.ability_layer(twins)
    assert refused.value.code == "unsupported-card"
    assert pe.read_name(twins) == "Twin Emperors"                               # its title is named after its text


# the card makers' own bars (LAYOUT_SUPPORT.md): one card per family
LAYOUT_BARS = [
    ("Auxiliary/Minions/Bulborb Larva.psd", "hp", 2, None),                         # A: each digit a picture of the row
    ("Creatures/Isaac/3 Stars/Tainted_Isaac.psd", "hp", 7, None),                   # C: lit hearts masked to the value
    ("Auxiliary/Minions/Dark_Esau.psd", "hp", 6, None),                             # C: that mask too short to move whole
    ("Creatures/Cuphead/5 Stars/Chef_Saltbaker.psd", "hp", 9, None),                # B: a dark exposure, a marker named
    ("Auxiliary/Minions/Clot_Black.psd", "atk", 3, None),                           # D: lit cells "0" and the value
    ("Items/Active/3 Stars/Blank_Card.psd", "hp", 7, None),                         # D: lit and dark pairs named 1-10
    ("Creatures/Everhood/3 Stars/Zigg.psd", "hp", 6, None),                         # E: cells lit and dark by their style
]


@pytest.mark.parametrize("rel, stat, value, note", LAYOUT_BARS)
def test_layout_bars_follow_the_card(clone, parser, rel, stat, value, note):
    """set_stat on each bar family: the row then reads the value as the parser does, every change declared per layer."""
    psd = PSDImage.open(_card(clone, rel)[0])
    parsed = pe.parse_card(parser, _card(clone, rel)[0], rel, psd)
    edit = pe.set_stat(psd, parsed, stat, value)
    assert pe._row_reads(stat_rows(psd)[stat][0][0]) == value and edit.region
    assert bool(note) == bool(edit.notes) and (not note or note in edit.notes[0])
    assert all(spec is not None for _, spec in edit.bar)


def test_dirty_box_bounds_the_untouched_gate(clone, parser, monkeypatch):
    """K-1: gate_dirty renders only dirty_box(old, new) and the regions (none on an untouched copy, inside the canvas on
    a stat edit, checked whole by PSD_DIRTY_VERIFY; old's box in a thread of its own the same), the whole canvas on a
    reorder."""
    path = _card(clone, MINI_DOOMER)[0]
    old, raw = PSDImage.open(path), Path(path).read_bytes()
    new = pe.edit_copy(old, raw)
    assert pe.dirty_box(old, new) is None
    assert pe._effect_margin(next(l for l in old if l.name == "Text")) == (18, False)    # a solid stroke reads no box
    edit = pe.set_stat(new, pe.parse_card(parser, path, MINI_DOOMER, old), "hp", 8)
    box, whole = pe.dirty_box(old, new), (0, 0, old.width, old.height)
    assert box and box != whole and environ["PSD_DIRTY_VERIFY"] == "1"
    shown = pe.gate_dirty(old, new, [edit])
    monkeypatch.setattr(pe, "OLD_BESIDE", True)
    assert np.array_equal(pe.gate_dirty(old, new, [edit]), shown)
    new = pe.edit_copy(old, raw)
    new[0].move_to(new, index=1)
    assert pe.dirty_box(old, new) == whole


BARS_FIX = "e401c98c"       # TTSCardMaker: Clot Black's HP dark hearts 1-2, Minecraft Panda's dark strips in their rows
CLOT_BLACK, PANDA = "Auxiliary/Minions/Clot_Black.psd", "Creatures/Pandas/2 Stars/Minecraft_Panda.psd"


def test_layout_bars_refuse_what_they_lack(clone, parser):
    """A cell with no dark picture refuses (Clot Black's HP 2 to 1), and a row that would show none says what to add
    (Minecraft Panda's 0)."""
    for rel, stat, value, why in ((CLOT_BLACK, "hp", 1, "cell 2 of 'hp' has no dark picture"),
                                  (PANDA, "hp", 0, "'Darks' would show no cell, and a row showing none has no value")):
        psd = PSDImage.open(_card(clone, rel)[0])
        with pytest.raises(pe.Refused, match=why):
            pe.set_stat(psd, pe.parse_card(parser, _card(clone, rel)[0], rel, psd), stat, value)


def _counted_card(hidden: int = 0, stats=("hp",)) -> PSDImage:
    """Two forms' stats as squares counted (Computer Virus's): row "1" shows 3 (and `hidden` more), row "2" shows 5."""
    from psd_tools.api.layers import PixelLayer
    psd = PSDImage.new("RGB", (400, 200 * len(stats)))
    psd.append(PixelLayer.frompil(Image.new("RGB", psd.size, (20, 20, 60)), psd, "Back"))
    bars = psd.create_group(name="Stats Bars")
    for at, stat in enumerate(stats):
        group = bars.create_group(name=stat)
        for row, (shown, top) in enumerate(((3, 40 + 200 * at), (5, 100 + 200 * at)), 1):
            squares = []
            for k in range(1, shown + (hidden if row == 1 else 0) + 1):
                squares.append(PixelLayer.frompil(Image.new("RGB", (30, 30), (0, 200, 0)), psd, str(k), top=top, left=20 + 50 * (k - 1)))
                squares[-1].visible = k <= shown
            group.create_group(squares, name=str(row))
    return psd


def test_counted_pictures_follow_the_value():
    """A row of pictures counted: down hides, up shows its hidden ones, then copies along the pitch as far as the stat's
    rows reach; 0 and past that reach refuse."""
    for hidden, value, shown, copied in ((0, 2, 2, 0), (1, 4, 4, 0), (0, 5, 5, 2)):
        psd = _counted_card(hidden)
        edit = pe.set_stat(psd, {"card": {"hp": 3}}, "hp", value)
        row = next(g for g, _, _ in stat_rows(psd)["hp"] if g.name == "1")
        assert pe._row_reads(row) == value and sum(layer.visible for layer in row) == shown
        assert len(edit.icons.done if edit.icons else []) == copied and edit.region
        assert [layer.bbox[0] for layer in row if layer.visible] == [20 + 50 * k for k in range(shown)]
    for value, why in ((0, "would show no picture"), (6, "has room for 5 pictures")):
        with pytest.raises(pe.Refused, match=why):
            pe.set_stat(_counted_card(), {"card": {"hp": 3}}, "hp", value)


def test_id_less_layers_match_by_place():
    """Layers with no id (Computer Virus's rows): matched by place while both sides list the same ids, so a stat edit's
    box is its square (PSD_DIRTY_VERIFY renders whole); a square removed: the whole canvas."""
    buf = BytesIO()
    _counted_card().save(buf)
    old, raw = PSDImage.open(BytesIO(buf.getvalue())), buf.getvalue()
    row = lambda psd: next(g for g, _, _ in stat_rows(psd)["hp"] if g.name == "1")
    assert [layer.layer_id for layer in row(old)] == [-1] * 3
    new = pe.edit_copy(old, raw)
    edit = pe.set_stat(new, {"card": {"hp": 3}}, "hp", 2)
    assert pe.dirty_box(old, new) == edit.region == (120, 40, 150, 70) and environ["PSD_DIRTY_VERIFY"] == "1"
    pe.gate_dirty(old, new, [edit])
    new = pe.edit_copy(old, raw)
    row(new).remove(row(new)[0])
    assert pe.dirty_box(old, new) == (0, 0, old.width, old.height)


def test_own_displays_cap_the_edit():
    """A card's own display (owner 2026-11-08): each creature's counted row caps its stat at its room, and classify
    refuses past it (never website only); other own bars cap at 10."""
    psd = _counted_card(stats=pe.STAT_FIELDS)
    assert pe.count_room(psd, next(g for g, _, _ in stat_rows(psd)["hp"] if g.name == "1")) == 5
    assert pe.stat_caps(psd) == {stat: [5, 5] for stat in pe.STAT_FIELDS}
    first, second = dict.fromkeys(pe.STAT_FIELDS, 3), dict.fromkeys(pe.STAT_FIELDS, 5)
    parsed = {"card": {**first, "creatures": [first, second]}}
    out = pe.classify(parsed, {"hp": 6, "atk": 5}, psd)
    assert out.jobs == {"atk": 5} and not out.site and [r.why for r in out.refusals] == ["hp 6: its HP row has room for 5 pictures"]
    out = pe.classify(parsed, {"creatures": [first, {**second, "def": 6}]}, psd)
    assert [r.why for r in out.refusals] == ["creatures: def 6: creature 2's DEF row has room for 5 pictures"]
    assert pe.cap_why("spd", 11, 10) == "spd 11: its bars show up to 10"


def test_layout_bars_bake_what_was_added(clone, parser, tmp_path):
    """With those added (BARS_FIX) both bake and come home as drawn: Clot Black's cells past its dark strip in the
    region, 1 -> 0 -> 2 reading 2 (not 3: the old value's name dropped); Minecraft Panda's 0, then 3 (review 2026-10-26:
    its 0 is its "0" strip's, no cell's, so lit cell 2 came back still "2": 5), then 10 and down from it."""
    for rel, stat, values in ((CLOT_BLACK, "hp", (1, 0, 2)), (PANDA, "def", (0, 3, 10, 2))):
        path = tmp_path / Path(rel).name
        path.write_bytes(at_rev(clone, BARS_FIX, rel))
        path = str(path)
        start = PSDImage.open(path)
        box = tuple(pe.stat_rows(start)[stat][0][0].bbox)
        for k, value in enumerate(values):
            out = str(tmp_path / f"{Path(rel).stem}{k}.psd")
            edit, psd, parsed = _edit_saved(parser, path, rel, stat, value, out)
            assert parsed["card"][stat] == value, (rel, value)
            if k == 0:
                pe.gate_dirty(PSDImage.open(path), psd, [edit])
            path = out
        render = lambda psd: np.asarray(psd.composite(viewport=box, ignore_preview=True, apply_icc=False)
                                        .convert("RGB")).astype(int)
        assert np.abs(render(psd) - render(start)).max() <= 2, rel


CLOT_GOLD, GOLD_SPARES = "Auxiliary/Minions/Clot_Gold.psd", "e29ab18c"    # TTSCardMaker: two spare HP series (E2)


def test_a_series_hidden_in_every_cell_never_shows(clone, parser, tmp_path):
    """E2: Clot Gold's HP cells carry two spare pictures hidden in every cell: 2 -> 5 lights the gold hearts alone, and
    2 -> 0 -> 2 and 2 -> 10 -> 3 come back with each cell's own lit and dark pictures (at 0 the lit series is the one
    another row shows, at 10 the dark)."""
    path = tmp_path / "Clot_Gold.psd"
    path.write_bytes(at_rev(clone, GOLD_SPARES, CLOT_GOLD))

    def cells(psd) -> list:
        group = stat_rows(psd)["hp"][0][0]
        found = pe._cells(group, pe._bar_box(psd, group, "hp", pe._bar_layer(psd, group, "hp")))
        return [[layer.visible for layer in sorted(cell, key=group.index)] for cell in found]
    lit, dark = [False, False, False, True], [False, False, True, False]
    assert cells(PSDImage.open(str(path))) == [lit] * 2 + [dark] * 8
    psd = PSDImage.open(str(path))
    pe.set_stat(psd, pe.parse_card(parser, str(path), CLOT_GOLD, psd), "hp", 5)
    assert cells(psd) == [lit] * 5 + [dark] * 5
    for chain, want in (((0, 2), 2), ((10, 3), 3)):
        at = str(path)
        for k, value in enumerate(chain):
            out = str(tmp_path / f"gold_{chain[0]}_{k}.psd")
            _, psd, parsed = _edit_saved(parser, at, CLOT_GOLD, "hp", value, out)
            assert parsed["card"]["hp"] == value
            at = out
        assert cells(psd) == [lit] * want + [dark] * (10 - want), chain


def test_numbered_cells_bake(clone, parser, tmp_path):
    """Skeleton Mate's and Grimora's bars, painted into the art until TTSCardMaker 80466bbe (numbered cells 1-10, lit over
    dark): every stat's edit bakes and reads back."""
    for rel in ("Auxiliary/Minions/Skeleton_Mate.psd", "Creatures/Other/3 Stars/Grimora.psd"):
        path = tmp_path / Path(rel).name
        path.write_bytes(at_rev(clone, "80466bbe", rel))
        psd = PSDImage.open(str(path))
        parsed, before = pe.parse_card(parser, str(path), rel, psd), pe.record_map(psd)
        want = {stat: parsed["card"][stat] % 10 + 1 for stat in pe.STAT_FIELDS}
        edits = [pe.set_stat(psd, parsed, stat, value) for stat, value in want.items()]
        for edit in edits:
            if edit.icons is not None:
                pe.index_icons(edit, before, pe.record_map(psd))
        saved = str(tmp_path / ("new_" + path.name))
        psd.save(saved, update_preview=False)
        pe.gate_bytes(str(path), saved, edits)
        card = pe.parse_card(parser, saved, rel)["card"]
        assert {stat: card[stat] for stat in want} == want, rel


# Lane 2 (owner 2026-10-26): a stat's several rows, split cells, numbered layers, moved edges
LANE2_BARS = [
    ("Creatures/Kirby/3 Stars/Pix.psd", "def", 7),                          # creature 1's row "1" (R3)
    ("Creatures/Kirby/3 Stars/Pix.psd", "hp", 3),                           # its one HP mask over three creatures' rows (R1)
    ("Creatures/World Of Warcraft/4 Stars/Twin_Emperors.psd", "hp", 5),     # the shared health row (R1)
    ("Creatures/Hollow Knight/2 Stars/False_Knight.psd", "atk", 2),         # lit "Filled" over dark "Empty" cells (R2)
    ("Creatures/Isaac/3 Stars/Tainted_Lazarus.psd", "spd", 9),              # Light and Spd Dark named 1-10 (numbered layers)
    ("Items/Active/2 Stars/Dirty_Bed.psd", "def", 3),                       # lit by look, cell 1 copied from its HP row (R6)
    ("Creatures/Other/2 Stars/Slugcat.psd", "hp", 10),                      # an edge moved to the bar's end (R4)
]


def test_lane2_bars_read_back(clone, parser, tmp_path):
    """Each edit saved and re-parsed reads the value (creature 1's on a card of several), its layer changes as declared
    (gate_bytes, a copied cell included)."""
    for rel, stat, value in LANE2_BARS:
        path = _card(clone, rel)[0]
        psd = PSDImage.open(path)
        parsed, before = pe.parse_card(parser, path, rel, psd), pe.record_map(psd)
        edit = pe.set_stat(psd, parsed, stat, value)
        if edit.icons is not None:
            pe.index_icons(edit, before, pe.record_map(psd))
        saved = str(tmp_path / Path(rel).name)
        psd.save(saved, update_preview=False)
        pe.gate_bytes(path, saved, [edit])
        assert pe.parse_card(parser, saved, rel)["card"][stat] == value, rel


def _edit_saved(parser, path, rel, stat, value, out):
    """set_stat on the PSD at path, saved to out and re-parsed: (the Edit, the saved PSD reopened, its parse)."""
    psd = PSDImage.open(path)
    edit = pe.set_stat(psd, pe.parse_card(parser, path, rel, psd), stat, value)
    psd.save(out, update_preview=False)
    return edit, PSDImage.open(out), pe.parse_card(parser, out, rel)


LANE2_CHAINS = [
    ("Creatures/Kirby/3 Stars/Pix.psd", "hp", (3, 10, 6)),                          # the moved tall mask found again
    ("Creatures/World Of Warcraft/4 Stars/Twin_Emperors.psd", "hp", (5, 10, 2)),    # an edge moved to the bar's end and back
    ("Creatures/Other/2 Stars/Slugcat.psd", "def", (0, 5)),                         # from 0
    ("Items/Active/2 Stars/Dirty_Bed.psd", "def", (3, 0)),                          # one dark picture per cell again
]


def test_lane2_bars_edit_again(clone, parser, tmp_path):
    """A Lane 2 bar edited again from its own output (review 2026-10-26: Pix, Twin Emperors and Slugcat refused every next
    value): each step reads back, the bar's art stays where it is, Dirty Bed's cell 1 shows one dark picture."""
    art = lambda psd: sorted(tuple(layer.bbox) for layer in psd.descendants() if layer.kind == "pixel"
                             and layer.bbox[2] - layer.bbox[0] > psd.width / 3)
    for rel, stat, values in LANE2_CHAINS:
        path = _card(clone, rel)[0]
        drawn = art(PSDImage.open(path))
        for k, value in enumerate(values):
            out = str(tmp_path / f"{Path(rel).stem}{k}.psd")
            _, psd, parsed = _edit_saved(parser, path, rel, stat, value, out)
            assert parsed["card"][stat] == value, (rel, value)
            path = out
        assert art(psd) == drawn, rel           # the bar's art stays (at 10 Pix's and Twin Emperors' moved off the bar)
    cell1 = [layer for layer in stat_rows(psd)["def"][0][0] if layer.is_visible() and layer.kind == "smartobject"
             and layer.bbox[0] < 440]
    assert len(cell1) == 1


def test_bar_edges_hold_over_a_chain(clone, parser, tmp_path):
    """Twin Emperors' HP (2026-10-26): 5 -> 10 -> 2 -> 7 comes back as drawn (the strict plan's template edges left a
    2 px seam at cell 8), and HP 1 lights one cell (its "1" mask's middle row has a gap: it lit two)."""
    rel = "Creatures/World Of Warcraft/4 Stars/Twin_Emperors.psd"
    original = PSDImage.open(_card(clone, rel)[0])
    (row, _, box), = pe.bar_rows(original, "hp")[0]
    render = lambda psd: np.asarray(psd.composite(viewport=box, ignore_preview=True, apply_icc=False)
                                    .convert("RGB")).astype(int)
    path = _card(clone, rel)[0]
    for k, value in enumerate((5, 10, 2, 7)):
        out = str(tmp_path / f"te{k}.psd")
        _, psd, parsed = _edit_saved(parser, path, rel, "hp", value, out)
        assert parsed["card"]["hp"] == value
        path = out
    assert np.abs(render(psd) - render(original)).max() <= 2
    starts = [box[0], *sorted(pe._digit_edges(row).values()), box[2]]
    centres = [(a + b) // 2 - box[0] for a, b in zip(starts, starts[1:])]
    shade = lambda image: [image[:, x - 5:x + 5].mean() for x in centres]
    seven = shade(render(original))             # 7 lit cells, 3 dark
    cut = (min(seven[:7]) + max(seven[7:])) / 2
    _, one, _ = _edit_saved(parser, _card(clone, rel)[0], rel, "hp", 1, str(tmp_path / "te_1.psd"))
    assert [k for k, s in enumerate(shade(render(one)), 1) if s > cut] == [1]


def test_numbered_layers_go_down_too(clone, parser, tmp_path):
    """Numbered layers 1-10 with no dark picture (owner 2026-10-26): Tainted Lazarus with its Dead Laz and dark rows
    taken out, its 'Light' layers in their group or straight in the stat's: a decrease hides the layers past the value."""
    rel = "Creatures/Isaac/3 Stars/Tainted_Lazarus.psd"
    for variant in ("group", "flat"):
        psd = PSDImage.open(_card(clone, rel)[0])
        psd.remove(next(layer for layer in psd if layer.name == "Dead Laz"))
        bars = next(layer for layer in next(layer for layer in psd if layer.name == "Laz") if layer.name == "Heart Bars")
        for row in bars:
            row.remove(next(layer for layer in row if layer.name.lower().endswith("dark")))
            if variant == "flat":
                light = next(layer for layer in row if layer.name == "Light")
                kids, at = list(light), row.index(light)
                for kid in kids:
                    light.remove(kid)
                row.remove(light)
                for n, kid in enumerate(kids):
                    row.insert(at + n, kid)
        path = str(tmp_path / f"{variant}.psd")
        psd.save(path)
        _, saved, parsed = _edit_saved(parser, path, rel, "hp", 3, str(tmp_path / f"{variant}3.psd"))
        assert parsed["card"]["hp"] == 3
        _, _, parsed = _edit_saved(parser, str(tmp_path / f"{variant}3.psd"), rel, "hp", 9, str(tmp_path / f"{variant}9.psd"))
        assert parsed["card"]["hp"] == 9


def test_split_cells_borrow_the_dark_look(clone, parser, tmp_path):
    """False Knight's DEF at 10 has no dark cell showing: from 10 its newly dark cells take the look of another row's
    (review 2026-10-26: they showed navy), and back at 10 its dark row is hidden again, as the card had it."""
    rel = "Creatures/Hollow Knight/2 Stars/False_Knight.psd"
    sig = lambda layer: sorted((bytes(key), layer.tagged_blocks[key].tobytes()) for key in pe.EFFECT_BLOCKS
                               if key in layer.tagged_blocks)
    _, psd, parsed = _edit_saved(parser, _card(clone, rel)[0], rel, "def", 4, str(tmp_path / "fk4.psd"))
    rows = {group.name: group for group, _, _ in stat_rows(psd)["def"]}
    last = lambda stat: max((layer for group, _, _ in stat_rows(psd)[stat] if group.name == "Empty" for layer in group),
                            key=lambda layer: layer.bbox[0])          # a dark cell past the row's value (HP 3, ATK 6)
    dark = sorted(rows["Empty"], key=lambda layer: layer.bbox[0])
    assert parsed["card"]["def"] == 4 and rows["Empty"].visible
    assert sig(dark[4]) in (sig(last("hp")), sig(last("atk"))) and all(sig(layer) == sig(dark[4]) for layer in dark[5:])
    _, psd, parsed = _edit_saved(parser, str(tmp_path / "fk4.psd"), rel, "def", 10, str(tmp_path / "fk10.psd"))
    assert parsed["card"]["def"] == 10 and not {g.name: g for g, _, _ in stat_rows(psd)["def"]}["Empty"].visible


def test_layout_bar_bakes_and_the_guards_export_it(clone, parser, chart, tmp_path):
    """Tainted Isaac's hp through apply_jobs and every gate (gate_bytes takes the redrawn mask and the rename), and the push
    guards' PNG check (png_export) draws the same PNG from the saved PSD: an exposure's change is where its mask is."""
    from commands import png_export
    rel = "Creatures/Isaac/3 Stars/Tainted_Isaac.psd"
    parsed, baked = _bake(clone, parser, rel, {"hp": 7}, tmp_path, chart)
    assert baked.reparse["card"]["hp"] == 7 and [fields for _, _, fields in baked.records] == [["blocks", "channels", "mask", "mask_box", "name"]]
    found = png_export.export(PSDImage.open(_card(clone, rel)[0]), PSDImage.open(baked.psd_path), Image.open(_card(clone, rel)[1]))
    assert found.outcome == "re-exported"
    assert not (np.asarray(found.image.convert("RGB"), dtype=int) - np.asarray(Image.open(baked.png_path).convert("RGB"), dtype=int)).any()


def test_title_layer_is_the_one_the_parser_reads(clone, parser):
    """name_layer takes the one layer PSDParser.title_layers reads, wherever the card keeps it (NEXT_IDEAS 5b A): a title
    named after the card under Text, a Name layer at the root. Two Name layers (an epithet) or a Name beside layers
    printing the rest of the title refuse: a bake would write the whole title into one piece (the website edits each
    box)."""
    bone = PSDImage.open(_card(clone, BONE)[0])
    assert pe._no_title(bone) == "title layer named 'Wham Bam Bone', not Name, the card's name or its text"
    assert pe.name_layer(bone).name == "Wham Bam Bone"                           # named after its text
    assert pe.name_layer(bone, card_name(BONE)).name == "Wham Bam Bone" and pe.read_name(bone, card_name(BONE)) == "Wham Bam Bone"
    parsed = pe.parse_card(parser, _card(clone, BONE)[0], BONE)
    assert pe.classify(parsed, {"name": "Wham Bam Bones"}, bone).jobs == {"name": "Wham Bam Bones"}
    virus = PSDImage.open(_card(clone, VIRUS)[0])
    assert pe.name_layer(virus).parent is virus and pe.read_name(virus) == "Computer Virus appears!"
    for rel, why in ((AZAMOTH_KING, "the title is split over 2 layers: edit each box on the website"),
                     (CANNON, "the title is split over several layers: edit each box on the website")):
        psd = PSDImage.open(_card(clone, rel)[0])
        with pytest.raises(pe.Refused, match=why) as refused:
            pe.name_layer(psd, card_name(rel))
        assert refused.value.code == "unsupported-card" and pe.read_name(psd, card_name(rel)) is None
        parsed = pe.parse_card(parser, _card(clone, rel)[0], rel)
        assert [r.why for r in pe.classify(parsed, {"name": "Azamoth"}, psd).refusals] == [why]


def test_a_split_titles_parts_named_name(clone, parser, tmp_path):
    """The split-title convention (owner 2026-11-08): every part named Name, read in reading order, lower lines stacked
    under the title region too (Knight Lost A Lot's 'A' and 'Lot'). Renamed so, a card reads as before, no standards note
    is left and a whole-name edit refuses plainly (each part has its box); a hidden extra title is never a part."""
    import commands.card_standards as cs
    for rel, names in ((CANNON, ["Eradicator", "Royal"]), (KNIGHT, ["Knight", "Lost", "A", "Lot"])):
        old, new = _card(clone, rel)[0], str(tmp_path / Path(rel).name)
        before = PSDImage.open(old)
        texts = [layer for layer in before.descendants() if layer.kind == "type"]
        title = pe.PSDParser.title_parts(before, texts, card_name(rel))[0]
        parts = [layer.layer_id for layer in title]
        assert cs.rule_part_names(before, Path(rel).stem) is not None
        assert sorted(layer.name for layer in title if layer.name != "Name") == sorted(names)
        for layer in title:                                                 # renamed so (the 11-08 pass)
            layer.name = "Name"
        pe.save_psd(before, new)
        after = PSDImage.open(new)
        texts = [layer for layer in after.descendants() if layer.kind == "type"]
        assert [layer.layer_id for layer in pe.PSDParser.title_parts(after, texts, card_name(rel))[0]] == parts
        assert {layer.name for layer in pe.PSDParser.title_layers(after, texts, card_name(rel))} == {"Name"}
        assert pe.parse_card(parser, new, rel)["card"] == pe.parse_card(parser, old, rel)["card"]
        assert cs.rule_part_names(after, Path(rel).stem) is None and cs.rule_name(after, Path(rel).stem) is None
        with pytest.raises(pe.Refused, match=f"split over {len(parts)} layers: edit each box on the website"):
            pe.name_layer(after, card_name(rel))
    psd = PSDImage.open(new)                                                # a box edit running into the next part refuses
    record = pe.card_parts(psd, rel, card_name(rel), parser)
    first = record["title"][0]
    with pytest.raises(pe.Refused, match=r"title part 1/4 .* would run into 'Lost', another part of the title"):
        pe.set_parts(psd, {str(first["id"]): {"text": "Knight\nKnight\nKnight"}}, record, str(clone / pe.FONTS_DIR),
                     card=card_name(rel), parser=parser, original=PSDImage.open(new))
    king = PSDImage.open(_card(clone, "Creatures/Other/2 Stars/Stubborn_King.psd")[0])     # its hidden 'Name copy': no part
    texts = [layer for layer in king.descendants() if layer.kind == "type"]
    assert {layer.name for layer in pe.PSDParser.title_parts(king, texts, "Stubborn King")[0]} == {"Name"}


def test_a_title_named_after_the_card_outside_text(clone, parser):
    """With no title under Text (55 status effects and 3 creatures without a Text group, 3 Hollow Knight titles beside
    it), the title is the visible text layer named after the card in the title region, at the root or in any group;
    letters and digits decide ('Mr. Jawsum' on Mr Jawsum). The parser reads the same layer."""
    for rel, path, title in ((AFRAID, "Afraid", "Afraid"), (JAWSUM, "Group 3/Group 2/Mr. Jawsum", "Mr. Jawsum"),
                             (SOUL_MASTER, "Soul Master", "Soul Master")):
        psd_path = _card(clone, rel)[0]
        psd = PSDImage.open(psd_path)
        layer = pe.name_layer(psd, card_name(rel))
        assert _layer_path(layer) == path and pe.read_name(psd, card_name(rel)) == title
        parsed = pe.parse_card(parser, psd_path, rel)
        assert parsed["card"].get("display_name") == (None if title == card_name(rel) else title)
        assert pe.classify(parsed, {"name": title}, psd).redundant == ["name"]
        assert pe.classify(parsed, {"name": title + "s"}, psd).jobs == {"name": title + "s"}
    assert pe._no_title(PSDImage.open(_card(clone, AFRAID)[0])) == "no Text group"


class _Fake:
    """A layer or group with what the title finder reads (bbox 100 px tall from top)."""
    def __init__(self, name, top=0, kind="type", visible=True, children=(), text=None):
        self.name, self.kind, self.visible, self.text = name, kind, visible, name if text is None else text
        self.bbox, self.parent, self.children, self.height = (0, top, 400, top + 100), None, list(children), 1000
        for child in self.children:
            child.parent = self

    def is_visible(self):
        return self.visible

    def is_group(self):
        return self.kind == "group"

    def __iter__(self):
        return iter(self.children)

    def descendants(self):
        for child in self.children:
            yield child
            if child.is_group():
                yield from child.descendants()


def _layer_path(layer) -> str:
    """"Group/Sub/Layer" by name, a real layer's or a _Fake's."""
    names = []
    while layer.parent is not None:
        names.append(layer.name)
        layer = layer.parent
    return "/".join(reversed(names))


def test_the_title_outside_text_is_the_single_visible_candidate():
    """Outside Text, only visible text layers in the title region named after the card are candidates; two refuse (a
    bake would change one), and a Name or a layer under Text named after the card still comes first."""
    def found(*layers):
        psd = _Fake("", kind="group", children=layers)
        texts = [layer for layer in psd.descendants() if layer.kind == "type"]
        return [_layer_path(layer) for layer in pe.PSDParser.title_layers(psd, texts, "Mr Jawsum")]
    assert found(_Fake("Mr. Jawsum", 20)) == ["Mr. Jawsum"]
    assert found(_Fake("Group", kind="group", children=[_Fake("MR JAWSUM", 20)])) == ["Group/MR JAWSUM"]
    assert found(_Fake("Mr Jawsum", 500)) == []                                 # below the title region
    assert found(_Fake("Mr Jawsum", 20, visible=False), _Fake("Mr Jawsum", 20, kind="pixel")) == []
    assert found(_Fake("Mr Jaws", 20), _Fake("Jawsum", 20)) == []                # named after part of it
    assert found(_Fake("Mr Jawsum", 20), _Fake("Text", kind="group", children=[_Fake("Name", 30)])) == ["Text/Name"]
    assert found(_Fake("Mr Jawsum", 20), _Fake("Text", kind="group", children=[_Fake("Mr Jawsum", 600)])) == ["Text/Mr Jawsum"]
    two = _Fake("", kind="group", children=[_Fake("Mr Jawsum", 20), _Fake("Group", kind="group", children=[_Fake("Mr. Jawsum", 40)])])
    with pytest.raises(pe.Refused, match="split over 2 layers"):
        pe.name_layer(two, "Mr Jawsum")
    assert pe.read_name(two, "Mr Jawsum") is None


def test_ability_layer_wherever_the_card_keeps_it(clone):
    """ability_layer takes the single visible Ability layer in any group or at the root (NEXT_IDEAS 5b A: 92 cards keep it
    outside the Text group); its FX layers go directly above its top-level group, the layer itself at the root."""
    marx = PSDImage.open(_card(clone, MARX)[0])
    layer = pe.ability_layer(marx)
    assert layer.parent is marx and pe._top(layer) is layer
    assert [fx.name for fx in pe.fx_layers(marx, layer)] == ["Ability FX: Glued"]
    doomer = PSDImage.open(_card(clone, MINI_DOOMER)[0])
    assert pe._top(pe.ability_layer(doomer)) is pe._text_group(doomer)


def test_a_title_named_after_its_own_text(clone, parser):
    """The last rule (owner, 2026-10-23: where the title sits is the developer's): a visible layer in the title region
    named after its own text, as Photoshop names a new text layer, when nothing else is found. Papyrus prints 'The
    Great Papyrus' and Sans 'snas.' (the live bake's two refusals of b22f4cc4): parser and bake read that layer, and
    the website's edits asking for those titles are redundant. Several such layers (Knight Lost A Lot's stacked words)
    are no own-text title: rule P reads them by place, one box each."""
    for rel, title in ((PAPYRUS, "The Great Papyrus"), (SANS, "snas.")):
        psd_path = _card(clone, rel)[0]
        psd = PSDImage.open(psd_path)
        layer = pe.name_layer(psd, card_name(rel))
        assert _layer_path(layer) == "Text/" + title and pe.read_name(psd, card_name(rel)) == title
        parsed = pe.parse_card(parser, psd_path, rel)
        assert parsed["card"]["display_name"] == pe.shown_name(parsed) == title
        assert pe.classify(parsed, {"name": title}, psd).redundant == ["name"]
        assert pe.classify(parsed, {"name": title + "s"}, psd).jobs == {"name": title + "s"}
    psd_path = _card(clone, KNIGHT)[0]
    parsed = pe.parse_card(parser, psd_path, KNIGHT)
    assert parsed["card"].get("display_name") is None and pe.shown_name(parsed) == "Knight Lost A Lot"
    assert [r.why for r in pe.classify(parsed, {"name": "Knight Lost A Lot"}, PSDImage.open(psd_path)).refusals] == []
    assert [r.why for r in pe.classify(parsed, {"name": "Knight Lost"}, PSDImage.open(psd_path)).refusals] == ["the title is split over 4 layers: edit each box on the website"]


def test_own_text_is_the_last_rule():
    """Only when no Name and no layer named after the card is found, and only the one visible text layer in the title
    region named after its text, letters and digits alike ('SNAS' printing 'snas.')."""
    def found(*layers):
        psd = _Fake("", kind="group", children=layers)
        texts = [layer for layer in psd.descendants() if layer.kind == "type"]
        return [_layer_path(layer) for layer in pe.PSDParser.title_layers(psd, texts, "Sans")]
    assert found(_Fake("Text", kind="group", children=[_Fake("snas.", 20)])) == ["Text/snas."]
    assert found(_Fake("SNAS", 20, text="snas.\r")) == ["SNAS"]
    assert found(_Fake("snas.", 500)) == [] and found(_Fake("snas.", 20, visible=False)) == []
    assert found(_Fake("Layer 1", 20, text="snas.")) == [] and found(_Fake("-", 20)) == []    # named otherwise; no letters
    assert found(_Fake("Knight", 20), _Fake("Lost", 60)) == []                  # several: none
    assert found(_Fake("snas.", 20), _Fake("Text", kind="group", children=[_Fake("Name", 30, text="Sans")])) == ["Text/Name"]
    assert found(_Fake("snas.", 20), _Fake("Sans", 40, text="the skeleton")) == ["Sans"]      # named after the card first
    stacked = _Fake("", kind="group", children=[_Fake("Text", kind="group", children=[_Fake("Knight", 20), _Fake("Lost", 60)])])
    with pytest.raises(pe.Refused, match="split over 2 layers"):                # rule P reads both (one box each)
        pe.name_layer(stacked, "Knight Lost A Lot")


TITLES_BY_PLACE = [   # rule P: (card, the title layers' names); no other rule finds their titles
    ("Creatures/Other/5 Stars/Alex_YIIK.psd", ["this card fucking sucks"]),
    ("Auxiliary/Minions/Lorian.psd", ["Twin Princes"]),
    ("Creatures/Souls/5 Stars/Lothric.psd", ["Twin Princes"]),
    ("Items/Heal/2 Stars/Thunder_Thighs.psd", ["Supper"]),
    ("Creatures/Kirby/3 Stars/Dark_Matter_Swordsman.psd", ["Dark Matter ", "Swordsman"]),
    ("Creatures/Everhood/5 Stars/Chris_&_Jordi.psd", ["Knight copy", "Knight copy 2", "Knight"]),
    (KNIGHT, ["Knight", "Lost", "A", "Lot"]),                                  # two lines past the title region, stacked
]


def test_titles_by_place(clone, parser):
    """Rule P, the last: the text under Text in the title region and the lines stacked under it (same face and size),
    names and words aside; never where another rule finds a title or on a picture title."""
    for rel, names in TITLES_BY_PLACE:
        psd_path = _card(clone, rel)[0]
        psd = PSDImage.open(psd_path)
        texts = [layer for layer in psd.descendants() if layer.kind == "type"]
        found = pe.PSDParser.title_layers(psd, texts, card_name(rel))
        assert [layer.name for layer in found] == names, rel
        assert pe.name_key(" ".join(pe.title_text(layer.text) for layer in found)) == pe.name_key(card_name(rel))
        assert pe.parse_card(parser, psd_path, rel)["card"].get("display_name") == ("Thunder thighs" if "Thunder" in rel else None)
    for rel in ("Creatures/Other/5 Stars/Baba.psd", BONE):                    # a picture title; a title by its name
        psd = PSDImage.open(_card(clone, rel)[0])
        texts = [layer for layer in psd.descendants() if layer.kind == "type"]
        assert [layer.name for layer in pe.PSDParser.title_layers(psd, texts, card_name(rel))] == ([] if "Baba" in rel else ["Wham Bam Bone"])
    def found(*layers):
        psd = _Fake("", kind="group", children=[_Fake("Text", kind="group", children=list(layers))])
        texts = [layer for layer in psd.descendants() if layer.kind == "type"]
        return [layer.name for layer in pe.PSDParser.title_layers(psd, texts, "Card")]
    assert found(_Fake("Layer 1", 20, text="Card")) == ["Layer 1"]
    assert found(_Fake("Layer 1", 500)) == [] and found(_Fake("Ability", 20, text="Deal 2.")) == [] and found(_Fake("Layer 1", 20, text=" ")) == []


def test_gate_bytes_refuses_a_renamed_title(monkeypatch):
    """A text edit never renames its layer (the rename-along of a title named after its text: gone 2026-11-12)."""
    files = {"old": [_record("Text"), _record("snas.")],
             "new": [_record("Text"), _record("sans.", channels=((-1, 5), (0, 5), (1, 5), (2, 5)))]}
    monkeypatch.setattr(pe, "layer_records", lambda path: [dict(r) for r in files[path]])
    with pytest.raises(pe.Refused, match="changed channels, name"):
        pe.gate_bytes("old", "new", [pe.Edit("name", "snas.", "sans.", [], [1], None)])


def test_a_title_or_ability_printed_twice_refuses(clone):
    """Another visible text layer printing the same words refuses (Tainted Eden's glitch copies of its title, SOMETHING's
    two offset copies of its ability): a bake would change one and leave the copies (a plain ability edit there goes
    through set_parts, which edits them too). An empty Ability is none (11-13: Anubisath's, beside an empty 'Layer 1')."""
    with pytest.raises(pe.Refused, match="the title is printed again by 'Name copy'") as refused:
        pe.name_layer(PSDImage.open(_card(clone, EDEN)[0]), card_name(EDEN))
    assert refused.value.code == "unsupported-card"
    with pytest.raises(pe.Refused, match="the ability is printed again by 'Attacks are piercing") as refused:
        pe.ability_layer(PSDImage.open(_card(clone, SOMETHING)[0]))
    assert refused.value.code == "unsupported-card"
    with pytest.raises(pe.Refused, match="0 visible Ability layers"):
        pe.ability_layer(PSDImage.open(_card(clone, ANUBISATH)[0]))


def test_split_title_keeps_its_printed_letter_case(clone, parser):
    """A title split over layers (owner 2026-10-30): the same words as the file name in its order but another letter case
    is printed (Azamoth's "Azamoth The" + "Possessed Vessel"); the name's words in another order still fall back to the
    file name (the pieces' order is a guess)."""
    rel = "Auxiliary/Creatures/Azamoth_the_Possessed_Vessel.psd"
    psd = PSDImage.open(clone / rel)
    texts = [layer for layer in psd.descendants() if layer.kind == "type"]
    assert parser._printed_title(psd, texts, "Azamoth the Possessed Vessel") == "Azamoth The Possessed Vessel"
    assert parser._printed_title(psd, texts, "Possessed Vessel the Azamoth") is None


def test_a_title_typed_over_in_another_case_prints_once(clone, parser):
    """Grapes (11-18): Name 'GRAPES' over the old Name 'Grapes' is one title, the file's spelling; else the first read."""
    psd = PSDImage.open(BytesIO(card_blob(clone, "0ec86e216ec81a40199a721f7b830a3a2012bac3")))
    texts = [layer for layer in psd.descendants() if layer.kind == "type"]
    assert parser._printed_title(psd, texts, "Grapes") is None
    assert parser._printed_title(psd, texts, "Grape Bunch") == "GRAPES"


def test_name_redundancy_uses_the_printed_title(clone, parser):
    """A name edit is redundant when the bot already shows it (the parser's display_name, else the file name)."""
    path = _card(clone, MINI_DOOMER)[0]
    parsed = pe.parse_card(parser, path, MINI_DOOMER)
    psd = PSDImage.open(path)
    assert parsed["card"].get("display_name") is None and pe.shown_name(parsed) == "Mini Doomer"   # prints its file name
    assert pe.classify(parsed, {"name": "Mini  Doomer\r"}, psd).redundant == ["name"]
    assert pe.classify(parsed, {"name": "Mini Doomer II"}, psd).jobs == {"name": "Mini Doomer II"}
    path = _card(clone, VIRUS)[0]                                          # Name at the root: read and editable
    parsed = pe.parse_card(parser, path, VIRUS)
    assert parsed["card"]["display_name"] == pe.shown_name(parsed) == "Computer Virus appears!"
    assert pe.classify(parsed, {"name": "Computer Virus appears!"}, PSDImage.open(path)).redundant == ["name"]
    assert pe.classify(parsed, {"name": "Computer Virus"}, PSDImage.open(path)).jobs == {"name": "Computer Virus"}


def test_a_styled_digit_replaces_an_unstyled_block(clone, parser, tmp_path):
    """Idea 12's replace path on the Cannon's hp (9 styled with ColorOverlay + BevelEmboss) -> 2 (a block with nothing
    enabled): 2's block goes, 9's lands; gate bytes sees one flag byte per digit plus the moved blocks."""
    path = _card(clone, CANNON)[0]
    parsed = pe.parse_card(parser, path, CANNON)
    psd = PSDImage.open(path)
    edit = pe.set_stat(psd, parsed, "hp", 2)
    row = pe.template_rows(psd, "hp")[0]
    two, nine = pe._record_index(row.digits["2"]), pe._record_index(row.digits["9"])
    assert edit.moves == [(two, None, b"lfx2"), (two, None, b"lrFX"), (nine, two, b"lfx2"), (nine, two, b"lrFX")]
    saved = str(tmp_path / "cannon_hp2.psd")
    psd.save(saved, update_preview=False)
    records, flag_bytes, block_bytes = pe.gate_bytes(path, saved, [edit])
    assert (flag_bytes, block_bytes) == (2, 6360) and [(name, fields) for _, name, fields in records] == [("2", STAT_RECORD), ("9", STAT_RECORD)]
    assert sorted(pe._enabled_effects(pe.template_rows(PSDImage.open(saved), "hp")[0].digits["2"])) == ["BevelEmboss", "ColorOverlay"]
    with pytest.raises(pe.Refused, match="hp 11: the bar's one row prints up to 10") as refused:
        pe.set_stat(PSDImage.open(path), parsed, "hp", 11)
    assert refused.value.code == "stat>10"


def test_effect_rules_on_styled_rows(clone, tmp_path):
    """Idea 12's rule on real rows: Mettaton atk 7 -> 8 moves nothing (7 is unstyled; the hidden styled 6 stays); 7 -> 6 keeps 6's
    own effect; hp 5 -> 10 moves nothing (5 keeps its block, hidden) and 10 -> 3 then takes it from 5; Green Mage before its fix
    (OFF_CANVAS_MAGE) atk 10 -> 4 takes the one hidden styled digit's (7) (its row's toggle); the live Green Mage (atk 6, its 6
    styled) 6 -> 4 takes 6's."""
    path = _card(clone, METTATON)[0]
    parsed = {"card": {"hp": 5, "atk": 7}}
    psd = PSDImage.open(path)
    edit = pe.set_stat(psd, parsed, "atk", 8)
    row = pe.template_rows(psd, "atk")[0]
    assert edit.moves == [] and row.visible == [8] and pe._enabled_effects(row.digits["6"]) == ["GradientOverlay"]
    assert pe._enabled_effects(row.digits["8"]) == [] and [layer.name for layer in edit.layers] == ["8", "7"]
    psd = PSDImage.open(path)
    edit = pe.set_stat(psd, parsed, "atk", 6)
    row = pe.template_rows(psd, "atk")[0]
    assert edit.moves == [] and row.visible == [6] and pe._enabled_effects(row.digits["6"]) == ["GradientOverlay"]
    psd = PSDImage.open(path)
    edit = pe.set_stat(psd, parsed, "hp", 10)
    row = pe.template_rows(psd, "hp")[0]
    assert edit.moves == [] and row.visible == [] and [layer.name for layer in edit.layers] == ["5"]
    assert pe._enabled_effects(row.digits["5"]) == ["GradientOverlay"] and pe.stat_value([row]) == 10
    edit = pe.set_stat(psd, {"card": {"hp": 10}}, "hp", 3)
    five, three = pe._record_index(row.digits["5"]), pe._record_index(row.digits["3"])
    assert edit.moves == [(five, three, b"lfx2"), (five, three, b"lrFX")]
    assert [layer.name for layer in edit.layers] == ["3", "5"]
    assert row.visible == [3] and pe._enabled_effects(row.digits["3"]) == ["GradientOverlay"] and pe._enabled_effects(row.digits["5"]) == []
    green = PSDImage.open(_at(clone, tmp_path, OFF_CANVAS_MAGE, GREEN_MAGE)[0])
    row = pe.template_rows(green, "atk")[0]
    changed, moves, _ = pe._toggle_row(row, 4)
    assert [layer.name for layer in changed] == ["4", "7"] and [bytes(key) for _, _, key in moves] == [b"lfx2", b"lrFX"]
    assert pe._enabled_effects(row.digits["4"]) == ["GradientOverlay"] and pe._enabled_effects(row.digits["7"]) == []
    green = PSDImage.open(_card(clone, GREEN_MAGE)[0])
    edit = pe.set_stat(green, {"card": {"atk": 6}}, "atk", 4)
    row = pe.template_rows(green, "atk")[0]
    assert [layer.name for layer in edit.layers] == ["4", "6"] and [bytes(key) for _, _, key in edit.moves] == [b"lfx2", b"lrFX"]
    assert row.visible == [4] and pe._enabled_effects(row.digits["4"]) == ["GradientOverlay"] and pe._enabled_effects(row.digits["6"]) == []


def test_a_toggles_region_stays_on_the_canvas(clone):
    """Green Mage's bars toggle inside the canvas; Pure Vessel's masks start on the canvas and reach past it: its region
    stops at the canvas edge."""
    parsed = {"card": {"hp": 7, "def": 4, "atk": 6, "spd": 7}}
    for stat, value in (("hp", 3), ("def", 5), ("atk", 4), ("spd", 10)):
        psd = PSDImage.open(_card(clone, GREEN_MAGE)[0])
        x0, y0, x1, y1 = pe.set_stat(psd, parsed, stat, value).region
        assert 0 <= x0 < x1 <= psd.width and 0 <= y0 < y1 <= psd.height
    pure = PSDImage.open(_card(clone, PURE_VESSEL)[0])
    edit = pe.set_stat(pure, {"card": {"hp": 7}}, "hp", 3)
    x0, y0, x1, y1 = edit.region
    assert [layer.name for layer in edit.layers] == ["3", "7"] and 0 <= x0 < x1 <= pure.width and 0 <= y0 < y1 <= pure.height


def test_dirty_gate_lets_a_level_or_two_go(tmp_path):
    """B, outside the edited box (A's), 2 levels off looks the same (owner 11-13: PoD12BAD's stars with its ability); 3
    refuses."""
    from psd_tools.api.layers import PixelLayer
    psd = PSDImage.new("RGB", (400, 300), color=(120, 90, 60))
    for n, (name, colour, left, top) in enumerate((("B", 100, 20, 20), ("A", 200, 300, 200)), 1):
        psd.append(PixelLayer.fromarray(np.full((40, 40, 3), colour, np.uint8), psd, name=name, top=top, left=left))
        psd[-1]._record.tagged_blocks.set_data(Tag.LAYER_ID, n)
    psd.save(str(tmp_path / "b.psd"))
    old = PSDImage.open(str(tmp_path / "b.psd"))
    edit = pe.Edit("name", 1, 2, [], [], (300, 200, 340, 240))
    for off, refused in ((2, False), (3, True)):
        new = pe.edit_copy(old, (tmp_path / "b.psd").read_bytes())
        b = PixelLayer.fromarray(np.full((40, 40, 3), 100 + off, np.uint8), new, name="B", top=20, left=20)
        b._record.tagged_blocks.set_data(Tag.LAYER_ID, 1)
        new.remove(new[0])
        new.insert(0, b)
        if refused:
            with pytest.raises(pe.Refused, match="1600 pixels outside"):
                pe.gate_dirty(old, new, [edit])
        else:
            pe.gate_dirty(old, new, [edit])


# ========================
# Stats (the fork: viewport renders)
# ========================
def _pre_sweep(clone, rel: str, tmp_path) -> tuple:
    """A card's PSD and PNG as Photoshop exported them, before the 10-25 badge sweep re-made them (TTSCardMaker 218a122d)."""
    out = tmp_path / Path(rel).name
    out.write_bytes(at_rev(clone, PRE_SWEEP, rel))
    png = out.with_suffix(".png")
    png.write_bytes(at_rev(clone, PRE_SWEEP, rel[:len(rel) - 4] + ".png"))
    return str(out), str(png)


def test_export_icc_follows_the_png(clone, tmp_path):
    """The harness's ICC vote over the stored preview: a raw export votes 1.0 (render unconverted), a converted one 0.0, a
    card without a foreign profile has no vote (converted, as before)."""
    for rel, icc in ((RED_BLOON, False), (BLOCK_HOPPER, False), (MINI_DOOMER, True), (METTATON, True)):
        psd_path, png_path = _pre_sweep(clone, rel, tmp_path)
        psd, png = PSDImage.open(psd_path), Image.open(png_path)
        vote, moved = pe.icc_vote(psd, png)
        assert moved >= pe.ICC_MIN_PX and vote == (0.0 if icc else 1.0) and pe.export_icc(psd, png) is icc
    plain = PSDImage.new("RGB", (4, 4))
    assert pe.foreign_profile(plain) is None and pe.icc_vote(plain, Image.new("RGB", (4, 4))) is None
    assert pe.export_icc(plain, Image.new("RGB", (4, 4)))


def test_a_recorded_raw_vote_follows_the_png(clone, tmp_path, monkeypatch):
    """With no stored image a recorded raw vote is taken again against the PNG, once a PNG: one its maker exported
    converted since is drawn converted (PoD01Red_Bloon, Paint_Warrior, 2026-12-28). A recorded converted vote stands."""
    psd_path, png_path = _pre_sweep(clone, RED_BLOON, tmp_path)
    psd, raw_png = PSDImage.open(psd_path), Image.open(png_path).convert("RGB")
    converted = psd.composite(ignore_preview=True, apply_icc=True).convert("RGB")
    facts, drawn, render = pe.look_facts(psd, raw_png), [], pe._render_vote
    monkeypatch.setattr(pe, "_render_vote", lambda *args: drawn.append(1) or render(*args))
    pe.strip(pe.use_record(psd, RED_BLOON, facts))
    assert facts["icc"][0] == 1.0
    for count, (png, icc) in enumerate(((raw_png, False), (converted, True)), 1):
        assert pe.export_icc(psd, png) is icc and pe.icc_vote(psd, png)[0] == (0.0 if icc else 1.0) and len(drawn) == count
    pe.use_record(psd, RED_BLOON, {**facts, "icc": [0.0, 5000]})
    assert pe.icc_vote(psd, raw_png) == (0.0, 5000) and pe.export_icc(psd, raw_png) and len(drawn) == 2


def test_mini_doomer_hp_5_to_8(clone, parser, tmp_path):
    """S2's gate: 2 flag bytes, the parser reads 8, 0 pixels differ outside the row mask, a rerun does nothing. The PSD
    is saved with no merged image (owner 2026-11-07)."""
    parsed, baked = _bake(clone, parser, MINI_DOOMER, {"hp": 8}, tmp_path)
    assert parsed["card"]["hp"] == 5 and baked.reparse["card"]["hp"] == 8 and baked.reparse["validator"] == []
    assert baked.flag_bytes == 2 and [(name, fields) for _, name, fields in baked.records] == [("5", ["flags"]), ("8", ["flags"])]
    assert baked.block_bytes == 0 and baked.edits[0].moves == []
    assert list(baked.parity) == ["hp"] and baked.parity["hp"]["bad_pct"] == 0 and baked.parity["hp"]["mean"] <= pe.PARITY_MEAN_MAX
    assert clip(baked.region, 1200, 2400) == (763, 1199, 1174, 1285)      # digits 5 and 8 + the Stats Bars stroke
    old = np.asarray(Image.open(_card(clone, MINI_DOOMER)[1]).convert("RGBA"))
    new = np.asarray(Image.open(baked.png_path).convert("RGBA"))
    differs = (old != new).any(axis=2)
    row = np.zeros_like(differs)
    row[HP_ROW[1]:HP_ROW[3], HP_ROW[0]:HP_ROW[2]] = True
    assert int((differs & ~row).sum()) == 0 and 0 < int(differs.sum()) <= baked.changed_pixels   # a replaced pixel may equal the PNG's
    saved = PSDImage.open(baked.psd_path)
    shown = {d.name for r in pe.template_rows(saved, "hp") for d in r.digits.values() if d.visible}
    assert not saved.has_preview() and shown == {"8"}
    assert Image.open(baked.png_path).info.get("icc_profile") == Image.open(_card(clone, MINI_DOOMER)[1]).info.get("icc_profile")
    again = pe.classify(baked.reparse, {"hp": 8}, saved)
    assert again.jobs == {} and again.redundant == ["hp"]
    print("timings", {k: round(v, 2) for k, v in baked.timings.items()})


# ========================
# Text (the fork: text engine)
# ========================
@pytest.mark.parametrize("rel", NAMED)
def test_name_edit_passes_every_gate(clone, parser, chart, rel, tmp_path):
    psd_path = _card(clone, rel)[0]
    title = pe.read_name(PSDImage.open(psd_path))
    new = _typo_fix(title)
    parsed, baked = _bake(clone, parser, rel, {"name": new}, tmp_path, chart)
    assert [(name, fields) for _, name, fields in baked.records] == [("Name", TEXT_RECORD)] and baked.flag_bytes == 0
    without = {k: v for k, v in parsed["card"].items() if k != "display_name"}
    assert baked.reparse["card"] == {**without, "display_name": new}      # the parser reads the new title
    saved = PSDImage.open(baked.psd_path)
    assert pe.read_name(saved) == new
    assert pe.stories(saved)[pe.story_index(pe.name_layer(saved))] == new + "\r"   # what Photoshop reads
    assert pe.stale_stories(saved) == []
    assert pe.classify(baked.reparse, {"name": new}, saved).redundant == ["name"]
    assert pe.classify(baked.reparse, {"name": title}, saved).jobs == {"name": title}


def test_a_bake_runs_the_untouched_gate(clone, parser, chart, tmp_path, monkeypatch):
    """apply_jobs runs the untouched gate (gate_dirty): Claw's new FX layer put directly above its Text group, as before round 5, takes
    MagentaSmorg and Exposure 1 off the title; the bake refuses region (review 2026-10-24)."""
    rel = "Auxiliary/Minions/Claw.psd"
    psd_path = _card(clone, rel)[0]
    new = pe.normalize_ability(pe.parse_card(parser, psd_path, rel)["card"]["ability"]) + " Inflict Blazing."
    made = pe._regenerate_fx

    def under_chain(psd, layer, *args):
        out = made(psd, layer, *args)
        group = pe._top(layer)
        for n, fx in enumerate(out):
            fx.move_to(psd, index=psd.index(group) + 1 + n)
        return out
    monkeypatch.setattr(pe, "_regenerate_fx", under_chain)
    with pytest.raises(pe.Refused, match="outside the edited boxes") as refused:
        _bake(clone, parser, rel, {"ability": new}, tmp_path, chart)
    assert refused.value.code == "region"


def test_long_title_is_flagged(clone, chart):
    """Point text has no box: a title that runs off the canvas (moved back on when it fits) bakes, flagged overflow
    (owner 2026-10-24: the editor previewed it)."""
    fonts = str(clone / pe.FONTS_DIR)
    psd = PSDImage.open(_card(clone, ANUBISATH)[0])
    title = pe.read_name(psd)
    flagged(pe.set_text_layer(psd, "name", title + " Of The Temple", fonts, chart).notes,
            r"^overflow: name: moved -\d+ px to stay on the card$")        # R4 (owner 2026-10-26); wider than the card: told
    psd = PSDImage.open(_card(clone, ANUBISATH)[0])
    flagged(pe.set_text_layer(psd, "name", title + " Of The Temple Of The Ancient Ones", fonts, chart).notes,
            "^overflow: name runs off the canvas$")
    psd = PSDImage.open(_card(clone, MINI_DOOMER)[0])                          # centred: 'Mini Doomer II' ends 3 px short of the star
    edit = pe.set_text_layer(psd, "name", pe.read_name(psd) + " II", fonts, chart)
    assert edit.notes == [] and tuple(pe.name_layer(psd).bbox)[2] < 936


def test_ability_edit_colours_a_status_word(clone, parser, chart, tmp_path):
    paths = _plain(clone, tmp_path)
    old = pe.parse_card(parser, paths[0], MINI_DOOMER)["card"]["ability"]
    parsed, baked = _bake(clone, parser, MINI_DOOMER, {"ability": old + " Inflict Poison."}, tmp_path, chart, paths=paths)
    assert [(name, fields) for _, name, fields in baked.records] == [("Ability", TEXT_RECORD)]
    assert pe.normalize_ability(baked.reparse["card"]["ability"]) == pe.normalize_ability(old + " Inflict Poison.")
    after = PSDImage.open(baked.psd_path)
    layer = pe.ability_layer(after)
    text = layer.text
    start = text.index("Poison")
    fills = [fill for s, e, fill in pe.run_fills(layer) if s <= start < e]
    assert fills == [chart["poison"].fill] and chart["poison"].styled is False
    assert baked.region[1] < 1815 and baked.region[3] > 2245                 # the ability box plus the Text group's halo
    before = PSDImage.open(paths[0])                # no composer key: written Single-line, through every gate
    assert pe.unset_composer(before, pe.ability_layer(before)) and pe.unset_composer(after, layer) == []


def test_a_typed_dash_its_font_lacks_bakes_plain(clone, parser, chart, tmp_path):
    """D13 through every gate: Mini Doomer's font has no \u2013; typed, it bakes and reads back as '-', no box told
    (the re-parse and idempotence gates take it as typed)."""
    paths = _plain(clone, tmp_path)
    old = pe.parse_card(parser, paths[0], MINI_DOOMER)["card"]["ability"]
    _, baked = _bake(clone, parser, MINI_DOOMER, {"ability": old + " Heal 1\u20132 HP."}, tmp_path, chart, paths=paths)
    assert baked.reparse["card"]["ability"].endswith(" Heal 1-2 HP.")
    assert not any("glyph" in note for edit in baked.edits for note in edit.notes)


def test_a_typed_letter_its_font_lacks_bakes_in_myriad_pro(clone, parser, chart, tmp_path):
    """r51: Photoshop 2023 sets a typed character its font has no glyph for in Myriad Pro, that character alone, not a
    box. Chef Saltbaker's Cuphead Memphis has no '+': typed, it bakes in a MyriadPro-Regular run of its own through
    every gate, no font note, and reads back."""
    rel = "Creatures/Cuphead/5 Stars/Chef_Saltbaker.psd"
    old = pe.parse_card(parser, _card(clone, rel)[0], rel)["card"]["ability"]
    new = old.replace("items.", "items. Gain +1 ATK.", 1)
    _, baked = _bake(clone, parser, rel, {"ability": new}, tmp_path, chart)
    assert baked.reparse["card"]["ability"] == new
    assert not any(note.startswith("font") for edit in baked.edits for note in edit.notes)
    layer = pe.ability_layer(PSDImage.open(baked.psd_path))
    at, runs = layer.text.index("+1 ATK"), pe._run_fonts(layer)
    assert runs[at] == pe.MGP_FONT and runs[at - 1] == runs[at + 1] == "CupheadMemphis-Medium"


def test_a_plain_line_edit_draws_its_lines_only(clone, parser, chart, tmp_path, monkeypatch):
    """A plain Ability spliced in place on a card with no stored image (since the big pass): its region and the
    untouched gate's box are its changed glyphs' (Edit.lines) plus the effects' reach, the whole renders agreeing
    (PSD_DIRTY_VERIFY); its box moved under its own Gradient Overlay, the whole box as before."""
    paths = _plain(clone, tmp_path)
    psd, bare = PSDImage.open(paths[0]), tmp_path / "bare"
    psd.strip_merged()
    bare.mkdir()
    psd.save(bare / Path(paths[0]).name)
    (bare / Path(paths[1]).name).write_bytes(Path(paths[1]).read_bytes())
    paths = tuple(str(bare / Path(path).name) for path in paths)
    old = pe.parse_card(parser, paths[0], MINI_DOOMER)["card"]["ability"]
    boxes, dirty = [], pe.dirty_box
    monkeypatch.setattr(pe, "dirty_box", lambda a, b, lines=None: boxes.append(dirty(a, b, lines)) or boxes[-1])
    regions = []
    for n, text in enumerate((old.replace("-2", "-1"), old + " Inflict Poison.")):
        (tmp_path / str(n)).mkdir()
        (edit,) = _bake(clone, parser, MINI_DOOMER, {"ability": text}, tmp_path / str(n), chart, paths=paths)[1].edits
        regions.append((edit.lines, edit.region, boxes[-1]))
    (lines, region, box), (none, whole, _) = regions
    assert lines == (683, 1903, 734, 1972) and region == (670, 1890, 747, 1985)     # fx_pad 13
    assert box == (661, 1881, 756, 1994)                                           # its 4 and the Text group's 18
    assert none is None and whole == (7, 1802, 1177, 2258)


def test_fx_kind_names_how_each_fx_layer_is_made_again(chart):
    """BUG 2: an ability edit makes every FX layer again, each keeping its own style (owner q6): a styled chart status, another word under a chart status's style (Monkey D Goofy's "1#1" under Become Back
    Money's gradient), and since 2026-10-23 one in a style no chart status has, or none ("own": Smoldering's stroke,
    +2/4/6 ATK's; the owner's ruling, the 2026-10-21 refusal gone). Only an FX layer that is no pixel layer refuses
    (Photoshop would draw a type layer from its text)."""
    base = SimpleNamespace(name="Ability")
    names = ["Ability FX: (1CD) | (3U) | (OYT) | (ENDT)", "Ability FX: [fire]", "Ability FX: Blazing", "Ability FX: Frozen#2",
             "Ability FX: Smoldering", "Ability FX: +2/4/6 ATK", "Ability FX: 1#1"]
    fx = [SimpleNamespace(name=name, kind="pixel", tagged_blocks=None) for name in names]
    assert [pe.fx_kind(layer, base, chart) for layer in fx] == ["own", "own", "status", "status", "own", "own", "own"]
    assert [pe.fx_kind(layer, base, None) for layer in fx] == ["own"] * 7
    goofy = SimpleNamespace(name="Ability FX: 1#1", kind="pixel", tagged_blocks=chart["become back money"].blocks)
    assert pe.fx_kind(goofy, base, chart) == "styled" and set(pe.ANCHORED) == {"styled", "own"}
    typed = [SimpleNamespace(name=name, kind="type") for name in names[:4]]
    assert [pe.fx_kind(layer, base, chart) for layer in typed] == [""] * 4
    assert pe.fx_phrases(base, fx[0]) == ["(1CD)", "(3U)", "(OYT)", "(ENDT)"] and pe.fx_phrases(base, fx[3]) == ["Frozen#2"]


def test_phrase_ranges_follow_the_jsx():
    """Effect Layers.jsx's phraseRanges: any case, any blanks between words, whole words first, else every match, #n the
    nth; the parser's EFFECT LAYER WORDS NOT IN TEXT counts alike."""
    goofy = "Attacks inflict either 3T2 Smeckeldorfed or 3T1 Become Back Money.\r(1CD) Draw"
    assert pe.phrase_ranges(goofy, ["1#1"]) == [(46, 47)] and pe.phrase_ranges(goofy, ["become back money"]) == [(48, 65)]
    assert pe.phrase_ranges(goofy, ["1"]) == [(46, 47), (68, 69)] and pe.phrase_ranges(goofy, ["1#3", "Poison"]) == []
    text = "Blazing blazingly blazing\x03Frozen In  Time"
    assert pe.phrase_ranges(text, ["Blazing", "frozen in time", "Blazing#2"]) == [(0, 7), (18, 25), (26, 41), (18, 25)]
    assert pe.phrase_ranges("Blazingly", ["Blazing"]) == [(0, 7)]


def test_follow_fx_refuses_what_would_move_an_anchored_layer(chart):
    """An "own" or "styled" phrase found only inside other words (Mr Krabs' "2T" of "2T1"): a new such match typed would
    join the layer under Update all, and a whole word typed would take the JSX's match off its own: both refuse
    unsupported-card; its own match kept bakes. A numbered status layer on a status word a digit touches ("2Frozen")
    refuses a whole-word one typed, which would take its "#1"."""
    old = "Inflict 2T1 Become Back Money."
    plan = pe.FxPlan(SimpleNamespace(name="Ability FX: 2T"), ["2T"], "own", ranges=[(8, 10)], found=[("2T", [(8, 10)])])
    for new, why in ((old + " Then 2T3 Poison.", "the '2T' of '2T3' would join the layer Ability FX: 2T; edit in Photoshop"),
                     (old + " Then 2T.", "a whole-word '2T' in the ability would move the layer Ability FX: 2T off the "
                                         "'2T' of '2T1'; edit in Photoshop")):
        with pytest.raises(pe.Refused) as refused:
            pe.follow_fx(plan, new, pe.kept_chars(old, new))
        assert (refused.value.code, refused.value.why) == ("unsupported-card", why)
    assert pe.follow_fx(plan, old + " Die.", pe.kept_chars(old, old + " Die."))[0] == ("2T", "2T", [(8, 10)], [(8, 10)], "")
    old = "Inflict 2Frozen."
    plan = pe.FxPlan(SimpleNamespace(name="Ability FX: Frozen#1"), ["Frozen#1"], "status", ranges=[(9, 15)],
                     found=[("Frozen#1", [(9, 15)])], status="frozen")
    new = old + " Then Frozen."
    with pytest.raises(pe.Refused, match="^unsupported-card: a whole-word 'Frozen' in the ability would move the layer "
                                         "Ability FX: Frozen#1 off the 'Frozen' of '2Frozen'; edit in Photoshop$"):
        pe.follow_fx(plan, new, pe.kept_chars(old, new), pe.status_spans(new, chart, []))


def test_ambiguous_fx_layers(clone, chart):
    """On Morpho Knight and Mini Doomer altered in memory: an FX layer whose words now fall in a badge (an own layer
    named "CD", the letters of its "(1CD)": the JSX would cut every badge into it) goes, told; two FX layers that would
    end with one name (+2/4/6 ATK renamed a second Smoldering) and an FX layer that is no pixel layer (a type layer named
    like one: Photoshop would draw it from its text) refuse unsupported-card."""
    fonts = str(clone / pe.FONTS_DIR)

    def morpho(rename: dict):
        psd = PSDImage.open(_card(clone, MORPHO)[0])
        layer = pe.ability_layer(psd)
        for fx in pe.fx_layers(psd, layer):
            fx.name = rename.get(fx.name, fx.name)
        return psd, pe.normalize_ability(layer.text) + " Die."

    psd, text = morpho({"Ability FX: Burning": "Ability FX: CD"})
    edit = pe.set_text_layer(psd, "ability", text, fonts, chart)
    assert "Ability FX: CD deleted: its words now fall in a badge or token" in edit.notes and "Ability FX: CD" in edit.dropped
    psd, text = morpho({"Ability FX: +2/4/6 ATK": "Ability FX: Smoldering"})
    with pytest.raises(pe.Refused, match="^unsupported-card: two FX layers would be named Ability FX: Smoldering; edit in "
                                         "Photoshop$"):
        pe.set_text_layer(psd, "ability", text, fonts, chart)
    psd = PSDImage.open(_card(clone, MINI_DOOMER)[0])
    pe.name_layer(psd).name = "Ability FX: Die"
    layer = pe.ability_layer(psd)
    with pytest.raises(pe.Refused, match="^unsupported-card: FX layers that are no pixel layers: Ability FX: Die; edit in "
                                         "Photoshop$"):
        pe.set_text_layer(psd, "ability", pe.normalize_ability(layer.text) + " Die.", fonts, chart)


def test_own_style_fx_layers_are_made_again_in_their_style(clone, parser, chart, tmp_path):
    """Owner 2026-10-23: FX layers in no chart status's style are rebuilt in their own style, as the others (the 2026-10-21
    refusal went). Morpho Knight's Burning, +2/4/6 ATK and Smoldering strokes bake an appended sentence through every
    gate: each record kept whole or cut again (rect and channels), its style bytes unchanged, no new layer; its old badge
    layer goes (its words fall in a badge). Its Blazing, a styled chart status, takes the chart's style (owner
    2026-11-07). Without the chart the card still refuses (its FX words can't be told apart)."""
    paths = _at(clone, tmp_path, BADGED, MORPHO)
    psd_path = paths[0]
    psd = PSDImage.open(psd_path)
    layer = pe.ability_layer(psd)
    text, fx = pe.normalize_ability(layer.text), [f.name for f in pe.fx_layers(psd, layer)]
    assert [pe.fx_kind(f, layer, chart) for f in pe.fx_layers(psd, layer)] == ["own", "own", "status", "own", "own"]
    with pytest.raises(pe.Refused, match="status word layers over the ability"):
        pe.set_text_layer(psd, "ability", text + " Die.", str(clone / pe.FONTS_DIR), None)
    old = pe.normalize_ability(pe.parse_card(parser, psd_path, MORPHO)["card"]["ability"])
    parsed, baked = _bake(clone, parser, MORPHO, {"ability": old + " Die."}, _dir(tmp_path, "bake"), chart, paths=paths)
    edit, = baked.edits
    badge, words, blazing = fx[0], fx[1:], "Ability FX: Blazing"
    assert edit.fx_names == words and edit.fx == [] and edit.dropped == [badge] and baked.block_bytes == 0
    for name in words:
        if name != blazing:
            assert _style(baked.psd_path, name) == _style(psd_path, name)
    chart_blocks = {bytes(key): block.tobytes() for key, block in chart["blazing"].blocks.items()}
    assert [blocks for _, blocks in edit.restyled] == [chart_blocks]
    assert {k: v for k, v in _style(baked.psd_path, blazing)[2] if k in chart_blocks} == chart_blocks
    assert all(fields in (["channels", "rect"], ["channels"]) for _, name, fields in baked.records
               if name in words and name != blazing)    # salt font: the box stays
    assert (badge, ["removed"]) in [(name, fields) for _, name, fields in baked.records]


SNOW_BUNNY = "Items/Heal/2 Stars/Snow_Bunny.psd"   # L7: 'Ability FX: Frozen' keeps its old overlay's style, not the chart's


def _style(path: str, name: str) -> tuple:
    """An FX record's style bytes: blending, opacity, clipping, flags and every tagged block (lfx2, lrFX, iOpa...)."""
    record, = [r for r in pe.layer_records(path) if r["name"] == name]
    return record["blend"], record["flags"], record["blocks"]


def test_fx_gates_refuse_a_wrong_cut(clone, parser, chart, tmp_path):
    """BUG 2 review: the gates on a rebuilt FX layer refuse a wrong one. Snow Bunny's Frozen moved by an edit, then its
    FX layer shifted, cut short, or not the Ability's pixels: gate_fx refuses (reparse), and for a faint stripe away
    from its words too when the layer counts as kept (the own-pixels check skipped); its opacity or name changed on the
    saved card: gate_bytes refuses (bytes)."""
    psd_path = _card(clone, SNOW_BUNNY)[0]
    text = pe.normalize_ability(pe.parse_card(parser, psd_path, SNOW_BUNNY)["card"]["ability"]).replace("at least ", "")
    parsed, baked = _bake(clone, parser, SNOW_BUNNY, {"ability": text}, tmp_path, chart)
    fonts, store = str(clone / pe.FONTS_DIR), pe._fx_engine()[6]

    def tampered(how):
        psd = PSDImage.open(baked.psd_path)
        fx, = pe.fx_layers(psd, pe.ability_layer(psd))
        x0, y0, x1, y1 = fx.bbox
        rgba = np.concatenate([fx.numpy("color"), fx.numpy("shape")], axis=2).astype(np.float32)
        if how == "shifted":
            store(fx, rgba, (x0 + 6, y0, x1 + 6, y1))
        elif how == "short":
            store(fx, rgba[:, :rgba.shape[1] // 2].copy(), (x0, y0, x0 + rgba.shape[1] // 2, y1))
        elif how == "repainted":
            rgba[..., :3] = np.where(rgba[..., 3:] > 0, 1.0 - rgba[..., :3], 0.0)
            store(fx, rgba, (x0, y0, x1, y1))
        elif how == "faint":                    # a 10 px stripe at alpha 0.3, 60 px right of the words
            wide = np.zeros((rgba.shape[0], rgba.shape[1] + 70, 4), np.float32)
            wide[:, :rgba.shape[1]] = rgba
            wide[:, rgba.shape[1] + 60:, :] = (1.0, 1.0, 1.0, 0.3)
            store(fx, wide, (x0, y0, x1 + 70, y1))
        elif how == "opacity":
            fx.opacity = 200
        elif how == "renamed":
            fx.name = "Ability FX: Thawed"
        fx._invalidate_bbox()
        return psd

    pe.gate_fx(PSDImage.open(baked.psd_path), baked.edits, fonts)
    for how, why in (("shifted", "inks .* px outside its words' glyph boxes"), ("short", "covers .* of its words'"),
                     ("repainted", "is not the Ability's own pixels")):
        with pytest.raises(pe.Refused, match=r"'Ability FX: Frozen' " + why) as refused:
            pe.gate_fx(tampered(how), baked.edits, fonts)
        assert refused.value.code == "reparse"
    with pytest.raises(pe.Refused, match=r"'Ability FX: Frozen' inks \d+ px outside"):
        pe.gate_fx(tampered("faint"), [replace(baked.edits[0], rebuilt=[])], fonts)
    renamed = r"renamed 'Ability FX: Thawed', not 'Ability FX: Frozen'"     # gate_bytes' name check fires first
    for how, why in (("opacity", "changed .*blend"), ("renamed", renamed)):
        path = tmp_path / f"{how}.psd"
        tampered(how).save(str(path))
        with pytest.raises(pe.Refused, match=why) as refused:
            pe.gate_bytes(psd_path, str(path), baked.edits)
        assert refused.value.code == "bytes"


def test_a_stale_fx_layer_is_cut_again(clone, parser, chart, tmp_path):
    """Owner 2026-11-08: Marx's 'Ability FX: Glued' kept an older raster's edges after its Ability was re-laid (3550 of
    Glued's 3602 px). An edit that leaves Glued alone cuts it again from the Ability's own pixels and bakes."""
    psd_path, png_path = _card(clone, MARX)
    psd = PSDImage.open(psd_path)
    fx, = pe.fx_layers(psd, pe.ability_layer(psd))
    rgba = np.concatenate([fx.numpy("color"), fx.numpy("shape")], axis=2).astype(np.float32)
    rgba[rgba[..., 3] < 0.75] = 0.0             # its edges as another anti-aliasing left them
    pe._fx_engine()[6](fx, rgba, tuple(fx.bbox))
    card = tmp_path / "card"
    card.mkdir()
    psd.save(str(card / "Marx.psd"))
    (card / "Marx.png").write_bytes(Path(png_path).read_bytes())
    paths = (str(card / "Marx.psd"), str(card / "Marx.png"))
    old = pe.parse_card(parser, paths[0], MARX)["card"]["ability"]
    at = old.rindex("until")
    parsed, baked = _bake(clone, parser, MARX, {"ability": old[:at] + "test" + old[at + 5:]}, tmp_path, chart, paths=paths)
    saved = PSDImage.open(baked.psd_path)
    layer = pe.ability_layer(saved)
    fx, = pe.fx_layers(saved, layer)
    canvas = (saved.height, saved.width)
    ours, base = pe._on_canvas(fx, canvas), pe._on_canvas(layer, canvas)
    held = ours[..., 3] > 0
    assert held.sum() > 3500 and np.array_equal(ours[held], base[held])
    assert "Ability FX: Glued" in [name for _, name, _ in baked.records] and not baked.fx_notes


def test_a_stale_fx_layer_refuses_only_its_own_edits(clone, parser, tmp_path):
    """Marx's 'Ability FX: Glued' out of date since a push: an HP edit bakes, the problem staying as it was (it refused
    every field). One the edit caused, or left by an Ability edit, refuses."""
    psd_path, png_path = _card(clone, MARX)
    psd = PSDImage.open(psd_path)
    fx, = pe.fx_layers(psd, pe.ability_layer(psd))
    fx.top += 200
    path = tmp_path / "Marx.psd"
    psd.save(str(path))
    parsed = pe.parse_card(parser, str(path), MARX)
    assert parsed["validator"] == ["EFFECT LAYER OUT OF DATE: Ability FX: Glued (run Effect Layers > Update all)"]
    out = tmp_path / "new"
    out.mkdir()
    baked = _bake(clone, parser, MARX, {"hp": parsed["card"]["hp"] - 1}, out, paths=(str(path), png_path))[1]
    assert baked.reparse["validator"] == parsed["validator"] and not baked.fx_notes
    for jobs, before in (({}, []), ({"ability": parsed["card"]["ability"]}, parsed["validator"])):
        with pytest.raises(pe.Refused, match="effect layer problems remain"):
            pe.gate_reparse(parser, {**parsed, "validator": before}, str(path), MARX, jobs, psd, [], [])


def test_a_moved_line_keeps_its_fx_layer(clone, chart):
    """A line the edit moves keeps its own-style FX layer, as it keeps its colours (text_align.moves): Computer Virus's
    '1st: Slime' swapped above the first line is cut again there, not deleted with its words printed plain."""
    psd = PSDImage.open(_card(clone, VIRUS)[0])
    layer = pe.ability_layer(psd)
    slime = "Ability FX: 1st: Slime"
    top = {fx.name: fx.bbox[1] for fx in pe.fx_layers(psd, layer)}[slime]
    lines = layer.text.split("\r")
    lines[0], lines[1] = lines[1], lines[0]
    edit = pe.set_text_layer(psd, "ability", "\n".join(lines), str(clone / pe.FONTS_DIR), chart)
    assert not edit.dropped and not edit.notes and (slime, [(0, 10)]) in edit.held
    fx, = [fx for fx in pe.fx_layers(psd, layer) if fx.name == slime]
    canvas = (psd.height, psd.width)
    ours, base = pe._on_canvas(fx, canvas), pe._on_canvas(layer, canvas)
    held = ours[..., 3] > 0
    assert fx.bbox[1] < top - 100 and held.sum() > 2000 and np.array_equal(ours[held], base[held])


HYDRANT = "ca501fe209e861144453ade45476c662d293db66"   # The Hydrant: 'Ability FX: Blazing' on its last line


def test_a_moved_fx_line_is_cut_again_silently(clone, chart, tmp_path):
    """A layer that moved with its line is cut again with no note: The Hydrant's last line moved to the top with
    ' Twice.' typed at its end keeps Blazing there, not 'cut again: it held pixels outside its words'."""
    path = tmp_path / "The_Hydrant.psd"
    path.write_bytes(card_blob(clone, HYDRANT))
    psd = PSDImage.open(str(path))
    layer = pe.ability_layer(psd)
    lines = layer.text.split("\r")
    text = "\n".join([lines[-1] + " Twice."] + lines[:-1])
    edit = pe.set_text_layer(psd, "ability", text, str(clone / pe.FONTS_DIR), chart)
    fx, = pe.fx_layers(psd, layer)
    assert not edit.notes and not edit.dropped and fx.name == "Ability FX: Blazing" and fx.bbox[1] < 1702 - 300


def test_a_typed_badge_takes_the_alternates_under_an_overlay(clone, parser, chart, tmp_path):
    """Owner 2026-10-23: a timing tag typed anywhere is set in the stoogedings badge font, at the card's own badge style,
    sized and shifted to its text (owner 2026-10-25: the pill 1.35 times the capital height, its middle on theirs; Mini
    Doomer's 50 pt (BOT) is 51.02). Under the overlay (owner 2026-10-25) it and the kept "(BOT)" take Stylistic
    Alternates, one-colour pills; the body text typed beside them does not, nor the retired badge layer stay. Every gate
    passes; the parser reads it back."""
    paths = _at(clone, tmp_path, BADGED, MINI_DOOMER)
    old = pe.normalize_ability(pe.parse_card(parser, paths[0], MINI_DOOMER)["card"]["ability"])
    parsed, baked = _bake(clone, parser, MINI_DOOMER, {"ability": old + " Then (bot) wins."}, tmp_path, chart, paths=paths)
    edit, = baked.edits
    assert edit.fx_names == [] and edit.dropped == ["Ability FX: (BOT)"] and edit.fonts == []
    assert baked.reparse["card"]["ability"].endswith("(BOT) Die. Then (bot) wins.") and baked.reparse["validator"] == []
    layer = pe.ability_layer(PSDImage.open(baked.psd_path))
    runs = _runs(layer)
    assert [run[:3] for run in runs if run[1] == pe.ICON_FONT] == [("(BOT)", pe.ICON_FONT, 50.0), ("(bot)", pe.ICON_FONT, 51.02)]
    typed, = [fit for fit in pe.badge_fits(layer, pe.font_map(str(clone / pe.FONTS_DIR))) if fit["token"] == "(bot)"]
    assert abs(typed["off_px"]) < 0.1 and abs(typed["size_off"]) < 0.001
    text = layer.text
    assert [text[a:b] for a, b in pe.stylistic_alternates(layer)] == ["(BOT)", "(bot)"]
    assert not any("Stylistic" in note for note in baked.fx_notes)


def test_a_badge_edited_in_place_keeps_its_size(clone, parser, chart):
    """A digit changed in a badge keeps its size and middle, as Photoshop's own edit does, unless the guards' rule
    (badge_wants) resizes it: Pandamonium's 55 pt (1GCD) was set at 59.15 pt."""
    rel = "Items/Active/4 Stars/Pandamonium.psd"
    path = _card(clone, rel)[0]
    psd = PSDImage.open(path)
    layer = pe.ability_layer(psd)
    before = [(r.style.font_size, r.style.baseline_shift) for p in layer.typesetting for r in p.runs]
    text = pe.normalize_ability(pe.parse_card(parser, path, rel)["card"]["ability"])
    pe.set_text_layer(psd, "ability", text.replace("(1GCD)", "(2GCD)", 1), str(clone / pe.FONTS_DIR), chart, parser=parser)
    assert "(2GCD)" in layer.text and [(r.style.font_size, r.style.baseline_shift) for p in layer.typesetting
                                       for r in p.runs] == before


def test_typed_icons_that_print_wrong_are_flagged(clone, parser, chart):
    """Baked and told (owner 2026-10-24): a colour icon typed under the Ability's colour or gradient overlay (Cat; a badge
    or sticker takes the one-colour alternates there, owner 2026-10-25) and a [type] token on a card whose type icons are
    image layers in the ability's gaps (Nebulous Precipice's darkmatter: the website's text holds their tokens)."""
    fonts = str(clone / pe.FONTS_DIR)
    for rel, edit, why in (
            ("Auxiliary/Minions/Cat.psd", lambda t: t + " [fire] Die.", r"^unsupported-card: ability: \[fire\]: the Ability's "
                                                                       r"look \(its Color Overlay\) changes the typed icon's "
                                                                       r"colours$"),
            ("Field/3 Stars/Nebulous_Precipice.psd", lambda t: t + " Deal 1 [fire] damage.", r"\[type\] tokens on a card with image icons")):
        psd = PSDImage.open(_card(clone, rel)[0])
        text = edit(pe.normalize_ability(pe.ability_layer(psd).text))
        flagged(pe.set_text_layer(psd, "ability", text, fonts, chart, parser=parser).notes, why)
    psd = PSDImage.open(_card(clone, "Auxiliary/Minions/Cat.psd")[0])
    text = pe.normalize_ability(pe.ability_layer(psd).text) + " (1CD) [fire:sticker] Die."
    notes = pe.set_text_layer(psd, "ability", text, fonts, chart, parser=parser).notes
    assert not any("look" in note for note in notes)
    layer = pe.ability_layer(psd)
    assert [layer.text[a:b] for a, b in pe.stylistic_alternates(layer)][-2:] == ["(1CD)", "[fire:sticker]"]


def test_words_typed_for_a_badge_or_token_print_in_the_ability_font(clone, parser, chart):
    """Words typed in place of a badge or token take the Ability's own font and colour, not the icon font's plain
    letters (Blazing's "[fire]" made "Fire"; Barry's printed "U n k n o w n"); a mistyped badge as the website shows
    it."""
    fonts = str(clone / pe.FONTS_DIR)
    for rel, old, new in (("Auxiliary/Status Effects/Debuffs/2 Stars/Blazing.psd", "[fire]", "Fire"),
                          (MINI_DOOMER, "(BOT)", "(abc)")):
        psd = PSDImage.open(_card(clone, rel)[0])
        text = pe.normalize_ability(pe.ability_layer(psd).text).replace(old, new)
        notes = pe.set_text_layer(psd, "ability", text, fonts, chart, parser=parser).notes
        layer = pe.ability_layer(psd)
        fills, icons, styles, _ = pe._char_styles(layer)
        at = layer.text.index(new)
        body = next(i for i in range(at - 1, -1, -1) if not icons[i] and layer.text[i] != " ")
        assert not any("icon font" in note for note in notes)
        assert not any(icons[at:at + len(new)]) and styles[at]["Font"] == styles[body]["Font"]
        assert fills[at] == fills[body]


TURTLE = "Auxiliary/Minions/Turtle.psd"               # '(1GCD)' under a Color Overlay, 'Ability FX: (1GCD)' over it
BLOOD_BOMB = "Items/Attack/3 Stars/Blood_Bomb.psd"       # Pin Light: its [machine] token bare, no badge FX layer


def test_typed_icons_under_any_tint(clone, parser, chart, tmp_path):
    """Review 2026-10-23: the tint counted only an opaque Normal overlay. Soul of Eden's Pin Light blend printed a typed
    (2CD) white on cyan, Ice Staff's two 69% gradients a pale blue one and Holy Mantle's Pin Light a washed [fire], The
    Patients' 78% opacity a dimmed one, Claw's and Miasma's Exposure 1 clipped to Text a pale one (reviews 2026-10-24):
    _tinted names each, and the edit is flagged. Binge Eater, Pin Light with an old badge layer: the layer goes (its
    words fall in a badge) and a typed badge is told as any (no overlay: no alternates)."""
    fonts = str(clone / pe.FONTS_DIR)
    for rel, why in (("Items/Equip/2 Stars/Soul_of_Eden.psd", "its Pin Light blending"),
                     ("Items/Equip/2 Stars/Ice_Staff.psd", "its Gradient Overlay"),
                     ("Items/Equip/4 Stars/Holy_Mantle.psd", "its Pin Light blending"),
                     ("Creatures/Other/3 Stars/The_Patients.psd", "its opacity or fill below full"),
                     ("Auxiliary/Minions/Claw.psd", "'Exposure 1', clipped to its group 'Text'"),
                     ("Auxiliary/Minions/Miasma.psd", "'Exposure 1', clipped to its group 'Text'")):
        layer = pe.ability_layer(PSDImage.open(_card(clone, rel)[0]))
        assert pe._tinted(layer) == why and not pe._overlaid(layer)
        assert pe.one_colour(layer) == ("Overlay" in why)
    psd = PSDImage.open(_card(clone, "Items/Equip/4 Stars/Holy_Mantle.psd")[0])
    edit = pe.set_text_layer(psd, "ability", pe.normalize_ability(pe.ability_layer(psd).text) + " [fire]", fonts, chart,
                             parser=parser)
    flagged(edit.notes, r"^unsupported-card: ability: \[fire\]: the Ability's look \(its Pin Light blending\) changes the "
                        r"typed icon's colours$")
    assert not pe._tinted(pe.ability_layer(PSDImage.open(_card(clone, "Auxiliary/Creatures/Mettaton_NEO.psd")[0])))
    psd = PSDImage.open(_at(clone, tmp_path, BADGED, "Items/Equip/4 Stars/Binge_Eater.psd")[0])
    text = pe.normalize_ability(pe.ability_layer(psd).text) + " (2CD) Die."
    edit = pe.set_text_layer(psd, "ability", text, fonts, chart, parser=parser)
    assert edit.fx_names == [] and edit.dropped == ["Ability FX: (1CD)"]
    assert "Ability FX: (1CD) deleted: its words now fall in a badge or token" in edit.notes
    flagged(edit.notes, r"^unsupported-card: ability: \(2CD\): the Ability's look \(its Pin Light blending\) changes the "
                        r"typed badge's colours$")


def test_a_badge_edited_by_deleting_letters_takes_the_alternates(clone, parser, chart, tmp_path):
    """Review 2026-10-23: Turtle's "(1GCD)" made "(1CD)" keeps every character, so it does not count as typed; under
    the Ability's Color Overlay it takes Stylistic Alternates all the same (every badge does), and the old badge layer
    goes, every gate passing, nothing told about colours."""
    paths = _at(clone, tmp_path, BADGED, TURTLE)
    old = pe.normalize_ability(pe.parse_card(parser, paths[0], TURTLE)["card"]["ability"])
    parsed, baked = _bake(clone, parser, TURTLE, {"ability": old.replace("(1GCD)", "(1CD)")}, tmp_path, chart, paths=paths)
    edit, = baked.edits
    assert edit.fx_names == [] and edit.dropped == ["Ability FX: (1GCD)"] and baked.fx == []
    assert baked.fx_notes == ["Ability FX: (1GCD) deleted: the edit changes its '(1GCD)' (now '(1CD)'), which would lose "
                              "the layer's style"]
    layer = pe.ability_layer(PSDImage.open(baked.psd_path))
    assert [layer.text[a:b] for a, b in pe.stylistic_alternates(layer)] == ["(1CD)"]


def test_alternates_go_on_badges_and_stickers_only(clone):
    """set_alternates (owner 2026-10-25): Stylistic Alternates on the badges and stickers, off on a typed character that
    took them from the badge before it; a kept one keeps its flag. alternate_spans picks badges and :stickers only."""
    text = "(1CD) Burn [fire] and [fire:sticker]."
    drawn = [(0, 5), (11, 17), (22, 36)]
    assert pe.alternate_spans(text, drawn) == [(0, 5), (22, 36)]
    psd = PSDImage.open(_card(clone, MINI_DOOMER)[0])
    layer = pe.ability_layer(psd)
    at, end = layer.text.index("(BOT)"), len(layer.text)
    layer.set_span_style(0, end, StylisticAlternates=True)
    pe.set_alternates(layer, [(at, at + 5)], [(at + 5, end)])
    assert pe.stylistic_alternates(layer) == ((0, at + 5),)
    pe.set_alternates(layer, [(at, at + 5)], [(0, end)])
    assert pe.stylistic_alternates(layer) == ((at, at + 5),)


def test_bare_icons_under_a_tinted_ability(clone, tmp_path):
    """bare_icons, independent of the rebuild: Turtle's badge under its Color Overlay is in the overlay's colour until
    it takes Stylistic Alternates (owner 2026-10-25: one colour on purpose); Blood Bomb's [machine] (Pin Light) is bare.
    gate_fx tells neither under the Ability (a title's still is, test_gate_fx_checks_a_title_edits_icons)."""
    from psd_tools.composite.text import FontMap
    fonts_dir = str(clone / pe.FONTS_DIR)
    fonts = FontMap(dirs=[fonts_dir])
    turtle = _at(clone, tmp_path, BADGED, TURTLE)[0]
    old = PSDImage.open(turtle)
    assert pe.bare_icons(old, fonts) == Counter({"(1gcd)": 1})
    psd = PSDImage.open(turtle)
    layer = pe.ability_layer(psd)
    at = layer.text.index("(1GCD)")
    layer.set_span_style(at, at + 6, StylisticAlternates=True)
    assert pe.bare_icons(psd, fonts) == Counter()
    edit = SimpleNamespace(field="ability", fx_names=[], several=False)
    assert pe.gate_fx(psd, [edit], fonts_dir, None) == [] and pe.gate_fx(old, [edit], fonts_dir, None) == []
    bomb = PSDImage.open(_card(clone, BLOOD_BOMB)[0])
    assert pe.bare_icons(bomb, fonts) == Counter({"[machine]": 1}) and pe.gate_fx(bomb, [edit], fonts_dir) == []


def test_letters_a_deletion_leaves_in_the_icon_font_are_flagged(clone, parser, chart, tmp_path):
    """"(1GCD)" made "(GCD)" (Turtle) left "(GCD)" in the icon font, drawn as plain letters: the check looked only at
    typed characters. Any letter the icon font now draws plainly is told, unless it did before the edit. A "★" typed
    for the badge is told under the overlay (a colour icon; the old badge layer goes)."""
    turtle = _at(clone, tmp_path, BADGED, TURTLE)[0]
    psd = PSDImage.open(turtle)
    text = pe.normalize_ability(pe.ability_layer(psd).text)
    edit = pe.set_text_layer(psd, "ability", text.replace("(1GCD)", "(GCD)"), str(clone / pe.FONTS_DIR), chart, parser=parser)
    flagged(edit.notes, r"^unsupported-card: ability: '\(GCD\)' set in the icon font, which draws no badge or icon of it$")
    psd = PSDImage.open(turtle)
    edit = pe.set_text_layer(psd, "ability", text.replace("(1GCD)", "★"), str(clone / pe.FONTS_DIR), chart, parser=parser)
    flagged(edit.notes, r"^Ability FX: \(1GCD\) deleted: its words left the ability$")
    flagged(edit.notes, r"^unsupported-card: ability: ★: the Ability's look \(its Color Overlay\) changes the typed icon's")


def test_gate_fx_tells_letters_in_the_icon_font(clone):
    """lettered_icons, independent of icon_text: "[fire:]" typed right after The Hive's (1GCD) (no overlay), in the badge's
    icon font, shapes as seven letters, no ligature: gate_fx tells it. The card as it is draws none, and its badge and
    token are one cluster each."""
    from psd_tools.composite.text import FontMap
    fonts_dir = str(clone / pe.FONTS_DIR)
    fonts = FontMap(dirs=[fonts_dir])
    old, psd = PSDImage.open(_card(clone, HIVE)[0]), PSDImage.open(_card(clone, HIVE)[0])
    assert pe.lettered_icons(old, fonts) == Counter()
    layer = pe.ability_layer(psd)
    text = layer.text.replace("(1GCD) Summon", "(1GCD)[fire:] Summon")
    pe.splice_text(layer, text, pe.edit_parts(layer.text, text, *pe.changed_range(layer.text, text)))
    layer.rasterize(fonts=fonts)
    assert pe.lettered_icons(psd, fonts) == Counter("[fire:]")
    assert pe.gate_fx(psd, [SimpleNamespace(field="ability", fx_names=[], several=False)], fonts_dir, None, old) == [
        "unsupported-card: ability: ':[]efir': the icon font draws them as letters, no badge or icon"]


def test_gate_fx_tells_a_token_not_shaped_as_one_icon(clone, parser):
    """unshaped_icons, the layout's check of icon_text: each badge or token it reads is one icon-font cluster. A "[fire]"
    typed in The Hive's body font (an edit's style there) is six letters: gate_fx tells it; its badge and token as they
    are pass."""
    from psd_tools.composite.text import FontMap
    fonts_dir = str(clone / pe.FONTS_DIR)
    fonts = FontMap(dirs=[fonts_dir])
    old, psd = PSDImage.open(_card(clone, HIVE)[0]), PSDImage.open(_card(clone, HIVE)[0])
    assert pe.unshaped_icons(old, fonts, parser.icons) == Counter()
    layer = pe.ability_layer(psd)
    text = layer.text.replace("onto any", "onto [fire] any")
    pe.splice_text(layer, text, pe.edit_parts(layer.text, text, *pe.changed_range(layer.text, text)))
    layer.rasterize(fonts=fonts)
    assert not any(pe._char_styles(layer)[1][i] for i in range(text.index("[fire]"), text.index(" any")))
    assert pe.unshaped_icons(psd, fonts, parser.icons) == Counter({"[fire]": 1})
    assert pe.gate_fx(psd, [SimpleNamespace(field="ability", fx_names=[], several=False)], fonts_dir, None, old) == []   # no vocabulary
    assert pe.gate_fx(psd, [SimpleNamespace(field="ability", fx_names=[], several=False)], fonts_dir, None, old, parser.icons) == [
        "unsupported-card: ability: [fire]: not drawn as one badge or icon"]


def test_a_line_typed_above_keeps_the_badge_it_starts_like(clone, parser, chart):
    """"(1GCD) Heal 1 HP." typed above The Hive's "(1GCD) Summon": the engine's prefix took the kept "(1GCD) " for the
    new line's and retyped it after, in the body font (178 of 768 cards, 11-15). It stays in the icon font, untold."""
    from psd_tools.composite.text import FontMap
    fonts_dir = str(clone / pe.FONTS_DIR)
    old, psd = PSDImage.open(_card(clone, HIVE)[0]), PSDImage.open(_card(clone, HIVE)[0])
    layer = pe.ability_layer(psd)
    edit = pe.set_text_layer(psd, "ability", "(1GCD) Heal 1 HP.\r" + pe.normalize_ability(layer.text), fonts_dir, chart,
                             parser=parser)
    at = layer.text.index("(1GCD) Summon")
    assert all(pe._char_styles(layer)[1][at:at + 6])
    layer.rasterize(fonts=FontMap(dirs=[fonts_dir]))
    assert pe.gate_fx(psd, [edit], fonts_dir, None, old, parser.icons) == [] and edit.notes == []


@pytest.mark.parametrize("how", ["join", "split"])
def test_a_line_join_or_split_keeps_every_letters_look(clone, parser, chart, how):
    """Spawn of the Forbidden One's first two lines joined, or its first line split at its middle space: every kept
    letter keeps its fill, font and underline, as in Photoshop (11-15: the joined line 2 took line 1's white underlined
    look, the split line 1 gained line 3's underline)."""
    def looks(layer):
        fonts = [str(font["Name"].value) for font in layer.resource_dict["FontSet"]]
        style, out = layer.engine_dict["StyleRun"], []
        for n, run in zip(style["RunLengthArray"], style["RunArray"]):
            data = run["StyleSheet"]["StyleSheetData"]
            fill = tuple(float(v) for v in data["FillColor"]["Values"]) if "FillColor" in data else None
            out += [(fill, fonts[int(data["Font"])], bool(data.get("Underline", False)))] * int(n)
        return out

    psd = PSDImage.open(_card(clone, SPAWN)[0])
    layer = pe.ability_layer(psd)
    old, before = layer.text, looks(layer)
    status = {i for s, e, _ in pe.status_spans(old, chart, pe.icon_spans(layer)) for i in range(s, e)}   # chart fills
    line = old.index("\r")
    at = line if how == "join" else old.index(" ", line // 2)
    text = old[:at] + (" " if how == "join" else "\r") + old[at + 1:]
    edit = pe.set_text_layer(psd, "ability", text, str(clone / pe.FONTS_DIR), chart, parser=parser)
    after = looks(layer)
    assert layer.text == text and edit.notes == []
    kept = [i for i in range(len(old)) if i != at and i not in status]
    assert [before[i] for i in kept] == [after[i] for i in kept]


DART = "N.M.E/Electric_Dart.psd"   # 'Purchase Cost' line in its own font, 26.7 pt leading at 168.8 pt text


def test_a_line_typed_under_a_header_takes_the_next_lines_look(clone, parser, chart):
    """A line typed right under Electric Dart's cost line (a header: heads) takes the next line's look, font, size,
    leading and fill, not the cost line's (r48: it printed on top of it); one typed at the end keeps the caret's."""
    def look(layer, i):
        s = next(run.style for p in layer.typesetting for run in p.runs if run.start <= i < run.end)
        return s.font_name, s.font_size, s.leading, s.auto_leading, s.fill_color

    for where in ("under", "end"):
        psd = PSDImage.open(_card(clone, DART)[0])
        layer = pe.ability_layer(psd)
        old = layer.text
        lines, _, found = pe.heads(layer)
        assert [old[slice(*lines[k])] for k in found] == ["Purchase Cost: 5 Points"]
        reading = pe.normalize_ability(old)
        at = reading.index("\n") if where == "under" else len(reading)
        pe.set_text_layer(psd, "ability", reading[:at] + "\nGain 1 SP." + reading[at:], str(clone / pe.FONTS_DIR), chart,
                          parser=parser)
        new = layer.text
        typed, body = look(layer, new.index("Gain 1 SP.")), look(layer, new.index("Deal"))
        above = look(layer, len(new[:new.index("Gain 1 SP.")].rstrip(" \r\x03")) - 1)
        assert typed == (body if where == "under" else above) and typed[0] != "EBGaramond-Regular"


def test_icon_text_follows_the_fonts_spellings(parser):
    """What the stoogedings font draws (its GSUB): timing tags of badge_tags() and costs of cost_tags() in any case (not
    a cost glued to a number, "2(x counters)", nor one past the font's numbers), tokens the vocabulary knows with a
    variant the font has; not "[fire: no]" (no space by the variant) or "[foo]". canonical_tokens reads them as the
    parser does in the icon font, and classify calls "[Fire]" for "[fire]" redundant."""
    text = "(1cd)(Action)(2 points) [Fire:Sticker] [fire: no] [foo] [warp star] [fire:NO] (2/3GCD)"
    assert [text[a:b] for a, b in pe.icon_text(text, parser.icons)] == [
        "(1cd)", "(Action)", "(2 points)", "[Fire:Sticker]", "[warp star]", "[fire:NO]", "(2/3GCD)"]
    assert [text[a:b] for a, b in pe.icon_text(text, None)][3:8] == ["[Fire:Sticker]", "[fire: no]", "[foo]", "[warp star]", "[fire:NO]"]
    more = "Deal 2(x counters) DMG. (x counters)(-2/1cd)(7 Star Points)(51 points)(12/10CD)(1.5 POINTS)"
    assert [more[a:b] for a, b in pe.icon_text(more, None)] == ["(x counters)", "(-2/1cd)", "(7 Star Points)", "(1.5 POINTS)"]
    assert pe.canonical_tokens(text, parser.icons) == "(1cd)(Action)(2 points) [fire] [fire: no] [foo] [warpstar] [fire:no] (2/3GCD)"
    parsed = {"card": {"ability": "Deal 1 [fire] damage."}}
    assert pe.classify(parsed, {"ability": "Deal 1 [Fire] damage."}, parser=parser).redundant == ["ability"]
    assert pe.classify(parsed, {"ability": "Deal 1 [Fire] damage."}).jobs == {"ability": "Deal 1 [Fire] damage."}
    assert len(pe.BADGE_TAGS) == 1140 and len(pe.COST_TAGS) == 682 and pe.BADGE_KEYS["action"] == "Action"


def test_icon_style_takes_the_commonest_size_first(parser, monkeypatch):
    """Owner 2026-10-24: a typed badge takes the card's usual badge size. Three 32 pt badges each with its own baseline
    shift and two alike at 18 pt: 32 pt (the commonest whole style was the 18 pt one), then its commonest style."""
    text = "(1CD)(1CD)(1CD)(2U)(2U) Die."
    layer = SimpleNamespace(text=text)
    style = lambda size, shift: {"Font": pe.ICON_FONT, "FontSize": size, "BaselineShift": shift}
    looks = [style(32.0, 0.0)] * 5 + [style(32.0, 1.0)] * 5 + [style(32.0, 2.0)] * 5 + [style(18.0, 5.0)] * 8
    styles = looks + [{"Font": "Body", "FontSize": 32.0}] * (len(text) - len(looks))
    monkeypatch.setattr(pe, "_char_styles", lambda _: ([None] * len(text), [i < len(looks) for i in range(len(text))],
                                                       styles, [0] * len(text)))
    got = pe.icon_style(layer, True, parser.icons)
    assert (got["FontSize"], got["BaselineShift"]) == (32.0, 0.0)


PALACE = "Field/4 Stars/Palace_of_Shadow.psd"   # [dark:sticker] white on its white first line, [light:sticker] in grey


def test_a_typed_variant_is_an_edit(clone, parser):
    """A box's token changed only to a variant ([light] -> [light:glow], the token picker's) is a job, not 'already on
    the card'; the box's plain token, or the variant the layer prints ([dark:sticker]), stays redundant."""
    path = _card(clone, PALACE)[0]
    psd = PSDImage.open(path)
    parsed = pe.parse_card(parser, path, PALACE, psd)
    box = pe.card_parts(psd, PALACE, pe._card_name(parsed), parser)["ability"][0]
    assert "[dark]" in box["text"] and "[light]" in box["text"]
    for typed, job in (("[dark:sticker]", False), ("[Dark]", False), ("[dark:glow]", True)):
        edit = {"field": "ability", "sha": box["sha"], "text": box["text"].replace("[dark]", typed, 1)}
        plan = pe.plan_parts(psd, parsed, {str(box["id"]): edit}, parser)
        assert (str(box["id"]) in plan.jobs) == job, typed
    assert not pe._part_same("Burn [fire]", "Burn [fire:tint]", parser.icons, raw="Burn [Fire]")
    assert pe._part_same("Burn [fire]", "Burn [fire:tint]", parser.icons)     # no layer text: as before


def test_a_typed_variant_replaces_the_printed_one(clone, parser, chart, tmp_path):
    """Afraid prints [dark:sticker], its box [dark]: typed [dark:glow] takes the sticker's place (letter by letter it
    printed '[dark:glow:sticker]' and the read-back refused, r47); a case change keeps the printed variant."""
    assert pe.project("affect [darkmatter].", "affect [darkmatter:glow].", "affect [darkmatter:sticker].") \
        == "affect [darkmatter:glow]."
    assert pe.project("affect [dark].", "affect [Dark].", "affect [dark:sticker].") == "affect [Dark:sticker]."
    psd_path, png = _card(clone, AFRAID)
    psd = PSDImage.open(psd_path)
    parsed = pe.parse_card(parser, psd_path, AFRAID, psd)
    box = pe.card_parts(psd, AFRAID, pe._card_name(parsed), parser)["ability"][0]
    edit = {"field": "ability", "sha": box["sha"], "text": box["text"].replace("[dark]", "[dark:glow]")}
    jobs = pe.classify(parsed, {"parts": {str(box["id"]): edit}}, psd, parser).jobs
    baked = pe.apply_jobs(psd_path, png, AFRAID, jobs, parsed, parser, str(tmp_path), str(clone / pe.FONTS_DIR), chart,
                          psd=psd)
    layer = {layer.layer_id: layer for layer in PSDImage.open(baked.psd_path).descendants()}[box["id"]]
    assert "[dark:glow]" in layer.text and "sticker" not in layer.text


BENCH ="Field/1 Stars/Bench.psd"           # its title 'Bench', no effects, room for an icon after it
NEO = "Auxiliary/Creatures/Mettaton_NEO.psd"   # its title under a gradient overlay


def test_gate_fx_checks_a_title_edits_icons(clone, parser):
    """A title edit's icons take the Ability's icon checks (owner 2026-10-24, gate_fx's titles): "[fire]" typed in
    Bench's title in its own font is six letters (unshaped_icons), "[fire:]" in the icon font seven (lettered_icons),
    and under Mettaton NEO's gradient overlay an icon is bare (bare_icons); each is told. One set right passes."""
    from psd_tools.composite.text import FontMap
    fonts_dir = str(clone / pe.FONTS_DIR)
    fonts = FontMap(dirs=[fonts_dir])
    edits = [SimpleNamespace(field="name", fx_names=[])]
    for rel, title, icon, why in ((BENCH, "Bench [fire]", False, r"\[fire\]: not drawn as one badge or icon"),
                                  (BENCH, "Bench [fire:]", True, r"the icon font draws them as letters"),
                                  (NEO, "Mettaton NEO [fire]", True, r"\[fire\]: under the title's look \(its Gradient Overlay\)"),
                                  (BENCH, "Bench [fire]", True, None)):
        old, psd = PSDImage.open(_card(clone, rel)[0]), PSDImage.open(_card(clone, rel)[0])
        layer = pe.name_layer(psd, Path(rel).stem.replace("_", " "))
        layer.set_text(title)
        if icon:
            layer.add_font(pe.ICON_FONT)
            layer.set_span_style(title.index("["), len(title), Font=pe.ICON_FONT)
        layer.rasterize(fonts=fonts)
        titles = (layer, pe.name_layer(old, Path(rel).stem.replace("_", " ")))
        assert pe.gate_fx(psd, [SimpleNamespace(field="ability", fx_names=[], several=False)], fonts_dir, None, old, parser.icons) == []
        notes = pe.gate_fx(psd, edits, fonts_dir, None, old, parser.icons, titles)
        if why is None:
            assert notes == []
        else:
            flagged(notes, "^unsupported-card: name: .*" + why)


MIASMA = "Auxiliary/Minions/Miasma.psd"   # its merged image a third of the file


def test_layer_records_compare_channel_bytes(tmp_path):
    """layer_records holds each channel's bytes as read: a same-length change shows, records taken before it stay."""
    from psd_tools.api.layers import PixelLayer
    psd = PSDImage.new("RGB", (8, 8))
    psd.append(PixelLayer.frompil(Image.new("RGB", (8, 8), (200, 30, 30)), psd, "Square"))
    psd.save(str(tmp_path / "a.psd"))
    old, psd = pe.layer_records(str(tmp_path / "a.psd")), PSDImage.open(tmp_path / "a.psd")
    taken = pe.layer_records(psd)
    channel = psd._record.layer_and_mask_information.layer_info.channel_image_data[0][1]
    channel.data = channel.data[:-1] + bytes([channel.data[-1] ^ 1])
    assert taken == old and pe.layer_records(psd) != old
    with pytest.raises(TypeError):
        hash(old[0]["channels"])

def test_save_psd_writes_effects_photoshop_reads(clone, tmp_path):
    """An effects block at version 1 (psd-tools' set_data, 11-08): Photoshop 2023 cannot read it; save_psd writes 0."""
    psd = PSDImage.open(_card(clone, GASOLINE)[0])
    layer = next(one for one in psd.descendants() if Tag.OBJECT_BASED_EFFECTS_LAYER_INFO in one.tagged_blocks)
    layer.tagged_blocks[Tag.OBJECT_BASED_EFFECTS_LAYER_INFO].data.version = 1
    assert pe.unreadable_effects(psd) == [layer]
    old = pe.layer_records(psd)
    pe.save_psd(psd, str(tmp_path / "fx.psd"))
    assert pe.unreadable_effects(PSDImage.open(tmp_path / "fx.psd")) == []
    pe.gate_bytes(old, str(tmp_path / "fx.psd"), [])          # the repair is no change to the gates


def test_a_first_strip_passes_the_size_gate(clone, tmp_path):
    """A2: a card's first strip may shrink it past SIZE_TOLERANCE (its old merged image left out of both); a save cut
    short by as much still refuses."""
    path = _card(clone, MIASMA)[0]
    stripped = tmp_path / "stripped.psd"
    pe.save_psd(PSDImage.open(path), str(stripped))
    assert stripped.stat().st_size < Path(path).stat().st_size * (1 - pe.SIZE_TOLERANCE)
    pe.gate_size(path, str(stripped))
    cut = tmp_path / "cut.psd"
    cut.write_bytes(stripped.read_bytes()[:int(stripped.stat().st_size * 0.7)])
    with pytest.raises(pe.Refused, match="size"):
        pe.gate_size(str(stripped), str(cut))


def test_merge_records_follows_renames():
    """A renamed PSD keeps its records (11-11: 25 renames lost theirs): git's renames first, then a stars edit's move,
    else the one PSD in its folder named alike (case, punctuation); never onto a path with an entry, never a guess."""
    render = {"A/Sir_Grodus.psd": {"icc": [1]}, "A/Bob-ulk.psd": {"icc": [2]}, "A/P.A.N.D.A.psd": {"icc": [3]},
              "A/Moved.psd": {"icc": [4]}, "A/Old.psd": {"icc": [5]}, "A/Taken.psd": {"icc": [6]}, "A/taken!.psd": {"icc": [7]},
              "A/Twin.psd": {"icc": [8]}}
    spot = {"A/hr-h.psd": {"7": {"core": [1, 2, 3, 4]}}}
    paths = {"A/Grodus.psd", "A/Bob-Ulk.psd", "A/PANDA.psd", "B/Moved.psd", "B/Old_one.psd", "A/taken!.psd", "A/TWIN.psd",
             "A/twin.psd", "A/HR-H.psd"}
    out_r, out_s = pe.merge_records(render, spot, [], paths, {"A/Sir_Grodus.psd": "A/Grodus.psd", "A/Taken.psd": "A/taken!.psd"})
    assert out_r == {"A/Grodus.psd": {"icc": [1]}, "A/Bob-Ulk.psd": {"icc": [2]}, "A/PANDA.psd": {"icc": [3]},
                     "B/Moved.psd": {"icc": [4]}, "A/Old.psd": {"icc": [5]}, "A/Taken.psd": {"icc": [6]},
                     "A/taken!.psd": {"icc": [7]}, "A/Twin.psd": {"icc": [8]}}
    assert out_s == {"A/HR-H.psd": {"7": {"core": [1, 2, 3, 4]}}}
    assert "A/Sir_Grodus.psd" in pe.merge_records(render, spot, [], paths)[0]      # a word rename: git's only


KEL = "Creatures/Omori/3 Stars/Kel.psd"   # its stat labels drawn straight in its stored image


def test_the_render_record_draws_as_the_stored_image(clone):
    """A16: the facts read off Kel's stored image (its ICC vote; each type layer straight or in the gamma) draw the card
    stripped of it as the stored image's blends did, in the bake's renders; with none its straight labels move."""
    path, png = _card(clone, KEL)
    psd, raw = PSDImage.open(path), Path(path).read_bytes()
    facts = pe.look_facts(psd, Image.open(png))
    assert "straight" in {how for _, how in facts["text"].values()} and facts["icc"][1] >= pe.ICC_MIN_PX
    want = pe.render_all(psd)
    bare = pe.edit_copy(psd, raw)
    pe._LOOKS.pop(bare, None)
    pe.strip(bare)
    assert not bare.has_preview() and not np.array_equal(pe.render_all(bare), want)
    stripped = pe.use_record(PSDImage.open(BytesIO(raw)), KEL, facts)
    pe.strip(stripped)
    assert np.array_equal(pe.render_all(stripped), want)
    assert pe.icc_vote(stripped, Image.open(png)) == tuple(facts["icc"]) and pe.export_icc(stripped, Image.open(png)) \
        == pe.export_icc(psd, Image.open(png))


def test_a_straight_bake_draws_its_edited_text_in_the_gamma():
    """Photoshop draws a type layer it redraws in the text gamma on a card exported straight too (Wooden_Spikes'
    title: 577 px off its export): "straight" pins the edited layers as "preview" does; "gamma" draws all in it."""
    psd = PSDImage.new("RGB", (4, 4))
    gamma = pe.text_kwargs(psd, "preview", (7,))["layer_text_gamma"][7]
    assert gamma is not None
    assert pe.text_kwargs(psd, "straight", (7,)) == {"text_gamma": None, "layer_text_gamma": {7: gamma}}
    assert pe.text_kwargs(psd, "straight") == {"text_gamma": None}
    assert pe.text_kwargs(psd, "gamma", (7,)) == {"text_preview": False}


def test_the_edit_copy_renders_as_the_card(clone):
    """K-3/K-5: apply_jobs edits the card opened again from its bytes (a deepcopy lost Lorian's smart filters, review
    2026-10-24), with the card's eye flags, sharing its one stored-preview read (icc_vote, renders)."""
    from psd_tools.composite.composite import _TEXT_REFERENCES
    path = _card(clone, LORIAN)[0]
    old, raw = PSDImage.open(path), Path(path).read_bytes()
    layer = next(layer for layer in old.descendants() if layer.kind == "smartobject" and layer.visible)
    layer.visible = False
    copy = pe.edit_copy(old, raw)
    assert [entry[1:] for entry in copy._opened_records.values()] == [entry[1:] for entry in old._opened_records.values()]
    assert np.array_equal(pe.render_all(copy), pe.render_all(old))
    assert _TEXT_REFERENCES[copy][1] is _TEXT_REFERENCES[old][1]
    assert np.array_equal(np.asarray(pe.preview_image(copy)), np.asarray(old.topil(apply_icc=False)))
    copy[0].move_to(copy, index=1)
    with pytest.raises(pe.Refused, match="other layers"):
        pe.edit_copy(copy, raw)


def _runs(layer) -> list:
    """(text, font, size, fill) per style run."""
    return [(layer.text[r.start:r.end], r.style.font_name, round(r.style.font_size, 2),
             tuple(round(v, 3) for v in r.style.fill_color[-3:])) for p in layer.typesetting for r in p.runs]


def _at(clone, tmp_path, rev: str, rel: str) -> tuple:
    """rel's PSD and PNG at rev, in tmp_path/at/."""
    out = tmp_path / "at"
    out.mkdir(exist_ok=True)
    paths = []
    for ext in (".psd", ".png"):
        name = rel[:len(rel) - 4] + ext
        (out / Path(name).name).write_bytes(at_rev(clone, rev, name))
        paths.append(str(out / Path(name).name))
    return tuple(paths)


def test_typed_text_keeps_the_layers_characters_and_takes_the_body_colour(clone, parser, chart):
    """Bake bugs (owner 2026-10-25): text typed at a line's end in a line of several colours takes the body fill, not
    the coloured word beside it (Binge Eater's ", 1T" after its olive "SPD"), typed inside a run that run's; a whole
    ability edit keeps what the parser's reading leaves out (Deepnest's "reroll :3": normalize_ability dropped it)."""
    fonts = str(clone / pe.FONTS_DIR)
    psd = PSDImage.open(_card(clone, "Items/Equip/4 Stars/Binge_Eater.psd")[0])
    layer = pe.ability_layer(psd)
    body, olive = pe.body_fill(layer, chart), pe._char_styles(layer)[0][layer.text.index("SPD")]
    old = pe.normalize_ability(layer.text)
    pe.set_text_layer(psd, "ability", old.replace("-1 SPD", "-1 big SPD, 1T", 1), fonts, chart, parser=parser)
    fills, text = pe._char_styles(layer)[0], layer.text
    assert body != olive and fills[text.index(", 1T") + 3] == body and fills[text.index("big")] == olive
    psd = PSDImage.open(_card(clone, "Field/3 Stars/Deepnest.psd")[0])
    pe.set_text_layer(psd, "ability", "Does nothing at all, reroll:3", fonts, chart, parser=parser)
    assert pe.ability_layer(psd).text == "Does nothing at all, reroll :3"


def test_text_typed_at_a_lines_end_takes_the_lines_colour(clone, parser, chart):
    """Words typed at the end of a line in several colours take the line's own colour where one holds LINE_INK of its
    letters: Chris & Jordi's blue last line printed them in the magenta of its first (Binge Eater's short line: the
    body's)."""
    psd = PSDImage.open(_card(clone, "Creatures/Everhood/5 Stars/Chris_&_Jordi.psd")[0])
    layer = pe.ability_layer(psd)
    body, blue = pe.body_fill(layer, chart), pe._char_styles(layer)[0][layer.text.index("If this creature chooses to d")]
    old = pe.normalize_ability(layer.text)
    pe.set_text_layer(psd, "ability", old + " Gain 2 DEF.", str(clone / pe.FONTS_DIR), chart, parser=parser)
    fills, text = pe._char_styles(layer)[0], layer.text
    assert body != blue and {fills[i] for i in range(text.index("Gain 2"), text.index("Gain 2") + 11)} == {blue}


def test_a_lines_colour_counts_by_8_bit_value(clone, parser, chart):
    """Yin Yarn's Mega Form line is 85% tan seen (#d29c52, as the mock-up counts), its top float variant 61%: words
    typed at its end take the tan, not the body's lavender."""
    psd = PSDImage.open(_card(clone, "Creatures/Kirby/5 Stars/Yin_Yarn.psd")[0])
    layer = pe.ability_layer(psd)
    new = pe.normalize_ability(layer.text).replace("damage reduction.", "damage reduction. Gain 2 DEF.", 1)
    pe.set_text_layer(psd, "ability", new, str(clone / pe.FONTS_DIR), chart, parser=parser)
    fills, at = pe._char_styles(layer)[0], layer.text.index("Gain 2")
    assert {pe._hex(fills[i]) for i in range(at, at + 11)} == {"#d29c52"}


def test_story_style_drift_compares_kerning(clone):
    """B12: Pandamonium's Health is kerned off in its Txt2 story (Photoshop's), on in TySh (the engine's); the drift says
    so, the bake's own check leaves it (kerning=False: an edited layer follows the story, the others keep their pixels)
    and follow_kerning makes TySh the story's."""
    psd = PSDImage.open(_card(clone, "Items/Active/4 Stars/Pandamonium.psd")[0])
    assert pe.story_style_drift(psd) == [("Health", "AutoKerning at 1: layer True, story False")]
    assert pe.story_style_drift(psd, kerning=False) == []
    health = next(layer for layer in psd.descendants() if layer.name == "Health")
    assert pe.follow_kerning(psd, health) and pe.story_style_drift(psd) == [] and not pe.follow_kerning(psd, health)


def test_text_typed_before_a_paragraph_is_kerned(clone, parser, chart):
    """Pot Full of Spiders!' first letter is unkerned in TySh; its story run leaves kerning to its sheet, whose parent
    Normal kerns. follow_kerning turns it on (no drift either way), so text typed before it is kerned as Photoshop
    draws it (Gulka's insert wrapped onto a 4th line)."""
    def kerned(layer):
        style = layer.engine_dict["StyleRun"]
        return [v is None or bool(getattr(v, "value", v)) for n, run in zip(style["RunLengthArray"], style["RunArray"])
                for v in [run["StyleSheet"]["StyleSheetData"].get("AutoKerning")] * int(n)]
    rel = "Creatures/Crypt/2 Stars/Pot_Full_of_Spiders!.psd"
    psd = PSDImage.open(_card(clone, rel)[0])
    layer = pe.ability_layer(psd)
    assert not kerned(layer)[0] and pe.story_style_drift(psd) == []
    assert pe.follow_kerning(psd, layer) and kerned(layer)[0] and pe.story_style_drift(psd) == []
    psd = PSDImage.open(_card(clone, rel)[0])
    old = pe.normalize_ability(pe.ability_layer(psd).text)
    pe.set_text_layer(psd, "ability", "Draw a card. " + old, str(clone / pe.FONTS_DIR), chart, parser=parser)
    layer = pe.ability_layer(psd)
    assert layer.text.startswith("Draw a card. ") and all(kerned(layer)[:13])


def test_a_two_site_edit_bakes_its_runs_into_the_story(clone, parser, chart, tmp_path):
    """Through apply_jobs and every gate: the saved PSD's TySh and Txt2 story agree run by run (story_style_drift) and
    keep the badge between the edits."""
    paths = _at(clone, tmp_path, COLOURED, PIZZA)
    old = pe.parse_card(parser, paths[0], PIZZA)["card"]["ability"]
    new = old.replace("add 1 bar", "add 2 bar", 1).replace("one 2 star", "one 3 star", 1)
    _, baked = _bake(clone, parser, PIZZA, {"ability": new}, tmp_path, chart, paths=paths)
    saved = PSDImage.open(baked.psd_path)
    assert pe.story_style_drift(saved) == []
    assert pe.normalize_ability(baked.reparse["card"]["ability"]) == pe.normalize_ability(new)
    badges = [r[0] for r in _runs(pe.ability_layer(saved)) if r[1] == "stoogedings-Regular"]
    assert badges == ["(1GCD)", "(1CD)", "(1GCD)"]


def test_new_text_past_its_design_is_told(clone, parser, chart):
    """Review 2026-10-24: an Ability's added line printed over what lies below its old text (Deep Focus' flourish, Holy
    Card's torn panel border, Autopsy Report off its box) with no note; inks_over passed them, the old ink touching
    those layers elsewhere. It bakes set smaller until it stays off them and no lower than the old text (fit_below, the
    website preview's fit), else with a note, off the card at the largest size on it (six more sentences on Deep
    Focus: r32, lifted at full size over its art); a line added on the plain panel has none."""
    fonts = str(clone / pe.FONTS_DIR)
    focus, gain = "Items/Equip/3 Stars/Deep_Focus.psd", " Gain 1 HP. Die."
    for rel, more, want in ((focus, gain, "fit"), ("Items/Equip/2 Stars/Holy_Card.psd", gain, "fit"),
                            ("Auxiliary/Items/Autopsy_Report.psd", gain, "fit"), (focus, " Gain 1 HP and draw a card." * 6, "told"),
                            ("Auxiliary/Creatures/Mettaton_EX.psd", gain, None)):
        psd_path = _card(clone, rel)[0]
        psd = PSDImage.open(psd_path)
        old = pe.normalize_ability(pe.parse_card(parser, psd_path, rel)["card"]["ability"])
        size = _runs(pe.ability_layer(psd))[0][2]
        edit = pe.set_text_layer(psd, "ability", old + more, fonts, chart, parser=parser)
        notes = [note for note in edit.notes if note.startswith("ability: ")]
        fit = _runs(edit.layers[0])[0][2] < size
        assert (bool(notes), bool(fit), edit.lifted) == (want == "told", want is not None, 0), (rel, edit.notes)
        assert all(note.endswith("; check the card") for note in notes)


def test_a_shrunk_ability_grows_back(clone, parser, chart):
    """r16: fit_below only shrinks, from the size the text has now: an Ability an edit set smaller stayed smaller once a
    later edit shortened it (Old Chica, Morpho Knight). With the earlier bake's fit (its verdict) its runs go back to
    the card maker's size first; text that fits no size keeps the size it had."""
    fonts, rel = str(clone / pe.FONTS_DIR), "Items/Equip/3 Stars/Deep_Focus.psd"
    psd = PSDImage.open(_card(clone, rel)[0])
    old = pe.normalize_ability(pe.parse_card(parser, _card(clone, rel)[0], rel)["card"]["ability"])
    sizes = lambda: [run[2] for run in _runs(pe.ability_layer(psd))]
    made = sizes()
    shrunk = pe.set_text_layer(psd, "ability", old + " Gain 1 HP. Die.", fonts, chart, parser=parser)
    small = sizes()
    assert pe.FIT_MIN <= shrunk.fit < 1 and max(small) < max(made)
    long = pe.set_text_layer(psd, "ability", old + " Gain 1 HP and draw a card." * 16, fonts, chart, parser=parser,
                             fit=shrunk.fit)
    assert long.fit == shrunk.fit and set(sizes()) == set(small) and long.lifted > 0   # lifted at that size
    back = pe.set_text_layer(psd, "ability", old, fonts, chart, parser=parser, fit=long.fit)
    assert back.fit == 1.0 and sizes() == pytest.approx(made, abs=0.011)     # the shrink's 2 decimals


def test_ink_checks_look_at_the_text_alone(clone, parser, chart, monkeypatch):
    """11-08: ink_beyond and inks_over build their masks on _ink_box, not the whole canvas: every verdict and px count
    as the whole canvas's (Deep Focus' lines past its old text, then pushed past each edge of the canvas)."""
    real, box, seen = pe.ink_beyond, pe._ink_box, []

    def both(psd, layer, before):
        got = real(psd, layer, before)
        monkeypatch.setattr(pe, "_ink_box", lambda psd, layer, before, pad=0: (0, 0, psd.width, psd.height))
        assert got == real(psd, layer, before)
        monkeypatch.setattr(pe, "_ink_box", box)
        seen.append(got)
        return got
    monkeypatch.setattr(pe, "ink_beyond", both)
    rel = "Items/Equip/3 Stars/Deep_Focus.psd"
    psd = PSDImage.open(_card(clone, rel)[0])
    layer = pe.ability_layer(psd)
    before = pe._on_canvas(layer, (psd.height, psd.width))
    old = pe.normalize_ability(pe.parse_card(parser, _card(clone, rel)[0], rel)["card"]["ability"])
    pe.set_text_layer(psd, "ability", old + " Gain 1 HP and draw a card." * 6, str(clone / pe.FONTS_DIR), chart, parser=parser)
    for dx, dy in ((0, psd.height + 40 - layer.bbox[3]), (-30 - layer.bbox[0], 0), (psd.width + 30 - layer.bbox[2], -30 - layer.bbox[1])):
        pe.nudge(layer, dx, dy)
        both(psd, layer, before)
    assert len(seen) >= 4 and all(search(r"\(\d+ px", got) for got in seen)


def test_an_ability_moves_across_to_keep_its_outline_on_the_card(clone, parser, chart):
    """12-28: a comma typed into a status effect's line set off the card's centre (Paralyzed) cut its outline at the
    card's side: the Ability moves across until it is on, at its size; undone with the px the verdict keeps, it is back
    where the card maker put it. Letters off the card are set smaller where they stand, not moved (Burning)."""
    fonts = str(clone / pe.FONTS_DIR)
    psd = PSDImage.open(_card(clone, AFRAID)[0])
    layer = pe.ability_layer(psd)
    old, edge = layer.text, pe._stroke_reach(layer)
    pe.nudge(layer, edge + 12 - pe._ink_extent(layer)[0], 0)
    place = layer._data.transform
    edit = pe.set_text_layer(psd, "ability", old.replace("affect", "affect,"), fonts, chart, "Afraid", parser)
    x0, _, x1, _ = pe._ink_extent(layer)
    assert edge and x0 == edge and x1 + edge <= psd.width and edit.fit == 1 and edit.moved > 0
    assert layer._data.transform[4] == place[4] + edit.moved and pe.real_notes(edit.notes) == []
    edit = pe.set_text_layer(psd, "ability", old, fonts, chart, "Afraid", parser, anchor=edit.moved)
    assert edit.moved == 0 and layer._data.transform == pytest.approx(place)
    edit = pe.set_text_layer(psd, "ability", old.replace("affect", "affect any"), fonts, chart, "Afraid", parser)
    assert edit.fit < 1 and abs(edit.moved) <= edge and pe.real_notes(edit.notes) == []


def test_an_ability_too_wide_with_its_outline_is_set_smaller(clone, parser, chart, monkeypatch):
    """12-29 ("Set it a bit smaller"): letters that fit on the card with an outline that doesn't, one FIT_STEP smaller, the
    whole outline on it; the letters off the card too: as before."""
    psd = PSDImage.open(_card(clone, AFRAID)[0])
    layer = pe.ability_layer(psd)
    text = layer.text.replace("affect", "affect any more")
    monkeypatch.setattr(pe, "_stroke_reach", lambda layer: 0)
    first = pe.set_text_layer(psd, "ability", text, str(clone / pe.FONTS_DIR), chart, "Afraid", parser)
    plain = pe._ink_extent(layer)[2] - pe._ink_extent(layer)[0]
    psd = PSDImage.open(_card(clone, AFRAID)[0])
    layer, edge = pe.ability_layer(psd), (psd.width - plain) // 2 + 4
    monkeypatch.setattr(pe, "_stroke_reach", lambda layer: edge)
    edit = pe.set_text_layer(psd, "ability", text, str(clone / pe.FONTS_DIR), chart, "Afraid", parser)
    x0, _, x1, _ = pe._ink_extent(layer)
    assert edit.fit == pytest.approx(first.fit * pe.FIT_STEP) and x0 >= edge and x1 + edge <= psd.width


def test_an_ability_off_the_card_moves_up(clone, parser, chart, tmp_path, monkeypatch):
    """11-08: an added line no size fits (fit_below) ran off the card's bottom, unseen (46 cards). The Ability moves up
    until its last line ends where the old one did, TySh and raster together, through every gate (Krabby Patty's, no
    size tried). r32: lifted at full size, Dryya's longer Ability covered its ATK and SPD rows: the largest size on the
    card no lower than the old text is set instead when it prints over less. r44: no such size and, lifted, still off
    the card (a status effect's added line past both sides): the largest size on it once lifted."""
    rel = "Creatures/Hollow Knight/4 Stars/Dryya.psd"
    psd = PSDImage.open(_card(clone, rel)[0])
    old = pe.normalize_ability(pe.parse_card(parser, _card(clone, rel)[0], rel)["card"]["ability"])
    was = _ink(pe.ability_layer(psd), psd)
    size = _runs(pe.ability_layer(psd))[0][2]
    stats = [layer.bbox for layer in psd.descendants() if layer.kind == "type" and layer.name in ("Attack", "Speed")]
    edit = pe.set_text_layer(psd, "ability", old + " Attacks deal 1 extra damage to every enemy creature. At the start "
                             "of your turn, heal 1 HP.", str(clone / pe.FONTS_DIR), chart, parser=parser)
    ink = _ink(edit.layers[0], psd)
    assert edit.lifted == 0 and _runs(edit.layers[0])[0][2] < size and len(stats) == 2
    assert np.nonzero(ink.any(axis=1))[0].max() <= np.nonzero(was.any(axis=1))[0].max() + pe.BEYOND[0]
    assert not any(ink[y0:y1, x0:x1].any() for x0, y0, x1, y1 in stats)
    rel = "Auxiliary/Status Effects/Debuffs/2 Stars/Blazing.psd"        # r44: lifted, its added line still past both
    psd = PSDImage.open(_card(clone, rel)[0])                            # sides: smaller, then lifted
    old = pe.normalize_ability(pe.parse_card(parser, _card(clone, rel)[0], rel)["card"]["ability"])
    edit = pe.set_text_layer(psd, "ability", old + "\nAttacks inflict 1T Burning and 1T Blazing.",
                             str(clone / pe.FONTS_DIR), chart, parser=parser)
    assert edit.lifted > 0 and pe.FIT_MIN <= edit.fit < 1
    assert not pe._ink_off_canvas(edit.layers[0], psd.width, psd.height)
    monkeypatch.setattr(pe, "FIT_MIN", 1.0)
    rel = "Auxiliary/Items/Krabby_Patty.psd"
    old = PSDImage.open(_card(clone, rel)[0])
    text = pe.normalize_ability(pe.parse_card(parser, _card(clone, rel)[0], rel)["card"]["ability"]) + "\nDraw a card."
    parsed, baked = _bake(clone, parser, rel, {"ability": text}, tmp_path, chart)
    new = PSDImage.open(baked.psd_path)
    up = next(edit.lifted for edit in baked.edits if edit.field == "ability")
    a, b = pe.ability_layer(old), pe.ability_layer(new)
    assert up > 0 and b._data.transform[5] == a._data.transform[5] - up
    assert not pe._ink_off_canvas(b, new.width, new.height)
    assert np.nonzero(_ink(b, new).any(axis=1))[0].max() == np.nonzero(_ink(a, old).any(axis=1))[0].max()
    assert pe.normalize_ability(baked.reparse["card"]["ability"]) == pe.normalize_ability(text)


STACKED = (("Creatures/R.E.P.O/2 Stars/Apex_Predator.psd", "3a94159a6452730130e192b2415fdeb9f041c24e",   # since 11-09
            "563614a35f44b8ad1c05cda2ff88beb77fa0ff77", -1,
            "being in the same slot for the purposes of slot & lane targeting and gain 1 SP."),
           ("Creatures/Other/3 Stars/Empress_Bulblax.psd", "c3e4df565b0fe3511498ac1e16c15c5f4a90e1be",
            "01bcce7218a10fa408554216a943025c149daebc", 1, "Whenever any slot ends its turn, Attacks inflict 1 Blazing."))


@pytest.mark.parametrize("rel, psd_blob, png_blob, at, text", STACKED, ids=["apex", "empress"])
def test_a_stacked_box_stays_in_its_row(clone, parser, chart, tmp_path, rel, psd_blob, png_blob, at, text):
    """r49: each of Apex Predator's and Empress Bulblax's Ability lines is its own full-frame layer, blank rows above
    its line. Words added to a lower line printed over the line above, untold: fit_below scaled the blank rows too (the
    line rose) and lift moved it up onto that text. It is set smaller in its own row, on no other text's ink, untold;
    Empress' added status rises onto the line above as it shrinks and moves back down, its FX layer on its own box. The
    maker's words typed back print at the maker's size and place again (the box's Edit.fits, from the verdict)."""
    paths = (tmp_path / "card.psd", tmp_path / "card.png")
    for path, blob in zip(paths, (psd_blob, png_blob)):
        path.write_bytes(card_blob(clone, blob))
    old = PSDImage.open(str(paths[0]))
    box = pe.card_parts(old, rel, card_name(rel), parser)["ability"][at]
    jobs = {"parts": {str(box["id"]): {"field": "ability", "text": text, "sha": box["sha"]}}}
    _, baked = _bake(clone, parser, rel, jobs, tmp_path, chart, tuple(map(str, paths)))
    new = PSDImage.open(baked.psd_path)
    layer = pe.lyid_index(new)[box["id"]]
    ink = lambda layer: pe._on_canvas(layer, (new.height, new.width))[..., 3] > 127
    others = [ink(other) for other in new.descendants() if other.kind == "type" and other.is_visible() and other is not layer]
    assert pe.size_runs(layer)[-1][2]["FontSize"] < pe.size_runs(pe.lyid_index(old)[box["id"]])[-1][2]["FontSize"]
    assert not any((ink(layer) & other).any() for other in others) and not [n for e in baked.edits for n in e.notes]
    key, was = str(box["id"]), pe.lyid_index(old)[box["id"]]
    assert pe.FIT_MIN <= baked.ability_fits[key][0] < 1 and baked.fit == 1
    back = pe.set_parts(new, {key: {"text": box["text"]}}, pe.card_parts(new, rel, card_name(rel), parser),
                        str(clone / pe.FONTS_DIR), chart, card_name(rel), parser, new, ability_fits=baked.ability_fits)[-1]
    assert back.fits == {key: [1, False, 0]} and layer._data.transform == was._data.transform
    assert [size for *_, size in pe.size_runs(layer)][-1] == pytest.approx(pe.size_runs(was)[-1][2], abs=0.02)


def test_an_abilitys_copies_shrink_with_it(clone, parser, chart):
    """SOMETHING prints its Ability three times, 2 and 3 px apart. A longer text set the first smaller (fit_below) and
    left its two copies at full size under it, off the card; they take its size, and grow back with it."""
    psd = PSDImage.open(_card(clone, SOMETHING)[0])
    record = pe.card_parts(psd, SOMETHING, "SOMETHING", parser)
    part, index = record["ability"][0], pe.lyid_index(psd)
    layers = [index[part["id"]], *(index[f["id"]] for f in record["follow"])]
    sizes = lambda: [pe.size_runs(layer)[0][2]["FontSize"] for layer in layers]
    tops = lambda: {(layer.top, layer.height) for layer in layers}
    fit, made = 1.0, sizes()
    for more in ("\nAttacks deal 1 extra damage to every enemy creature. At the start of your turn, heal 1 HP and gain 1 "
                 "SP. Draw a card.", ""):
        record = pe.card_parts(psd, SOMETHING, "SOMETHING", parser)
        edit = pe.set_parts(psd, {str(part["id"]): {"text": part["text"] + more}}, record, str(clone / pe.FONTS_DIR),
                            chart, "SOMETHING", parser, psd, fit=fit)[-1]
        fit = edit.fit
        assert len(layers) == 3 == len(edit.parts) and (fit < 1) is bool(more)
        assert sizes() == pytest.approx([size * fit for size in made], abs=0.02) and len(tops()) == 1
        assert not any("canvas" in note for note in edit.notes)


def test_a_line_below_its_box_grows_the_box(clone, parser, chart, tmp_path, monkeypatch):
    """r22: a status added to Keelhaul Key's Ability lays its last line below the box; the PNG shows it, Photoshop hides
    it when it lays the text out again. The box grows down to hold it (hold_lines), through every gate, pixels kept
    (no size tried: since r32 the fit sets this one smaller)."""
    from psd_tools.composite.text.layout import layout
    from psd_tools.composite.text.model import TextModel
    monkeypatch.setattr(pe, "FIT_MIN", 1.0)
    rel = "Field/1 Stars/Keelhaul Key.psd"
    text = pe.normalize_ability(pe.parse_card(parser, _card(clone, rel)[0], rel)["card"]["ability"]) \
        + " Attacks inflict 1 Blazing."
    (tmp_path / "grown").mkdir()
    (tmp_path / "plain").mkdir()
    baked = _bake(clone, parser, rel, {"ability": text}, tmp_path / "grown", chart)[1]
    monkeypatch.setattr(pe, "hold_lines", lambda layer, fonts, undrawn=False: 0)
    plain = _bake(clone, parser, rel, {"ability": text}, tmp_path / "plain", chart)[1]
    was, now = (TextModel.from_layer(pe.ability_layer(PSDImage.open(b.psd_path))) for b in (plain, baked))
    fonts = pe.layout_fonts(str(clone / pe.FONTS_DIR))
    last = lambda model: max(line.y for line in layout(model, fonts).lines if line.text.strip())
    assert last(was) > was.box[3] and last(now) < now.box[3]
    assert now.box[:3] == was.box[:3] and now.transform == was.transform
    assert Path(baked.png_path).read_bytes() == Path(plain.png_path).read_bytes()
    flagged(baked.fx_notes, r"^overflow: ability: its box \d+ px taller")


def test_lines_left_undrawn_grow_the_box_first(clone, parser, chart, tmp_path):
    """r29: an Ability edit two lines past its box: the fork leaves the last undrawn (Photoshop's overset), so typed
    words were lost with no note (Mr Softener). The box grows to hold every line before the fit, through every gate."""
    from psd_tools.composite.text.layout import layout
    from psd_tools.composite.text.model import TextModel
    rel = "Field/1 Stars/Keelhaul Key.psd"
    text = pe.normalize_ability(pe.parse_card(parser, _card(clone, rel)[0], rel)["card"]["ability"]) \
        + " Attacks deal 1 extra damage to every enemy creature."
    baked = _bake(clone, parser, rel, {"ability": text}, tmp_path, chart)[1]
    model = TextModel.from_layer(pe.ability_layer(PSDImage.open(baked.psd_path)))
    lines = [line for line in layout(model, pe.layout_fonts(str(clone / pe.FONTS_DIR))).lines if line.text.strip()]
    assert all(line.drawn for line in lines) and lines[-1].text.strip().endswith("enemy creature.")
    flagged(baked.fx_notes, r"^overflow: ability: its box \d+ px taller")


def test_a_long_box_title_keeps_its_last_words(clone, parser, chart, tmp_path):
    """Computer Virus' title is box text one line tall: the fork leaves the new title's third line undrawn, so the PNG
    lost its last words while the bot read the whole name. Its box grows to hold them, told with every line."""
    from psd_tools.composite.text.geometry import text_geometry
    title = "Computer Virus appears in the Ancient Kingdom and never leaves!"
    baked = _bake(clone, parser, VIRUS, {"name": title}, tmp_path, chart)[1]
    layer = pe.name_layer(PSDImage.open(baked.psd_path), "Computer Virus")
    lines = [line for line in text_geometry(layer, pe.layout_fonts(str(clone / pe.FONTS_DIR)))["lines"] if line["text"].strip()]
    assert len(lines) == 3 and all(line["drawn"] for line in lines) and lines[-1]["text"].endswith("leaves!")
    flagged(baked.fx_notes, r"^overflow: name: it runs onto 3 lines \(it has 1\)")


def test_a_box_tilted_by_a_hair_grows_too(clone, parser, chart, tmp_path):
    """r33: 19 cards' Ability boxes keep a free-transform tilt of 0.01-0.18 deg (Miasma's 0.08). hold_lines skipped
    them, so a long edit lost its last 4 lines with no note. Under 1% the box grows like any other, its tilt kept."""
    from psd_tools.composite.text.layout import layout
    from psd_tools.composite.text.model import TextModel
    rel = "Auxiliary/Minions/Miasma.psd"
    tilt = pe.ability_layer(PSDImage.open(_card(clone, rel)[0]))._data.transform[:4]
    text = pe.normalize_ability(pe.parse_card(parser, _card(clone, rel)[0], rel)["card"]["ability"]) \
        + " Attacks deal 1 extra damage to every enemy creature. At the start of your turn, heal 1 HP."
    baked = _bake(clone, parser, rel, {"ability": text}, tmp_path, chart)[1]
    layer = pe.ability_layer(PSDImage.open(baked.psd_path))
    lines = [line for line in layout(TextModel.from_layer(layer), pe.layout_fonts(str(clone / pe.FONTS_DIR))).lines
             if line.text.strip()]
    assert 0 < abs(tilt[1]) < 0.01 * tilt[0] and layer._data.transform[:4] == tilt
    assert all(line.drawn for line in lines) and lines[-1].text.strip().endswith("heal 1 HP.")
    flagged(baked.fx_notes, r"^overflow: ability: its box \d+ px taller")


def test_tab_stops_bake(clone, parser, chart, tmp_path):
    """Owner 2026-10-24 ("tab stops should be supported"): the fork lays tabs to Photoshop's stops. The website shows
    Michael's Blessing's tabs as spaces: they stay tabs, and an edited tabbed line keeps its '->' column (it collapsed,
    review 2026-10-24)."""
    rel = "N.M.E/Michael's_Blessing.psd"
    psd_path = _pre_sweep(clone, rel, tmp_path)[0]
    psd = PSDImage.open(psd_path)
    layer = pe.ability_layer(psd)
    old, before = layer.text, _ink(layer, psd)
    text = pe.normalize_ability(pe.parse_card(parser, psd_path, rel)["card"]["ability"])
    assert "\t" in old and "\t" not in text
    pe.set_text_layer(psd, "ability", text.replace("-> (1GCD)", "-> (2GCD)", 1), str(clone / pe.FONTS_DIR), chart,
                      parser=parser)
    assert layer.text == old.replace("(1GCD)", "(2GCD)", 1)
    ys, xs = np.nonzero(_ink(layer, psd) != before)
    assert len(xs) and xs.min() > 760 and 1140 < ys.min() <= ys.max() < 1250     # the OYT row's badge only (fitted)


def test_styled_status_word_gets_an_fx_layer(clone, chart, tmp_path):
    """Idea 14 in memory on Mini_Doomer: Blazing is styled on the chart, so the edit cuts "Ability FX: Blazing" from the new
    raster (the ability's own pixels under the word), directly above Text, carrying the chart layer's lfx2/lrFX bytes and a
    fresh layer id; the word keeps the swatch. The next edit makes it again as Effect Layers.jsx's Update all does (BUG 2):
    in place, a repeat cut into the same layer, and a removed word leaves nothing behind."""
    assert sorted(c.name for c in chart.values() if c.styled) == STYLED
    fonts = str(clone / pe.FONTS_DIR)
    psd = PSDImage.open(_plain(clone, tmp_path)[0])
    count = len(list(psd.descendants()))
    white, red = (1.0, 1.0, 1.0), (1.0, 0.0, 0.0)
    edit = pe.set_text_layer(psd, "ability", "Inflict Blazing.", fonts, chart)
    layer, text = pe.ability_layer(psd), pe._text_group(psd)
    assert _fills(layer)[1:] == [("Blazing", red), (".", white)]
    one, = pe.fx_layers(psd, layer)
    assert one.name == "Ability FX: Blazing" and edit.fx[0][0] == one.name and (edit.dropped, edit.hidden) == ([], [])
    assert one.parent is psd and psd.index(one) == psd.index(text) + 1 and one.kind == "pixel" and one.is_visible()
    assert pe._enabled_effects(one) == ["OuterGlow"] and one.layer_id > 0
    assert one.layer_id not in {other.layer_id for other in psd.descendants() if other is not one}
    assert edit.fx[0][1] == {bytes(k): b.tobytes() for k, b in chart["blazing"].blocks.items()} and set(edit.fx[0][1]) == {b"lfx2", b"lrFX"}
    assert {bytes(k): one.tagged_blocks[k].tobytes() for k in pe.EFFECT_BLOCKS if k in one.tagged_blocks} == edit.fx[0][1]
    x0, y0, x1, y1 = one.bbox
    ax0, ay0, ax1, ay1 = layer.bbox
    assert ax0 <= x0 < x1 <= ax1 and ay0 <= y0 < y1 <= ay1 and pe.PSDParser._pixel_coverage(one, layer) == 1.0
    cut, under = one.numpy("shape")[..., 0], layer.numpy("shape")[y0 - ay0:y1 - ay0, x0 - ax0:x1 - ax0, 0]
    assert np.array_equal(cut[cut > 0], under[cut > 0])                        # copied from the raster, not re-rendered
    assert edit.region[0] <= x0 - GLOW and edit.region[2] >= x1 + GLOW and edit.region[3] >= y1 + GLOW
    ink = pe.PSDParser._pixel_coverage(one, layer), int((one.numpy("shape") > 0.5).sum())
    edit = pe.set_text_layer(psd, "ability", "Inflict Blazing. Blazing again.", fonts, chart)
    again, = pe.fx_layers(psd, pe.ability_layer(psd))
    assert again is one and again.name == "Ability FX: Blazing" and (edit.fx, edit.dropped) == ([], [])
    assert [name for _, _, name in edit.rebuilt] == edit.fx_names == ["Ability FX: Blazing"] and psd.index(one) == psd.index(text) + 1
    assert int((one.numpy("shape") > 0.5).sum()) > 1.8 * ink[1] and pe.PSDParser._pixel_coverage(one, pe.ability_layer(psd)) == 1.0
    edit = pe.set_text_layer(psd, "ability", "Inflict Poison.", fonts, chart)
    assert pe.fx_layers(psd, pe.ability_layer(psd)) == [] and edit.fx == [] and edit.dropped == ["Ability FX: Blazing"]
    assert len(list(psd.descendants())) == count
    edit = pe.set_text_layer(psd, "ability", "Inflict blazing.", fonts, chart)     # lowercase: prose (owner 2026-11-07)
    assert pe.fx_layers(psd, pe.ability_layer(psd)) == [] and edit.fx == []
    assert red not in [fill for _, fill in _fills(pe.ability_layer(psd))]


PALACE = "Field/4 Stars/Palace_of_Shadow.psd"   # 'Ability FX: +2 DEF': a Stroke alone over its words' own blue


def test_gate_fx_refuses_an_own_style_layer_over_a_new_colour(clone, chart):
    """gate_fx_colours, independent of set_text_layer's fills: Palace of Shadow's stroke-only '+2 DEF' layer over its
    words in the body's grey (what a typed copy got) refuses reparse, from gate_fx too; the card as it is passes."""
    path = _card(clone, PALACE)[0]
    old, psd = PSDImage.open(path), PSDImage.open(path)
    pe.gate_fx_colours(psd, old, chart)
    layer = pe.ability_layer(psd)
    start = layer.text.index("+2 DEF")
    layer.set_span_style(start + 3, start + 6, fill=(0.2, 0.2, 0.2))
    why = r"^reparse: 'Ability FX: \+2 DEF' covers '\+2 DEF' in a colour its words did not have$"
    with pytest.raises(pe.Refused, match=why):
        pe.gate_fx_colours(psd, old, chart)
    with pytest.raises(pe.Refused, match=why):
        pe.gate_fx(psd, [SimpleNamespace(field="ability", fx_names=[], several=False)], str(clone / pe.FONTS_DIR), chart, old)


def test_an_ability_edit_cuts_an_own_colour_fx_layer_in_it(clone, chart):
    """Palace of Shadow as 1dceda4f left it ('+2 DEF' in the body's grey under its blue stroke-only FX layer): a word
    typed before it cuts the layer again in its own blue (own_paint), not the grey under it; gate_fx passes it."""
    fonts, path = str(clone / pe.FONTS_DIR), _card(clone, PALACE)[0]
    old, psd = PSDImage.open(path), PSDImage.open(path)
    for doc in (old, psd):
        layer = pe.ability_layer(doc)
        start = layer.text.index("+2 DEF")
        layer.set_span_style(start, start + 6, fill=(0.33333, 0.35294, 0.41176))
    edit = pe.set_text_layer(psd, "ability", layer.text.replace(": +2", ": gain +2"), fonts, chart)
    fx, = pe.fx_layers(psd, pe.ability_layer(psd))
    ink = fx.numpy("color")[fx.numpy("shape")[..., 0] > 0]
    assert edit.painted == {fx.name: (6, 0, 255)} and np.unique(np.rint(ink * 255), axis=0).tolist() == [[6, 0, 255]]
    assert pe.gate_fx(psd, [edit], fonts, chart, old) == []


def test_the_bakes_vocabulary_knows_only_the_fonts_icons():
    """A Types/ icon the font was not rebuilt with ("newtype": in Types/, not in the manifest) is no icon to the bake:
    set in the icon font, its [token] would print the font's letters and read back as the token (review 2026-10-23). It
    stays a plain [token]; without a manifest every Types/ name is one, as before."""
    vocab = json.loads(VOCAB.read_text(encoding="utf-8"))
    text = "Deal [fire] and [newtype] damage."
    fonted = pe.offline_parser(vocab["all_types"] + ["newtype"], vocab["stars"], vocab["manifest"])
    assert [text[a:b] for a, b in pe.icon_text(text, fonted.icons)] == ["[fire]"] and fonted.icons.lookup("newtype") is None
    bare = pe.offline_parser(vocab["all_types"] + ["newtype"], vocab["stars"], None)
    assert [text[a:b] for a, b in pe.icon_text(text, bare.icons)] == ["[fire]", "[newtype]"]


def test_ability_bake_regenerates_fx_layers_through_every_gate(clone, parser, chart, tmp_path):
    """Idea 14 through apply_jobs on Mini_Doomer: adding Blazing and Frozen cuts two FX layers (2 x 5916 block bytes landed),
    within the parity bar, the validator clean, nothing outside the region."""
    psd_path, png_path = _plain(clone, tmp_path)
    old = pe.parse_card(parser, psd_path, MINI_DOOMER)["card"]["ability"]
    one = tmp_path / "one"
    one.mkdir()
    parsed, baked = _bake(clone, parser, MINI_DOOMER, {"ability": old + " Inflict Blazing and Frozen."}, one, chart,
                          paths=(psd_path, png_path))
    assert [(name, fields) for _, name, fields in baked.records] == [("Ability", TEXT_RECORD), ("Ability FX: Blazing", ["added"]),
                                                                     ("Ability FX: Frozen", ["added"])]
    assert baked.fx == ["Ability FX: Blazing", "Ability FX: Frozen"] and (baked.flag_bytes, baked.block_bytes) == (0, 2 * 5916)
    assert baked.reparse["validator"] == [] and pe._within_bar(baked.parity["ability"])
    saved = PSDImage.open(baked.psd_path)
    layer = pe.ability_layer(saved)
    for fx in pe.fx_layers(saved, layer):
        assert pe.PSDParser._pixel_coverage(fx, layer) == 1.0 and pe._enabled_effects(fx) == ["OuterGlow"]
        x0, y0, x1, y1 = fx.bbox
        assert baked.region[0] <= x0 - GLOW and baked.region[2] >= x1 + GLOW and baked.region[3] >= y1 + GLOW
    before = np.asarray(Image.open(png_path).convert("RGBA"))
    after = np.asarray(Image.open(baked.png_path).convert("RGBA"))
    differs = (before != after).any(axis=2)
    inside = np.zeros_like(differs)
    inside[baked.region[1]:baked.region[3], baked.region[0]:baked.region[2]] = True
    assert int((differs & ~inside).sum()) == 0 and 0 < int(differs.sum()) <= baked.changed_pixels   # a replaced pixel may equal the PNG's
    assert pe.classify(baked.reparse, {"ability": old + " Inflict Blazing and Frozen."}, saved).redundant == ["ability"]


def test_missing_and_loose_fonts(clone, parser, tmp_path, monkeypatch):
    """A face no file holds is drawn in the fork's stand-in (owner 2026-10-24: fonts flagged, not refused), whatever this
    machine has installed: Anubisath's title face found only loosely bakes, told; Termination Shock's OCR A Extended made
    to miss redraws the whole title in the stand-in, past the parity floor: refused (a gross render error)."""
    from psd_tools.composite.text import FontMap
    lookup = FontMap._lookup
    monkeypatch.setattr(FontMap, "_lookup", lambda self, name: (lambda hit: None if hit is None else (hit[0], "loose"))(lookup(self, name)))
    psd_path = _card(clone, ANUBISATH)[0]
    parsed, baked = _bake(clone, parser, ANUBISATH, {"name": _typo_fix(pe.read_name(PSDImage.open(psd_path)))}, tmp_path)
    flagged(baked.fx_notes, "^font: name: not resolved exactly, drawn in a stand-in: ")
    monkeypatch.setattr(FontMap, "_lookup", lambda self, name: None if name == "OCRAExtended" else lookup(self, name))
    rel = "N.M.E/Termination_Shock.psd"
    with pytest.raises(pe.Refused) as refused:
        _bake(clone, parser, rel, {"name": pe.read_name(PSDImage.open(_card(clone, rel)[0])) + " II"}, tmp_path)
    assert refused.value.code == "parity" and "past the 25% floor" in refused.value.why


def _painted(clone, tmp_path, rows: float) -> tuple:
    """Mini Doomer's PSD, and its PNG with the top share of a box (the hp row) inverted (a render broken there), in
    tmp_path/card."""
    psd, png = _card(clone, MINI_DOOMER)
    out = tmp_path / "card"
    out.mkdir()
    (out / Path(png).name).write_bytes(painted(Path(png).read_bytes(), HP_ROW, rows))
    (out / Path(psd).name).write_bytes(Path(psd).read_bytes())
    return str(out / Path(psd).name), str(out / Path(png).name)


def test_a_broken_render_is_refused_past_the_floor(clone, parser, tmp_path):
    """The safety floor (owner, 2026-10-23): more than 25% of the edited box's pixels past 24 is a broken render, refused
    `parity` before anything is written; a box a tenth broken bakes, told; the re-render is held to the same floor."""
    with pytest.raises(pe.Refused) as refused:
        _bake(clone, parser, MINI_DOOMER, {"hp": 8}, tmp_path, paths=_painted(clone, tmp_path, 1.0))
    assert refused.value.code == "parity" and refused.value.why.endswith("past the 25% floor")
    assert float(search(r"bad ([\d.]+)%", refused.value.why).group(1)) > pe.PARITY_FLOOR
    assert [p.name for p in tmp_path.iterdir()] == ["card"]
    out = tmp_path / "out"
    out.mkdir()
    _, baked = _bake(clone, parser, MINI_DOOMER, {"hp": 8}, out, paths=_painted(clone, out, 0.1))
    assert 5 < baked.parity["hp"]["bad_pct"] < pe.PARITY_FLOOR and baked.reparse["card"]["hp"] == 8
    merged = np.array(Image.open(baked.png_path))
    x0, y0, x1, y1 = HP_ROW
    merged[y0:y1, x0:x1, :3] = 255 - merged[y0:y1, x0:x1, :3]
    with pytest.raises(pe.Refused) as refused:
        pe.gate_idempotence(baked.reparse, {"hp": 8}, PSDImage.open(baked.psd_path), Image.fromarray(merged), baked.edits,
                            baked.icc)
    assert refused.value.code == "idempotence" and refused.value.why.endswith("past the 25% floor")


SHIELD = "Items/Equip/3 Stars/Shield_of_the_Guilty.psd"   # its ability box drawn without text: 10.7% bad, under the floor


def _no_ability(monkeypatch):
    """The fork drawing no ability text: every render hides the visible Text/Ability layer (the baseline's too: no cut
    from the whole render, crop_pair)."""
    monkeypatch.setattr(pe, "crop_pair", lambda *args, **kwargs: None)
    def blank(psd, region, icc=True, text="preview", edited=(), real=pe.render_region):
        layer = pe.ability_layer(psd)
        layer.visible = False
        try:
            return real(psd, region, icc, text, edited)
        finally:
            layer.visible = True
    monkeypatch.setattr(pe, "render_region", blank)


def test_a_blank_render_under_the_floor_is_refused(clone, parser, tmp_path, monkeypatch):
    """The fork drawing no ability text misses only 10.7% of Shield of the Guilty's box, under the floor, and its merge
    replaces no pixel: the PSD would carry the new ability, the PNG the old. Refused `parity` before anything is written
    (review, 2026-10-23)."""
    psd_path, png_path = _card(clone, SHIELD)
    _no_ability(monkeypatch)
    old = pe.parse_card(parser, psd_path, SHIELD)["card"]["ability"]
    new = old[:len(old) - 1] + ("!" if old[len(old) - 1] != "!" else ".")
    with pytest.raises(pe.Refused) as refused:
        _bake(clone, parser, SHIELD, {"ability": new}, tmp_path)
    assert refused.value.code == "parity" and refused.value.why.startswith("ability: the render shows no change, baseline bad ")
    assert 5 < float(search(r"bad ([\d.]+)%", refused.value.why).group(1)) < pe.PARITY_FLOOR
    assert not list(tmp_path.iterdir())


JACOB = "Creatures/Isaac/3 Stars/Tainted_Jacob.psd"
STALE_JACOB = "06617167^"   # its PNG kept as pushed (guards, 11-11): the Ability's old lines


def test_a_png_that_does_not_show_its_psd_is_refused(clone, parser, chart, tmp_path):
    """Tainted Jacob's stale PNG (STALE_JACOB, its fonts then): the website's (1CD) badge before line 1 misses the bar
    under the floor over its changed line, but the layer's own box is past it: refused `parity`, not a second line."""
    psd, png = _at(clone, tmp_path, STALE_JACOB, JACOB)
    fonts = tmp_path / "fonts"
    fonts.mkdir()
    (fonts / "stoogedings.ttf").write_bytes(at_rev(clone, STALE_JACOB, pe.FONTS_DIR + "/stoogedings.ttf"))
    (fonts / "PixelMplus10 Regular.ttf").write_bytes((clone / pe.FONTS_DIR / "PixelMplus10 Regular.ttf").read_bytes())
    (box,) = pe.card_parts(PSDImage.open(psd), JACOB, card_name(JACOB), parser)["ability"]
    jobs = {"parts": {str(box["id"]): {"field": "ability", "text": "(1CD) " + box["text"], "sha": box["sha"]}}}
    with pytest.raises(pe.Refused) as refused:
        pe.apply_jobs(psd, png, JACOB, jobs, pe.parse_card(parser, psd, JACOB), parser, str(tmp_path), str(fonts), chart)
    why = refused.value.why
    assert refused.value.code == "parity" and why.startswith("the card's PNG does not show its PSD's Ability (baseline bad ")
    assert float(search(r"bad ([\d.]+)%", why).group(1)) > pe.PARITY_FLOOR
    assert sorted(p.name for p in tmp_path.iterdir()) == ["at", "fonts"]


def test_a_text_edit_is_drawn_once(clone, parser, tmp_path, monkeypatch):
    """The merge and the re-render cut their regions from gate_dirty's render (no render_region): the same bytes and
    measurements as drawing each region."""
    old = pe.parse_card(parser, _card(clone, SHIELD)[0], SHIELD)["card"]["ability"]
    jobs = {"ability": old[:len(old) - 1] + ("!" if old[len(old) - 1] != "!" else ".")}
    drawn, draw, crop = [], pe.render_region, pe.crop_pair
    monkeypatch.setattr(pe, "render_region", lambda *args, **kwargs: drawn.append(args[1]) or draw(*args, **kwargs))
    baked = []
    for name in ("cut", "drawn"):
        (tmp_path / name).mkdir()
        baked.append(_bake(clone, parser, SHIELD, jobs, tmp_path / name)[1])
        assert len(drawn) == (0 if name == "cut" else 2)
        monkeypatch.setattr(pe, "crop_pair", lambda psd, full, region, icc=True, at=None:
                            None if at else crop(psd, full, region, icc))
    cut, whole = baked
    assert Path(cut.png_path).read_bytes() == Path(whole.png_path).read_bytes()
    assert Path(cut.psd_path).read_bytes() == Path(whole.psd_path).read_bytes()
    assert cut.parity == whole.parity and cut.rerender == whole.rerender


def test_baseline_falls_back_when_the_png_disagrees_with_the_preview(clone, tmp_path):
    """Shell_Shock's Ability before its re-save (MISMATCHED_SHOCK): its preview shows the edge straight, its PNG (another
    session's) in the text gamma. The preview's blend misses the bar and baseline() takes the gamma's instead. The live card
    (re-saved, its PNG re-exported) agrees with its preview: baseline() keeps the preview's."""
    for (psd_path, png_path), text in ((_at(clone, tmp_path, MISMATCHED_SHOCK, SHELL_SHOCK), "gamma"),
                                       (_card(clone, SHELL_SHOCK), "preview")):
        psd, png = PSDImage.open(psd_path), Image.open(png_path).convert("RGBA")
        layer = pe.ability_layer(psd)
        region = pe._pad(tuple(layer.bbox), fx_pad(layer), psd)
        icc = pe.export_icc(psd, png)
        assert pe._within_bar(pe._measure(pe.render_region(psd, region, icc), png.crop(region))) == (text == "preview")
        render, measured = pe.baseline(psd, png, region, icc)
        assert measured["text"] == text and pe._within_bar(measured)
        assert np.array_equal(np.asarray(render), np.asarray(pe.render_region(psd, region, icc, text)))


# ========================
# Txt2 stories (the copy of the text Photoshop reads)
# ========================
@pytest.mark.parametrize("rel", NAMED)
def test_story_reader_agrees_with_the_fork(clone, rel):
    """psd_edit reads Txt2 itself (the gates check the fork): its story per layer is the fork's story_text."""
    psd = PSDImage.open(_card(clone, rel)[0])
    texts = pe.stories(psd)
    layers = [layer for layer in psd.descendants() if layer.kind == "type"]
    assert layers and [texts[pe.story_index(layer)] for layer in layers] == [layer.story_text for layer in layers]
    assert pe.stale_stories(psd) == []


def test_gate_stories_refuses_a_tysh_only_edit(clone, tmp_path):
    """The 2026-10-22 flaw: the title changed in TySh, its story did not; Photoshop would show the old title."""
    title = pe.read_name(PSDImage.open(_card(clone, MINI_DOOMER)[0]))
    path, index = stale_copy(clone, MINI_DOOMER, _typo_fix(title), tmp_path)
    stale = PSDImage.open(path)
    assert pe.stale_stories(stale) == [("Name", title + "\r", _typo_fix(title) + "\r")]
    with pytest.raises(pe.Refused, match="Name's Txt2 story holds") as refused:
        pe.gate_stories(PSDImage.open(_card(clone, MINI_DOOMER)[0]), stale, {index})
    assert refused.value.code == "bytes"


def test_gate_stories_refuses_changes_beyond_the_edit(clone):
    """Another layer's story, Txt2 outside the stories, or another document block: refused."""
    path = _card(clone, MINI_DOOMER)[0]
    old, new = PSDImage.open(path), PSDImage.open(path)
    assert pe.gate_stories(old, new, set()) == []
    ability = pe.story_index(pe.ability_layer(new))
    features = pe._story_list(pe._txt2(new))[2][ability]["0"]["6"]["0"][0]["0"]["0"]["6"]
    features["1"] = engine_data.Float(99.0)                     # the ability's font size, in its story alone
    with pytest.raises(pe.Refused, match=rf"stories \[{ability}\] changed: no edit there"):
        pe.gate_stories(old, new, {pe.story_index(pe.name_layer(new))})
    with pytest.raises(pe.Refused, match="Ability's Txt2 story has other styles: FontSize at 0-72: layer 50.0, story 99.0"):
        pe.gate_stories(old, new, {ability})                    # the layer's own size disagrees: Photoshop shows 99
    pe.ability_layer(new).engine_dict["StyleRun"]["RunArray"][0]["StyleSheet"]["StyleSheetData"]["FontSize"] = \
        engine_data.Float(99.0)
    assert pe.gate_stories(old, new, {ability}) == [ability]
    new = PSDImage.open(path)
    pe._txt2(new)["1"]["0"]["99"] = engine_data.Integer(1)      # DocumentSettings gains a key
    with pytest.raises(pe.Refused, match="outside its stories"):
        pe.gate_stories(old, new, set())
    new = PSDImage.open(path)
    blocks = new._record.layer_and_mask_information.tagged_blocks
    del blocks[next(key for key in blocks.keys() if key != Tag.TEXT_ENGINE_DATA)]
    with pytest.raises(pe.Refused, match="document blocks changed"):
        pe.gate_stories(old, new, set())


def test_icon_font_tokens_and_colour_glyphs(clone, chart):
    """The_Hive is set in stoogedings: a typed [fire] takes the icon font in TySh and the story. Its glyphs are SVG colour
    glyphs and no overlay covers the ability (Mini Doomer's gradient covers its badges): the fork draws them in colour,
    so the edit is taken."""
    psd = PSDImage.open(_card(clone, HIVE)[0])
    layer = pe.ability_layer(psd)
    assert pe.uses_icon_font(layer) and pe.icon_font(layer) == "stoogedings-Regular"
    assert not pe.uses_icon_font(pe.name_layer(psd)) and not pe._overlaid(layer)
    assert pe._overlaid(pe.ability_layer(PSDImage.open(_card(clone, MINI_DOOMER)[0])))
    text = pe.normalize_ability(layer.text) + " Deal 1 [fire] damage."
    assert pe.set_text_layer(psd, "ability", text, str(clone / pe.FONTS_DIR), chart).layers == [layer]
    start = layer.text.index("[fire]")
    fonts = [str(font["Name"].value) for font in layer.resource_dict["FontSet"]]
    style, unit = layer.engine_dict["StyleRun"], 0
    for n, run in zip(style["RunLengthArray"], style["RunArray"]):
        if unit <= start < unit + int(n):
            assert fonts[int(run["StyleSheet"]["StyleSheetData"]["Font"])] == "stoogedings-Regular"
            assert unit + int(n) == start + len("[fire]")
        unit += int(n)
    assert pe.stale_stories(psd) == [] and pe.story_style_drift(psd) == []     # the story's font is the same


RED_KNIFE = "Auxiliary/Items/Red_Knife.psd"     # its Ability near the card's foot: a halo's faint tail passes it


SWAPPED_FONTS = {"Items/Equip/3 Stars/Shiny_Knife.psd": "OMORI_GAME2",    # its title's pixels in the other Omori font
                 "Auxiliary/Minions/Dark_Tentacle.psd": "OMORI_GAME"}


GUST = "Items/Support/2 Stars/Gust_of_Wind.psd"     # its names: smart objects linking a PSB, under a 6 px Motion Blur
GUST_REV = "aa8a491f5b1fdb78249f71c4cc95f7f7609425b9"
GUST_NAME = "MDW/Linked/Gust_of_Wind - Name #1.psb"


def test_placed_title_bakes_under_its_blur(clone, parser, tmp_path, monkeypatch):
    """A title drawn by a smart object (Gust of Wind's, Croissant's Motion Blur; owner 2026-11-11) bakes with the blur
    kept: its PSB's text set and the canvas cropped to it, the text keeping its anchor on the card, the layer drawn
    again under the blur and relinked to the new file, which the parser reads back. Without a reader: website only."""
    import commands.psd_links as pl
    files = {rel: at_rev(clone, GUST_REV, rel) for rel in (GUST, GUST[:-4] + ".png", GUST_NAME)}
    psd_path, png_path = tmp_path / Path(GUST).name, tmp_path / (Path(GUST).stem + ".png")
    psd_path.write_bytes(files[GUST])
    png_path.write_bytes(files[GUST[:-4] + ".png"])
    psd = PSDImage.open(psd_path)
    parsed = pe.parse_card(parser, str(psd_path), GUST, psd)
    assert pe.classify(parsed, {"name": "Gust of Winds"}, psd, parser).site == {"name": pe.PICTURE_TITLE}
    monkeypatch.setattr(parser, "linked", files.get, raising=False)
    parsed = pe.parse_card(parser, str(psd_path), GUST, psd)
    out = pe.classify(parsed, {"name": "Gust of Winds"}, psd, parser)
    assert out.jobs == {"name": "Gust of Winds"} and not out.site and not out.refusals
    old = next(layer for layer in psd.descendants() if layer.name == "Name #1")
    anchor = pl.corners_of(old)[0] + PSDImage.open(BytesIO(files[GUST_NAME]))[0].transform[4]
    (tmp_path / "out").mkdir()
    baked = pe.apply_jobs(str(psd_path), str(png_path), GUST, out.jobs, parsed, parser, str(tmp_path / "out"),
                          str(clone / pe.FONTS_DIR), view=1)
    assert parser.linked == files.get and baked.reparse["card"]["display_name"] == "Gust of Winds"
    data = baked.files[GUST_NAME]
    inner = PSDImage.open(BytesIO(data))
    assert [layer.text for layer in inner.descendants()] == ["Gust of Winds"] and tuple(inner[0].bbox) == (0, 0, *inner.size)
    new = PSDImage.open(baked.psd_path)
    layer = next(layer for layer in new.descendants() if layer.name == "Name #1")
    corners = pl.corners_of(layer)
    assert corners[0] + inner[0].transform[4] == pytest.approx(anchor) and layer.smart_object.filesize == len(data)
    assert pl.why_not_redrawn(layer) is None and pl._size_of(layer) == inner.size
    want, box = layer.smart_object.draw_filters(*pl.draw(pl.picture(new, data, "psb"), corners, Image.BICUBIC), corners)
    assert tuple(layer.bbox) == box and np.abs(layer.numpy() - want).max() <= 1 / 255


def test_picture_titles_and_titles_off_the_card(clone, parser, chart):
    """A title that is part of the picture (no title layer, no text in the title region) takes a new name on the website
    only (classify's site; owner 2026-10-26), a title layer with another name bakes (rule P finds it); a new title
    running off the card's side moves back on, its outline too (R4), and back where it was through its title box too."""
    for rel, site in (("Items/Equip/2 Stars/Holy_Card.psd", True), ("Field/2 Stars/E._Gadd's_Garage.psd", True),
                      ("Creatures/Other/5 Stars/Alex_YIIK.psd", False)):
        psd = PSDImage.open(_card(clone, rel)[0])
        out = pe.classify(pe.parse_card(parser, _card(clone, rel)[0], rel, psd), {"name": "X II"}, psd, parser)
        assert (out.site == {"name": pe.PICTURE_TITLE}) == site and bool(out.jobs) != site and not out.refusals
    psd = PSDImage.open(_card(clone, "Creatures/Other/3 Stars/Stay.psd")[0])
    layer = pe.name_layer(psd, "Stay")
    edit = pe.set_text_layer(psd, "name", "Stay II", str(clone / pe.FONTS_DIR), chart, "Stay", parser=parser)
    flagged(edit.notes, r"^overflow: name: moved \+\d+ px to stay on the card$")
    assert not pe._ink_off_canvas(layer, psd.width, psd.height) and layer.bbox[0] >= 0
    moved = int(search(r"moved \+(\d+) px", " ".join(edit.notes)).group(1))
    tx = layer._data.transform[4]                # renamed back: where the card maker put it, not where the move left it
    edit = pe.set_text_layer(psd, "name", "Stay", str(clone / pe.FONTS_DIR), chart, "Stay", parser=parser, anchor=moved)
    assert layer._data.transform[4] == tx - moved and "name: back where the card maker put it (-%d px)" % moved in edit.notes
    pe.set_text_layer(psd, "name", "Stay II", str(clone / pe.FONTS_DIR), chart, "Stay", parser=parser)   # its title box too
    record = pe.card_parts(psd, "Creatures/Other/3 Stars/Stay.psd", "Stay", parser)
    pe.set_parts(psd, {str(record["title"][0]["id"]): {"field": "name", "text": "Stay"}}, record, str(clone / pe.FONTS_DIR),
                 chart, "Stay", parser=parser, anchor=moved)
    assert layer._data.transform[4] == tx - moved


def test_a_title_over_the_stars_is_set_smaller(clone, parser, chart):
    """r52: a title edit that would print over a star or type icon its old text left clear is set smaller about its
    anchor until it clears them (fit_title), else as drawn and told; a next edit (its fit and the maker's boxes) as
    from the maker's PSD; back to the maker's text, the maker's size."""
    fonts, rel = str(clone / pe.FONTS_DIR), "Auxiliary/Minions/Abyss_Watcher.psd"
    psd = PSDImage.open(_card(clone, rel)[0])
    layer, icons = pe.name_layer(psd, "Abyss Watcher"), pe.header_icons(psd, parser, "Abyss Watcher")
    sizes, tx, box = [keys["FontSize"] for _, _, keys in pe.size_runs(layer)], layer._data.transform[4], list(layer.bbox)
    edit = pe.set_text_layer(psd, "name", "Abyss WATCHER", fonts, chart, "Abyss Watcher", parser=parser)
    assert pe.TITLE_MIN <= edit.fit < 1 and edit.notes == [] and not pe._reached(layer, icons) and edit.was == [box]
    assert layer._data.transform[4] == tx                # about its anchor: not moved
    fresh = pe.set_text_layer(PSDImage.open(_card(clone, rel)[0]), "name", "Abyss WATCHERS", fonts, chart,
                              "Abyss Watcher", parser=parser)
    edit = pe.set_text_layer(psd, "name", "Abyss WATCHERS", fonts, chart, "Abyss Watcher", parser=parser, fit=edit.fit,
                             was=edit.was)              # wider again: never back over the stars (r52 retry)
    assert edit.fit == pytest.approx(fresh.fit) and edit.fit < 1 and edit.notes == [] and not pe._reached(layer, icons)
    edit = pe.set_text_layer(psd, "name", "Abyss Watcher", fonts, chart, "Abyss Watcher", parser=parser, fit=edit.fit,
                             was=edit.was)
    assert edit.fit == 1 and edit.was is None
    assert [keys["FontSize"] for _, _, keys in pe.size_runs(layer)] == pytest.approx(sizes, abs=0.02)
    psd = PSDImage.open(_card(clone, rel)[0])
    edit = pe.set_text_layer(psd, "name", "Abyss Watcher Of The Ancients", fonts, chart, "Abyss Watcher", parser=parser)
    assert edit.fit == 1
    flagged(edit.notes, r"^name: it prints over the (stars|\w+ icon)( and the \w+ icon)?: check the card$")


def test_box_split_moved_and_copied_titles_over_the_stars(clone, parser, chart):
    """r4-2: a box title (Bolts and Screws) is set smaller on its first baseline, a split title's part (Dark Matter
    Swordsman's) smaller alone, each back to the maker's text at the maker's size and place (its fit and boxes as the
    next bake has them); a title part R4 moves onto an icon (Knight Lost A Lot's) smaller where it moves to; a title with
    copies (Tainted Eden) told."""
    fonts = str(clone / pe.FONTS_DIR)

    def edit(rel, name, more, **memory):
        psd = PSDImage.open(_card(clone, rel)[0])
        record = pe.card_parts(psd, rel, name, parser)
        part = record["title"][0]
        layer = pe.lyid_index(psd)[part["id"]]
        before = ([keys["FontSize"] for _, _, keys in pe.size_runs(layer)], layer._data.transform[4:],
                  pe.first_base(layer, pe.font_map(fonts, layer)))
        out = pe.set_parts(psd, {str(part["id"]): {"text": part["text"] + more}}, record, fonts, chart, name, parser, psd)
        done = out[len(out) - 1]
        fit = (done.fit, done.was) if done.fits is None else done.fits[str(part["id"])]
        return psd, part, layer, before, done, fit, pe.header_icons(psd, parser, name)
    for rel, name in (("Items/Heal/1 Stars/Bolts_and_Screws.psd", "Bolts and Screws"),
                      ("Creatures/Kirby/3 Stars/Dark_Matter_Swordsman.psd", "Dark Matter Swordsman")):
        psd, part, layer, (sizes, at, base), done, (fit, was), icons = edit(rel, name, " Prime")
        assert pe.TITLE_MIN <= fit < 1 and was and not pe._reached(layer, icons) and done.notes == []
        assert pe.first_base(layer, pe.font_map(fonts, layer)) == pytest.approx(base, abs=1)
        record = pe.card_parts(psd, rel, name, parser)
        back = pe.set_parts(psd, {str(part["id"]): {"text": part["text"]}}, record, fonts, chart, name, parser, psd,
                            title_fit=done.fit, title_was=done.was, title_fits=done.fits)
        back = back[len(back) - 1]
        assert (back.fit, back.was) == (1, None) and back.fits in (None, {str(part["id"]): [1, None]})
        assert {round(keys["FontSize"], 1) for _, _, keys in pe.size_runs(layer)} == {round(v, 1) for v in sizes}
        assert layer._data.transform[4:] == pytest.approx(at, abs=0.6)
    psd, part, layer, _, done, (fit, _), icons = edit("Creatures/Everhood/2 Stars/Knight_Lost_A_Lot.psd",
                                                      "Knight Lost A Lot", " Prime")
    assert pe.TITLE_MIN <= fit < 1 and not pe._reached(layer, icons) and "prints over" not in " ".join(done.notes)
    flagged(done.notes, r"^overflow: name \(title 1/4\): moved \+\d+ px to stay on the card$")
    psd, part, layer, (sizes, _, _), done, (fit, _), _ = edit("Creatures/Isaac/2 Stars/Tainted_Eden.psd", "Tainted Eden",
                                                              " Prime")
    assert fit == 1 and "name: it prints over the stars: check the card" in done.notes
    assert [keys["FontSize"] for _, _, keys in pe.size_runs(layer)] == sizes


def test_a_title_drawn_in_another_font_is_set_in_that_face(clone, parser, chart, tmp_path):
    """Shiny Knife's title names OMORI_GAME2, Dark Tentacle's OMORI_GAME, but Photoshop drew each in the other (review
    2026-10-24): an edit sets the title in the face its pixels show and the PSD names it from then on (R3, owner
    2026-10-26); the whole redraw draws it there too (font_map's alias), so Dull Knife's rename bakes through every gate
    (refused past the floor before). Another Omori title sets untold."""
    from psd_tools.composite.text.model import TextModel
    fonts = str(clone / pe.FONTS_DIR)
    for rel, font in SWAPPED_FONTS.items():
        psd = PSDImage.open(_card(clone, rel)[0])
        card = Path(rel).stem.replace("_", " ")
        other = "OMORI_GAME" if font == "OMORI_GAME2" else "OMORI_GAME2"
        layer = pe.name_layer(psd, card)
        assert pe.shown_faces(layer, fonts) == {font: other} and pe.font_map(fonts, layer).aliases == {font: other}
        pe.set_text_layer(psd, "name", layer.text + "s", fonts, chart, card, parser=parser)
        assert {run.style.font for run in TextModel.from_layer(layer).runs} == {other} and pe.shown_faces(layer, fonts) == {}
    psd = PSDImage.open(_card(clone, RED_KNIFE)[0])     # OMORI_GAME2, drawn in it
    assert not [n for n in pe.set_text_layer(psd, "name", "Red Knifes", fonts, chart, "Red Knife", parser=parser).notes
                if n.startswith("font:")]
    parsed, baked = _bake(clone, parser, "Auxiliary/Items/Dull_Knife.psd", {"name": "Dull Knife II"}, tmp_path, chart)
    assert baked.reparse["card"]["display_name"] == "Dull Knife II" and pe._within_bar(baked.parity["name"])
    title = pe.name_layer(PSDImage.open(baked.psd_path), "Dull Knife")
    assert {run.style.font for run in TextModel.from_layer(title).runs} == {"OMORI_GAME"}


def test_an_arc_warped_title_copy_bends_as_photoshop_draws_it(clone, parser, chart):
    """Mosling's script name behind its Ability (Art/Name) is a title copy on Photoshop's Arc warp (bend 12%), which the
    engine draws flat: bent (arc_bent) its saved pixels read as its font (flat: 16% alike, a false font note), and a
    title edit prints the copy bent in its box measured again, not flat and off the card's bottom (r46)."""
    from struct import pack, unpack
    bar = (0, -10, 100, 0)
    rgba, box = pe.arc_bent(np.ones((10, 100, 4), np.float32), bar, (1, 0, 0, 1, 0, 0), bar, 0.12)
    assert box == (-2, -15, 102, 0) and rgba[0, 52, 3] == pytest.approx(0.73, abs=0.01)    # corners kept, middle up
    fonts, rel = str(clone / pe.FONTS_DIR), "Auxiliary/Minions/Mosling.psd"
    psd = PSDImage.open(_card(clone, rel)[0])
    copy, = [layer for layer in psd.descendants() if pe._arc(layer)]
    assert pe._arc(copy) == 0.12 and pe.drawn_in_font(copy, pe.font_map(fonts), (psd.height, psd.width)) is None
    was = pe._text_box(copy)
    record = pe.card_parts(psd, rel, "Mosling", parser)
    edits = pe.set_parts(psd, {str(record["title"][0]["id"]): {"field": "name", "text": "Moslings"}}, record, fonts,
                         chart, "Mosling", parser=parser)
    assert not [note for edit in edits for note in edit.notes if note.startswith(("font", "overflow"))]
    now, data = pe._text_box(copy), copy._data
    assert now[2] - now[0] > was[2] - was[0] + 10 and now[1::2] == was[1::2] and copy.bbox[3] < 2380   # flat: 2430
    assert [unpack(">f", pack(">i", v))[0] for v in (data.left, data.top, data.right, data.bottom)] \
        == pytest.approx(now)


def test_font_map_shared_while_the_fonts_stand(clone, tmp_path, monkeypatch):
    """One FontMap per fonts dir while its files stand; a font added makes a new one. With FONT_DIRS_ENV starting with
    the dir it is walked once, the index the same."""
    from shutil import copy
    from psd_tools.composite.text import FontMap
    fonts = tmp_path / "fonts"
    fonts.mkdir()
    copy(clone / pe.FONTS_DIR / "Box.ttf", fonts)
    monkeypatch.delenv(pe.FONT_DIRS_ENV, raising=False)
    first = pe.font_map(str(fonts))
    before = dict(first._user_index().exact)
    assert pe.font_map(str(fonts)) is first and len(before) == 1
    copy(clone / pe.FONTS_DIR / "Minecrafter.ttf", fonts)
    again = pe.font_map(str(fonts))
    assert again is not first and len(again._user_index().exact) == 2
    monkeypatch.setenv(pe.FONT_DIRS_ENV, str(fonts))
    once = pe.font_map(str(fonts))
    assert once.dirs == (str(fonts),) and once._user_index().exact == FontMap(dirs=[str(fonts)])._user_index().exact


def test_bake_repairs_a_stale_story(clone, parser, tmp_path):
    """A pre-fix bake's PSD has its stale Txt2 stories synced (commands.txt2_repair.sync_stories), told, whatever the
    job; gate_stories lets the repaired stories change."""
    title = pe.read_name(PSDImage.open(_card(clone, MINI_DOOMER)[0]))
    path, _ = stale_copy(clone, MINI_DOOMER, _typo_fix(title), tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    parsed = pe.parse_card(parser, path, MINI_DOOMER)
    baked = pe.apply_jobs(path, _card(clone, MINI_DOOMER)[1], MINI_DOOMER, {"hp": 8}, parsed, parser, str(out),
                          str(clone / pe.FONTS_DIR))
    flagged(baked.fx_notes, r"^Txt2 story repaired \(commands.txt2_repair\): ")
    assert pe.stale_stories(PSDImage.open(baked.psd_path)) == []


# ========================
# Part edits (PARTS_EDITOR.md)
# ========================
MIRACLE = "Creatures/Kirby/3 Stars/Miracle_Matter.psd"            # five, padded ('\r    Fire: 5/5/8/7'), 'Ability FX: (1GCD)'


def _dir(tmp_path, name: str):
    (tmp_path / name).mkdir()
    return tmp_path / name


def test_project_keeps_a_layers_padding():
    """A box's edit put back over its layer keeps the layer's blank ends and indent (project)."""
    assert pe.project("Deal 7 DMG.", "Deal 9 DMG.", "\r    Deal 7 DMG.\r   ") == "\r    Deal 9 DMG.\r   "


def test_project_keeps_a_hidden_indent_only_at_a_kept_lines_start():
    """An indent the box never shows (Warcraftian Hunter's pets, Mage's title) goes with its break or line; a line
    still starting a line keeps it, and words typed at its start go after it."""
    old, raw = "Pets: \nTurtle  Cat\nHawk  Wolf\nEnd.", "Pets: \r      Turtle  Cat\r      Hawk  Wolf\rEnd."
    assert pe.project(old, "Pets: \nTurtle  Cat\nEnd.", raw) == "Pets: \r      Turtle  Cat\rEnd."
    assert pe.project(old, "Pets: Turtle  Cat\nHawk  Wolf\nEnd.", raw) == "Pets: Turtle  Cat\r      Hawk  Wolf\rEnd."
    assert pe.project(old, "Turtle  Cat\nHawk  Wolf\nEnd.", raw) == "      Turtle  Cat\r      Hawk  Wolf\rEnd."
    assert pe.project(old, "Hawk  Wolf\nEnd.", raw) == "      Hawk  Wolf\rEnd."
    assert pe.project(old, "Pets: \nBig Turtle  Cat\nHawk  Wolf\nEnd.", raw) == \
        "Pets: \r      Big Turtle  Cat\r      Hawk  Wolf\rEnd."
    was = "Warcraftian \x03             Mage\r"
    assert pe._part_raw(was, "Warcraftian \nMage", "Warcraftian Mage") == "Warcraftian Mage\r"
    assert pe._part_raw(was, "Warcraftian \nMage", "Mage") == "             Mage\r"


def test_project_fills_an_empty_box_in_order():
    """Lines typed into an empty box keep their order."""
    assert pe.project("", "A\nB", "") == "A\rB"

WATCHER = "Auxiliary/Minions/Abyss_Watcher.psd"                  # no ability part (a hidden empty Ability)


def test_plus_ability_adds_the_templates_layer(clone, parser, chart, tmp_path):
    """§10 step 6: "+ability": Creature_Template's Ability comes in at the top of the Text group, named Ability with a
    fresh id and its own story, reads the box's text and is flagged."""
    path, png = _card(clone, WATCHER)
    psd = PSDImage.open(path)
    parsed = pe.parse_card(parser, path, WATCHER, psd)
    edits = {"parts": {"+ability": {"field": "ability", "text": "Attacks inflict 1T Afraid."}}}
    jobs = pe.classify(parsed, edits, psd, parser).jobs
    assert pe.template_for(parsed["card"]["type"], WATCHER) == "MDW/Templates/Creature_Template.psd"
    baked = pe.apply_jobs(path, png, WATCHER, jobs, parsed, parser, str(tmp_path), str(clone / pe.FONTS_DIR), chart,
                          psd=psd, ability_from=(PSDImage.open(clone / pe.TEMPLATE_DIR / "Creature_Template.psd"),
                                                 "Creature_Template"))
    saved = PSDImage.open(baked.psd_path)
    added = [layer for layer in saved.descendants() if pe._is_text_layer(layer) and layer.text]
    added = [layer for layer in added if layer.layer_id not in pe.lyid_index(psd)]
    assert [(layer.name, layer.parent.name, layer.text) for layer in added] == [("Ability", "Text", "Attacks inflict 1T Afraid.")]
    assert pe.stale_stories(saved) == [] and "ability: ability layer created from Creature_Template: check its place" in baked.fx_notes
    assert font_check.layer_fonts(added[0]) == ["EBGaramond-Regular"]      # its closing \r too: no Andy-Bold
    stats = ability_place.elements(psd, parser.all_types)["stats"]     # below the stats, on the canvas (owner 10-25)
    ink, first = ability_place.ink_rows(added[0])
    assert first > max(b[3] for b in stats) and ink[3] <= saved.height and 0 <= ink[0] < ink[2] <= saved.width
    # its Txt2 frame: the template's Bezier scaled to the new BoxBounds (Photoshop's point order), every strike rect
    # that was the template's box now the new one (review 2026-10-25)
    template = PSDImage.open(clone / pe.TEMPLATE_DIR / "Creature_Template.psd")
    was = _frame(template, next(l for l in template.descendants() if pe._is_text_layer(l) and l.name == "Ability"))
    now = _frame(saved, added[0])
    (_, _, w0, h0), (_, _, w1, h1) = was[0], now[0]
    assert now[1] == pytest.approx([v * (w1 / w0 if k % 2 == 0 else h1 / h0) for k, v in enumerate(was[1])], abs=0.01)
    assert len(was[2]) >= 2 and now[2] == []    # the redraw dropped its strikes: Photoshop composes the story at open


PROBE = "Auxiliary/Minions/Electro_Probe.psd"                     # a visible empty Ability layer (cardissues 11-13)


def test_an_empty_ability_layer_is_none(clone, parser, chart, tmp_path):
    """An empty Ability layer is no part and no ability_layer() (Electro Probe's two): +ability lays its text out as on
    a card with none, the empty layer removed (Anubisath's; Electro Probe has no room under its bars: NO_ROOM)."""
    path, png = _card(clone, PROBE)
    psd = PSDImage.open(path)
    assert pe.card_parts(psd, PROBE, "Electro Probe", parser)["ability"] == []
    with pytest.raises(pe.Refused, match="0 visible Ability layers"):
        pe.ability_layer(psd)
    path, png = _card(clone, ANUBISATH)
    psd = PSDImage.open(path)
    parsed = pe.parse_card(parser, path, ANUBISATH, psd)
    edits = {"parts": {"+ability": {"field": "ability", "text": "Attacks inflict 1T Afraid."}}}
    baked = pe.apply_jobs(path, png, ANUBISATH, pe.classify(parsed, edits, psd, parser).jobs, parsed, parser, str(tmp_path),
                          str(clone / pe.FONTS_DIR), chart, psd=psd,
                          ability_from=(PSDImage.open(clone / pe.TEMPLATE_DIR / "Creature_Template.psd"), "Creature_Template"))
    saved = PSDImage.open(baked.psd_path)
    assert [layer.text for layer in saved.descendants() if pe._is_text_layer(layer) and layer.name == "Ability"] == \
        ["Attacks inflict 1T Afraid."] and "ability: its empty Ability layer removed" in baked.fx_notes


def _frame(psd, layer) -> tuple:
    """(BoxBounds, its story's frame Bezier points, the rects of its 'F' and 'R' strikes) from the saved Txt2."""
    from psd_tools.api import text_edit
    root, keys, stories = text_edit._txt2(psd)
    story = text_edit._nth_story(stories, int(layer._data.text_data[b"TextIndex"].value), keys)
    frames = text_edit._resource_items(root, keys, keys.frame_set)
    points = [float(v) for i in text_edit._frame_refs(story, keys) for v in frames[i]["0"]["1"]["0"]]
    rects, pending = [], [story[keys.view].get(keys.strikes)]
    while pending:
        node = pending.pop()
        if isinstance(node, engine_data.List):
            pending.extend(node)
        elif isinstance(node, engine_data.Dict):
            tag = node.get(keys.frame_strike[0])
            if str(getattr(tag, "value", tag)) in ("F", "R") and "1" in node:
                rects.append([float(v) for v in node["1"]])
            pending.extend(node.values())
    box = [float(v) for v in layer.engine_dict["Rendered"]["Shapes"]["Children"][0]["Cookie"]["Photoshop"]["BoxBounds"]]
    return box, points, rects


ADRENALINE = "Items/Equip/3 Stars/Adrenaline.psd"                  # an Isaac-style item: a paper panel under its art


def test_plus_ability_on_an_item_starts_at_its_panels_top(clone, parser, chart):
    """+ability on an item without its ability: the text starts at the top of the empty paper panel, flows down inside
    it, in the card's own font (its title's on these cards: ability_place)."""
    psd = PSDImage.open(str(clone / ADRENALINE))
    layer = pe.ability_layer(psd)
    for fx in pe.fx_layers(psd, layer):
        fx.parent.remove(fx)
    pe.remove_layer(psd, layer)
    template = PSDImage.open(clone / pe.TEMPLATE_DIR / "Item_Template.psd")
    edit = pe.add_ability(psd, "+2 ATK while below half HP.", template, "Item_Template", str(clone / pe.FONTS_DIR), chart,
                          "Adrenaline", parser, None, ADRENALINE)
    added = next(l for l in psd.descendants() if pe._record_index(l) in edit.added)
    x0, top, x1, y1 = ability_place.panel(psd)
    ink, first = ability_place.ink_rows(added)
    assert top < first < top + (y1 - top) / 4 and x0 <= ink[0] < ink[2] <= x1 and ink[3] <= y1
    assert ability_place.layer_font(added)[0] == ability_place.title_font(psd, ADRENALINE, parser)[0]


def test_plus_ability_skips_art_and_other_text(clone, parser):
    """Review 2026-10-25: Humphrey's art beside its stats is no text panel (its text went into a 22 px band above the
    free space), and Autopsy Report's second Name and "Type: ..." layers are no place for the text."""
    for rel, text in (("Creatures/Omori/5 Stars/Humphrey.psd", "Attacks inflict 1T Afraid. When this dies, draw a card."),
                      ("Auxiliary/Items/Autopsy_Report.psd", "Attacks inflict 1T Afraid. When this dies, draw a card.")):
        psd = PSDImage.open(str(clone / rel))
        layer = pe.ability_layer(psd)
        for fx in pe.fx_layers(psd, layer):
            fx.parent.remove(fx)
        pe.remove_layer(psd, layer)
        t = pe.template_for(pe.parse_card(parser, str(clone / rel), rel, psd)["card"]["type"], rel)
        got = ability_place.plan(psd, rel, PSDImage.open(str(clone / t)), t, text, str(clone / pe.FONTS_DIR), parser)
        el = ability_place.elements(psd, parser.all_types)
        assert not any("shrunk" in note for note in got.notes)
        assert got.box[3] - got.box[1] > 3 * got.size and got.ink[3] <= got.box[3]
        for b in el["stats"] + el["text"]:
            assert min(got.ink[3], b[3]) <= max(got.ink[1], b[1]) or min(got.ink[2], b[2]) <= max(got.ink[0], b[0])


def test_plus_ability_needs_room_under_the_stats(clone, parser):
    """Owner 2026-11-13: "+ability" on a card with stats and no room for two lines under them is refused (NO_ROOM),
    never laid over the art above them (Whelp) nor squeezed at the card's bottom edge (Paint Warrior); Mini Bee fits.
    room(), the fact card_checks keeps for the website: None, else a box under the stats, with its look (the plan's
    font, px and leading, the template Ability's colour and stroke) for the mock-up."""
    import commands.card_checks as cc
    for rel, room in (("Auxiliary/Minions/Whelp.psd", False), ("Auxiliary/Minions/Paint_Warrior.psd", False),
                      ("Auxiliary/Minions/Mini_Bee.psd", True)):
        psd = PSDImage.open(str(clone / rel))
        for layer in [l for l in psd.descendants() if pe._is_text_layer(l) and l.name == "Ability"]:   # empty at the pin
            pe.remove_layer(psd, layer)
        parsed = pe.parse_card(parser, str(clone / rel), rel, psd)
        t = pe.template_for(parsed["card"]["type"], rel)
        plan = lambda: ability_place.plan(psd, rel, PSDImage.open(str(clone / t)), t, "Deal 3 damage to an enemy "
                                          "creature and inflict 2T Burn.", str(clone / pe.FONTS_DIR), parser)
        got = ability_place.room(psd, rel, PSDImage.open(str(clone / t)), t, str(clone / pe.FONTS_DIR), parser)
        box = got and got.room
        ctx = SimpleNamespace(snapshot=SimpleNamespace(tree={t: ""}), template=lambda p: PSDImage.open(str(clone / p)),
                              fonts=str(clone / pe.FONTS_DIR), parser=parser)
        fact = cc.ability_room(ctx, rel, psd, parsed, {})
        if room:
            stats = ability_place.elements(psd, parser.all_types)["stats"]
            assert plan().ink[1] > max(b[3] for b in stats) and box[1] >= max(b[3] for b in stats), rel
            look = fact["look"]
            assert fact["room"] == list(box) and (look["font"], look["px"], look["lead"]) == \
                (got.font, round(got.size, 2), round(got.leading, 2)) and look["color"] and len(look["stroke"]) == 4
        else:
            with pytest.raises(pe.Refused, match=ability_place.NO_ROOM):
                plan()
            assert box is None and fact == {"room": False}, rel


DRUID = "Creatures/World Of Warcraft/4 Stars/Warcraftian_Druid.psd"   # its title over 'Text/Name' and 'Text/Druid '
PARTS = Path(__file__).resolve().parent / "fixtures" / "parts"


def test_parts_title_enter_and_legacy_edits(clone, parser, chart, tmp_path):
    """PARTS_EDITOR.md §11 cases 6 and 9: an Enter in Warcraftian Druid's second title box makes its layer two lines
    (one record, its name kept) and the name reads one line; a plain ability edit bakes on a card
    printing it over one layer (SOMETHING's two copies follow it: set_parts), and is refused as impossible on Miracle
    Matter's five."""
    fixture = json.loads((PARTS / "card_edits.parts.json").read_text(encoding="utf-8"))["cards"]["Warcraftian Druid"]
    psd_path, png = _card(clone, DRUID)
    psd = PSDImage.open(psd_path)
    parsed = pe.parse_card(parser, psd_path, DRUID, psd)
    jobs = pe.classify(parsed, {"name": fixture["name"], "parts": fixture["parts"]}, psd, parser).jobs
    assert jobs == {"parts": fixture["parts"]}              # the plain name is derived: never baked on its own
    baked = pe.apply_jobs(psd_path, png, DRUID, jobs, parsed, parser, str(tmp_path), str(clone / pe.FONTS_DIR), chart,
                          psd=psd)
    assert [(name, fields) for _, name, fields in baked.records] == [("Druid ", TEXT_RECORD[:2] + ["rect"])]
    saved = {layer.layer_id: layer for layer in PSDImage.open(baked.psd_path).descendants()}
    assert saved[1034].text == "Druid of\rthe Claw\r" and saved[1034].name == "Druid "
    assert pe.part_text(parser, saved[1034]) == "Druid of\nthe Claw"
    assert " ".join(pe.title_text(saved[k].text) for k in (422, 1034)) == fixture["name"]
    assert not [note for note in baked.fx_notes if "runs onto" in note]     # the typed break is no overflow
    assert baked.reparse["card"]["display_name"] == fixture["name"]       # the longer piece stays in the title
    mm_path, mm_png = _card(clone, MIRACLE)
    mm = PSDImage.open(mm_path)
    mm_parsed = pe.parse_card(parser, mm_path, MIRACLE, mm)
    jobs = pe.classify(mm_parsed, {"ability": mm_parsed["card"]["ability"].replace("heal 2", "heal 3")}, mm, parser).jobs
    with pytest.raises(pe.Refused, match="5 ability layers: edit each box on the website"):
        pe.apply_jobs(mm_path, mm_png, MIRACLE, jobs, mm_parsed, parser, str(_dir(tmp_path, "mm")), str(clone / pe.FONTS_DIR),
                      chart, psd=mm)
    doomer = PSDImage.open(_card(clone, MINI_DOOMER)[0])
    single = pe.classify(pe.parse_card(parser, _card(clone, MINI_DOOMER)[0], MINI_DOOMER, doomer), {"ability": "Die."},
                         doomer, parser)
    assert single.jobs == {"ability": "Die."} and not single.refusals
    path, png = _card(clone, SOMETHING)
    parsed = pe.parse_card(parser, path, SOMETHING)
    value = parsed["card"]["ability"].replace("piercing", "very piercing", 1)
    baked = pe.apply_jobs(path, png, SOMETHING, {"ability": value}, parsed, parser, str(_dir(tmp_path, "s")),
                          str(clone / pe.FONTS_DIR), chart)
    assert sum("very piercing" in layer.text for layer in PSDImage.open(baked.psd_path).descendants()
               if layer.kind == "type") == 3



def test_a_deleted_title_box_leaves_the_watermark_too(clone, parser):
    """A watermark in the art prints a split title joined (made here on Azamoth): deleting one box alone left the old
    title on it, untold; it takes what is left, as after any title edit."""
    fonts, name = str(clone / pe.FONTS_DIR), "Azamoth the Forgotten King"
    psd = PSDImage.open(_card(clone, AZAMOTH_KING)[0])
    first, second = pe.card_parts(psd, AZAMOTH_KING, name, parser)["title"]
    mark = pe.lyid_index(psd)[second["id"]].copy_to(next(layer for layer in psd if layer.name == "images"))
    mark.name = "Name"
    pe.set_text_layer(psd, "name", f"{first['text']} {second['text']}", fonts, None, name, parser, layer=mark, copy=True)
    pe.nudge(mark, 0, 900)                       # below the title
    record = pe.card_parts(psd, AZAMOTH_KING, name, parser)
    assert [(f["id"], f["how"]) for f in record["follow"]] == [(mark.layer_id, "watermark")]
    done = pe.set_parts(psd, {str(second["id"]): {"field": "name", "delete": True}}, record, fonts, None, name, parser, psd)
    assert mark.text == first["text"] and "name: the watermark 'images/Name' follows the title" in done[0].notes


def test_a_rewritten_paragraph_keeps_its_own_colour(clone):
    """Owner 2026-11-03, Pot Full of Spiders!: its first two paragraphs rewritten at once, the second's new words take
    its own bright red, never the first's dark red (a letter diff paired them with the first's leftovers); the badges
    typed in the first take the first's colour, the third is untouched."""
    layer = pe.ability_layer(PSDImage.open(_card(clone, "Creatures/Crypt/2 Stars/Pot_Full_of_Spiders!.psd")[0]))
    old, fills = layer.text, pe._char_styles(layer)[0]
    one, two, three = old.split("\r")[:3]
    new = old.replace(one, "(OFS)/(BOT) Gain 2 spider counters.").replace(
        two, "When damaged, spend all spider counters to summon an equal amount of Lil Spoods.")
    parts = pe.edit_parts(old, new, *pe._word_bounds(new, *pe.changed_range(old, new)))
    styles = pe.edit_styles(layer, parts, None, pe.text_moves(old, new))
    colour = {k: Counter(fills[i] for i in range(start, start + len(p)) if not p[i - start].isspace()).most_common(1)[0][0]
              for k, (start, p) in enumerate([(0, one), (len(one) + 1, two)])}
    second = new.index("When damaged")
    assert colour[0] != colour[1]
    assert {fill for a, b, fill, _ in styles if a >= second} == {colour[1]}
    assert {fill for a, b, fill, _ in styles if b <= second} == {colour[0]}


def test_no_module_defines_a_name_twice():
    """A second top-level def of a name replaces the first for the whole module (r40-1: a memo helper named _offset
    replaced the comp states' own, and every layer-comp bar bake crashed)."""
    import ast
    for path in sorted((Path(pe.__file__).parent).glob("*.py")):
        names = Counter(node.name for node in ast.parse(path.read_text(encoding="utf-8")).body
                        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)))
        assert not [name for name, n in names.items() if n > 1], path.name
