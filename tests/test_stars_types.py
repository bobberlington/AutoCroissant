"""
psd_edit's stars and types bakes (owner, 2026-10-23: teach the bake instead of refusing the card): the layouts the
planners know (hidden stars, rows of two, a line; a type row that closes up, icons from the card's
own hidden layers or Types/), their per-field refusals, and the gates (records, read-back, nothing changed outside).
Fixture cards are built here with psd-tools (no clone needed); the real-card tests copy cards from the clone. Bakes
need the fork's layer copy API (Layer.duplicate, PixelLayer.fromarray):
    ~/.venvs/ac-py314-fork/bin/python -m pytest -q tests/test_stars_types.py
"""
import json
from math import cos, pi, sin
from os import environ
from pathlib import Path
from shutil import copy
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw
from psd_tools import PSDImage
from psd_tools.api.layers import Group, PixelLayer
from psd_tools.constants import BlendMode

import commands.psd_edit as pe
from conftest import at_rev
from helpers import parser  # noqa: F401 (fixture)

VOCAB = Path(__file__).resolve().parent / "goldens" / "_vocab.json"
REL = "Auxiliary/Items/Fixture.psd"                     # an aux item: the parser counts its stars from the PSD
KRABBY = "Auxiliary/Items/Krabby_Patty.psd"             # a column of two, a third hidden under them
LOVE = "Auxiliary/Items/Love.psd"                       # rows of two, the third centred: 4 moves it aside
METTATON = "Auxiliary/Creatures/Mettaton_EX.psd"        # four stars in a zigzag: a fifth carries it on
SPRINGTRAP = "Auxiliary/Minions/Springtrap.psd"         # two stars over three: a sixth lays them out again as rows of two
CLAW = "N.M.E/The_Claw.psd"                             # one star over a pair: a fourth makes two rows of two
FREEZER = "Field/1 Stars/The_Freezer.psd"               # a field card: its "1 Stars" folder sets the stars
MORPHO = "Auxiliary/Creatures/Morpho_Knight.psd"        # Fire over Undead: dropping Fire moves Undead up
MAGNUM = "Auxiliary/Items/Magnum_Opus.psd"              # its field type: a small icon in a card-sized smart object
ABIGAIL = "Auxiliary/Minions/Abigail.psd"               # a row of two icons running into the title: a third goes under
NASUS = "Creatures/Other/4 Stars/Nasus.psd"             # Fire, Light and a wide Undead (the row closes up)


# ========================
# Fixture cards
# ========================
def _star() -> Image.Image:
    size = 100
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    points = [(size / 2 + size / 2 * (1 if k % 2 == 0 else 0.45) * cos(-pi / 2 + k * pi / 5),
               size / 2 + size / 2 * (1 if k % 2 == 0 else 0.45) * sin(-pi / 2 + k * pi / 5)) for k in range(10)]
    ImageDraw.Draw(image).polygon(points, fill=(250, 200, 30, 255), outline=(0, 0, 0, 255))
    return image


def _icon(colour: tuple, size: tuple = (120, 140)) -> Image.Image:
    image = Image.new("RGBA", size, (0, 0, 0, 0))
    ImageDraw.Draw(image).ellipse((4, 4, size[0] - 4, size[1] - 4), fill=colour + (255,))
    return image


def _types_dir(tmp_path) -> str:
    """A Types/ folder of plain icons (what the card repo's are, as far as the bake cares)."""
    folder = tmp_path / "Types"
    folder.mkdir(exist_ok=True)
    for name, colour in (("fire", (230, 80, 20)), ("water", (30, 90, 230)), ("ice", (150, 220, 250)),
                         ("Fragile Equip", (120, 120, 120))):
        _icon(colour, (200, 160)).save(folder / f"{name}.png")
    return str(folder)


def _fixture(tmp_path, stars=((1080, 20), (970, 20)), hidden=(), types=(("Fire", (30, 30)),), name="Fixture",
             row="Types", wide=0) -> tuple:
    """
    A 1200x1800 card: a gradient art layer, a Stars group (stars at the given top-lefts, hidden ones) and a Types group
    of icons ((name, top-left[, size]); row "Stars": in the Stars group, as Mangle's). wide: each shown star a group with
    a texture clipped onto it, this many px past the star on every side (Shield of Ogmur's).

    Returns:
        (PSD path, PNG path): the PNG is the PSD's own render (the official export)
    """
    psd = PSDImage.new("RGB", (1200, 1800), color=(120, 90, 60))
    art = np.zeros((1800, 1200, 3), np.uint8)
    art[..., 0] = np.linspace(60, 200, 1200)[None, :].astype(np.uint8)
    art[..., 1] = np.linspace(40, 160, 1800)[:, None].astype(np.uint8)
    art[..., 2] = 90
    psd.append(PixelLayer.fromarray(art, psd, name="Art"))
    group = psd.create_group(name="Stars")
    for x, y in stars:
        star = PixelLayer.fromarray(np.asarray(_star()), psd, name="Star", top=y, left=x)
        if wide:
            unit = Group.new(group, name="Star")
            unit.append(star)
            unit.append(PixelLayer.fromarray(np.full((100 + 2 * wide, 100 + 2 * wide, 4), (200, 60, 200, 255), np.uint8),
                                             psd, name="Texture", top=y - wide, left=x - wide))
            unit[1].clipping = True
        else:
            group.append(star)
    for x, y in hidden:
        layer = PixelLayer.fromarray(np.asarray(_star()), psd, name="Star", top=y, left=x)
        group.append(layer)
        layer.visible = False
    row = group if row == "Stars" else psd.create_group(name=row)
    for icon, (x, y), *size in types:
        row.append(PixelLayer.fromarray(np.asarray(_icon((200, 40 + 30 * len(icon), 60), *size)), psd, name=icon, top=y,
                                        left=x))
    path = tmp_path / "old" / f"{name}.psd"
    path.parent.mkdir(exist_ok=True)
    psd.save(str(path))
    PSDImage.open(str(path)).composite(ignore_preview=True).save(str(path)[:-4] + ".png")
    return str(path), str(path)[:-4] + ".png"


def _bake(parser, paths, jobs, tmp_path, rel=REL, types_dir=None):
    psd, png = paths
    parsed = pe.parse_card(parser, psd, rel)
    classified = pe.classify(parsed, jobs, PSDImage.open(psd), parser)
    assert classified.jobs == jobs, classified.refusals
    out = tmp_path / "new"
    out.mkdir(exist_ok=True)
    return parsed, pe.apply_jobs(psd, png, rel, jobs, parsed, parser, str(out), str(tmp_path / "no-fonts"),
                                 types_dir=types_dir)


def _plan(parser, path, rel, field, value):
    parsed = pe.parse_card(parser, path, rel)
    psd = PSDImage.open(path)
    return pe.plan_stars(psd, parsed, value, parser) if field == "stars" else pe.plan_types(psd, parsed, value, parser)


def _clone_card(clone, rel, tmp_path) -> tuple:
    source, png = clone / rel, clone / (rel[:-4] + ".png")
    (tmp_path / "old").mkdir(exist_ok=True)
    copy(source, tmp_path / "old" / source.name)
    copy(png, tmp_path / "old" / png.name)
    return str(tmp_path / "old" / source.name), str(tmp_path / "old" / png.name)


# ========================
# Pure functions
# ========================
def _unit(x, y):
    return pe._Unit([], (x, y, x + 100, y + 100))


def test_layouts_rows_of_two_and_lines():
    """Rows of two (an odd last one centred), a line, neither; a lone star is a pair's right one."""
    size = (100, 100)
    pair = [_unit(1080, 20), _unit(970, 20)]
    assert pe._pyramid(pair, size) == (1130, 1020, 70, 100, False)
    assert pe._pyramid_spots(pe._pyramid(pair, size), 3) == [(1130, 70), (1020, 70), (1075, 170)]
    assert pe._pyramid_spots(pe._pyramid(pair, size), 1) == [(1130, 70)]         # the right one stays
    triangle = pair + [_unit(1025, 125)]
    assert pe._pyramid(triangle, size) == (1130, 1020, 70, 105, False)
    claw = [_unit(1025, 20), _unit(1080, 125), _unit(970, 125)]                       # the odd one on top (The Claw)
    assert pe._pyramid(claw, size) == (1130, 1020, 70, 105, True)
    assert pe._pyramid_spots(pe._pyramid(claw, size), 4) == [(1130, 70), (1020, 70), (1130, 175), (1020, 175)]
    assert pe._pyramid_spots(pe._pyramid(claw, size), 5) == [(1075, 70), (1130, 175), (1020, 175), (1130, 280), (1020, 280)]
    zigzag2 = [_unit(1080, 20), _unit(970, 130), _unit(1080, 240)]                    # the bloons: right, left, right
    assert pe._zigzag(zigzag2, size) == ((1130, 70), (1020, 180), (0, 220))
    assert pe._pyramid([_unit(1080, 20), _unit(970, 60)], size) is None               # a pair askew: no row
    column = [_unit(1080, 20), _unit(1080, 160)]
    assert pe._pyramid(column, size) is None and pe._line(column, size) == ((1130, 70), (0, 140))
    ell = [_unit(1080, 20), _unit(970, 20), _unit(1080, 300)]
    assert pe._pyramid(ell, size) is None and pe._line(ell, size) is None and pe._zigzag(ell, size) is None
    lone = pe._Unit([SimpleLayer("Star", (1080, 20, 1190, 130))], (1085, 25, 1185, 125))
    assert pe._pyramid([lone], size) == (1135, 1025, 75, 110, False)
    assert [how for how, _ in pe._star_layouts([lone], size, 2)] == ["rows of two", "a column"]
    moves, free = pe._place(triangle, pe._pyramid_spots(pe._pyramid(triangle, size), 4), size)
    assert [(unit.core, dx, dy) for unit, dx, dy in moves] == [((1025, 125, 1125, 225), 55, 0)] and free == [(1020, 175)]


def test_dice_faces_and_a_v_funnel():
    """A die's five is found by its spots (the middle a little low, as Nightmare's); a V's point becomes a touching pair
    a tenth of a star lower, and no other shape or count takes the funnel."""
    size = (100, 100)
    die = [_unit(1080, 20), _unit(960, 20), _unit(1020, 75), _unit(1080, 140), _unit(960, 140)]
    spots = pe._dice_five(die, size)
    assert {spot: unit.core[:2] for spot, unit in spots.items()} == {
        "top right": (1080, 20), "top left": (960, 20), "middle": (1020, 75), "bottom right": (1080, 140),
        "bottom left": (960, 140)}
    assert pe._dice_five(die[:4] + [_unit(1100, 75)], size) is None                  # the fifth off the middle
    vee = [_unit(300, 0), _unit(0, 0), _unit(230, 110), _unit(70, 110), _unit(150, 210)]
    (how, centres), = pe._funnel(pe._reading(vee, 100, True), size, 6)
    assert how == "a V's point as a pair" and centres[4:] == [(250, 270), (150, 270)]
    assert pe._funnel(pe._reading(vee, 100, True), size, 7) == []
    assert pe._funnel(pe._reading([_unit(300, 0), _unit(0, 0), _unit(300, 110), _unit(0, 110), _unit(150, 210)], 100,
                                  True), size, 6) == []                               # rows of two, the odd one under


class SimpleLayer:
    """A layer's name and bbox, all the layout code reads."""
    def __init__(self, name, bbox):
        self.name, self.bbox = name, bbox


def test_record_moved_checks_rect_mask_and_blocks():
    a = {"name": "Star", "flags": b"\x08", "rect": (10, 20, 110, 120), "channels": ((-1, 9), (0, 9)), "mask": b"",
         "blend": (0, 255, 0), "blocks": ((b"lyid", b"1"), (b"SoLd", b"old"), (b"lfx2", b"glow"))}
    b = dict(a, rect=(60, 20, 160, 120), blocks=((b"lyid", b"1"), (b"SoLd", b"new"), (b"lfx2", b"glow")))
    assert pe._record_moved(a, b, 0, 50, pe.MOVE_BLOCKS) is None
    assert "rect" in pe._record_moved(a, b, 0, 40, pe.MOVE_BLOCKS)
    assert "lfx2" in pe._record_moved(a, dict(b, blocks=((b"lyid", b"1"), (b"SoLd", b"new"), (b"lfx2", b"x"))), 0, 50, pe.MOVE_BLOCKS)
    assert "lyid" in pe._record_moved(a, dict(b, blocks=((b"lyid", b"2"), (b"SoLd", b"new"), (b"lfx2", b"glow"))), 0, 50, pe.MOVE_BLOCKS)
    copied = dict(b, name="Star copy", blocks=((b"lyid", b"2"), (b"SoLd", b"new"), (b"lfx2", b"glow")))
    assert pe._record_moved(a, copied, 0, 50, pe.COPY_BLOCKS, renamed=True) is None
    assert pe._record_moved(a, copied, 0, 50, pe.COPY_BLOCKS) == "name"
    assert "flag" in pe._record_moved(a, dict(b, flags=b"\x0a"), 0, 50, pe.MOVE_BLOCKS)
    assert pe._record_moved(a, dict(b, flags=b"\x0a"), 0, 50, pe.MOVE_BLOCKS, flags=True) is None
    group = dict(a, rect=(0, 0, 0, 0))                                          # an empty rect stays where it is
    assert pe._record_moved(group, group, 5, 5, pe.MOVE_BLOCKS) is None
    masked = dict(a, mask_box=(10, 20, 110, 120, None, None, None, None), mask_norm=b"m")
    moved = dict(masked, rect=(60, 20, 160, 120), blocks=b["blocks"])
    assert pe._record_moved(masked, dict(moved, mask_box=(60, 20, 160, 120, None, None, None, None)), 0, 50, pe.MOVE_BLOCKS) is None
    assert pe._record_moved(masked, moved, 0, 50, pe.MOVE_BLOCKS) == "mask"


def test_gate_bytes_takes_declared_copies_moves_toggles_and_icons(monkeypatch):
    """A star copied (its record a moved copy of the source's), one moved, one hidden, a type icon made from Types/;
    anything undeclared refuses, with the field it belongs to."""
    def record(name, rect=(0, 0, 10, 10), flags=b"\x08", blocks=((b"lyid", b"1"),)):
        return {"name": name, "flags": flags, "rect": rect, "channels": ((-1, 9), (0, 9), (1, 9), (2, 9)), "mask": b"",
                "blend": (0, 255, 0), "blocks": blocks}
    old = [record("Art"), record("Star", (10, 900, 110, 1000)), record("Star", (10, 1000, 110, 1100)), record("Fire")]
    new = [record("Art"), record("Star", (10, 900, 110, 1000), flags=b"\x0a"),
           record("Star", (10, 1000, 110, 1100)), record("Star copy", (120, 950, 220, 1050), blocks=((b"lyid", b"9"),)),
           record("Fire", (40, 0, 50, 10)), record("water", blocks=((b"lfx2", b"glow"),))]
    files = {"old": old, "new": new}
    monkeypatch.setattr(pe, "layer_records", lambda path: [dict(r) for r in files[path]])
    stars = pe.Edit("stars", 2, 2, [], [], (0, 0, 1, 1), toggled=[1], copied=[(3, 2, -50, 110)])
    types = pe.Edit("types", ["fire"], ["fire", "water"], [], [], (0, 0, 1, 1), shifted=[(4, 3, 0, 40)],
                    made=[(5, {b"lfx2": b"glow"})])
    records, flag_bytes, block_bytes = pe.gate_bytes("old", "new", [stars, types])
    assert records == [(1, "Star", ["flags"]), (3, "Star copy", ["added"]), (4, "Fire", ["rect"]), (5, "water", ["added"])]
    assert (flag_bytes, block_bytes) == (1, 4)
    with pytest.raises(pe.Refused, match="no copy of 'Star' moved: rect") as refused:
        pe.gate_bytes("old", "new", [pe.Edit("stars", 2, 3, [], [], None, toggled=[1], copied=[(3, 2, -50, 100)]), types])
    assert refused.value.field == "stars"
    with pytest.raises(pe.Refused, match="moved layer 4 'Fire'") as refused:
        pe.gate_bytes("old", "new", [stars, pe.Edit("types", [], [], [], [], None, shifted=[(4, 3, 0, 30)],
                                                    made=[(5, {b"lfx2": b"glow"})])])
    assert refused.value.field == "types"
    with pytest.raises(pe.Refused, match="not the declared pixel layer"):
        pe.gate_bytes("old", "new", [stars, pe.Edit("types", [], [], [], [], None, shifted=[(4, 3, 0, 40)],
                                                    made=[(5, {b"lfx2": b"other"})])])
    with pytest.raises(pe.Refused, match="layer 1 'Star' changed flags"):          # a toggle nobody declared
        pe.gate_bytes("old", "new", [pe.Edit("stars", 2, 3, [], [], None, copied=[(3, 2, -50, 110)]), types])


def test_classify_icon_fields_per_field():
    """Equal stars and types (any order or spelling) are redundant; without a PSD a refusal names the field."""
    parsed = {"card": {"type": "minion", "stars": 2, "types": ["fire", "fragile equip"], "hp": 5}}
    vocab = json.loads(VOCAB.read_text(encoding="utf-8"))
    parser = pe.offline_parser(vocab["all_types"], vocab["stars"], vocab["manifest"])
    out = pe.classify(parsed, {"stars": 2, "types": ["Fragile_Equip", "Fire"], "hp": 6}, None, parser)
    assert out.redundant == ["stars", "types"] and out.jobs == {"hp": 6}
    out = pe.classify(parsed, {"stars": 3, "types": ["water"]}, None, parser)
    assert [(r.code, r.field) for r in out.refusals] == [("unsupported-card", "stars"), ("unsupported-card", "types")]
    assert out.refusals[0].why == "stars: no PSD to place them on"
    assert pe.same_types(parser, ["fire", "water"], ["Water", "FIRE"]) and not pe.same_types(parser, ["fire"], ["fire", "fire"])


# ========================
# Fixture cards (the fork)
# ========================
def test_stars_pair_to_three_copies_centred_below(parser, tmp_path):
    """Two stars in a row: the third is the last one copied, centred under the pair (the templates' '3 star')."""
    paths = _fixture(tmp_path)
    parsed, baked = _bake(parser, paths, {"stars": 3}, tmp_path)
    assert baked.reparse["card"]["stars"] == 3 and baked.icons == {"stars": "rows of two"}
    assert [fields for _, _, fields in baked.records] == [["added"]]
    saved = PSDImage.open(baked.psd_path)
    stars = [layer for layer in saved.descendants() if layer.name.startswith("Star") and not layer.is_group()]
    assert [(layer.name, tuple(layer.bbox)) for layer in stars] == [   # a row below: the stars' core height (91) down
        ("Star", (1080, 20, 1180, 120)), ("Star", (970, 20, 1070, 120)), ("Star copy", (1025, 111, 1125, 211))]
    png = np.asarray(Image.open(baked.png_path).convert("RGB"))
    assert tuple(png[161, 1075]) == (250, 200, 30)                     # the new star's middle, in the merged PNG
    old = np.asarray(Image.open(paths[1]).convert("RGB"))
    outside = np.ones(old.shape[:2], bool)
    x0, y0, x1, y1 = baked.region
    outside[y0:y1, x0:x1] = False
    assert (old[outside] == png[outside]).all()


def test_stars_fewer_hide_the_last_and_more_show_hidden_first(parser, tmp_path):
    paths = _fixture(tmp_path, stars=((1080, 20), (970, 20), (1025, 125)), hidden=((1080, 230),))
    plan = _plan(parser, paths[0], REL, "stars", 2)
    assert [tuple(layer.bbox) for layer in plan.hide] == [(1025, 125, 1125, 225)] and not plan.moves
    plan = _plan(parser, paths[0], REL, "stars", 4)                    # the hidden star first, then the layout
    assert [tuple(layer.bbox) for layer in plan.show] == [(1080, 230, 1180, 330)] and plan.copies == []
    on = _fixture(tmp_path, stars=((1080, 20), (970, 20)), hidden=((1075, 25),), name="Spare")
    plan = _plan(parser, on[0], REL, "stars", 3)                       # a spare on a shown star stays hidden (R5)
    assert not plan.show and len(plan.copies) == 1
    _, baked = _bake(parser, paths, {"stars": 1}, tmp_path)
    assert baked.reparse["card"]["stars"] == 1 and baked.flag_bytes == 2      # two stars hidden: one flag byte each
    hidden = [tuple(layer.bbox) for layer in PSDImage.open(baked.psd_path).descendants()
              if layer.name == "Star" and layer.is_visible()]
    assert hidden == [(1080, 20, 1180, 120)]                           # the pair's right one stays


def test_stars_copy_a_shown_star_and_a_folder_card_reads_back_its_drawn_stars(parser, tmp_path):
    """A hidden star shown, then one copied: the copy's source is a star shown now (a hidden one's copy stays hidden).
    A folder card's reparse reads its folder, so the gate counts the stars drawn."""
    paths = _fixture(tmp_path, hidden=((1025, 125),))
    _, baked = _bake(parser, paths, {"stars": 4}, tmp_path)
    assert baked.reparse["card"]["stars"] == 4
    assert all(layer.visible for layer in PSDImage.open(baked.psd_path).descendants() if layer.name.startswith("Star"))
    rel, moved = "Items/Heal/2 Stars/Fixture.psd", "Items/Heal/3 Stars/Fixture.psd"
    parsed = pe.parse_card(parser, paths[0], rel)
    with pytest.raises(pe.Refused, match="stars: the card draws 2, not 3"):     # moved, not redrawn
        pe.gate_reparse(parser, parsed, paths[0], moved, {"stars": 3}, PSDImage.open(paths[0]), [], [])


def test_stars_refuse_per_field(parser, tmp_path):
    paths = _fixture(tmp_path, stars=((1080, 20), (970, 20), (1080, 300)))      # an L: its short row grows (layout support)
    plan = _plan(parser, paths[0], REL, "stars", 4)
    assert plan.how == "its rows carried on" and [(dx, dy) for _, dx, dy, _ in plan.copies] == [(-110, 0)]
    assert _plan(parser, paths[0], REL, "stars", 2).hide                # fewer still bakes: hide the last
    with pytest.raises(pe.Refused, match="at least one"):
        _plan(parser, paths[0], REL, "stars", 0)
    with pytest.raises(pe.Refused, match=r"the parser counts 5, the Stars group draws 3$"):    # no header text blamed
        pe.plan_stars(PSDImage.open(paths[0]), {"card": {"stars": 5, "path": REL}, "info": None}, 4, parser)
    assert pe.star_target("Auxiliary/Status Effects/Debuffs/2 Stars/Afraid.psd", 3) == "Auxiliary/Status Effects/Debuffs/3 Stars"
    assert pe.star_folder(REL) is None and pe.star_folder("Auxiliary/Status Effects/Buffs/Fixture.psd") is None
    with pytest.raises(pe.Refused, match="the parser reads no stars on a buff card"):
        _plan(parser, paths[0], "Auxiliary/Status Effects/Buffs/Fixture.psd", "stars", 2)
    with pytest.raises(pe.Refused, match="no stars on this card$"):            # psd_details' type "": no "card card"
        pe.plan_stars(PSDImage.open(paths[0]), {"card": {"stars": 1, "path": "Auxiliary/Status Effects/Buffs/Fixture.psd",
                                                         "type": ""}, "info": None}, 2, parser)
    low = _fixture(tmp_path, stars=((1095, 20), (1095, 1650)), name="Low")      # a star below the middle: no count reads
    with pytest.raises(pe.Refused, match="draws 1 more below its middle"):      # it, so no layout redraws it (refused)
        _plan(parser, low[0], REL, "stars", 2)


def test_stars_a_texture_clipped_onto_each_counts_inside_it(parser, tmp_path):
    """Shield of Ogmur's stars each clip a texture past the card's edge: it shows only inside its star, so the column
    carries on (was: a third beside it, a fourth refused as off the canvas)."""
    paths = _fixture(tmp_path, stars=((1090, 20), (1090, 130)), wide=30)
    plan = _plan(parser, paths[0], REL, "stars", 3)
    assert plan.how == "a line" and [(dx, dy) for _, dx, dy, _ in plan.copies] == [(0, 110)]
    _, baked = _bake(parser, paths, {"stars": 4}, tmp_path)
    assert baked.reparse["card"]["stars"] == 4


def test_gate_size_floor(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    old.write_bytes(bytes(1000))
    new.write_bytes(bytes(1000 + pe.SIZE_FLOOR))
    pe.gate_size(str(old), str(new))
    new.write_bytes(bytes(1001 + pe.SIZE_FLOOR))
    with pytest.raises(pe.Refused):
        pe.gate_size(str(old), str(new))


def test_texts_take_every_picture():
    """A Snack's pictures plan the same stars: every picture's title is clear of them, on any view."""
    class Text(SimpleNamespace):
        def is_visible(self):
            return self.visible
    one, two = (Text(name=f"Name #{n}", kind="type", visible=n == 1, parent=None) for n in (1, 2))
    assert pe._texts(SimpleNamespace(descendants=lambda: [one, two])) == [one, two] and not two.visible


def test_each_edit_keeps_to_its_own_box(tmp_path):
    """Stars, then a title: a pixel the stars change in the title's box refuses the stars, one the title changes in the
    stars' box the title (each judged against the card before it); a lone edit alike."""
    paths, stray = _fixture(tmp_path), lambda psd, x, y: psd.append(
        PixelLayer.fromarray(np.asarray(_star()), psd, name="Stray", top=y, left=x))
    stars, name = pe.Edit("stars", 2, 3, [], [], (950, 0, 1200, 300)), pe.Edit("name", "", "", [], [], (480, 880, 620, 1020))
    old, new = PSDImage.open(paths[0]), PSDImage.open(paths[0])
    assert pe.gate_step(old, new, [stars], None)[0] == stars.region
    stray(new, 500, 900)
    for gate in (lambda: pe.gate_step(old, new, [stars], None), lambda: pe.gate_dirty(old, new, [stars], icon=True)):
        with pytest.raises(pe.Refused, match="stars: the card changes") as refused:
            gate()
        assert refused.value.code == "region" and refused.value.field == "stars"
    new = PSDImage.open(paths[0])
    stray(new, 1000, 100)
    last = pe.gate_step(old, new, [stars], None)
    stray(new, 500, 900)
    pe.gate_dirty(old, new, [stars, name], last=last, rest=[name])
    stray(new, 1100, 200)
    with pytest.raises(pe.Refused, match="name: the card changes"):
        pe.gate_dirty(old, new, [stars, name], last=last, rest=[name])


def test_a_new_icon_goes_above_the_clip_chain_and_takes_it(parser, clone, tmp_path):
    """Mini Doomer's Wind has a Curves clipped to it: a Fire beside it goes above that Curves (else Wind would lose it
    to Fire, outside Fire's box: gate_outside's catch) and gets a copy clipped to itself."""
    rel = "Auxiliary/Minions/Mini_Doomer.psd"
    paths = _clone_card(clone, rel, tmp_path)
    _, baked = _bake(parser, paths, {"types": ["wind", "light", "defensive_minion", "fire"]}, tmp_path, rel,
                     str(clone / "Types"))
    row = [(layer.name, layer.clipping) for layer in next(layer for layer in PSDImage.open(baked.psd_path).descendants()
                                                         if layer.name == "fire").parent]
    assert row[:4] == [("wind", False), ("Curves 1 copy", True), ("fire", False), ("Curves 1 copy", True)]
    assert sorted(fields for _, _, fields in baked.records) == [["added"], ["added"]]


def test_a_made_icon_takes_the_cards_profile(clone, tmp_path):
    """As Photoshop places one: stored converted into Abigail's 'Display' profile (the export gives Types/' colours back),
    as it is on an sRGB card, and from a PNG's own profile (field.png's Adobe RGB)."""
    from io import BytesIO
    from PIL import ImageCms
    from psd_tools.api.pil_io import post_process
    types_dir = _types_dir(tmp_path)
    with Image.open(clone / "Types/field.png") as png:
        adobe = png.info["icc_profile"]
    _icon((230, 80, 20), (200, 160)).save(Path(types_dir) / "field.png", icc_profile=adobe)
    field = ImageCms.profileToProfile(Image.new("RGB", (1, 1), (230, 80, 20)), ImageCms.ImageCmsProfile(BytesIO(adobe)),
                                      ImageCms.createProfile("sRGB")).getpixel((0, 0))
    for psd in (PSDImage.open(_clone_card(clone, ABIGAIL, tmp_path)[0]), PSDImage.open(_fixture(tmp_path)[0])):
        reference = next(layer for layer in psd.descendants() if layer.name in ("Undead", "Fire"))
        profile = pe.foreign_profile(psd)
        for stem, colour in (("fire", (230, 80, 20)), ("field", field)):
            stored = pe._make_icon(psd, types_dir, stem, (20, 400, 220, 560), reference).topil(apply_icc=False).convert("RGB")
            shown = post_process(stored, None, profile) if profile else stored
            centre = stored.width // 2, stored.height // 2
            assert (stored.getpixel(centre) != colour) is (profile is not None), stem
            assert max(abs(a - b) for a, b in zip(shown.getpixel(centre), colour)) <= 1, (stem, shown.getpixel(centre), colour)


def test_types_add_from_types_png_and_close_up(parser, tmp_path):
    """Add Water under a lone Fire (made from Types/, fitted to Fire's box, a smart object linking it: Q4); drop the
    first of two and the row closes up."""
    from psd_tools.api.links import LINK_DATE
    from commands.psd_links import links_of
    types_dir = _types_dir(tmp_path)
    paths = _fixture(tmp_path, types=(("Fire", (30, 30)),))
    _, baked = _bake(parser, paths, {"types": ["fire", "water"]}, tmp_path, types_dir=types_dir)
    assert sorted(baked.reparse["card"]["types"]) == ["fire", "water"] and baked.icons == {"types": "1 made from Types/"}
    saved = PSDImage.open(baked.psd_path)
    water = next(layer for layer in saved.descendants() if layer.name == "water")
    fire = pe._core(next(layer for layer in saved.descendants() if layer.name == "Fire"))
    assert water.kind == "smartobject" and water.parent.name == "Types"
    link = links_of(saved, REL, ["Types/water.png"])[0]
    item = water.smart_object._data
    assert (link.path, link.size, link.canonical, item.timestamp) == ("Types/water.png", Path(types_dir, "water.png").stat().st_size,
                                                                      True, LINK_DATE)
    assert item.linked_file[b"relPath"].value.rstrip("\x00") == "../../Types/water.png"
    x0, y0, x1, y1 = water.bbox                                        # fitted into Fire's core, centred under it
    assert x1 - x0 == fire[2] - fire[0] and y1 - y0 < fire[3] - fire[1]
    assert abs((x0 + x1) - (fire[0] + fire[2])) <= 1 and abs((y0 + y1) / 2 - (fire[1] + fire[3]) / 2 - (fire[3] - fire[1] + 22)) <= 1
    two = _fixture(tmp_path, types=(("Fire", (30, 30)), ("Water", (30, 200))), name="Two")
    plan = _plan(parser, two[0], REL, "types", ["water"])
    assert [layer.name for layer in plan.hide] == ["Fire"] and [(layer.name, dx, dy) for layer, dx, dy in plan.moves] == [
        ("Water", 0, -170)]


def test_a_made_icon_keeps_its_glow(clone, parser, tmp_path):
    """support.png's halo past its opaque part comes along (as Photoshop draws the link), not cut square; the opaque
    part lands where it did before."""
    types_dir = _types_dir(tmp_path)
    copy(clone / "Types/support.png", Path(types_dir) / "support.png")
    path = _fixture(tmp_path)[0]
    psd = PSDImage.open(path)
    plan = pe.plan_types(psd, pe.parse_card(parser, path, REL, psd), ["fire", "support"], parser, types_dir=types_dir)
    pe.set_icons(psd, plan, types_dir)
    made = next(layer for layer in psd.descendants() if layer.name == "support")
    old, left, top, _ = pe._icon_image(str(Path(types_dir) / "support.png"), plan.icons[0][1])
    x0, y0 = made.offset
    alpha = np.asarray(made.topil().getchannel("A")).astype(int)
    inside = np.zeros(alpha.shape, bool)
    inside[top - y0:top - y0 + old.height, left - x0:left - x0 + old.width] = True
    assert (alpha[~inside] > 0).sum() > 1000
    was = np.zeros(alpha.shape, bool)
    was[inside] = (np.asarray(old.getchannel("A")) >= 128).ravel()
    assert ((alpha >= 128) != was).sum() <= 2


def test_stars_and_types_bake_together(parser, tmp_path):
    """Stars and types in one bake, real renders (87cfb4a3's files dict shared the icon render's name: AttributeError)."""
    paths = _fixture(tmp_path)
    _, baked = _bake(parser, paths, {"stars": 3, "types": ["fire", "water"]}, tmp_path, types_dir=_types_dir(tmp_path))
    assert baked.reparse["card"]["stars"] == 3 and sorted(baked.reparse["card"]["types"]) == ["fire", "water"]


def test_types_refuse_per_field(parser, tmp_path, monkeypatch):
    paths = _fixture(tmp_path)
    with pytest.raises(pe.Refused, match="'lava' is no type icon") as refused:
        _plan(parser, paths[0], REL, "types", ["lava"])
    assert refused.value.field == "types"
    bare = _fixture(tmp_path, types=(), name="Bare")
    with pytest.raises(pe.Refused, match="no type icon on the card to line a new one up with"):
        _plan(parser, bare[0], REL, "types", ["fire"])
    monkeypatch.setattr(pe, "type_row", lambda psd, parser, *_: ([], [SimpleLayer("Types", (0, 0, 1, 1))]))
    with pytest.raises(pe.Refused, match="printed as icon tokens in 'Types'"):
        _plan(parser, paths[0], REL, "types", ["fire"])


def test_a_type_named_frame_is_no_icon(parser, tmp_path):
    """11-11 (Tomato's 'Food'): a card-wide picture named after a type is no icon: one Fire read, kept by ["fire"],
    the real icon hidden by []."""
    path = _fixture(tmp_path, types=(("Fire", (0, 100), (1200, 1500)), ("Fire", (30, 30))))[0]
    assert pe.parse_card(parser, path, REL)["card"]["types"] == ["fire"]
    same = _plan(parser, path, REL, "types", ["fire"])
    assert not (same.hide or same.moves or same.icons or same.show)
    assert [tuple(layer.bbox) for layer in _plan(parser, path, REL, "types", []).hide] == [(30, 30, 150, 170)]


# ========================
# Real cards (copies from the clone)
# ========================
def test_real_star_layouts(clone, parser, tmp_path):
    """Krabby Patty shows its own hidden third star; Love's centred third moves aside for a fourth, The Claw's top one
    too; Mettaton's zigzag takes a fifth; Springtrap's two over three hides one and takes a sixth as rows of two."""
    krabby = _plan(parser, _clone_card(clone, KRABBY, tmp_path)[0], KRABBY, "stars", 3)
    assert [layer.name for layer in krabby.show] == ["Patrick Star copy 2"] and not krabby.copies
    love = _plan(parser, _clone_card(clone, LOVE, tmp_path)[0], LOVE, "stars", 4)
    assert [(layer.name, dx, dy) for layer, dx, dy in love.moves] == [("Starstorm copy 2", 43, 0)]
    assert [(unit.layers[0].name, dx, dy, name) for unit, dx, dy, name in love.copies] == [
        ("Starstorm copy 2", -46, 0, "Starstorm copy 3")]
    claw = _plan(parser, _clone_card(clone, CLAW, tmp_path)[0], CLAW, "stars", 4)
    assert claw.how == "rows of two" and [(layer.name, dx, dy) for layer, dx, dy in claw.moves] == [("Top", 54, 0)]
    mettaton = _plan(parser, _clone_card(clone, METTATON, tmp_path)[0], METTATON, "stars", 5)
    assert mettaton.how == "a zigzag" and [(dx, dy) for _, dx, dy, _ in mettaton.copies] == [(77, 90)]
    springtrap = _clone_card(clone, SPRINGTRAP, tmp_path)[0]
    assert len(_plan(parser, springtrap, SPRINGTRAP, "stars", 4).hide) == 1
    six = _plan(parser, springtrap, SPRINGTRAP, "stars", 6)        # no room to grow its top row: laid out again
    assert six.how == "rows of two, laid out again" and len(six.copies) == 1


LAYOUT_STARS = [   # LAYOUT_SUPPORT.md's star rules, one card each: (card, stars, how, notes)
    ("Auxiliary/Minions/Lorian.psd", 6, "its rows carried on", 0),             # 2 over 3: the top row grows
    ("Auxiliary/Minions/God_Tamer.psd", 6, "rows of two, laid out again", 0),  # a dice five: its six
    ("Auxiliary/Minions/Cat.psd", 2, "1 hidden", 0),                           # a group drawing two beside a group of one
    ("Auxiliary/Items/Nasty_Patty.psd", 4, "rows of two", 0),                  # no Stars group: Patrick Stars in a group
    ("Auxiliary/Minions/Paint_Warrior.psd", 3, "rows of two", 0),              # two Stars groups, one star each
]


@pytest.mark.parametrize("rel, value, how, notes", LAYOUT_STARS)
def test_layout_star_rules(clone, parser, tmp_path, rel, value, how, notes):
    plan = _plan(parser, _clone_card(clone, rel, tmp_path)[0], rel, "stars", value)
    assert plan.how == how and len(plan.notes) == notes


STAR_COUNTS = [   # the star counter (psd_parser.star_sets) on real cards: (card, stars, N-1 and N+1 plan or refusal)
    ("Creatures/FTL/2 Stars/Zoltan.psd", 2, None),                         # two stars overlapping by half
    ("Creatures/Kirby/5 Stars/Nightmare.psd", 5, None),                    # a dice face: the centre's core on a corner's
    ("Creatures/Other/5 Stars/Kyle.psd", 5, None),                         # a canvas-wide Color Fill clipped to each star
    ("Creatures/Fnaf/3 Stars/Toy_Chica.psd", 3, None),                     # a LINE below the middle in its stars group
    ("Creatures/Isaac/4 Stars/Tainted_Bethany.psd", 4, None),              # glows spanning two rows join their stars
    ("Creatures/Other/2 Stars/Auto_Croissant.psd", 2, None),               # the cat's art in the Stars group
    ("Creatures/Other/3 Stars/Grimora.psd", 3, None),                      # one layer, three stars: split (R4)
    ("Auxiliary/Minions/Living_Bread.psd", 2, None),                       # each star drawn twice (R3)
    ("Creatures/Hollow Knight/4 Stars/Nosk.psd", 4, None),                 # outside the group (R2; MMC's 5th: refused)
    ("Creatures/Isaac/3 Stars/Tainted_Lazarus.psd", 3, None),              # Dead Laz upside down: both sets
]


def test_star_counter_on_real_cards(clone, parser, tmp_path):
    """The parser and the bake count one way: N on each card; plan_stars at N-1 and N+1 plans (one layer drawing
    several split, stacked copies one star, stars outside the group laid out with it, a second creature's turned)."""
    for rel, stars, refused in STAR_COUNTS:
        path = _clone_card(clone, rel, tmp_path)[0]
        psd = PSDImage.open(path)
        parsed = pe.parse_card(parser, path, rel, psd)
        assert parser._count_stars(psd) == stars == pe.PSDParser.stars_drawn(psd, parser.all_types, parser.star_names()), rel
        for value in (stars - 1, stars + 1):
            if refused is None:
                assert pe.plan_stars(psd, parsed, value, parser).how, (rel, value)
            else:
                with pytest.raises(pe.Refused, match=refused):
                    pe.plan_stars(psd, parsed, value, parser)
    staff = "N.M.E/Staff_of_Purity.psd"          # a column of 5 would cross the middle, where no count reads a star
    assert _plan(parser, _clone_card(clone, staff, tmp_path)[0], staff, "stars", 5).how == "its rows carried on"


def test_linked_star_icons_outside_the_group(clone, parser, tmp_path, monkeypatch):
    """Hero Cap's two 'Mother' outside its Stars group link Starstorm.png: 3 stars, not 1 (an edit to 1 or 2 hides
    them); one named after a type icon is that type's (Thunderfury's 'Equip' links a star icon's file)."""
    monkeypatch.setattr("commands.psd_parser.linked_name",  # the pin's are embedded: linked as on TC main
                        lambda layer: layer.smart_object.filename if layer.kind == "smartobject" else "")
    psd, parsed = _open(parser, clone, "Auxiliary/Items/Hero_Cap.psd", tmp_path)
    assert parsed["card"]["stars"] == 3
    assert [len(pe.plan_stars(psd, parsed, n, parser).hide) for n in (1, 2, 3)] == [2, 1, 0]
    next(one for one in psd.descendants() if one.name == "Mother" and one.parent.name == "images").name = "Equip"
    assert pe.PSDParser.stars_drawn(psd, parser.all_types, parser.star_names()) == 2


@pytest.mark.header_stars
def test_star_layout_fixes_on_real_cards(clone, parser, tmp_path):
    """A dice 5 at 4 loses its middle (Nightmare, Kyle's 2 over 3), and Nightmare's 4 at 5 shows it again, no copy; a
    moved star under a shadow is copied on top instead (Flower of Decay); with no room on the banner the stars sit on,
    every star shrinks until the new one fits there (Thunder Thighs; owner 11-10, option B); the website's header lays
    out the stars outside the group as the bake does (Massive Moss Charger), whose fifth steps down clear of the moss
    (owner 11-08); Tyler's six, laid out again, fit at the top (its bows are clipped onto the stars), and step down
    together once the bows show past them."""
    import commands.psd_details as pd
    for rel, gone in (("Creatures/Kirby/5 Stars/Nightmare.psd", "Warpstar copy 4"), ("Creatures/Other/5 Stars/Kyle.psd", "middle")):
        psd, parsed = _open(parser, clone, rel, tmp_path)
        plan = pe.plan_stars(psd, parsed, 4, parser)
        assert [layer.name for layer in plan.hide] == [gone] and not plan.moves, rel
        if gone == "Warpstar copy 4":                       # the bake's 4, back to 5
            plan.hide[0].visible = False
            rel = rel.replace("5 Stars", "4 Stars")
            five = pe.plan_stars(psd, pe.parse_card(parser, rel, rel, psd), 5, parser)
            assert five.show == plan.hide and not five.copies and not five.moves
    rel = "Items/Infliction/3 Stars/Flower_Of_Decay.psd"
    plan = pe.plan_stars(*_open(parser, clone, rel, tmp_path), 4, parser)
    assert plan.how == "rows of two" and [layer.name for layer in plan.hide] == ["star"] and not plan.moves
    assert len(plan.copies) == 2
    rel = "Items/Heal/2 Stars/Thunder_Thighs.psd"            # no room on its banner full size (Remote Detonator's: below)
    thighs = pe.plan_stars(*_open(parser, clone, rel, tmp_path), 3, parser)
    assert thighs.how == "a row on its banner, every star at 95%" and len(thighs.copies) == 1
    assert [s for _, s, _, _ in thighs.scaled] == [0.95, 0.95] and "stars: every star shrunk to 95% to fit 'Layer 13'" in \
        thighs.notes and not any("placed off" in note for note in thighs.notes)
    rel = "Auxiliary/Minions/Massive_Moss_Charger.psd"
    psd = PSDImage.open(_clone_card(clone, rel, tmp_path)[0])
    header = pd._star_header(psd, rel, tuple(parser.all_types), parser)
    assert parser._count_stars(psd) == 4 and len(header["units"]) == 4 and len(header["at"]["5"]) == 5   # the two
    #   outside are stars of the column
    assert "5" not in header["refused"] and header["at"]["5"][4][1] == 1054      # 539 px under its spot, past the moss
    psd, parsed = _open(parser, clone, "Creatures/Other/5 Stars/Tyler.psd", tmp_path)
    assert pe.plan_stars(psd, parsed, 6, parser).notes == []
    for bow in (layer for layer in psd.descendants() if layer.name == "Bow"):
        bow.clipping = False                                # unclipped, the bows run off the top: all go down
    assert pe.plan_stars(psd, parsed, 6, parser).notes == ["stars: the stars placed 20 px lower to fit: check it"]


def test_star_beside_an_empty_stars_group_and_an_aux_items_icon(clone, parser, tmp_path):
    """Double Pain's star icon loose beside an empty Stars group (TC 11-09): the bake copies it as the parser counts
    it. Poorly Drawn Cabbage's Attack icon is its item type (72b4876): taken off, the reparse expects none; the types
    asked for still name the item type expected."""
    rel = "N.M.E/Double_Pain.psd"
    psd, _ = _open(parser, clone, rel, tmp_path)
    group = next(layer for layer in psd if layer.name == "Stars")
    group[0].move_to(psd, index=list(psd).index(group) + 1)
    parsed = pe.parse_card(parser, rel, rel, psd)
    assert parsed["card"]["stars"] == 1 and len(pe.plan_stars(psd, parsed, 2, parser).copies) == 1
    rel = "Auxiliary/Items/Poorly_Drawn_Cabbage.psd"
    psd, parsed = _open(parser, clone, rel, tmp_path)
    assert parsed["card"]["subtype"] == "attack"
    next(layer for layer in psd.descendants() if layer.name == "Attack").visible = False
    path = str(tmp_path / "untyped.psd")
    psd.save(path)
    assert not pe.gate_reparse(parser, parsed, path, rel, {"types": []}, PSDImage.open(path), [], [])["card"].get("subtype")
    with pytest.raises(pe.Refused, match="subtype"):
        pe.gate_reparse(parser, parsed, path, rel, {"types": ["Food"]}, PSDImage.open(path), [], [])


def _renamed(parser, clone, rel, tmp_path) -> tuple:
    """A card whose stars are in "Group 1" (Yin Yarn, Leshy) with it named "Stars", as TTSCardMaker has it since."""
    psd, _ = _open(parser, clone, rel, tmp_path)
    for layer in psd.descendants():
        if layer.name == "Group 1":          # none once the pin is past the rename
            layer.name = "Stars"
    return psd, pe.parse_card(parser, str(tmp_path / "old" / Path(rel).name), rel, psd)


def _centres(plan) -> list:
    return [(round(x), round(y)) for x, y in plan.centres]


def test_star_cases_of_10_26(clone, parser, tmp_path):
    """Leshy's half-opaque shadows are no stars (5, not 3); its 4 hides the bottom-left drop (the middle one would bare
    its neighbour's shadow) and its 1 keeps it (the top-right's shadow would show). Yin Yarn's yarn clipped onto its
    group follows its 6 (owner 11-09: no note). A die's five keeps its faces (Yin Yarn, Nightmare: 1 the middle, 2 and
    3 a diagonal). Bolts and Screws' gear is no banner: a column; nor Spiky Ball Trap's brick wall, the card's
    background (it reaches the canvas's top and right): its 5 lays out rows of two, not stepped down. Remote
    Detonator's row is centred and tightened on its banner; Crowned Magolor's V point becomes a pair."""
    leshy = "Creatures/Other/5 Stars/Leshy.psd"
    psd, parsed = _renamed(parser, clone, leshy, tmp_path)
    assert parser._count_stars(psd) == 5
    assert [layer.name for layer in pe.plan_stars(psd, parsed, 4, parser).hide] == ["Layer 9 copy 2"]
    assert _centres(pe.plan_stars(psd, parsed, 1, parser)) == [(912, 209)]
    yarn = "Creatures/Kirby/5 Stars/Yin_Yarn.psd"
    psd, parsed = _renamed(parser, clone, yarn, tmp_path)
    six = pe.plan_stars(psd, parsed, 6, parser)
    assert [t.name for t in six.textures] == ["Layer 6"] and not any("Layer 6" in note for note in six.notes)
    assert _centres(pe.plan_stars(psd, parsed, 2, parser)) == [(1137, 108), (1024, 205)]   # a diagonal
    psd, parsed = _open(parser, clone, "Creatures/Kirby/5 Stars/Nightmare.psd", tmp_path)
    assert _centres(pe.plan_stars(psd, parsed, 1, parser)) == [(1048, 118)]             # the middle
    assert _centres(pe.plan_stars(psd, parsed, 3, parser)) == [(1104, 70), (1048, 118), (992, 174)]
    bolts = pe.plan_stars(*_open(parser, clone, "Items/Heal/1 Stars/Bolts_and_Screws.psd", tmp_path), 2, parser)
    assert bolts.how == "a column" and [(dx, dy) for _, dx, dy, _ in bolts.copies] == [(0, 130)]
    spiky = pe.plan_stars(*_open(parser, clone, "Items/Counter/3 Stars/Spiky_Ball_Trap.psd", tmp_path), 5, parser)
    assert spiky.how == "rows of two, laid out again" and not spiky.notes          # no step down, no banner note
    prize = pe.plan_stars(*_open(parser, clone, "Items/Support/1 Stars/Consolation_Prize.psd", tmp_path), 2, parser)
    assert prize.how == "a row on its banner, every star at 95%"        # a lone star's banner too (option B)
    psd, parsed = _open(parser, clone, "N.M.E/Remote_Detonator.psd", tmp_path)
    row = pe.plan_stars(psd, parsed, 3, parser)
    assert row.how == "a row on its banner" and len(row.copies) == 1
    assert _centres(row) == [(1127, 98), (1063, 98), (999, 98)]         # tightened from its pitch of 74 to fit
    magolor = pe.plan_stars(*_open(parser, clone, "Creatures/Kirby/5 Stars/Crowned_Magolor.psd", tmp_path), 6, parser)
    assert magolor.how == "a V's point as a pair" and [(dx, dy) for _, dx, dy in magolor.moves] == [(55, 12)]
    assert len(magolor.copies) == 1 and _centres(magolor)[4:] == [(252, 326), (142, 326)] and not magolor.notes


def test_stars_shrink_to_fit_their_banner(clone, parser, tmp_path):
    """Option B (owner 11-10): Bubble's lone star on its ribbon, a smart object, at 2: both drawn at 60% (the
    transform too) in a row on the ribbon, baked through every gate, told so, no off-banner note; the website's header
    says so. Shrunk stars sit on the banner as fully as the card's own and a banner row's gap clear of the text
    (Consolation Prize's 3: a row at 65%, not its column at 70% over the paper's end and by PRIZE); none steps down
    (Remote Detonator's 7: no size fits at its spots, so off the banner as before, told; a lone star too: the Prize's 5)."""
    import commands.psd_details as pd
    rel = "N.M.E/Bubble.psd"
    paths = _clone_card(clone, rel, tmp_path)
    parsed = pe.parse_card(parser, paths[0], rel)
    out = tmp_path / "new"
    out.mkdir(exist_ok=True)
    baked = pe.apply_jobs(*paths, rel, {"stars": 2}, parsed, parser, str(out), str(tmp_path / "no-fonts"))
    assert baked.reparse["card"]["stars"] == 2 and baked.icons["stars"] == "a row on its banner, every star at 60%"
    assert "stars: every star shrunk to 60% to fit 'Layer 4'" in baked.fx_notes
    assert not any("placed off" in note for note in baked.fx_notes)
    old, new = PSDImage.open(paths[0]), PSDImage.open(baked.psd_path)
    star = lambda psd: [layer for layer in psd.descendants() if layer.name.startswith("starfish14")]
    (was,), now = star(old), star(new)
    width = lambda layer: pe.corners_of(layer)[2] - pe.corners_of(layer)[0]
    assert len(now) == 2 and all(abs(width(layer) - 0.6 * width(was)) < 1e-6 for layer in now)
    assert all(abs(layer.width - 0.6 * was.width) <= 2 for layer in now)
    header = pd._star_header(old, rel, tuple(parser.all_types), parser)
    assert header["scale"]["2"] == 0.6 and len(header["at"]["2"]) == 2
    psd, parsed = _open(parser, clone, "Items/Support/1 Stars/Consolation_Prize.psd", tmp_path)
    assert pe.plan_stars(psd, parsed, 3, parser).how == "a row on its banner, every star at 65%"
    assert pe.plan_stars(psd, parsed, 5, parser).notes == ["stars: placed off 'Layer 13' under them: check it"]
    bomb = pe.plan_stars(*_open(parser, clone, "N.M.E/Remote_Detonator.psd", tmp_path), 7, parser)
    assert not bomb.scaled and bomb.notes == ["stars: placed off 'Layer 13' under them: check it"]


def test_a_star_group_with_a_mask_does_not_shrink():
    """Option B shrinks a star group's layers, not its own mask or effects: a group with one cannot shrink."""
    psd = PSDImage.new("RGB", (40, 40))
    star = PixelLayer.frompil(Image.new("RGB", (10, 10), (255, 0, 0)), psd, "star", 5, 5)
    psd.append(star)
    group = psd.create_group([star], name="star one")
    assert pe._scalable(group) is None
    group.create_mask(Image.new("L", (10, 10), 255), top=5, left=5)
    assert pe._scalable(group) == "'star one' has a mask or effects"


def test_a_texture_on_the_stars_follows_them(clone, parser, tmp_path):
    """Yin Yarn's 6 (owner 11-09): its yarn 'Layer 6', clipped onto Stars, copied over the moved and the new star where
    it no longer lies, clipped right above it under Color Balance 2; they print as the originals beside them."""
    psd, parsed = _renamed(parser, clone, "Creatures/Kirby/5 Stars/Yin_Yarn.psd", tmp_path)
    plan = pe.plan_stars(psd, parsed, 6, parser, split=True)
    edit = pe.set_icons(psd, plan)
    made = [done[1] for done in plan.done if done[0] == "made"]
    top = list(psd)
    at = next(i for i, layer in enumerate(top) if layer.name == "Layer 6")
    assert top[at + 1:at + 4] == made + [top[at + 3]] and top[at + 3].name == "Color Balance 2"
    assert all(layer.clipping and layer.opacity == top[at].opacity for layer in made)
    assert all(pe.union_box([edit.region, tuple(layer.bbox)]) == edit.region for layer in made)
    shown = pe.render_all(psd).astype(int)
    stars = {layer.name: layer for layer in psd.descendants() if "warpstar" in layer.name}
    for new, old in (("old warpstar copy 4", "old warpstar copy 3"), ("old warpstar copy 5", "old warpstar copy 2")):
        a, b = stars[new], stars[old]
        core = np.asarray(a.topil().convert("RGBA"))[..., 3] == 255
        h, w = core.shape
        diff = np.abs(shown[a.top:a.top + h, a.left:a.left + w] - shown[b.top:b.top + h, b.left:b.left + w]).max(-1)
        assert diff[core].mean() < 1


@pytest.mark.parametrize("rev", ["", "1c6a08c0"])
def test_a_smart_object_paint_on_the_stars_follows_them(clone, parser, tmp_path, rev):
    """Paint Warrior's 4 (owner 11-09): its paint, a smart object clipped onto each Stars group, is drawn on each new
    star as on the original beside it: the group under it opaque, then the paint copied, moved and masked to the star,
    right above the paint. Multiply too (rev: Croissant's 11-11 push)."""
    rel = "Auxiliary/Minions/Paint_Warrior.psd"
    if rev:
        path = tmp_path / "Paint_Warrior.psd"
        path.write_bytes(at_rev(clone, rev, rel))
        psd = PSDImage.open(path)
        parsed = pe.parse_card(parser, str(path), rel, psd)
    else:
        psd, parsed = _open(parser, clone, rel, tmp_path)
    plan = pe.plan_stars(psd, parsed, 4, parser)
    assert plan.how == "rows of two" and len(plan.textures) == 2 and not plan.notes
    assert {(paint.blend_mode, paint.opacity) for paint in plan.textures} == \
        {(BlendMode.MULTIPLY if rev else BlendMode.NORMAL, 212)}
    pe.set_icons(psd, plan)
    pairs = [(a[1], b) for a, b in zip(plan.done, plan.done[1:]) if a[0] == "made" and b[0] == "masked copy"]
    assert len(pairs) == 2
    for base, (_, paint, copy, dx, dy) in pairs:
        chain = list(paint.parent)
        assert chain.index(paint) < chain.index(base) == chain.index(copy) - 1 and copy.has_mask()
        assert base.clipping and copy.clipping and copy.opacity == paint.opacity and (dx, dy) != (0, 0)
    shown = pe.render_all(psd).astype(int)
    for group in [layer for layer in psd if layer.is_group() and layer.name == "Stars"]:
        stars = [layer for layer in group if not layer.clipping]
        old, new = stars[0], stars[1:]
        for star in new:
            core = np.asarray(star.topil().convert("RGBA"))[..., 3] == 255
            h, w = core.shape
            diff = np.abs(shown[star.top:star.top + h, star.left:star.left + w]
                          - shown[old.top:old.top + h, old.left:old.left + w]).max(-1)
            assert diff[core].mean() < 1


def _open(parser, clone, rel, tmp_path) -> tuple:
    path = _clone_card(clone, rel, tmp_path)[0]
    psd = PSDImage.open(path)
    return psd, pe.parse_card(parser, path, rel, psd)


def test_star_pieces_split_and_read_masks():
    """One layer drawing two stars is two pieces; a mask hiding one leaves one, and the core box is the shown star's."""
    psd = PSDImage.new("RGB", (1200, 1800))
    two = Image.new("RGBA", (230, 100), (0, 0, 0, 0))
    two.paste(_star(), (0, 0)), two.paste(_star(), (130, 0))
    layer = PixelLayer.fromarray(np.asarray(two), psd, name="Stars art", top=20, left=900)
    psd.append(layer)
    pieces = sorted(pe.star_pieces(layer))
    assert len(pieces) == 2 and pieces[0][2] < pieces[1][0]
    mask = Image.new("L", (230, 100), 0)
    mask.paste(255, (0, 0, 115, 100))
    layer.create_mask(mask)
    assert len(pe.star_pieces(layer)) == 1 and pe.PSDParser._core_box(layer)[2] <= 1015


def test_type_icons_in_stars_are_no_stars(clone, parser, tmp_path):
    """Toy Freddy's stars group holds its Machine icon beside 3 stars: a move redraws them (a fourth copied); Pike Beam's
    Offensive_Minion icon in Stars reads 2 stars, not 3, and taking it off moves Machine into its spot (it blocked
    that as a star), the stars unchanged; Dark Matter's two icons in Stars likewise."""
    freddy = "Creatures/Fnaf/3 Stars/Toy_Freddy.psd"
    path = _clone_card(clone, freddy, tmp_path)[0]
    plan = pe.plan_stars(PSDImage.open(path), pe.parse_card(parser, path, freddy), 4, parser)
    assert len(plan.copies) == 1 and not plan.hide
    pike = "Auxiliary/Minions/Pike_Beam.psd"
    paths = _clone_card(clone, pike, tmp_path)
    assert pe.parse_card(parser, paths[0], pike)["card"]["stars"] == 2
    _, baked = _bake(parser, paths, {"types": ["machine"]}, tmp_path, pike)
    assert baked.reparse["card"]["types"] == ["machine"] and baked.reparse["card"]["stars"] == 2
    dark = "Creatures/Kirby/3 Stars/Dark_matter.psd"           # its PNG is Dark_Matter.png: the PSD alone
    plan = _plan(parser, str(clone / dark), dark, "types", ["darkmatter"])
    assert [layer.name for layer, _, _ in plan.moves] == ["darkmatter"] and [layer.name for layer in plan.hide] == ["electric"]


def test_copied_smart_stars_bake_alike(clone, parser, tmp_path):
    """Mini Doomer's Warpstars are smart objects: two bakes of a third copy one with the same placed ID (bake_pictures
    compares each picture's layers), one the card doesn't hold yet."""
    rel = "Auxiliary/Minions/Mini_Doomer.psd"
    path = _clone_card(clone, rel, tmp_path)[0]
    records = []
    for k in range(2):
        psd = PSDImage.open(path)
        plan = pe.plan_stars(psd, pe.parse_card(parser, path, rel), 3, parser)
        pe.set_icons(psd, plan)
        psd.save(str(tmp_path / f"{k}.psd"))
        records.append(pe.layer_records(str(tmp_path / f"{k}.psd")))
        ids = [str(data[b"placed"].value) for layer in psd.descendants() for data in pe._placed(layer)[:1]]
        assert len(plan.copies) == 1 and len(ids) == len(set(ids))
    assert records[0] == records[1]


def test_a_first_type_icon_on_the_title_bakes(clone, parser, tmp_path):
    """John Ward has no type icon; Creature_Template's spot touches its Name: the icon is made there."""
    rel = "Creatures/Other/3 Stars/John_Ward.psd"
    path = _clone_card(clone, rel, tmp_path)[0]
    template = clone / "MDW/Templates/Creature_Template.psd"
    psd = PSDImage.open(path)
    spot = pe.template_icon(PSDImage.open(str(template)), psd, parser, "Creature_Template")
    plan = pe.plan_types(psd, pe.parse_card(parser, path, rel), ["fire"], parser, spot)
    edit = pe.set_icons(psd, plan, _types_dir(tmp_path))
    assert plan.first == "Creature_Template" and [done[0] for done in plan.done].count("made") == 1 and not edit.notes


def test_a_redrawn_icon_keeps_its_spots(clone, parser, tmp_path, monkeypatch):
    """Owner 11-07: the pass redraws Mari's Light from a Types file with a fainter edge (its ink core smaller): with
    its spot record entry a new icon goes where it went before; a bake adding a type leaves the entry valid."""
    import commands.psd_links as pl
    from io import BytesIO
    rel = "Creatures/Omori/4 Stars/Mari.psd"
    before, parsed = _open(parser, clone, rel, tmp_path)
    light = next(layer for layer in before.descendants() if layer.name == "Light")
    rgba = pl.decode(light.smart_object.data, "png").copy()
    x0, y0, x1, y1 = pl.ink_box(rgba)
    ring = np.ones(rgba.shape[:2], bool)
    ring[y0 + (y1 - y0) // 6:y1 - (y1 - y0) // 6, x0 + (x1 - x0) // 6:x1 - (x1 - x0) // 6] = False
    rgba[..., 3] = np.where(ring, np.minimum(rgba[..., 3], 100), rgba[..., 3])
    out = BytesIO()
    Image.fromarray(rgba).save(out, "PNG")
    files = {"Types/light.png": out.getvalue()}
    rows = pl.assign([(rel, pl.items(before, pl.TypesIndex(files).vocab()))], pl.TypesIndex(files), {})["psds"][rel]
    after = PSDImage.open(_clone_card(clone, rel, tmp_path)[0])
    assert pl.link_card(after, rel, rows, files.get, set(files), pl.ppis_of(files.get)).redrawn == ["Light"]
    saved = BytesIO()
    after.save(saved)
    after = PSDImage.open(BytesIO(saved.getvalue()))
    spot = lambda card: pe.plan_types(card, parsed, ["light", "fire"], parser).icons[0][1]     # noqa: E731
    entries = pe.spot_entries(before, after, parser, rel, "Mari")
    assert list(entries) == [str(light.layer_id)] and spot(after) != spot(before)              # the ink moved
    monkeypatch.setattr(pe, "spot_record", lambda: {rel: entries})
    assert spot(after) == spot(before)
    pe.set_icons(after, pe.plan_types(after, parsed, ["light", "fire"], parser), _types_dir(tmp_path), rel)
    light = next(layer for layer in after.descendants() if layer.name == "Light")
    assert {k: v for k, v in entries[str(light.layer_id)].items() if k != "core"} == pe.spot_key(light, rel)


def test_real_type_rows(clone, parser, tmp_path, monkeypatch):
    morpho = _plan(parser, _clone_card(clone, MORPHO, tmp_path)[0], MORPHO, "types", ["undead"])
    assert [layer.name for layer in morpho.hide] == ["Fire"] and [layer.name for layer, _, _ in morpho.moves] == ["Undead", "Gradient Map 2"]
    assert [layer.name for layer in _plan(parser, _clone_card(clone, MAGNUM, tmp_path)[0], MAGNUM, "types", ["active"]).hide] == ["field"]
    freezer, boxes, dirty = _clone_card(clone, FREEZER, tmp_path), [], pe.dirty_box
    monkeypatch.setattr(pe, "dirty_box", lambda old, new, lines=None: boxes.append((dirty(old, new, lines), old.width * old.height))
                        or boxes[-1][0])
    _, baked = _bake(parser, freezer, {"types": ["field", "ice"]}, tmp_path, FREEZER, str(clone / "Types"))
    assert sorted(baked.reparse["card"]["types"]) == ["field", "ice"]
    (box, canvas), = boxes          # a lone types edit with its new Types/ link: its box rendered, not the card twice
    assert (box[2] - box[0]) * (box[3] - box[1]) < canvas / 10
    nasus = _clone_card(clone, NASUS, tmp_path)     # its wide Undead takes Fire's spot: the new Water closes up beside it
    _, baked = _bake(parser, nasus, {"types": ["undead", "water"]}, tmp_path, NASUS, str(clone / "Types"))
    assert sorted(baked.reparse["card"]["types"]) == ["undead", "water"] and not [n for e in baked.edits for n in e.notes]
    abigail = _plan(parser, _clone_card(clone, ABIGAIL, tmp_path)[0], ABIGAIL, "types", ["undead", "defensive_minion", "fire"])
    (stem, box, reference), = abigail.icons
    shield = next(layer for layer in PSDImage.open(_clone_card(clone, ABIGAIL, tmp_path)[0]).descendants()
                  if layer.name == "Defensive_Minion")
    core = pe._core(shield)
    assert stem == "fire" and box[0] == core[0] and box[1] > core[3]       # under the row's first icon, not by the title


@pytest.mark.parametrize("rel, value", [("Auxiliary/Minions/Sigma.psd", 4),
                                        ("Creatures/World Of Warcraft/4 Stars/Warcraftian_Druid.psd", 5)])
def test_a_clipped_adjustment_stays_in_its_icons_box(clone, parser, tmp_path, rel, value):
    """A stars edit's dirty box stays the stars' though they carry a clipped adjustment (Sigma's Black & White;
    Warcraftian Druid's in pass-through groups) the fork counts as the whole canvas; PSD_DIRTY_VERIFY renders whole."""
    path = _clone_card(clone, rel, tmp_path)[0]
    old, raw = PSDImage.open(path), Path(path).read_bytes()
    new = pe.edit_copy(old, raw)
    edit = pe.set_icons(new, pe.plan_stars(new, pe.parse_card(parser, path, rel, old), value, parser, split=True), None, rel)
    box = pe.dirty_box(old, new)
    assert (box[2] - box[0]) * (box[3] - box[1]) < old.width * old.height / 10 and environ["PSD_DIRTY_VERIFY"] == "1"
    pe.gate_dirty(old, new, [edit], icon=True)


def test_a_clip_layer_falling_to_another_base(tmp_path):
    """B2 removed: C (clipped, the whole canvas) falls onto B1. The box holds both bases, so the gate sees B1's change."""
    from psd_tools.constants import Tag
    psd = PSDImage.new("RGB", (600, 400), color=(120, 90, 60))
    for n, (name, colour, (w, h), (left, top)) in enumerate((("B1", 200, (60, 60), (20, 20)),
                                                            ("B2", 50, (60, 60), (500, 300)),
                                                            ("C", 250, (600, 400), (0, 0))), 1):
        psd.append(PixelLayer.fromarray(np.full((h, w, 3), colour, np.uint8), psd, name=name, top=top, left=left))
        psd[-1]._record.tagged_blocks.set_data(Tag.LAYER_ID, n)
    psd[-1].clipping = True
    psd.save(str(tmp_path / "clip.psd"))
    old = PSDImage.open(str(tmp_path / "clip.psd"))
    new = pe.edit_copy(old, (tmp_path / "clip.psd").read_bytes())
    new.remove(new[1])
    assert pe.dirty_box(old, new) == (20, 20, 560, 360)
    with pytest.raises(pe.Refused, match="outside the edited boxes"):
        pe.gate_dirty(old, new, [pe.Edit("stars", 1, 2, [], [], (500, 300, 560, 360))])


@pytest.mark.parametrize("rel", [REL, "N.M.E/Fixture.psd"])
def test_an_auxiliary_items_type_follows_a_type_edit(parser, tmp_path, rel):
    """Refused after the bake until 11-09 (reparse: subtype): swapping the item-type icon bakes and the item type
    follows it; dropping it leaves none. N.M.E. items alike."""
    types_dir = _types_dir(tmp_path)
    _icon((200, 200, 40), (200, 160)).save(Path(types_dir, "active.png"))
    paths = _fixture(tmp_path, types=(("Fragile Equip", (30, 30)), ("Fire", (30, 200))))
    assert pe.parse_card(parser, paths[0], rel)["card"]["subtype"] == "equip"
    for value, subtype in ((["active", "fire"], "active"), (["fire"], None)):
        _, baked = _bake(parser, paths, {"types": value}, tmp_path, rel, types_dir=types_dir)
        assert baked.reparse["card"].get("subtype") == subtype and sorted(baked.reparse["card"]["types"]) == value



def test_icons_and_stars_go_by_ink(clone, parser, tmp_path):
    """Refused until 11-07: fills (Cloud Soiree, Kyle), a row of overlapping icons (Kyle), text in the picture (Return To
    Sender), a column (Masked Dedede), a lone star's backdrop (Bubble)."""
    types = str(clone / "Types")
    for rel in ("Field/1 Stars/Cloud_Soiree.psd", "Creatures/Other/5 Stars/Kyle.psd",
                "Items/Counter/4 Stars/Return_To_Sender.psd", "Creatures/Kirby/5 Stars/Masked_Dedede.psd"):
        psd, parsed = _open(parser, clone, rel, tmp_path)
        pe.set_icons(psd, pe.plan_types(psd, parsed, parsed["card"]["types"] + ["fire"], parser, types_dir=types), types)
    psd, parsed = _open(parser, clone, "N.M.E/Bubble.psd", tmp_path)
    pe.plan_stars(psd, parsed, 2, parser)


def test_lane3_star_layouts(clone, parser, tmp_path):
    """Grimora's one layer drawing three is split into masked copies and its centred row stays centred (a bake: the
    split's records pass gate_bytes); Tainted Lazarus's dead form takes the new count too, turned half round;
    Polevaulter Zombie's skewed 2 over 1 goes to rows of two again (owner 2026-10-26)."""
    rel = "Creatures/Other/3 Stars/Grimora.psd"
    paths = _clone_card(clone, rel, tmp_path)
    parsed = pe.parse_card(parser, paths[0], rel)
    out = tmp_path / "new"
    out.mkdir(exist_ok=True)
    baked = pe.apply_jobs(*paths, "Creatures/Other/2 Stars/Grimora.psd", {"stars": 2}, parsed, parser, str(out),
                          str(tmp_path / "no-fonts"))
    assert baked.reparse["card"]["stars"] == 2 and baked.icons["stars"] == "a centred row"
    saved = PSDImage.open(baked.psd_path)
    shown = sorted(pe.PSDParser._core_box(layer) for layer in saved.descendants()
                   if layer.name.startswith("Layer 4") and layer.is_visible())
    assert len(shown) == 2 and all(layer.has_mask() for layer in saved.descendants() if layer.name.startswith("Layer 4"))
    assert abs((shown[0][0] + shown[1][2]) / 2 - saved.width / 2) <= 2
    rel = "Creatures/Isaac/3 Stars/Tainted_Lazarus.psd"
    psd, parsed = _open(parser, clone, rel, tmp_path)
    plan = pe.plan_stars(psd, parsed, 4, parser)
    assert plan.how == "rows of two; below, turned: rows of two" and len(plan.copies) == 2
    rel = "Auxiliary/Minions/Polevaulter_Zombie.psd"
    assert pe._skewed_pairs([(980, 68), (1094, 57), (1051, 151), (937, 151)], 99, 13)
    plan = pe.plan_stars(*_open(parser, clone, rel, tmp_path), 4, parser)    # its stars carry smart filters: S1
    assert plan.how == "rows of two, laid out again"


def test_smart_filtered_stars_move_as_photoshop_does(clone, parser, tmp_path):
    """Magnet-shroom's star carries smart filters: its copy gets its own FEid item (the source's planes, its rectangle
    moved with the copy, named after the copy's placed ID, in file order) and is marked not valid at its new place, as
    Photoshop writes one; gate_filters refuses an FEid change no edit declares. Back to one star, the copy and its
    item go (D14)."""
    rel = "N.M.E/Magnet-shroom.psd"
    paths = _clone_card(clone, rel, tmp_path)
    parsed, baked = _bake(parser, paths, {"stars": 2}, tmp_path, rel)
    assert baked.reparse["card"]["stars"] == 2
    old, new = PSDImage.open(paths[0]), PSDImage.open(baked.psd_path)
    filtered = [layer for layer in new.descendants() if layer.kind == "smartobject" and layer.smart_object.filters]
    assert [str(item.uuid) for item in pe._filter_block(new)] == [layer.smart_object.placed_id for layer in filtered]
    copy = next(layer for layer in filtered if layer.name == "Layer 1 copy")
    source = next(layer for layer in old.descendants() if layer.name == "Layer 1 copy 3")
    item, was = copy.smart_object.filter_item, source.smart_object.filter_item
    assert item.rectangle == pe._moved_feid(was.rectangle, 0, copy.top - source.top) and item.channels == was.channels
    assert not copy.smart_object.filters[b"validAtPosition"].value
    with pytest.raises(pe.Refused, match="no smart-filtered layer moved or copied"):
        pe.gate_filters(old, new, [pe.Edit("stars", 1, 2, [], [], None)])
    (tmp_path / "back").mkdir()                 # D14: back to 1, the copy goes with its FEid item
    _, back = _bake(parser, (baked.psd_path, baked.png_path), {"stars": 1}, tmp_path / "back", rel)
    assert back.icons == {"stars": "the card maker's own layout"}
    assert [pe._item_bytes(item) for item in pe._filter_block(PSDImage.open(back.psd_path))] == \
        [pe._item_bytes(item) for item in pe._filter_block(old)]


def test_blurred_linked_stars_move_and_copy(clone, parser, tmp_path):
    """Gust of Wind's linked stars carry a Motion Blur and no FEid item (Croissant's 11-11 push): 2 -> 3 copies one,
    marked not valid at its new place (Photoshop's export of such a bake matches it, 11-18); another filter stays put."""
    rel = "Items/Support/2 Stars/Gust_of_Wind.psd"
    (tmp_path / "old").mkdir()
    paths = [tmp_path / "old" / f"Gust_of_Wind.{ext}" for ext in ("psd", "png")]
    for path in paths:
        path.write_bytes(at_rev(clone, "aa8a491f", rel[:-3] + path.suffix[1:]))
    parsed = pe.parse_card(parser, str(paths[0]), rel)
    (tmp_path / "new").mkdir()
    baked = pe.apply_jobs(*map(str, paths), rel.replace("2 Stars", "3 Stars"), {"stars": 3}, parsed, parser,
                          str(tmp_path / "new"), str(tmp_path / "no-fonts"))
    assert baked.reparse["card"]["stars"] == 3
    stars = [layer for layer in PSDImage.open(baked.psd_path).descendants() if layer.parent.name == "Stars"]
    assert sorted(layer.smart_object.filters[b"validAtPosition"].value for layer in stars) == [False, True, True]
    star = stars[0]
    star.smart_object.filters[b"filterFXList"][0][b"Fltr"].classID = b"PrsW"
    assert pe._shiftable(star) == "'star' has smart filters"


def _touching(plan) -> list:
    """The row's icons whose inks touch once the plan's moves are in (a moved or shown one of each pair)."""
    shifts = {id(layer): (dx, dy) for layer, dx, dy in plan.moves}
    inks = []
    for layer in plan.row:
        box, alpha = pe._ink(layer)
        inks.append((layer.name, (pe._moved_box(box, *shifts.get(id(layer), (0, 0))), alpha), id(layer) in shifts))
    return [(a, b) for k, (a, ink_a, moved_a) in enumerate(inks) for b, ink_b, moved_b in inks[k + 1:]
            if (moved_a or moved_b) and pe._inks_touch(ink_a, ink_b)]


def test_type_rows_carried_on_and_pulled_back(clone, parser, tmp_path):
    """Masher's 2 over 1 takes a fourth icon as a grid (owner 10-26): 'dark' under the shell, the new one under the
    gears; without Types/ to check the made icon, or where the grid touches (Mosling's Wind, Electric Dart's new icon),
    beside the third at the top row's pitch (S2). Removing Sword's first icon pulls the next back onto the card; a
    made icon over a pulled-back one steps down clear of it (Nasus, owner 11-08)."""
    types = str(clone / "Types")
    masher = "Auxiliary/Minions/Masher.psd"
    value = ["machine", "dark", "defensive_minion", "fire"]
    psd, parsed = _open(parser, clone, masher, tmp_path)
    plan = pe.plan_types(psd, parsed, value, parser, types_dir=types)
    gears = pe._core(next(layer for layer in psd.descendants() if layer.name == "machine"))
    (stem, box, _), = plan.icons
    assert [(layer.name, dx, dy) for layer, dx, dy in plan.moves] == [("dark", -33, 0)] and stem == "fire"
    assert abs((box[0] + box[2]) - (gears[0] + gears[2])) <= 2 and box[1] > gears[3] and not _touching(plan)
    pe.set_icons(psd, plan, types)
    (stem, box, _), = _plan(parser, _clone_card(clone, masher, tmp_path)[0], masher, "types", value).icons
    assert box[0] > 160 and box[1] > 160                                     # beside 'dark', under the top row
    for rel, value in (("Auxiliary/Minions/Mosling.psd", ["electric", "wind", "offensive_minion", "fire"]),
                       ("N.M.E/Electric_Dart.psd", ["nme", "attack", "food", "fire"])):
        psd, parsed = _open(parser, clone, rel, tmp_path)
        plan = pe.plan_types(psd, parsed, value, parser, types_dir=types)
        assert not plan.moves and plan.icons[0][1] == pe.plan_types(psd, parsed, value, parser).icons[0][1], rel
    sword = "Auxiliary/Minions/Sword.psd"
    plan = _plan(parser, _clone_card(clone, sword, tmp_path)[0], sword, "types", ["undead"])
    (layer, dx, dy), = plan.moves
    assert layer.name == "Undead" and layer.left + dx == 0 and plan.hide and plan.pulled == [layer]
    nasus = "Creatures/Other/4 Stars/Nasus.psd"
    psd, parsed = _open(parser, clone, nasus, tmp_path)
    plan = pe.plan_types(psd, parsed, ["undead", "water"], parser)
    assert pe.set_icons(psd, plan, types).notes == ["types: the 'water' icon placed 100 px lower to fit: check it"]


def test_a_closed_row_makes_room(clone, parser, tmp_path):
    """Owner 10-26: after a removal the last icon still fills the hole, and the icons after it slide just clear: Nasus
    without Fire is skull, Light; without Light the skull slides up to Fire; Masher without the shell is 'dark', then
    the gears. No icon inks over another."""
    nasus = "Creatures/Other/4 Stars/Nasus.psd"
    path = _clone_card(clone, nasus, tmp_path)[0]
    plan = _plan(parser, path, nasus, "types", ["undead", "light"])
    moved = {layer.name: (dx, dy) for layer, dx, dy in plan.moves}
    assert moved["Undead"][0] < -200 and moved["Light"][0] > 0 and not _touching(plan)
    assert [layer.name for layer in plan.pulled] == ["Undead"]
    plan = _plan(parser, path, nasus, "types", ["fire", "undead"])
    assert [layer.name for layer in plan.hide] == ["Light"] and not _touching(plan)
    assert -144 < plan.moves[0][1] < 0                                       # not centred on Light's spot (over Fire)
    masher = "Auxiliary/Minions/Masher.psd"
    plan = _plan(parser, _clone_card(clone, masher, tmp_path)[0], masher, "types", ["machine", "dark"])
    assert [(layer.name, dx, dy) for layer, dx, dy in plan.moves] == [("dark", -33, -166), ("machine", 51, 0)]
    assert not _touching(plan)


def test_a_blocked_new_icon_steps_down(parser, tmp_path):
    """Owner 11-08: a new star or type icon whose spot is blocked steps down a tenth of its height at a time until it
    fits, its centre above the card's middle and its core above the Ability text (_drops; MMC's and Nasus's
    above). Fire and Water ink over each other; Ice made in Fire's spot would cover Water: it goes under it."""
    assert list(pe._drops(SimpleNamespace(height=2400, descendants=lambda: []), (0, 1000, 100, 1100))) == \
        list(range(10, 151, 10))
    paths = _fixture(tmp_path, types=(("Fire", (30, 30)), ("Water", (100, 30))))
    psd, parsed = PSDImage.open(paths[0]), pe.parse_card(parser, paths[0], REL)
    plan = pe.plan_types(psd, parsed, ["ice", "water"], parser)
    assert [layer.name for layer in plan.hide] == ["Fire"] and not plan.moves
    edit = pe.set_icons(psd, plan, _types_dir(tmp_path))
    assert edit.notes == ["types: the 'ice' icon placed 72 px lower to fit: check it"]


def test_a_closed_row_slides_only_to_make_room(parser, tmp_path):
    """Wide Ice fills Fire's hole over Water, and a star stops Water sliding clear: refused at plan time. Narrow Ice
    clear of Water, which grazed a star already: Water stays."""
    covered = _fixture(tmp_path, stars=((262, 40), (1080, 20)), name="Covered",
                       types=(("fire", (30, 30), (110, 140)), ("water", (140, 30)), ("ice", (500, 30), (200, 140))))[0]
    with pytest.raises(pe.Refused, match=r"'ice' at \(-11, 34, 182, 167\) would cover 'water'"):
        _plan(parser, covered, REL, "types", ["water", "ice"])
    grazed = _fixture(tmp_path, stars=((342, 62), (1080, 20)), name="Grazed",
                      types=(("fire", (30, 30), (200, 140)), ("water", (232, 30)), ("ice", (600, 30), (100, 140))))[0]
    layers = {layer.name: layer for layer in reversed(list(PSDImage.open(grazed).descendants()))}
    assert pe._inks_touch(pe._ink(layers["water"]), pe._ink(layers["Star"]))         # the graze it had
    plan = _plan(parser, grazed, REL, "types", ["water", "ice"])
    assert [(layer.name, dx, dy) for layer, dx, dy in plan.moves] == [("ice", -520, 0)] and not _touching(plan)


def test_a_bakes_own_hidden_icon_comes_back(parser, tmp_path):
    """A made icon, fitted by its ink and smaller than its spot, hidden when its type went, is shown again when the type
    comes back, its row in a Types group or in the Stars group (Mangle's)."""
    types_dir = _types_dir(tmp_path)
    for row in ("Types", "Stars"):
        paths = _fixture(tmp_path, types=(("Fire", (30, 30), (120, 200)),), name=row, row=row)
        _, baked = _bake(parser, paths, {"types": ["fire", "water"]}, tmp_path, types_dir=types_dir)
        again = tmp_path / f"again {row}"
        again.mkdir()
        paths = copy(baked.psd_path, again / f"{row}.psd"), copy(baked.png_path, again / f"{row}.png")
        _, baked = _bake(parser, paths, {"types": ["fire"]}, tmp_path, types_dir=types_dir)
        plan = _plan(parser, baked.psd_path, REL, "types", ["fire", "water"])
        assert [layer.name for layer in plan.show] == ["water"] and not plan.icons, row


def test_a_bakes_own_hidden_star_comes_back(parser, tmp_path):
    """A hidden star on a shown one that moves aside (an earlier bake's copy, hidden as 4 went to 3) is shown there, not
    copied again."""
    paths = _fixture(tmp_path, stars=((1080, 20), (970, 20), (1025, 125)), hidden=((970, 125),))
    plan = _plan(parser, paths[0], REL, "stars", 4)
    assert [tuple(layer.bbox) for layer in plan.show] == [(970, 125, 1070, 225)] and not plan.copies
    assert [(tuple(layer.bbox), dx, dy) for layer, dx, dy in plan.moves] == [((1025, 125, 1125, 225), 55, 0)]


XMP = (b'<x:xmpmeta xmlns:x="adobe:ns:meta/">\n   <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">\n'
       b'      <rdf:Description rdf:about="" xmlns:xmpMM="http://ns.adobe.com/xap/1.0/mm/" xmpMM:InstanceID="xmp.iid:a"/>\n'
       b'   </rdf:RDF>\n</x:xmpmeta>\n')


def _xmp_card(paths: tuple, xmp: bytes = XMP) -> tuple:
    """The fixture card with an XMP packet (Photoshop's, where the bake keeps its star memo)."""
    from psd_tools.constants import Resource
    from psd_tools.psd.image_resources import ImageResource
    psd = PSDImage.open(paths[0])
    psd._record.image_resources[Resource.XMP_METADATA] = ImageResource(key=Resource.XMP_METADATA, data=xmp)
    psd.save(paths[0])
    return paths


def _layers_of(path) -> list:
    return [(layer.layer_id, layer.name, tuple(layer.bbox), layer.visible) for layer in PSDImage.open(path).descendants()]


def test_stars_back_to_the_makers_count_undo_the_bakes_moves(parser, tmp_path):
    """D14: 3 -> 4 -> 5 -> 3 restores the card maker's row exactly (layers, pixels, the XMP byte for byte); a card
    changed in Photoshop since (another InstanceID) or with a memo'd star moved plans afresh."""
    paths = _xmp_card(_fixture(tmp_path, stars=((1080, 20), (970, 20), (860, 20))))
    was, original = _layers_of(paths[0]), PSDImage.open(paths[0])
    assert pe.icon_memo(original, "stars") is None
    for k, value in enumerate((4, 5, 3)):
        (tmp_path / f"s{k}").mkdir()
        _, baked = _bake(parser, paths, {"stars": value}, tmp_path / f"s{k}")
        paths = (baked.psd_path, baked.png_path)
        memo = pe.icon_memo(PSDImage.open(baked.psd_path), "stars")
        assert (memo["count"], memo["now"]) == (3, value) if value != 3 else memo is None
    assert baked.icons == {"stars": "the card maker's own layout"} and _layers_of(paths[0]) == was
    saved = PSDImage.open(paths[0])
    assert saved.image_resources.get_data(pe.Resource.XMP_METADATA) == XMP
    assert (pe.render_all(saved) == pe.render_all(original)).all()
    (tmp_path / "again").mkdir()
    _, four = _bake(parser, paths, {"stars": 4}, tmp_path / "again")
    parsed = pe.parse_card(parser, four.psd_path, REL)
    assert pe.plan_stars(PSDImage.open(four.psd_path), parsed, 3, parser).undo
    changed = PSDImage.open(four.psd_path)
    pe.set_icon_memo(changed, "stars", {**pe.icon_memo(changed, "stars"), "iid": "xmp.iid:b"})     # Photoshop saved it since
    assert not pe.plan_stars(changed, parsed, 3, parser).undo
    moved = PSDImage.open(four.psd_path)
    next(layer for layer in moved.descendants() if layer.name == "Star copy").left += 5
    assert not pe.plan_stars(moved, parsed, 3, parser).undo


def test_a_plate_takes_a_delete_only_undo(parser, tmp_path):
    """D14: a pair given a third (a copy, nothing moved) and asked for two again: the undo only deletes, and the
    mock-up's plate picture of two (card_plates.star_value) is the card's own pair again."""
    import commands.card_plates as card_plates
    paths = _xmp_card(_fixture(tmp_path))
    (tmp_path / "three").mkdir()
    _, three = _bake(parser, paths, {"stars": 3}, tmp_path / "three")
    psd, png = PSDImage.open(three.psd_path), Image.open(three.png_path)
    with open(three.psd_path, "rb") as fh:
        raw = fh.read()
    parsed = pe.parse_card(parser, three.psd_path, REL, psd)
    merged = card_plates.star_value(psd, raw, png, parsed, parser, REL, 2, pe.export_icc(psd, png))
    was = np.asarray(Image.open(paths[1]).convert("RGB"), np.int16)
    assert merged is not None and np.abs(np.asarray(merged.convert("RGB"), np.int16) - was).max() <= 2


def test_a_real_row_comes_back(clone, parser, tmp_path):
    """D14 on Wolf, one of the 11 three-star cards whose 3 -> 4 -> 3 came back laid out otherwise: the maker's three come
    back as drawn, and the previews' paths take the same undo (plan_stars: classify, card_plates, psd_details)."""
    rel = "Auxiliary/Minions/Wolf.psd"
    paths = _clone_card(clone, rel, tmp_path)
    was, original = _layers_of(paths[0]), PSDImage.open(paths[0])
    (tmp_path / "four").mkdir()
    _, four = _bake(parser, paths, {"stars": 4}, tmp_path / "four", rel)
    plan = pe.plan_stars(PSDImage.open(four.psd_path), pe.parse_card(parser, four.psd_path, rel), 3, parser)
    assert plan.undo and len(plan.removed) == 1 and len(plan.centres) == 3
    (tmp_path / "back").mkdir()
    _, back = _bake(parser, (four.psd_path, four.png_path), {"stars": 3}, tmp_path / "back", rel)
    assert back.icons == {"stars": "the card maker's own layout"} and _layers_of(back.psd_path) == was
    assert (pe.render_all(PSDImage.open(back.psd_path)) == pe.render_all(original)).all()


def test_types_back_to_the_makers_undo_the_bakes_moves(parser, tmp_path):
    """Types as D14's stars: [fire, water] -> [water] (Fire hidden, Water slid up) -> [water, ice] (ice made) ->
    [water, fire] brings the maker's row back exactly (layers, pixels, XMP, no Types/ link left); the mock-up's record
    takes the same way back; a Photoshop save since plans afresh."""
    import commands.psd_details as pd
    types_dir = _types_dir(tmp_path)
    paths = _xmp_card(_fixture(tmp_path, types=(("Fire", (30, 30)), ("Water", (30, 200)))))
    psd = PSDImage.open(paths[0])
    for layer in psd.descendants():           # ids, as Photoshop gives every layer
        pe._issue_id(psd, layer)
    psd.save(paths[0])
    was, original = _layers_of(paths[0]), PSDImage.open(paths[0])
    for k, value in enumerate((["water"], ["water", "ice"], ["water", "fire"])):
        (tmp_path / f"t{k}").mkdir()
        _, baked = _bake(parser, paths, {"types": value}, tmp_path / f"t{k}", types_dir=types_dir)
        paths = (baked.psd_path, baked.png_path)
        if k == 0:
            psd = PSDImage.open(paths[0])
            assert pe.icon_memo(psd, "types")["count"] == ["fire", "water"]
            back = pd._types_back(psd, "Fixture", ["fire", "water", "ice"], REL)
            assert back["types"] == ["fire", "water"] and len(back["erase"]) == 1
            assert sorted(one["name"] for one in back["draw"]) == ["fire", "water"]
            changed = PSDImage.open(paths[0])
            pe.set_icon_memo(changed, "types", {**pe.icon_memo(changed, "types"), "iid": "xmp.iid:b"})
            assert _plan(parser, paths[0], REL, "types", ["fire", "water"]).undo
            assert not pe.plan_types(changed, pe.parse_card(parser, paths[0], REL), ["fire", "water"], parser).undo
    assert baked.icons == {"types": "the card maker's own icons"} and _layers_of(paths[0]) == was
    saved = PSDImage.open(paths[0])
    assert saved.image_resources.get_data(pe.Resource.XMP_METADATA) == XMP
    assert pe._document_blocks(saved) == pe._document_blocks(original)
    assert (pe.render_all(saved) == pe.render_all(original)).all()


def test_a_memo_clears_fast_from_photoshops_padding():
    """A stars or types memo written then taken out leaves Photoshop's XMP byte for byte, one it merged into its own
    Description goes too, and its 12 K blank padding costs milliseconds (each blank a fresh start took ~2 s)."""
    from time import process_time
    from psd_tools.constants import Resource
    from psd_tools.psd.image_resources import ImageResource
    padded = XMP + (b" " * 100 + b"\n") * 120 + b'<?xpacket end="w"?>'
    merged = padded.replace(b' xmpMM:InstanceID', b'\n            autocroissant:typeMoves="{}" xmpMM:InstanceID')
    for xmp in (padded, merged):
        psd = PSDImage.new("RGB", (8, 8))
        psd._record.image_resources[Resource.XMP_METADATA] = ImageResource(key=Resource.XMP_METADATA, data=xmp)
        start = process_time()
        for field in ("stars", "types"):
            pe.set_icon_memo(psd, field, {"v": 1, "count": 3, "now": 4})
            assert pe.icon_memo(psd, field) == {"v": 1, "count": 3, "now": 4}
            pe.set_icon_memo(psd, field, None)
        assert process_time() - start < 0.1
        assert psd.image_resources.get_data(Resource.XMP_METADATA) == padded


def test_other_creatures_icon_stays_off_the_header(clone, parser):
    """Tainted Lazarus reads [light, undead], its undead its Dead form's: the bake and the mock-up's record keep it out
    of the header row (adding fire makes one icon), taking it off is refused."""
    import commands.psd_details as pd
    rel = "Creatures/Isaac/3 Stars/Tainted_Lazarus.psd"
    path = str(clone / rel)
    parsed = pe.parse_card(parser, path, rel)
    assert parsed["card"]["types"] == ["light", "undead"]
    plan = _plan(parser, path, rel, "types", ["light", "undead", "fire"])
    assert plan.new == ["light", "fire"] and [stem for stem, _, _ in plan.icons] == ["fire"] and not plan.hide
    with pytest.raises(pe.Refused, match="'undead' is another creature's icon"):
        _plan(parser, path, rel, "types", ["light"])
    header = pd._type_header(PSDImage.open(path), "Tainted_Lazarus", parser.all_types, rel, parsed["info"])
    assert [row["name"] for row in header["row"]] == ["light"] and [name for name, _ in header["fixed"]] == ["undead"]


def test_a_shrink_comes_back(clone, parser, tmp_path, monkeypatch):
    """D14 after option B: Remote Detonator 2 -> 4 shrinks every star; back to 2 draws the maker's two again from the
    PSD the shrink started from (parser.blob, the plates' path too); without that PSD the return plans afresh."""
    import commands.card_plates as card_plates
    rel = "N.M.E/Remote_Detonator.psd"
    paths = _clone_card(clone, rel, tmp_path)
    raw = Path(paths[0]).read_bytes()
    was, original = _layers_of(paths[0]), PSDImage.open(paths[0])
    (tmp_path / "four").mkdir()
    _, four = _bake(parser, paths, {"stars": 4}, tmp_path / "four", rel)
    psd, data = PSDImage.open(four.psd_path), Path(four.psd_path).read_bytes()
    memo, parsed = pe.icon_memo(psd, "stars"), pe.parse_card(parser, four.psd_path, rel, psd)
    sha = pe.sha1(b"blob %d\0" % len(raw) + raw).hexdigest()
    assert memo["v"] == 2 and memo["scaled"] and memo["from"]["blob"] == sha
    monkeypatch.setattr(parser, "blob", lambda sha: None, raising=False)
    assert not pe.plan_stars(psd, parsed, 2, parser).undo
    monkeypatch.setattr(parser, "blob", {sha: raw}.get)
    png = Image.open(four.png_path)
    merged = card_plates.star_value(psd, data, png, parsed, parser, rel, 2, pe.export_icc(psd, png))
    first = np.asarray(Image.open(paths[1]).convert("RGB"), np.int16)
    assert merged is not None and np.abs(np.asarray(merged.convert("RGB"), np.int16) - first).max() <= 2
    (tmp_path / "back").mkdir()
    _, back = _bake(parser, (four.psd_path, four.png_path), {"stars": 2}, tmp_path / "back", rel)
    assert _layers_of(back.psd_path) == was and pe.icon_memo(PSDImage.open(back.psd_path), "stars") is None
    assert (pe.render_all(PSDImage.open(back.psd_path)) == pe.render_all(original)).all()


def test_another_count_after_a_shrink_starts_from_the_makers(clone, parser, tmp_path, monkeypatch):
    """Remote Detonator 2 -> 4 (option B) -> 3 lays the three out from the maker's two, as 2 -> 3 does (not three of
    the shrunk stars); -> 2 again is the maker's card (the memo kept the count); -> 5 shrinks again, its memo the first
    shrink's PSD."""
    rel = "N.M.E/Remote_Detonator.psd"
    paths = _clone_card(clone, rel, tmp_path)
    raw = Path(paths[0]).read_bytes()
    sha = pe.sha1(b"blob %d\0" % len(raw) + raw).hexdigest()
    monkeypatch.setattr(parser, "blob", {sha: raw}.get, raising=False)
    was, original = _layers_of(paths[0]), PSDImage.open(paths[0])
    pixels = lambda baked: np.asarray(Image.open(baked.png_path).convert("RGB"), np.int16)

    def bake(at, value, name):
        (tmp_path / name).mkdir()
        return _bake(parser, at, {"stars": value}, tmp_path / name, rel)[1]
    four = bake(paths, 4, "four")
    three, direct = bake((four.psd_path, four.png_path), 3, "three"), bake(paths, 3, "direct")
    assert three.icons["stars"].startswith("from the card maker's 2: ")
    assert [one[1:] for one in _layers_of(three.psd_path)] == [one[1:] for one in _layers_of(direct.psd_path)]
    assert np.abs(pixels(three) - pixels(direct)).max() <= 2
    back = bake((three.psd_path, three.png_path), 2, "back")
    assert _layers_of(back.psd_path) == was and pe.icon_memo(PSDImage.open(back.psd_path), "stars") is None
    assert (pe.render_all(PSDImage.open(back.psd_path)) == pe.render_all(original)).all()
    five = bake((four.psd_path, four.png_path), 5, "five")
    memo = pe.icon_memo(PSDImage.open(five.psd_path), "stars")
    assert (memo["count"], memo["now"], memo["from"]["blob"]) == (2, 5, sha) and "65%" in five.icons["stars"]


def test_another_count_keeps_the_texture_on_every_star(clone, parser, tmp_path):
    """Paint Warrior 2 -> 3 -> 4: the 3's paint is its own copies, so its paint layer no longer covered every star and
    the 4th printed bare. The 4 is laid out from the maker's two, as 2 -> 4 is; -> 2 again is the maker's card."""
    rel = "Auxiliary/Minions/Paint_Warrior.psd"
    paths = _clone_card(clone, rel, tmp_path)
    pixels = lambda baked: np.asarray(Image.open(baked.png_path).convert("RGB"), np.int16)

    def bake(at, value, name):
        (tmp_path / name).mkdir()
        return _bake(parser, at, {"stars": value}, tmp_path / name, rel)[1]
    three, direct = bake(paths, 3, "three"), bake(paths, 4, "direct")
    four = bake((three.psd_path, three.png_path), 4, "four")
    assert four.icons["stars"].startswith("from the card maker's 2: ") and not four.fx_notes
    assert [one[1:] for one in _layers_of(four.psd_path)] == [one[1:] for one in _layers_of(direct.psd_path)]
    assert np.abs(pixels(four) - pixels(direct)).max() <= 2
    back = bake((four.psd_path, four.png_path), 2, "back")
    assert _layers_of(back.psd_path) == _layers_of(paths[0])


def test_a_mixed_edit_never_draws_the_whole_card(parser, tmp_path, monkeypatch):
    """Stars with types: the boxes they change (gate_step, gate_dirty), the last render cut for the merge."""
    monkeypatch.setenv(pe.DIRTY_VERIFY, "0")
    for name in ("render_all", "render_region"):
        monkeypatch.setattr(pe, name, lambda *a, **k: pytest.fail("drawn again"))
    monkeypatch.setattr(pe, "gate_idempotence", lambda *a, **k: 0)
    baked = _bake(parser, _fixture(tmp_path), {"stars": 3, "types": ["fire", "water"]}, tmp_path, types_dir=_types_dir(tmp_path))[1]
    assert baked.parity["stars"]["bad_pct"] == baked.parity["types"]["bad_pct"] == 0


def test_a_star_beside_text_is_judged_alike_in_both_boxes(parser, tmp_path, monkeypatch):
    """A step's box holds a text it would cut (its blend is read off the stored preview in the box); a star with a text's
    layer id pins no text; a card the fork can't draw refuses before anything is set."""
    layer = lambda n, kind, box: SimpleNamespace(layer_id=n, kind=kind, bbox=box, is_visible=lambda: True)
    star, title, far = layer(1, "pixel", (0, 0, 9, 9)), layer(2, "type", (50, 0, 90, 20)), layer(3, "type", (0, 80, 9, 99))
    psd = SimpleNamespace(width=100, height=100, has_preview=lambda: True, descendants=lambda: [star, title, far])
    assert pe._whole_text(psd, (0, 0, 60, 10)) == (0, 0, 90, 20) and pe._whole_text(psd, (0, 0, 40, 10)) == (0, 0, 40, 10)
    edit = pe.Edit("stars", 1, 2, [star], [], (0, 0, 9, 9))
    assert not pe.shared_ids(psd, [edit])
    title.layer_id = 1
    assert pe.shared_ids(psd, [edit]) and not pe.shared_ids(psd, [pe.Edit("name", "", "", [title], [], (50, 0, 90, 20))])
    monkeypatch.setenv(pe.DIRTY_VERIFY, "0")
    monkeypatch.setattr(pe, "undrawable", lambda psd: ["Knock"])
    for jobs in ({"stars": 3}, {"stars": 3, "types": ["fire", "water"]}):
        with pytest.raises(pe.Refused, match="Knock"):
            _bake(parser, _fixture(tmp_path), jobs, tmp_path, types_dir=_types_dir(tmp_path))
