"""
Automatic card flags (owner 2026-11-07): what a card needs from a developer, read off its PSD and its picture, kept by PSD
blob in the card data's db/card_checks.json (TTSCardMaker's card-checks.yml, off Card sync's path; the website shows them).
hand: the picture says other than the data, no stat read off its bars, a stat the data lacks or holds above 20
(CardValidator's), old-style bars, a stat edit that cannot bake or
would bake bar cells unlike the card's (look_notes), a linked picture the repo lacks, one that looks the same as another
file, or one Card sync
could not draw again (db/links.json, worded at each
save). bars: special bars that do not read like the template. name: the website's name and the printed title disagree
(exact), or the title's file form and the file name (owner 2026-11-11: card_models.file_stem, small words' case and TM
(R) (C) aside); none once a person marked the names intended (Card Edits names_ok) until one changes; second pictures
left out; worded at each save (owner 2026-11-10). A note is one short sentence a developer can act on. Nothing here
blocks or tells anyone. room (no flag): on a card with no ability, where an added one goes (look: in what font, size and
colour), or false when the bake finds no room for one (the website then offers none, owner 2026-11-13).

    python -m commands.card_checks list --clone <checkout> --db <db dir> [--head <sha>] [--all] [--shard i/n]
    python -m commands.card_checks run  --clone <checkout> --db <db dir> --out <file> [--head <sha>] [--all] [--shard i/n]
                                        [--cards a,b] [--workers n] [--minutes m]
    python -m commands.card_checks save --clone <checkout> --db <db dir> [--head <sha>] [results.json ...]

list prints the blobs to check (PSDs without a result, their PNGs; a PNG pushed alone counts; their published plates, the
plates branch fetched to card_plates.LOCAL_REF: a stat sheet whose pixels are the same is kept); run checks them; save puts
the results in db/, drops PSDs gone from the tree, words every record's notes against the data (a website-only fix clears
without a push) and marks the people's flags that went (a sweep's change keeps them: db/changelog). Exit 0, also for what
it flags. No Discord or config imports.

Only stat edits are tried (a real bake is 25 s): on digit rows (an item's too) or on new bars under art (their pixels
too; every creature's). Any other edit that cannot bake is told when someone tries it on the website (owner 2026-11-08;
the title, star, type and ability trials were deleted 2026-11-12). A bake that breaks leaves no record: the next run
tries again.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from glob import glob
from io import BytesIO
from json import dumps, load as json_load, loads
from os import environ
from os.path import basename, dirname, exists, join, splitext
from re import IGNORECASE, fullmatch, sub
from shutil import rmtree
from sys import argv
from tempfile import mkdtemp
from time import perf_counter
from typing import Callable, Optional
from weakref import finalize

import numpy as np
from PIL import Image
from psd_tools import PSDImage

import commands.ability_place as ability_place
import commands.card_bake as card_bake
import commands.card_plates as card_plates
import commands.png_export as png_export
import commands.psd_details as psd_details
import commands.psd_edit as psd_edit
from commands.card_bake import Snapshot, local_snapshot, vocabulary
from commands.card_db import CHECKS_JSON, STATS_JSON, card as data_card
from commands.card_edits import NAMES_OK, CardAuthors, CardEdits
from commands.card_models import RAID_STARS, STAT_LIMIT, card_name, file_stem, picture_only, small_case
from commands.card_preview import outcome, resolve
from commands.card_standards import _bar_art
from commands.github_api import token_from_env
from commands.psd_parser import NO_STATS, CardValidator, picture_numbers, variant_view
from commands.psd_regions import (STATS, bar_box, comp_bars, comp_creature, drawn_bar, linked_items, placed_id,
                                  stat_rows, union_box)
from global_config import CARD_REPO, EDITS_PATH, ICON_MANIFEST_PATH

# ========================
# Configuration
# ========================
SPARSE_FILES = ("commands/card_checks.py", "commands/card_bake.py", "commands/card_db.py", "commands/card_edits.py",
                "commands/card_models.py", "commands/card_preview.py", "commands/card_preview_branch.py",
                "commands/card_standards.py", "commands/font_check.py", "commands/git_commit.py", "commands/github_api.py",
                "commands/png_export.py", "commands/psd_edit.py", "commands/psd_parser.py", "commands/psd_parts.py",
                "commands/psd_regions.py", "commands/repo_history.py", "commands/rulebook.py", "commands/text_align.py",
                "commands/txt2_repair.py", "commands/ability_place.py", "commands/ability_index.json", "global_config.py",
                "requirements-cards.txt",
                "commands/psd_links.py", "commands/card_plates.py",
                "commands/psd_details.py")              # card-checks.yml's bot checkout
VERSION = 1                                 # the file's "version"
SAVE_EVERY = 30                             # s between run()'s writes of its whole out file
STAT_ORDER = tuple(STATS)                   # hp, def, atk, spd: the template's rows, top to bottom
STAT_NAMES = {"hp": "HP", "def": "DEF", "atk": "ATK", "spd": "SPD"}
DATA_STATS = {"hp": "hp", "def": "defense", "atk": "attack", "spd": "speed"}    # stats.json's names
# the picture
TEMPLATE_CELLS = (0, 75, 158, 245, 326, 404, 487, 568, 649, 726, 813)   # the template bar's cell edges, px
TOP_BAND, BOTTOM_BAND = (0.12, 0.42), (0.58, 0.88)      # a row's two halves; past 10 the bottom one counts on
EDGE_GAP, EDGE_WIDTH = 5, 24                # px beside a cell edge that are compared, clear of its line
FIRST_EDGE = 1.5                            # the template's shading shows this much more at its first edge
STEP_MIN = 12.0                             # colour distance (Lab) a filled end shows at the least (true steps: 15 and up)
STEP_CLEAR = 1.8                            # a step reads when it beats every other edge by this much
STEP_NEAR = 0.6                             # an edge this close to the strongest could be the value too
HALF_ROW = 0.4                              # a step in the bottom half alone: the top half shows under this share of it
LIT_GAP = 10.0                              # lit and empty cells this far apart (L) tell a flat row's state
SPLIT_MIN = 10.0                            # L a busy template row's lit cells all beat its dark ones by (split_row)
CELL_TRIM = 0.2                             # a busy row's cell is read on its middle: this share off each side
PIXEL_MOVED = 24                            # a pixel counts as changed past this many levels (the census's)
SHOWS = 0.5                                 # card_plates.looks' ratio past which the PNG shows that value's picture
OWN = -0.5                                  # under which, on every value drawn, it shows the card's own
# the edits
MAX_STARS = 7                               # the census's: a star added up to here
# the notes
NO_STATS_NOTE = ("No stat is read off its bars, so the website, TTS and the bot show none: set them on the website as "
                 "Website only, or put its bars on the template in Photoshop.")     # the parser's NO_STATS
STAT_DATA_NOTE = "{}: fix its bars in Photoshop, or {} on the website."     # CardValidator's stat notes
OLD_NOTE = "Its stat bars are old-style digit rows: put them on the new bars in Photoshop."
# these and _note's "Stat edits need Photoshop": TC site/assets/mockup.js HAND_STATS reads them (keep in step)
NO_CHANGE_NOTE = "{} {} bake but change nothing on the card: change them in Photoshop."
SWAP_NOTE = "The {} bars are on each other's rows: a stat edit moves the wrong bar, put them back in Photoshop."
BRIGHT_NOTE = "Its shown digits brighten the cells, so a stat edit turns the bars dark: change its stats in Photoshop."
LINKS_JSON = "links.json"                   # the card data's db/: every PSD's links (card_data.gather_links)
CHANGELOG = "changelog"                     # db/changelog/*.jsonl (changelog.CHANGELOG_DIR)
DUP_NOTE = "{name} is drawn apart from this PSD: when the card changes, export it in Photoshop."
LINK_MISSING = "Links {name}, which is not in the repo: push that file."
LINK_ALIKE = "Links {name}, which looks the same as {kept}: link {kept} instead."
LINK_STUCK = "{layer} links {name}, changed since: Card sync could not draw it again ({why}); update it in Photoshop."
LINK_LEFT = "Links {name}, changed since: Card sync could not draw it again ({why}); update it in Photoshop and export its PNGs."
CUSTOM_NOTES = {"icons": "Its stat bars are separate icons with gaps, not the template's cells.",
                "pictures": "Its stat bars are pictures, not the template's cells.",
                "shape": "Its stat bars have their own shape, not the template's cells.",
                "creatures": "Its stat bars hold several creatures, not the template's four rows."}
NAME_FILE = 'The card prints "{printed}" but its file is {file}.'
NAME_SITE = 'The website shows "{site}" but the card prints "{printed}".'
NAME_BOTH = 'The card prints "{printed}" but the website shows "{site}" and its file is {file}.'
MARKS = "\u2122\u00ae\u00a9"                 # TM (R) (C): never count in the file-name check (owner 2026-11-11)
# hidden bar looks (cardissues 11-13: the conversion's leftovers under the darks a stat edit bakes)
LOOK_BANDS = ((0.15, 0.35), (0.4, 0.6), (0.65, 0.85))  # a cell's heights read (its middle half wide): a top-down gradient
LOOK_SAME = 12                              # levels (each channel, each band) two cells look alike within
LOOK_LIT = 60                               # a lit cell this far off the look the bar shows: unlike it
LOOK_DARK = 24                              # an empty cell this far off the other bars' there: unlike them
LOOK_SHARE = 0.6                            # bars alike on this share of the cells both show lit are one look (a
#                                             card's own row colour: King Bob-omb's ATK)
LIT_LOOK_NOTE = "Its {} hidden lit cells look unlike the lit ones shown: a raise bakes them, make them alike in Photoshop."
DARK_LOOK_NOTE = "Its {} empty cells look unlike the other bars': a stat edit bakes them, make them alike in Photoshop."


# ========================
# Reading a bar off the picture
# ========================
def _lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB 0-255 to Lab."""
    c = np.asarray(rgb, np.float64) / 255
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    xyz = c @ np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]).T
    f = xyz / np.array([0.9505, 1.0, 1.089])
    f = np.where(f > 0.008856, np.cbrt(f), 7.787 * f + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def _steps(row: np.ndarray, band: tuple) -> np.ndarray:
    """The colour change at each of a row's 9 inner cell edges, in one band of it."""
    height, width = row.shape[:2]
    part = row[int(height * band[0]):max(int(height * band[1]), int(height * band[0]) + 1)]
    scale = width / TEMPLATE_CELLS[-1]
    gap, reach = max(1, int(EDGE_GAP * scale)), max(2, int(EDGE_WIDTH * scale))
    out = []
    for edge in TEMPLATE_CELLS[1:-1]:
        x = int(edge * scale)
        left, right = part[:, max(x - reach, 0):x - gap], part[:, x + gap:x + reach]
        out.append(float(np.linalg.norm(_lab(left.reshape(-1, 3).mean(0)) - _lab(right.reshape(-1, 3).mean(0))))
                   if left.size and right.size else 0.0)
    out[0] /= FIRST_EDGE
    return np.array(out)


def _clear(steps: np.ndarray) -> Optional[int]:
    """The filled cells a row's steps read: its one clear step; None for none."""
    top = float(steps.max())
    return int(steps.argmax()) + 1 if top >= STEP_MIN and top >= STEP_CLEAR * float(np.sort(steps)[-2]) else None


def read_row(row: np.ndarray) -> dict:
    """
    One bar row as the picture shows it: {"best": the value it reads or None, "could": the values it does not rule out}.
    A step in both halves is that many cells; one in the bottom half alone is past 10; a flat row ("flat": True) is 0, 10
    or 20 (read_picture tells which); a busy one has no say (could None).
    """
    top, bottom = _steps(row, TOP_BAND), _steps(row, BOTTOM_BAND)
    both = (top + bottom) / 2
    strongest = float(both.max())
    near = [k + 1 for k, step in enumerate(both) if step >= STEP_NEAR * strongest]
    low = _clear(bottom)
    if low is not None and top[low - 1] < HALF_ROW * bottom[low - 1]:
        return {"best": 10 + low, "could": sorted({low, 10 + low, *near, *(10 + k for k in near)})}   # own art can hide a step
    if strongest < STEP_MIN:
        return {"best": None, "could": [0, 10, 20], "flat": True}
    best = _clear(both)
    return {"best": best, "could": near} if best is not None else {"best": None, "could": None}


def _colour(row: np.ndarray, first: int = 0, last: int = 10, trim: float = 0.0) -> np.ndarray:
    """The mean Lab of a row's cells first..last-1, its middle band; trim: this share of their width off each side."""
    height, width = row.shape[:2]
    scale = width / TEMPLATE_CELLS[-1]
    left, right = TEMPLATE_CELLS[first] * scale, TEMPLATE_CELLS[last] * scale
    cut = (right - left) * trim
    part = row[int(height * TOP_BAND[0]):int(height * BOTTOM_BAND[1]), int(left + cut):int(right - cut)]
    return _lab(part.reshape(-1, 3).mean(0))


def _lightness(row: np.ndarray, first: int = 0, last: int = 10, trim: float = 0.0) -> float:
    """_colour's L."""
    return float(_colour(row, first, last, trim)[0])


def _middles(row: np.ndarray) -> list:
    """Each cell's L on its middle: clear of borders, the bar's middle gap and its rounded end."""
    return [_lightness(row, n, n + 1, CELL_TRIM) for n in range(10)]


def _tell_flats(rows: list) -> None:
    """A flat row is full or empty by the card's other rows' lit and empty cells; left open when they don't tell."""
    stepped = [(row, read) for row, read in rows if read["best"] and read["best"] < 10]
    if not stepped:
        return
    lit = float(np.median([_lightness(row, 0, read["best"]) for row, read in stepped]))
    empty = float(np.median([_lightness(row, read["best"]) for row, read in stepped]))
    if lit - empty < LIT_GAP:
        return
    for row, read in rows:
        if read.get("flat"):
            full = abs(_lightness(row) - lit) < abs(_lightness(row) - empty)
            read.update(best=10 if full else 0, could=[10, 20] if full else [0])


def split_row(row: np.ndarray) -> Optional[dict]:
    """
    A busy row (textured cells: Kyle, Michael, Gandhi) by its cells' lightness: the count whose lit cells all beat the
    rest by SPLIT_MIN, STEP_CLEAR times any other count's (could: 10 more too, as read_row's); else None (fading paint).
    """
    cells = _middles(row)
    (top, best), (second, _) = sorted(((min(cells[:k]) - max(cells[k:]), k) for k in range(1, 10)), reverse=True)[:2]
    if top < SPLIT_MIN or top < STEP_CLEAR * second:
        return None
    return {"best": best, "could": [best, 10 + best]}


def colour_row(row: np.ndarray) -> Optional[dict]:
    """
    An open row by its cells' colours (lit and empty of one lightness: PoD04Zebra Bloon's art, Dirty Bed's hearts): the
    count whose nearest lit and empty cells are SPLIT_MIN farther apart than any two on one side (one at most); else None.
    """
    cells = np.array([_colour(row, n, n + 1, CELL_TRIM) for n in range(10)])
    apart = np.linalg.norm(cells[:, None] - cells[None], axis=-1)
    for k in range(1, 10):
        if apart[:k, k:].min() - max(apart[:k, :k].max(), apart[k:, k:].max()) >= SPLIT_MIN:
            return {"best": k, "could": [k, 10 + k]}
    return None


def _tell_busy(rows: list) -> None:
    """
    A busy row split_row left open is full when every cell's middle is nearer the card's lit cells than its empty ones
    and its darkest beats empty by SPLIT_MIN (patterned art: Claw's ATK); mirrored, empty. Lit, empty: the stepped rows'.
    """
    stepped = [(_middles(row), read["best"]) for row, read in rows if read["best"] and read["best"] < 10]
    if not stepped:
        return
    lit = float(np.median([np.mean(cells[:best]) for cells, best in stepped]))
    empty = float(np.median([np.mean(cells[best:]) for cells, best in stepped]))
    if lit - empty < SPLIT_MIN:
        return
    for row, read in rows:
        if read["could"] is None:
            cells = _middles(row)
            if min(cells) - empty >= SPLIT_MIN and all(abs(c - lit) < abs(c - empty) for c in cells):
                read.update(best=10, could=[10, 20])
            elif lit - max(cells) >= SPLIT_MIN and all(abs(c - empty) < abs(c - lit) for c in cells):
                read.update(best=0, could=[0])


def bar_boxes(psd: PSDImage) -> dict:
    """{stat: [each bar's box, top to bottom]}: the layer-comp bars, else the digit rows."""
    found = {stat: [tuple(box) for _, _, box in bars] for stat, bars in comp_bars(psd).items()}
    if not any(found.values()):
        found = {stat: [bar_box(psd, stat, box) for _, _, box in rows if box] for stat, rows in stat_rows(psd).items()}
    return {stat: sorted(boxes, key=lambda box: box[1]) for stat, boxes in found.items()}


def by_label(psd: PSDImage, boxes: dict) -> dict:
    """The bars by the labels printed beside them: a Defense bar on the Attack row is that row's. No four labels and four
    bars: by their layers' names."""
    if any(len(boxes[stat]) != 1 for stat in STAT_ORDER):
        return boxes
    rows = sorted((boxes[stat][0] for stat in STAT_ORDER), key=lambda box: box[1])
    labels = {}
    for layer in psd.descendants():
        word = (layer.text or "").strip() if layer.kind == "type" and layer.is_visible() else ""
        stat = next((key for key, pattern in STATS.items() if fullmatch(pattern, word, IGNORECASE)), None)
        if stat and rows[0][1] - 40 <= (layer.bbox[1] + layer.bbox[3]) / 2 <= rows[-1][3] + 40:
            labels[stat] = (layer.bbox[1] + layer.bbox[3]) / 2
    if len(labels) != len(STAT_ORDER):
        return boxes
    return {stat: [rows[n]] for n, stat in enumerate(sorted(STAT_ORDER, key=labels.get))}


def swapped(psd: PSDImage) -> list:
    """The stats whose bar lies on another's row by the printed labels: equal values show nothing, an edit moves the wrong bar."""
    boxes = bar_boxes(psd)
    rows = by_label(psd, boxes)
    return [stat for stat in STAT_ORDER if rows[stat] != boxes[stat]]


def _cut(pixels: np.ndarray, box: tuple, width: int) -> Optional[np.ndarray]:
    """A bar's part of a picture of a PSD this wide; None past the canvas."""
    scale = pixels.shape[1] / width
    x0, y0, x1, y1 = (int(v * scale) for v in box)
    return pixels[y0:y1, x0:x1] if 0 <= x0 < x1 <= pixels.shape[1] and 0 <= y0 < y1 <= pixels.shape[0] else None


def printed(psd: PSDImage) -> set:
    """The boxes of the shown layer-comp bars that print their value (psd_edit.bar_digits: Baba's word bars)."""
    return {tuple(box) for bars in comp_bars(psd).values() for layer, value, box in bars
            if value is not None and layer.is_visible() and psd_edit.bar_digits(psd, box, value)}


def read_picture(psd: PSDImage, image: Image.Image, cells: bool = False) -> dict:
    """
    {stat: [{"best", "could"} of each bar, top to bottom]} off the card's picture; a bar past the canvas has no say, nor
    one printing its value ("printed": its words misread as cells; check_card reads it by the bake's drawing).
    cells: the template's bars, a busy row read by its cells (split_row, _tell_busy, then colour_row).
    """
    pixels = np.asarray(image.convert("RGB"))
    out, rows, words = {}, [], printed(psd)
    for stat, boxes in by_label(psd, bar_boxes(psd)).items():
        out[stat] = []
        for box in boxes:
            if box in words:
                out[stat].append({"best": None, "could": None, "printed": True})
                continue
            row = _cut(pixels, box, psd.width)
            if row is None:
                out[stat].append({"best": None, "could": None})
                continue
            out[stat].append(read_row(row))
            rows.append((row, out[stat][-1]))
    _tell_flats(rows)
    if cells:
        for row, read in rows:
            if read["could"] is None:
                read.update(split_row(row) or {})
        _tell_busy(rows)
        for row, read in rows:
            if read["could"] is None:
                read.update(colour_row(row) or {})
    return out


def drawn_read(votes: dict, at: int) -> dict:
    """
    A custom bar off the picture by the bake's own drawing of it (card_plates.bar_changes' votes: {value: looks()}): the
    value whose picture is nearest the PNG over the bar (the most nearer over the pixels it changes: a value between the
    card's and the shown one is as near on its fewer pixels) when it is past SHOWS there, else at (the PSD's) when the
    PNG shows the card's own against every value drawn, else no say.
    """
    drawn = {int(value): (near, apart) for value, (near, apart) in votes.items() if apart > 0}
    best = max(drawn, key=lambda value: drawn[value][0], default=None)
    if best is not None and drawn[best][0] >= SHOWS * drawn[best][1]:
        return {"best": best, "could": [best], "drawn": True}
    if drawn and all(near <= OWN * apart for near, apart in drawn.values()):
        return {"best": at, "could": [at], "drawn": True}
    return {"best": None, "could": None, "drawn": True}


def drawn_reads(votes: dict, card: dict) -> dict:
    """read_picture's shape of a custom card's bars by drawn_read, a bar a creature (one not drawn has no say: a shared
    bar is creature 1's); {} when nothing was drawn."""
    if not votes:
        return {}
    creatures = card.get("creatures") or [card]
    out = {}
    for stat in STAT_ORDER:
        keys = [stat if n == 1 else f"{stat}@{n}" for n in range(1, len(creatures) + 1)]
        out[stat] = [drawn_read(votes[key], one.get(stat)) if key in votes else drawn_read({}, None)
                     for key, one in zip(keys, creatures)]
    return out


# ========================
# The picture against the data
# ========================
def _pairs(rows: list, values: list) -> list:
    """(read, value) per bar of a stat: a bar per creature, one bar for one value, two rows for one (they add up), else
    none."""
    if len(rows) == len(values):
        return list(zip(rows, values))
    if len(rows) == 2 and len(values) == 1 and all(row["best"] is not None and not row.get("drawn") for row in rows):
        total = rows[0]["best"] + rows[1]["best"]
        return [({"best": total, "could": [total]}, values[0])]
    return []


def mismatches(record: dict, data: dict, site=()) -> list:
    """
    What a card's picture says against its data, a line per bar: the card's own bars speak bar by bar, custom ones read
    by the bake's drawing (drawn_reads) too, others only when every bar reads by a step (a picture that merely looks
    like cells must stay silent; a flat row's lightness misses one small lit icon: Tainted Lost's HP 1 read 0).

    Args:
        record: check_card()'s
        data: The card in stats.json
        site: Its Card Edits fields: a website-only value differs from the picture on purpose, a pending one until it bakes
    """
    reads = record.get("reads") or {}
    if record.get("style") == "custom" and any((row["best"] is None or row.get("flat")) and not row.get("drawn")
                                               for rows in reads.values() for row in rows):
        return []
    if (data.get("stars") or 0) >= RAID_STARS:  # its bars run to 40 in rows of their own
        return []
    stats, creatures = data.get("stats") or {}, data.get("creatures") or []
    out = []
    for stat in STAT_ORDER:
        values = [one.get(DATA_STATS[stat]) for one in creatures] if creatures else [stats.get(DATA_STATS[stat])]
        if stat in site or "creatures" in site or not reads.get(stat):
            continue
        for n, (row, value) in enumerate(_pairs(reads[stat], values)):
            if value is None or value < 0 or row["could"] is None or value in row["could"]:
                continue
            whose = f"Creature {n + 1}'s {STAT_NAMES[stat]} bar" if creatures else f"The {STAT_NAMES[stat]} bar"
            shows = f"shows {row['best']}" if row["best"] is not None else "shows no step"
            out.append(f"{whose} {shows} but the data says {value}.")
    return out


# ========================
# The bars' style
# ========================
def _digits(rows: dict) -> list:
    """Every digit layer of the rows."""
    return [layer for found in rows.values() for group, _, _ in found for layer in group
            if not layer.is_group() and layer.name.strip().isdigit()]


def _template_rows(psd: PSDImage, rows: dict) -> bool:
    """Digit rows as the old template made them: one or two rows of darkening exposures a stat, over bars named so."""
    digits = _digits(rows)
    return all(1 <= len(rows[stat]) <= 2 for stat in STAT_ORDER) \
        and len(digits) >= 10 * len(STAT_ORDER) and all(layer.kind == "exposure" and layer.exposure <= 0 for layer in digits) \
        and all(_bar_art(psd, stat) for stat in STAT_ORDER)


def bar_style(psd: PSDImage, creatures: Optional[list]) -> tuple:
    """
    (style, why): "" for a card without bars, "few" for an item's digit rows, "new" for layer-comp bars, "old" for the old
    template's digit rows, "custom" for anything else, new bars over separate icons or four drawn bars no row reads
    (drawn_bar: Hive Knight's and omori's 11-10 pictures); why: CUSTOM_NOTES' key.
    """
    comps = comp_bars(psd)
    if any(comps.values()):
        fills = [psd_edit.art_fill(psd, tuple(box)) for bars in comps.values() for _, _, box in bars]
        return ("custom", "icons") if any(fill is not None and fill < psd_edit.ART_FILL for fill in fills) else ("new", "")
    rows = stat_rows(psd)
    if not any(rows.values()):
        return ("custom", "pictures") if all(drawn_bar(psd, stat) for stat in STAT_ORDER) else ("", "")
    if not all(rows.values()):                  # an item's HP and DEF: read, nothing to convert
        return "few", ""
    if creatures:
        return "custom", "creatures"
    if _template_rows(psd, rows):
        return "old", ""
    return "custom", "shape" if all(layer.kind == "exposure" for layer in _digits(rows)) else "pictures"


# ========================
# Hidden bar looks
# ========================
def _look_cells(image: np.ndarray, origin: tuple, box: tuple) -> np.ndarray:
    """A bar's 10 template cells' mean colours at LOOK_BANDS' heights: (10, 3 bands, RGB)."""
    x0, y0, x1, y1 = box
    scale, out = (x1 - x0) / TEMPLATE_CELLS[-1], np.zeros((10, len(LOOK_BANDS), 3))
    for c in range(10):
        a, b = x0 + TEMPLATE_CELLS[c] * scale - origin[0], x0 + TEMPLATE_CELLS[c + 1] * scale - origin[0]
        xa, xb = int(a + (b - a) / 4), int(a + 3 * (b - a) / 4)
        for n, (f0, f1) in enumerate(LOOK_BANDS):
            ya, yb = int(y0 + (y1 - y0) * f0) - origin[1], int(y0 + (y1 - y0) * f1) - origin[1]
            part = image[max(ya, 0):max(yb, ya + 1), max(xa, 0):max(xb, xa + 1), :3]
            out[c, n] = part.reshape(-1, 3).mean(0) if part.size else 0
    return out


def bar_looks(psd: PSDImage, raw: bytes) -> list:
    """
    The shown layer-comp bars as the bake draws them: [(label, value 0-10, lit cells, empty cells)] (_look_cells of the
    card with every bar at comp 10, then at comp 0: comp_render, as set_comp stores it); a bar the bake cannot draw
    raises Refused; one printing its value (printed: Baba's word bars, a word a cell) is left out.
    """
    from psd_tools.api.layers import TypeLayer
    words = printed(psd)
    found = [(stat, layer, value, tuple(box)) for stat, bars in comp_bars(psd).items() for layer, value, box in bars
             if value is not None and layer.is_visible() and tuple(box) not in words]
    if not found:
        return []
    x0, y0, x1, y1 = union_box([box for *_, box in found])
    view = (max(x0, 0), max(y0, 0), min(x1, psd.width), min(y1, psd.height))
    drawn = {}
    for at in (10, 0):
        card = psd_edit.edit_copy(psd, raw)
        for layer, value, _ in [bar for bars in comp_bars(card).values() for bar in bars]:
            if value is None or not layer.is_visible():
                continue
            rgba, where = psd_edit.comp_render(layer, at, check=False)
            TypeLayer._store_raster(layer, rgba if rgba is not None else np.zeros((0, 0, 4), np.float32), where)
            layer._invalidate_bbox()
        drawn[at] = np.asarray(card.composite(viewport=view, ignore_preview=True, apply_icc=False).convert("RGBA"),
                               np.float64)
    name = lambda stat, layer: STAT_NAMES[stat] + (f" (creature {n})" if (n := comp_creature(layer)) > 1 else "")
    return [(name(stat, layer), min(max(int(value), 0), 10), _look_cells(drawn[10], view, box),
             _look_cells(drawn[0], view, box)) for stat, layer, value, box in found]


def unlike_looks(rows: list) -> list:
    """
    [(label, "lit" | "dark")] of the bars whose hidden looks a stat edit would bake unlike the card's (bar_looks' rows):
    lit cells (a raise) off the bars of its look showing them lit (2 or more, alike; not on a texture, whose cells are
    unlike each other: Frog), or a flat run of them to the bar's end unlike every lit cell its look shows (a texture
    stopping at the value: PoD05 Lead Bloon; not among rows of their own colours: Pizza); empty cells (a lowering) off
    the bars showing them empty with a like lit cell there (2 or more, alike: Halberd Reactor's plain dark). A bar at 0
    is of the look whose empty cells it shares: a row of its own colour has its own (King Bob-omb's ATK), a leftover the
    others' (Abigail's DEF before 11-13).
    """
    far = lambda a, b: float(np.abs(a - b).max())
    alike = lambda cells: all(far(cell, cells[0]) <= LOOK_SAME for cell in cells)

    def one_look(a, b) -> bool:
        both = range(min(a[1], b[1]))
        if not both:                            # a bar at 0: its empty cells tell
            return sum(far(a[3][k], b[3][k]) <= LOOK_SAME for k in range(10)) >= LOOK_SHARE * 10
        return sum(far(a[2][k], b[2][k]) <= LOOK_LIT for k in both) >= LOOK_SHARE * len(both)
    out = []
    for row in rows:
        label, value, lit, dark = row
        others = [other for other in rows if other is not row]
        kin = [other for other in others if one_look(row, other)]
        bad = False
        for c in range(value, 10) if alike(list(lit[value:])) else ():
            refs = [other[2][c] for other in kin if c < other[1]]
            bad = bad or len(refs) >= 2 and alike(refs) and far(lit[c], np.mean(refs, 0)) > LOOK_LIT
        run = 0
        while run < 10 - value and far(lit[9 - run], lit[9]) <= LOOK_SAME:
            run += 1
        shown = [one[2][k] for one in (row, *kin) for k in range(one[1])]
        lits = [other for other in kin if other[1]]
        same = all(one_look(a, b) for n, a in enumerate(lits) for b in lits[n + 1:])
        bad = bad or same and run >= 2 and bool(shown) and min(far(lit[9], cell) for cell in shown) > LOOK_LIT
        if bad:
            out.append((label, "lit"))
        for c in range(value):
            refs = [other[3][c] for other in others if c >= other[1] and far(other[2][c], lit[c]) <= LOOK_SAME]
            if len(refs) >= 2 and alike(refs) and far(dark[c], np.mean(refs, 0)) > LOOK_DARK:
                out.append((label, "dark"))
                break
    return out


def look_notes(psd: PSDImage, raw: bytes) -> list:
    """unlike_looks as notes, the bars of each kind in one; none for a bar the bake cannot draw (its own note)."""
    try:
        found = unlike_looks(bar_looks(psd, raw))
    except psd_edit.Refused:
        return []
    out = []
    for kind, note in (("lit", LIT_LOOK_NOTE), ("dark", DARK_LOOK_NOTE)):
        labels = [label for label, which in found if which == kind]
        if labels:
            names = labels[0] if len(labels) == 1 else ", ".join(labels[:-1]) + " and " + labels[-1]
            out.append(note.format(f"{names} bar's" if len(labels) == 1 else f"{names} bars'"))
    return out


# ========================
# Website edits
# ========================
@dataclass
class Context:
    """What every card's check shares: the tree, the parser, the fonts, the status chart, the templates and the type
    probe's icons."""
    snapshot: Snapshot
    parser: object
    fonts: str
    colors: list = field(default_factory=list)
    templates: dict = field(default_factory=dict)
    plates: dict = field(default_factory=dict)  # {PSD path: its published plates file's blob} (plate_blobs)
    work: str = ""                              # the run's folder (run() removes it), else one of its own (types())
    typed: list = field(default_factory=list)  # types()'s folder, once

    def chart(self) -> Optional[dict]:
        """status_fills() of the status chart, once."""
        if not self.colors:
            path = psd_edit.STATUS_CHART
            self.colors.append(psd_edit.status_fills(PSDImage.open(BytesIO(self.snapshot.fetch(self.snapshot.sha(path)))))
                               if path in self.snapshot.tree else None)
        return self.colors[0]

    def types(self) -> str:
        """The Types/ folder of card_plates.PROBE_TYPES' icons (blobs_of lists them), fetched once."""
        if not self.typed:
            if not self.work:                   # gone with the Context
                self.work = mkdtemp(prefix="card-checks_", dir=environ.get(card_bake.WORK_ENV) or None)
                finalize(self, rmtree, self.work, True)
            self.typed.append(card_bake.types_icons(self.snapshot, self.work, self.parser, list(card_plates.PROBE_TYPES)))
        return self.typed[0]

    def template(self, path: str) -> PSDImage:
        """A template, opened once (fetched when the clone lacks it, as the bake's)."""
        if path not in self.templates:
            self.templates[path] = PSDImage.open(BytesIO(self.snapshot.fetch(self.snapshot.sha(path))))
        return self.templates[path]


def context(repository: str, clone: str, head: str = "") -> Context:
    """A Context on a checkout (blobless is enough)."""
    snapshot = local_snapshot(repository, clone, head)
    return Context(snapshot, vocabulary(snapshot), card_bake._fonts_dir(snapshot))


def _why(reason: str) -> str:
    """A refusal as a note's words: no code, field, coordinates or Photoshop advice."""
    if reason.startswith("size: "):
        return "the PSD would grow past the bake's limit"
    text = sub(r"^[a-z0-9>-]+: ", "", reason.split(";")[0].strip(), count=1)
    text = sub(r"^(website only: )?(stars|types|hp|def|atk|spd): ", "", text)
    text = text.replace(" at (", " (")
    for _ in range(2):                          # coordinates, nested in a sentence's brackets
        text = sub(r" ?\([^()]*\d[^()]*\)", "", text)
    text = sub(r"(?<![A-Za-z])'([^']{33})[^']+'(?![A-Za-z])", r"'\1…'", text)
    return sub(r":? ?((edit|set) (it|them) in Photoshop|a (change|toggle) would).*$", "", text).strip().rstrip(".,:")


def _note(reason: str) -> str:
    """A stat edit that cannot bake, as a sentence."""
    return f"Stat edits need Photoshop: {_why(reason)}."


def _real_bake(ctx: Context, rel: str, fields: dict, png: Optional[np.ndarray] = None) -> tuple:
    """A real bake on a temp copy, lean as a preview's: (state, reason, the pixels changed against png). One that broke
    raises: never clean, the next run checks the card again."""
    work = mkdtemp(prefix="card-checks_", dir=environ.get(card_bake.WORK_ENV) or None)
    try:
        card = resolve(ctx.snapshot, rel, fields)
        card_bake.bake_card(ctx.snapshot, card, ctx.parser, ctx.fonts, ctx.chart, work, lean=True)
        state, _, reason, _ = outcome(card)
        if state == "error":
            raise RuntimeError(reason)
        moved = None
        if png is not None and card.baked is not None:
            baked = np.asarray(Image.open(card.baked.png_path).convert("RGB"), np.int16)
            moved = np.abs(baked - png).max(-1) > PIXEL_MOVED if baked.shape == png.shape else None
        return state, reason, moved
    finally:
        rmtree(work, ignore_errors=True)


def _art_over_darks(psd: PSDImage) -> bool:
    """Layers but Lines above the new bars' Darks group: they can hide it (Sans, The Thin Man: their bars never change)."""
    darks = next(layer.parent for bars in comp_bars(psd).values() for layer, _, _ in bars)
    siblings = list(darks.parent)
    above = siblings[next(n for n, layer in enumerate(siblings) if layer is darks) + 1:]
    return any(layer.is_visible() and layer.name.strip().lower() != "lines" for layer in above)


def _still(psd: PSDImage, moved: np.ndarray, style: str) -> list:
    """The stats a bake left as they were: every one when nothing moved, else bar by bar on new bars alone (a digit row's
    box need not be where its picture changes: Zigg); a bar past the canvas has no say."""
    if not moved.any():
        return list(STAT_ORDER)
    if style != "new":
        return []
    rows = {stat: [_cut(moved, box, psd.width) for box in boxes] for stat, boxes in by_label(psd, bar_boxes(psd)).items()}
    return [stat for stat in STAT_ORDER if rows[stat] and all(row is not None and not row.any() for row in rows[stat])]


def _stat_notes(ctx: Context, rel: str, psd: PSDImage, parsed: dict, style: str, image: Optional[Image.Image]) -> list:
    """Stat edits that cannot bake: new bars by their state (their bakes draw: measured on every card) unless art lies
    over them; those and digit rows by a real bake of all four (an item's: the rows it has, Dirty Bed's DEF), one down and
    one up, which must move pixels (new bars: each); on a card of several creatures every creature's in the same bakes, a
    bar it shares with creature 1 moving with it."""
    card = parsed["card"]
    have = {stat: card.get(stat) for stat in STAT_ORDER if isinstance(card.get(stat), int) and card.get(stat) >= 0}
    rows = [stat for stat, found in stat_rows(psd).items() if found] if style == "few" else STAT_ORDER
    if not style or not rows or any(stat not in have for stat in rows):
        return []
    have = {stat: have[stat] for stat in rows}
    creatures = card.get("creatures") or []
    own = {(n, stat) for n in range(2, len(creatures) + 1) for stat in STAT_ORDER
           if psd_edit.creature_bar(psd, stat, n) != psd_edit.creature_bar(psd, stat, 1)}
    if style == "new":
        for stat, bars in comp_bars(psd).items():
            if len(bars) == 1 and (bars[0][1] is None or not bars[0][0].is_visible()):
                return [_note(f"{stat}: its bar shows no layer comp")]
        if not _art_over_darks(psd):
            return []
    exposures = [layer for layer in _digits(stat_rows(psd)) if layer.kind == "exposure"]
    if any(one.is_visible() and one.exposure > 0 for one in exposures) and any(not one.is_visible() and one.exposure < 0 for one in exposures):
        return [BRIGHT_NOTE]
    png = np.asarray(image.convert("RGB"), np.int16) if image is not None else None
    caps = psd_edit.stat_caps(psd) or {}        # a raise past a display's room is refused when typed: never a note
    cap = lambda stat, n=1: caps[stat][n - 1] if caps and n <= len(caps[stat]) else psd_edit.STAT_MAX
    down, up = (lambda value, top: value - 1 if value > 0 else value + 1), (lambda value, top: value + 1 if value < top else value - 1)
    with psd_edit.render_cache():               # one for both bakes: the second reuses the passes they share
        for what, step in (("edits", down), ("raises", up)):
            fields = {stat: step(value, cap(stat)) for stat, value in have.items()}
            if own:                             # creature 1's and the shared bars as fields, the others' own a step too
                fields["creatures"] = [{stat: fields[stat] if (n, stat) not in own else step(one[stat], cap(stat, n))
                                        if isinstance(one.get(stat), int) and one[stat] >= 0 else one.get(stat)
                                        for stat in STAT_ORDER} for n, one in enumerate(creatures, 1)]
            state, reason, moved = _real_bake(ctx, rel, fields, png)
            if state == "refused":
                return [_note(reason)]
            still = _still(psd, moved, style) if state == "baked" and moved is not None else []
            if still:
                names = "Stat" if len(still) == len(STAT_ORDER) else " and ".join(STAT_NAMES[stat] for stat in still)
                return [NO_CHANGE_NOTE.format(names, what)]
    return []


# ========================
# One card
# ========================
def check_card(ctx: Context, rel: str) -> dict:
    """
    A card PSD's record: {"card", "png", "style", "reads", "notes", "bars", "unredrawable", "plate"} and, on a card with
    no ability, "room" and "look" (ability_room); mismatches() and flags() word it. plate: the mock-up's (card_plates,
    published apart: save leaves it out of db/). A custom card's reads are its plate's bar pictures against its PNG
    (drawn_reads) when the bake drew any, as are bars printing their value (printed: Baba's). bars: CUSTOM_NOTES.

    Args:
        ctx: context()
        rel: Its repo path
    """
    snapshot = ctx.snapshot
    png_rel = snapshot.png_for(rel)[0]
    raw = snapshot.fetch(snapshot.sha(rel))
    psd = PSDImage.open(BytesIO(raw))
    image = Image.open(BytesIO(snapshot.fetch(snapshot.sha(png_rel)))) if png_rel else None
    if image is not None:
        image.load()
    parsed = psd_edit.parse_card(ctx.parser, rel, rel, psd)
    creatures = parsed["card"].get("creatures")
    style, why = bar_style(psd, creatures)
    plate, votes, parts = None, {}, None
    try:
        parts = psd_edit.card_parts(psd, rel, psd_edit._card_name(parsed), ctx.parser)
    except Exception as error:                  # noqa: BLE001 - no plate or room then, never a failed check
        print(f"{rel}: no parts: {type(error).__name__}: {error}", flush=True)
    room = ability_room(ctx, rel, psd, parsed, parts)
    dups = snapshot.dup_pictures().get(rel, []) if image is not None else []
    drawn = picture_numbers(psd, [*snapshot.png_for(rel)[1], *dups]) if image is not None else {}   # {PNG: picture n}
    if image is not None and parts is not None:
        try:
            old, pictures = _published(ctx, rel), _pictures(snapshot, rel, drawn)
            try:                                # the stars first: their sheet encodes while the rest is drawn
                stars, missed = card_plates.with_stars(None, psd, raw, image, parsed, ctx.parser, rel, MAX_STARS, old,
                                                       later=True, pictures=pictures), None
            except Exception as error:          # noqa: BLE001 - met where the stars were
                stars, missed = None, error
            with psd_edit.record_aside(psd):    # the rest as before: the stars' render record not yet
                plate = card_plates.plates(psd, image, parts, ctx.fonts, pictures, raw,
                                           psd_edit._card_name(parsed), ctx.chart)
                plate = card_plates.with_bars(plate, psd, raw, image, parsed, ctx.parser, rel, style, votes, old,
                                              later=True)
            if missed is not None:
                raise missed
            if stars:                           # picture 1's "icons", another's "icons@<n>"
                plate = {**(plate or stars), **{k: v for k, v in stars.items() if k.startswith("icons")}}
            plate = card_plates.with_under(plate, psd, image, ctx.parser, psd_edit._card_name(parsed))
            plate = card_plates.with_probe(plate, psd, raw, image, parsed, ctx.parser, rel, ctx.types(), old)
        except Exception as error:              # noqa: BLE001 - the mock-up's old way then, never a failed check
            print(f"{rel}: no plate: {type(error).__name__}: {error}", flush=True)
    notes = [OLD_NOTE] if style == "old" else []
    wrong = swapped(psd) if style else []
    if wrong:
        notes.append(SWAP_NOTE.format(" and ".join(STAT_NAMES[stat] for stat in wrong)))
    rows = [group for found in stat_rows(psd).values() for group, _, _ in found]
    counted = bool(rows) and all(psd_edit.counted_row(group) for group in rows)     # the picture is the data
    with variant_view(psd, 1):                  # a tagged PSD: Name.png is picture 1
        reads = read_picture(psd, image, cells=style in ("new", "few")) \
            if style and image is not None and not counted else {}
    if style == "custom" and votes:
        reads = drawn_reads(votes, parsed["card"])
    elif votes:                                 # a bar printing its value: by the bake's drawing too
        drawn = drawn_reads(votes, parsed["card"])
        reads = {stat: [drawn[stat][n] if row.get("printed") and n < len(drawn.get(stat, [])) else row
                        for n, row in enumerate(bars)] for stat, bars in reads.items()}
    notes += _stat_notes(ctx, rel, psd, parsed, style, image)
    if style == "new":
        with variant_view(psd, 1):
            notes += look_notes(psd, raw)
    for path in dups:                           # a picture: drawn (owner 11-09); nothing redraws the others (owner 11-07)
        if path not in drawn and png_export.drawn_apart(psd, image, png_export.open_png(snapshot.fetch(snapshot.sha(path)))):
            notes.append(DUP_NOTE.format(name=basename(path)))
    plate = card_plates.settled(plate, rel)     # the sheets' encodes ran meanwhile
    return {"card": card_name(rel), "png": png_key(snapshot, rel), "style": style, "reads": reads, "notes": notes,
            "bars": CUSTOM_NOTES[why] if style == "custom" else None,
            "unredrawable": unredrawable(psd, rel, snapshot.tree), "plate": plate, **room}


def _published(ctx: Context, rel: str) -> Optional[dict]:
    """The card's published plates file (Context.plates), or None: its sheets are encoded again."""
    sha = ctx.plates.get(rel)
    if not sha:
        return None
    try:
        return loads(ctx.snapshot.fetch(sha))
    except Exception as error:                  # noqa: BLE001 - encoded again then
        print(f"{rel}: no published plate: {type(error).__name__}: {error}", flush=True)
        return None


def _pictures(snapshot: Snapshot, rel: str, drawn: dict) -> dict:
    """{n: picture n's PNG} of drawn ({PNG: n}); one that can't be read is left out (picture 1's plate stays)."""
    pictures = {}
    for path, n in drawn.items():
        try:
            pictures[n] = png_export.open_png(snapshot.fetch(snapshot.sha(path)))
        except Exception as error:              # noqa: BLE001 - that picture's layers: no crops of their own
            print(f"{rel}: no picture {n}: {type(error).__name__}: {error}", flush=True)
    return pictures


def ability_room(ctx: Context, rel: str, psd: PSDImage, parsed: dict, parts: Optional[dict]) -> dict:
    """On a card with no ability: {"room": the box an added one goes in (ability_place.room, the bake's room rule; the
    mock-up draws it there), "look": how the bake sets it (the plan's font, px and leading, the template Ability's
    colour, stroke, just: psd_details)}, else {"room": False}: no room, the website offers none (owner 2026-11-13).
    {}: an ability, no template, or not told (one console line)."""
    if parts is None or parts.get("ability"):
        return {}
    path = psd_edit.template_for(parsed["card"].get("type"), rel)
    if not path or path not in ctx.snapshot.tree:
        return {}
    try:
        with variant_view(psd, 1):
            got = ability_place.room(psd, rel, ctx.template(path), path, ctx.fonts, ctx.parser)
        source = ability_place.template_ability(ctx.template(path))
        tpl = psd_details._text([source])[0] if got is not None and source is not None else {}
    except Exception as error:                  # noqa: BLE001 - no fact, never a failed check
        print(f"{rel}: no ability room: {type(error).__name__}: {error}", flush=True)
        return {}
    if got is None:
        return {"room": False}
    look = {"font": got.font, "px": round(got.size, 2), "lead": round(got.leading, 2),
            **{k: tpl[k] for k in ("color", "stroke", "just", "hx", "track") if tpl.get(k) is not None}}
    return {"room": list(got.room), "look": look}


def unredrawable(psd: PSDImage, rel: str, tree) -> dict:
    """{linked path: [layer, why]} of the linked layers Card sync cannot draw again when their file changes (a warp, smart
    filters: psd_links.why_not_redrawn); a fact of the blob, worded only once its file changed (link_notes)."""
    from commands.psd_links import why_not_redrawn
    paths = {item["uuid"]: item["path"] for item in linked_items(psd, rel, tree) if item["path"]}
    out: dict = {}
    for layer in psd.descendants():
        key = placed_id(layer)
        if paths.get(key) and paths[key] not in out:
            why = why_not_redrawn(layer)
            if why:
                out[paths[key]] = [layer.name, why]
    return out


def look_alikes(links: dict, sha: Callable[[str], str], paths) -> dict:
    """{MDW/Linked path: the file it looks the same as}: equal decoded pixels (db/links.json's pixels), other bytes; the
    one most PSDs link is kept (the older, Q6: no dates at depth 1), then the first by path (G3 merges byte-equal
    copies; these only get the note)."""
    groups: dict = {}
    for path in sorted(paths):
        found = (links.get("pixels") or {}).get(sha(path)) if path.startswith("MDW/Linked/") else None
        if found:
            groups.setdefault(found, []).append(path)
    users: dict = {}
    for rel, record in links.items():
        if rel not in ("files", "pixels") and isinstance(record, dict):
            for link in {link.get("path") for link in record.get("links") or []}:
                users[link] = users.get(link, 0) + 1
    out = {}
    for group in groups.values():
        kept = min(group, key=lambda p: (-users.get(p, 0), p))
        out.update({path: kept for path in group if sha(path) != sha(kept)})
    return out


def link_notes(rel: str, blob: str, links: dict, sha: Callable[[str], str], alike: dict, record: dict) -> list:
    """The hand notes of a PSD's links (db/links.json at its blob) against the tree now: a file the repo lacks, a
    look-alike, a changed file Card sync could not draw again (record's unredrawable, or the redraw's own refusal:
    psd_links._refusal). [] without a record at the blob."""
    found = links.get(rel)
    if not isinstance(found, dict) or found.get("blob") != blob:
        return []
    out = []
    for link in found.get("links") or []:
        path, name = link.get("path") or "", link.get("name") or ""
        if not path or not sha(path):
            out.append(LINK_MISSING.format(name=name or basename(path)))
            continue
        if path in alike:
            out.append(LINK_ALIKE.format(name=basename(path), kept=basename(alike[path])))
        size = ((links.get("files") or {}).get(path) or {}).get(sha(path))
        due = size is not None and (link.get("size") != size or bool(link.get("drawn") and link["drawn"] != sha(path)))
        stuck = (record.get("unredrawable") or {}).get(path)
        left = ((found.get("refused") or {}).get("links") or {}).get(path)
        if due and stuck:
            out.append(LINK_STUCK.format(layer=stuck[0], name=basename(path), why=stuck[1]))
        elif due and left and left[0] == sha(path):
            out.append(LINK_LEFT.format(name=basename(path), why=left[1]))
    return list(dict.fromkeys(out))


def name_note(card: Optional[dict], site: dict, rel: str) -> Optional[str]:
    """
    The name flag's note: the website's name against the printed title (exact), the title's file form against the file
    name (file_stem, small words' case aside, MARKS on neither side: owner 2026-11-11); None when they agree, when they
    are the names a person marked intended (site's names_ok), for a second picture (a marked card with its own PSD is
    checked: picture_only) or without the card's data. The data keeps no title equal to the file's name (none read
    either): the file's name stands for it, so a file name holding . : [ ] ... still differs.

    Args:
        card: The card in stats.json (parsed_values: the PSD's title under a website one)
        site: Its Card Edits entry (a name there is the website's)
        rel: Its PSD's repo path
    """
    if not card or picture_only(card) or card.get("variant_of"):
        return None
    parsed, stem = card.get("parsed_values") or {}, splitext(basename(rel))[0]
    title = parsed["name"] if "name" in parsed else card.get("display_name")
    printed = title or card_name(rel)
    shown = site["name"] if isinstance(site.get("name"), str) and site["name"].strip() else printed
    if site.get(NAMES_OK) == [shown, printed, stem]:
        return None
    unmarked = lambda text: "".join(c for c in text if c not in MARKS)
    off = small_case(file_stem(unmarked(printed))) != small_case(unmarked(stem))
    if shown == printed:
        return NAME_FILE.format(printed=printed, file=basename(rel)) if off else None
    return NAME_BOTH.format(printed=printed, site=shown, file=basename(rel)) if off else NAME_SITE.format(site=shown, printed=printed)


def stat_notes(data: Optional[dict], site=()) -> list:
    """CardValidator's stat notes on the data (a stat not read, one above 20; Card sync only prints them), a sentence
    per creature (Chris & Jordi 11-11: HP 26, no DEF, ATK or SPD); none for a stat the website sets or answered there
    (problems_ok, allow_high_stats), nor for NO_STATS (NO_STATS_NOTE)."""
    card = data_card(data) if data and "creatures" not in site else None
    out = []
    for n, stats in enumerate([one for one in card.creatures or [card.stats] if one] if card else ()):
        said = CardValidator.validate(replace(card, stats=stats))
        values = {STAT_NAMES[stat]: getattr(stats, DATA_STATS[stat]) for stat in STAT_ORDER if stat not in site}
        missing = [stat for stat in values if f"{stat} NOT FOUND" in said]
        high = [f"{stat} {value}" for stat, value in values.items() if "STATS TOO HIGH" in said and value > STAT_LIMIT]
        whose = f"creature {n + 1}'s" if card.creatures else "its"
        parts = []
        if missing:
            listed = ", ".join(missing[:-1]) + (" or " if len(missing) > 1 else "") + missing[-1]
            parts.append(f"no {listed} is read off {whose} bars")
        if high:
            parts.append(f"{whose} {' and '.join(high)} {'is' if len(high) == 1 else 'are'} above {STAT_LIMIT}")
        if parts:
            text = " and ".join(parts)
            out.append(STAT_DATA_NOTE.format(text[0].upper() + text[1:], "set them" if missing
                                             else f"mark them 'above {STAT_LIMIT} is intended'"))
    return out


def flags(record: dict, data: Optional[dict], site=(), linked=(), name: Optional[str] = None) -> dict:
    """{"hand", "bars", "name": note or None} of a record against the card's data (linked: link_notes; name: name_note);
    no stat read (the parser's NO_STATS, gone once all four have website values) is a hand note, so are stat_notes."""
    lost = [NO_STATS_NOTE] if any(p.startswith(NO_STATS) for p in (data or {}).get("problems") or ()) else []
    hand = ((mismatches(record, data, site) if data else []) + lost + stat_notes(data, site)
            + list(record.get("notes") or []) + list(linked))
    return {"hand": " ".join(hand) or None, "bars": record.get("bars"), "name": name}


# ========================
# The file
# ========================
def load(path: str) -> dict:
    """db/card_checks.json, {"version", "cards": {PSD blob: record}, "cleared": {PSD path: flags' psd}}; empty when new."""
    if not exists(path):
        return {"version": VERSION, "cards": {}, "cleared": {}}
    with open(path, encoding="utf-8") as fh:
        return json_load(fh)


def psd_steps(db: str) -> dict:
    """db/changelog's PSD changes by path, in order: [(old blob, new blob, a sweep's)] (art and changed events; sweep:
    card_data.mark_sweeps)."""
    found = []
    for path in sorted(glob(join(db, CHANGELOG, "*.jsonl"))):
        with open(path, encoding="utf-8") as fh:
            found += [e for e in map(loads, filter(str.strip, fh)) if e.get("kind") in ("art", "changed")]
    steps: dict = {}
    for e in sorted(found, key=lambda e: e.get("seq", 0)):
        blob = e.get("blob") or ()
        if len(blob) == 2 and all(blob) and e.get("path"):
            steps.setdefault(e["path"], []).append((blob[0], blob[1], bool(e.get("sweep"))))
    return steps


def by_person(steps: list, mark: str) -> bool:
    """A change no sweep made since the PSD blob mark (psd_steps' for its path): after the last step onto the mark, else
    from the first off it; none known: False (unknown never clears)."""
    onto = [n for n, (_, new, _) in enumerate(steps) if new.startswith(mark)]
    off = [n for n, (old, _, _) in enumerate(steps) if old.startswith(mark)]
    start = onto[-1] + 1 if onto else off[0] if off else len(steps)
    return any(not sweep for _, _, sweep in steps[start:])


def stats_of(db: str) -> dict:
    """db/stats.json's cards."""
    with open(join(db, STATS_JSON), encoding="utf-8") as fh:
        return json_load(fh)["cards"]


def text_of(checks: dict) -> str:
    """The file's text, one record a line."""
    cards = ",\n".join(f"{dumps(sha)}: {dumps(checks['cards'][sha], ensure_ascii=False, sort_keys=True)}" for sha in sorted(checks["cards"]))
    return (f'{{"version": {VERSION},\n"cleared": {dumps(checks.get("cleared") or {}, ensure_ascii=False, sort_keys=True)},\n'
            f'"cards": {{\n{cards}\n}}}}\n')


def png_key(snapshot: Snapshot, rel: str) -> str:
    """A record's "png": its PNG's blob (8 hex digits), its picture-only duplicates' after it; a change checks it again."""
    png = snapshot.png_for(rel)[0]
    return ",".join([snapshot.sha(png)[:8] if png else ""]
                    + [snapshot.sha(path)[:8] for path in snapshot.dup_pictures().get(rel, [])])


def to_check(snapshot: Snapshot, checks: dict, everything: bool = False, only=(), shard: tuple = (0, 1)) -> list:
    """The card PSDs to check: no result for the blob, or for its PNG (and duplicates); only: card keys."""
    out = []
    for key, rel in sorted(snapshot.psds.items(), key=lambda item: item[1]):
        sha = snapshot.sha(rel)
        record = checks["cards"].get(sha)
        stale = record is None or record.get("png") != png_key(snapshot, rel)
        if (key in only if only else everything or stale) and int(sha[:8], 16) % shard[1] == shard[0]:
            out.append(rel)
    return out


def plate_blobs(snapshot: Snapshot, rels: list, branch: dict, checks: dict) -> dict:
    """{PSD path: its published plates file's blob}: its PSD blob's on the branch (card_plates.on_branch), else that of
    a blob the checks file (load()) still holds under the card's name (pushed since: publish drops it after the run);
    none without."""
    named: dict = {}
    for blob, record in checks["cards"].items():
        named.setdefault(record.get("card"), []).append(blob)
    out = {}
    for rel in rels:
        found = next((branch[blob] for blob in [snapshot.sha(rel), *named.get(card_name(rel), [])] if blob in branch), None)
        if found:
            out[rel] = found
    return out


def blobs_of(snapshot: Snapshot, rels: list, plates: Optional[dict] = None) -> list:
    """The blobs check_card reads (one fetch, no REST read a card), shared first: the chart and manifest (a card read as
    it lands waits for none at the end) and the type probe's Types/ icons (Context.types), then each card's PSD, PNG,
    numbered PNGs, duplicates and published plates file (plates: plate_blobs)."""
    if not rels:
        return []
    plates = plates or {}
    shas = [snapshot.sha(path) for path in snapshot.tree if path in (psd_edit.STATUS_CHART, ICON_MANIFEST_PATH)]
    shas += [snapshot.sha(path) for path in snapshot.tree if dirname(path) == card_bake.TYPES_DIR
             and splitext(basename(path))[0].lower() in card_plates.PROBE_TYPES and path.lower().endswith(".png")]
    for rel in rels:
        png, numbered = snapshot.png_for(rel)
        shas += [snapshot.sha(path) for path in [rel, png, *numbered, *snapshot.dup_pictures().get(rel, [])] if path]
        shas += [plates[rel]] if rel in plates else []
    return list(dict.fromkeys(shas))


def refresh(checks: dict, snapshot: Snapshot, stats: dict, edits: CardEdits, links: Optional[dict] = None,
            steps: Optional[dict] = None) -> None:
    """Every record's "hand", "bars", "name" and "card" against the data, the tree and the links (db/links.json: a pushed
    file clears its note), the records of PSDs gone from the tree out, and the people's flags that went: set on another
    PSD than the card's, changed since by more than sweeps (steps: psd_steps), whose checks are clean (build_site leaves
    them out)."""
    own = [card for card in stats.values() if not picture_only(card) and not card.get("variant_of")]    # one a PSD
    cards = {card.get("blob_sha"): card for card in own if card.get("blob_sha")}
    by_path = {card.get("path"): card for card in own}
    blobs = {snapshot.sha(rel): key for key, rel in snapshot.psds.items()}
    checks["cards"] = {sha: record for sha, record in checks["cards"].items() if sha in blobs}
    def sha(path: str) -> str:
        return snapshot.sha(path) if path in snapshot.tree else ""
    alike = look_alikes(links, sha, snapshot.tree) if links else {}
    for blob, record in checks["cards"].items():
        rel, site = snapshot.psds[blobs[blob]], edits.cards.get(blobs[blob]) or {}
        linked = link_notes(rel, blob, links, sha, alike, record) if links else []
        record.update(flags(record, cards.get(blob), site, linked, name_note(by_path.get(rel), site, rel)),
                      card=card_name(rel))       # a renamed file's record follows it
    was, cleared = checks.get("cleared") or {}, {}
    for key, entry in edits.cards.items():
        mark, rel = (entry.get("flags") or {}).get("psd"), snapshot.psds.get(key)
        if not mark or not rel:
            continue
        record = checks["cards"].get(snapshot.sha(rel))
        clean = (record is not None and not record["hand"] and not record["bars"] and not record.get("name")
                 and not snapshot.sha(rel).startswith(mark)
                 and by_person((steps or {}).get(rel, []), mark))
        if clean or was.get(rel) == mark:
            cleared[rel] = mark                 # gone stays gone though the checks speak again; a new flag starts over
    checks["cleared"] = cleared


# ========================
# Public API Functions
# ========================
_worker: list = []


def _start(repository: str, clone: str, head: str, plates: dict, work: str) -> None:
    token_from_env()                            # a blob the clone lacks comes by REST
    card_bake.exit_with_parent()
    _worker[:] = [context(repository, clone, head)]
    _worker[0].plates, _worker[0].work = plates, work


def _one(rel: str) -> tuple:
    """(rel, record, seconds), or the error line in the record's place: one card never loses the others."""
    started = perf_counter()
    try:
        return rel, check_card(_worker[0], rel), perf_counter() - started
    except Exception as error:                  # noqa: BLE001 - it is checked again by the next run
        return rel, f"{type(error).__name__}: {error}", perf_counter() - started


def run(rels: list, repository: str, clone: str, head: str, workers: int, minutes: float, out: str,
        plates: Optional[dict] = None) -> dict:
    """check_card over rels in worker processes, for at most this long; {blob: record}, written to out as it grows
    (every SAVE_EVERY s and at the end: a record's plate is ~18 KB). plates: plate_blobs'."""
    snapshot = local_snapshot(repository, clone, head)
    found, started, saved = {}, perf_counter(), perf_counter()
    work = mkdtemp(prefix="card-checks_", dir=environ.get(card_bake.WORK_ENV) or None)    # the workers' Types/

    def save() -> None:
        nonlocal saved
        if found:
            with open(out, "w", encoding="utf-8") as fh:
                fh.write(dumps(found, ensure_ascii=False))
        saved = perf_counter()

    try:
        with ProcessPoolExecutor(workers, initializer=_start, initargs=(repository, clone, head, plates or {}, work)) as pool:
            jobs = [pool.submit(_one, rel) for rel in rels]
            for n, job in enumerate(as_completed(jobs), 1):
                rel, record, seconds = job.result()
                print(f"{n}/{len(rels)} {rel}: {record if isinstance(record, str) else 'done'} ({seconds:.1f} s)", flush=True)
                if isinstance(record, dict):
                    found[snapshot.sha(rel)] = {**record, "seconds": round(seconds, 1)}
                    if perf_counter() - saved >= SAVE_EVERY:
                        save()
                if perf_counter() - started > minutes * 60:
                    print(f"out of time: {len(rels) - n} cards wait for the next run", flush=True)
                    save()                      # before the pool waits for the cards still running
                    for left in jobs:
                        left.cancel()
                    break
    finally:
        save()
        rmtree(work, ignore_errors=True)
    return found


def main(args: Optional[list] = None) -> int:
    """The command line (module docstring)."""
    parser = ArgumentParser(prog="python -m commands.card_checks", description="Automatic card flags")
    parser.add_argument("action", choices=("list", "run", "save"))
    parser.add_argument("results", nargs="*", help="save: run's files")
    parser.add_argument("--clone", required=True, help="a checkout of the card repo (blobless is enough)")
    parser.add_argument("--db", required=True, help="the card data's db/")
    parser.add_argument("--head", default="", help="the commit (default: the clone's HEAD)")
    parser.add_argument("--repo", default=CARD_REPO)
    parser.add_argument("--all", action="store_true", help="every card, not only the PSDs without a result")
    parser.add_argument("--cards", default="", help="only these cards (comma separated)")
    parser.add_argument("--shard", default="0/1", help="i/n: this share of the cards")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--minutes", type=float, default=50)
    parser.add_argument("--out", default="", help="run: where its results go")
    options = parser.parse_args(list(argv[1:] if args is None else args))
    if options.action == "run" and not options.out:
        parser.error("run needs --out")
    token_from_env()
    snapshot = local_snapshot(options.repo, options.clone, options.head)
    path = join(options.db, CHECKS_JSON)
    checks = load(path)
    shard = tuple(int(part) for part in options.shard.split("/"))
    only = CardAuthors.keys(options.cards)
    if options.action == "save":
        for result in options.results:
            with open(result, encoding="utf-8") as fh:
                checks["cards"].update({sha: {k: v for k, v in record.items() if k not in ("seconds", "plate")}
                                        for sha, record in loads(fh.read()).items()})
        stats = stats_of(options.db)
        text = snapshot.fetch(snapshot.sha(EDITS_PATH)).decode("utf-8") if EDITS_PATH in snapshot.tree else "{}"
        links = {}
        if exists(join(options.db, LINKS_JSON)):
            with open(join(options.db, LINKS_JSON), encoding="utf-8") as fh:
                links = json_load(fh)
        refresh(checks, snapshot, stats, CardEdits.parse(text), links, psd_steps(options.db))
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text_of(checks))
        print(f"{len(checks['cards'])} records, {sum(1 for r in checks['cards'].values() if r.get('hand'))} hand, "
              f"{sum(1 for r in checks['cards'].values() if r.get('bars'))} bars, "
              f"{sum(1 for r in checks['cards'].values() if r.get('name'))} name")
        return 0
    rels = to_check(snapshot, checks, options.all, only, shard)
    plates = plate_blobs(snapshot, rels, card_plates.on_branch(options.clone), checks) if rels else {}
    if options.action == "list":
        print("\n".join(blobs_of(snapshot, rels, plates)))
    else:
        run(rels, options.repo, options.clone, options.head, options.workers, options.minutes, options.out, plates)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# ========================
# Module Exports
# ========================
__all__ = [
    'SPARSE_FILES',
    'VERSION',
    'ability_room',
    'blobs_of',
    'by_person',
    'check_card',
    'context',
    'drawn_read',
    'drawn_reads',
    'flags',
    'link_notes',
    'load',
    'look_alikes',
    'main',
    'mismatches',
    'name_note',
    'plate_blobs',
    'png_key',
    'printed',
    'psd_steps',
    'read_picture',
    'read_row',
    'refresh',
    'run',
    'swapped',
    'text_of',
    'to_check',
    'unredrawable',
]
