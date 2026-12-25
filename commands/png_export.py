"""
Guard 1 of the push guards (docs/Campaigns/PUSH_GUARDS.md section 5): a card PSD pushed without its PNG gets the PNG the
bake would make (owner, 2026-10-22). The fork renders the changed layers' box of the old and the new PSD
(psd_edit.render_region, the card's ICC export mode by icc_vote, or with no stored image by the same vote over the
renders) and the old PNG takes the new render's pixels where it differs from the old one (psd_edit.merge_png), gated as
the bake is (the PNG's shape, the baseline's parity). Photoshop's stored composite is never written: it is only a cross-check that can
refuse (the old PNG outside the change, the drawn change against Photoshop's own image). A PSD without one (Maximize
Compatibility off: every card since the 11-07 pass, G2) gets its PNG under the bake's own gates alone: the baseline and
every text the parser reads differently (its record changed) drawn with a change; the
Export is `unchecked`, never told (owner 2026-11-07: soft notes are no issue). Its text blends and ICC vote come from
the render record (psd_edit.use_record: open_psd's rel). Beside its PNG with at most KEPT_PX px past BESIDE_CUT it
keeps the PNG. A refusal is data (an Export with outcome "refused" and the line card makers read).
As the bake (owner, 2026-10-23), the bot's drawing refuses only past psd_edit.PARITY_FLOOR; a miss of the bar under it is
written and told (Export.misses). A card drawn whole (new, or beside its PNG) is held to the floor per text and stat
box too, and a text box drawn blank refuses (the bake's blank render). A stale old PNG
(Photoshop's own image against it, G5) and a change the bot cannot see (G6_UNSEEN) still refuse: no psd-tools fix can
draw those.

    export(old_psd, new_psd, old_png, numbered) -> Export   a PSD pushed without its PNG (gates G2-G8); old None: a new
                                                             PSD beside an existing PNG
    shows(png, psd, other) -> bool                           the PNG shows psd rather than other (G2's burst anchor)
    export_new(new_psd) -> Export                            a new PSD with no PNG (5.5)
    png_check(psd, png) -> dict                              R10: a PNG against its PSD (its stored image, else the render)
    changed_layers(old, new) -> (box, n)                     the layer records that really changed
    photoshop_saved(old, new) -> bool                        a new xmpMM:InstanceID and a later xmp:MetadataDate
    recompress(data, minimum, floor, old=) -> bytes or None  the PNG banded (a preview's: oxipng), checked, or None
    deflated(data) -> bytes                                  a STORED PNG band() couldn't take, at DEFLATED
    band(data, old) -> bytes or None                         the PNG deflated in BAND-row bands (git deltas a change);
                                                             old (the file it replaces): its unchanged bands kept
    use_cores(count), share(workers)                         band()'s threads: a pool worker's share of the cores
    same_png(a, b) -> bool                                   the same image: size, RGBA pixels and every chunk but text

Every PNG the guards and the bake write is recompressed losslessly (owner, 2026-10-23; Photoshop's exports measured 4.8x
too big): text chunks (Photoshop's XMP) stripped, a fully opaque card saved as RGB (owner, 2026-10-24;
docs/Finished/session-2026-10-25/SMALLER_PNG_PUSHES.md), deflated in BAND-row bands so an unchanged band is the same
bytes in the next version and git stores a small change small (owner, 2026-11-11). No oxipng needed; previews: oxipng's.

No Discord, network or config.
"""
import hashlib
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from contextlib import nullcontext
from io import BytesIO
from os import cpu_count
from re import search
from shutil import which
from struct import pack, unpack
from subprocess import DEVNULL, SubprocessError, run as run_process
from tempfile import TemporaryDirectory
from time import process_time
from typing import Callable, Optional

import numpy as np
from PIL import Image
from psd_tools import PSDImage
from psd_tools.api.pil_io import post_process
from psd_tools.constants import ColorMode, Resource, Tag

import commands.psd_edit as psd_edit
from commands.psd_parser import TITLE_REGION_RATIO, hidden_tags, layer_tag, picture_numbers, variant_view
from commands.psd_regions import fx_pad, stat_rows

# ========================
# Configuration
# ========================
TOL = 2                                         # |diff| a pixel may show and still be unchanged (ICC rounding)
BESIDE_CUT = 8                                  # new PSD beside its PNG: within this, the PNG is current (owner)
KEPT_PX = 300                                   # G2 beside: px past BESIDE_CUT up to which the PNG is kept (fork noise)
VOLATILE = (b"shmd", b"SoLd", b"SoLE", b"PlLd", b"TySh", b"lnsr", b"luni")   # rewritten by saves or linking; luni: a name
DILATE = 8                                      # px around a duplicate PNG's toggled area (5.4)
FX_EXTRA = 2                                    # px beyond fx_pad around a changed layer
OUTCOMES = ("re-exported", "current", "refused", "error")
EXPORT = "export it in Photoshop"               # every refusal ends so (owner, 2026-10-22)
G2_PROFILE = "PNG not made: the PSD's colour profile changed, and it has no stored image to check the bot's drawing; " + EXPORT
G2_BLANK = "PNG not made: the bot draws nothing for {what} (and the PSD has no stored image to check it against); " + EXPORT
G2_MODE = "PNG not made: the PSD is not 8-bit RGB, so the bot cannot check its drawing; " + EXPORT
G2_DRAW = "PNG not made: the bot cannot draw {what}'s knockout or Transparency Shapes Layer as Photoshop does; " + EXPORT
UNDRAWN = "the bot cannot draw {what}'s knockout or Transparency Shapes Layer as Photoshop does"   # png_check's (kept)
G5 = "PNG not made: the PSD and its old PNG already disagreed outside your change ({bad:.1f}% of pixels); " + EXPORT
G5_IN = "PNG not made: the PSD and its old PNG already disagreed where you changed it ({bad:.1f}% of pixels); " + EXPORT
G6_BASE = ("PNG not made: the bot cannot draw this part of the card as its old PNG shows it ({bad:.1f}% of pixels "
           "differ); " + EXPORT)
G6 = "PNG not made: the bot's drawing of your change does not match the PSD's own image ({bad:.1f}% of pixels); " + EXPORT
G6_UNSEEN = "PNG not made: the PSD's own image changed where the bot sees no layer change; " + EXPORT
G6_STALE = "PNG not made: the PSD's stored image no longer shows its layers (it was not saved by Photoshop); " + EXPORT
G6_NEW = "PNG not made: the bot's drawing of the new PSD does not match its own image ({bad:.1f}% of pixels); " + EXPORT
G6_BOX = "PNG not made: the bot's drawing of {what} does not match the PSD's own image ({bad:.1f}% of pixels there); " + EXPORT
G6_BLANK = "PNG not made: the bot draws nothing for {what}, which the PSD's own image shows; " + EXPORT
G7 = "PNG not made: the card changed size; " + EXPORT
G8 = "{name} not updated: re-export it in Photoshop"
UNTAGGED = "{name} not updated: tag its picture in the PSD"   # a NameN.png of no variant tag
HIDDEN = "picture {n} can't show {layers}: the hidden {groups} no tag"   # R12 (psd_parser.hidden_tags)
MISSED = {"baseline": "the old PSD drawn against the old PNG", "cross": "against the PSD's own image"}   # miss_notes' boxes
RECOMPRESS_MIN = 0.03                           # a pushed PNG is banded when this much smaller (ours; 10% kept 30 of oxipng's 45)
RECOMPRESS_BYTES = 65536                        # and at least this many bytes smaller: a tiny saving is not worth a commit
OXIPNG_LEVEL = 2                                # oxipng's default preset (4.8x on Photoshop's exports; level 4 adds 1%)
OXIPNG_TIMEOUT = 120                            # seconds per PNG: oxipng keeps its best so far
OXIPNG = "oxipng"                               # the CLI (10.2.1: the Actions' cards-python, brew on the Mac)
TEXT_CHUNKS = (b"iTXt", b"tEXt", b"zTXt")       # stripped: Photoshop's XMP (owner 2026-10-24); colour chunks kept
OXIPNG_FLAGS = ("-q", "--force", "-o", str(OXIPNG_LEVEL), "--nb", "--np", "--ng", "--timeout", str(OXIPNG_TIMEOUT))
SIGNATURE = b"\x89PNG\r\n\x1a\n"
BAND = 64                                       # rows a band: its own IDAT, ending in a full flush (owner 2026-11-11)
BAND_LEVEL = 8                                  # band()'s zlib level, Z_FILTERED (memLevel 9): smaller and faster than 9
DEFLATES = 4                                    # band()'s threads at most (numpy and zlib free the GIL)
FLUSH = b"\x00\x00\xff\xff"                     # the empty stored block a full flush ends with
PIXEL_BYTES = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}    # a pixel's bytes at bit depth 8, by colour type
STORED = 0                                      # zlib level of a PNG band() deflates again right after (encode, a bake)
DEFLATED = 6                                    # PIL's default: such a PNG band() can't take is saved at it (not 8-11 MB)
_cores = [cpu_count() or 1]                     # band()'s cores: a pool worker's share (use_cores)


# ========================
# Data
# ========================
@dataclass
class Export:
    """One card's guard-1 verdict."""
    outcome: str                                # one of OUTCOMES
    why: str = ""                               # the refusal line (card makers read it), or the error
    gate: str = ""                              # G2..G8 for a refusal
    image: Optional[Image.Image] = None         # the new PNG's pixels (re-exported)
    data: bytes = b""                           # the new PNG file
    changed_px: int = 0                         # |F|: pixels the fork's render moved past TOL
    box: Optional[tuple] = None                 # F's bbox (x0, y0, x1, y1)
    icc: str = ""                               # "converted", "raw" or "as stored"
    vote: Optional[tuple] = None                # psd_edit.icc_vote over the old pair
    writer: str = ""                            # "photoshop", "tool" (no new XMP stamp) or "new" (no old PSD)
    numbers: dict = field(default_factory=dict) # the gates' measures
    misses: dict = field(default_factory=dict)  # "baseline" / "cross" / a box: a measure past the bar, under the floor (told)
    numbered: dict = field(default_factory=dict)   # numbered PNG path -> (bytes, "") or (b"", refusal line)
    unchecked: bool = False                     # no stored composite (G2): the bake's own gates alone (never told)
    pictures: list = field(default_factory=list)   # the variant tags' pictures made as their own (render_picture)


# ========================
# Pixels
# ========================
def _diff(a: Image.Image, b: Image.Image) -> np.ndarray:
    """Per-pixel max |a - b| over the channels, both over white."""
    return psd_edit._px_diff(a, b).astype(np.int16)


def _stats(diff: np.ndarray) -> dict:
    """bad_pct, mean, max over a 1-D or 2-D diff; {"px": 0} when empty."""
    if diff.size == 0:
        return {"px": 0, "bad_pct": 0.0, "mean": 0.0, "max": 0}
    return {"px": int(diff.size), "bad_pct": round(float((diff > psd_edit.PARITY_THRESH).mean() * 100), 4),
            "mean": round(float(diff.mean()), 4), "max": int(diff.max())}


def _within(measured: dict) -> bool:
    return psd_edit._within_bar(measured)


def _drawn(result: "Export", key: str) -> bool:
    """The bot's drawing over numbers[key]: False past the floor (refuse); a miss of the bar under it is kept in misses."""
    measured = result.numbers[key]
    if psd_edit._past_floor(measured):
        return False
    if measured.get("px", 1) and not _within(measured):
        result.misses[key] = measured
    return True


def _boxes(psd: PSDImage) -> list:
    """The text and stat boxes of a card drawn whole (the bake's edit boxes): (what, layer, box) per visible, non-empty
    type layer drawn at some opacity, and per stat row (psd_regions.stat_rows), padded as changed_layers pads."""
    found = [(f"the {layer.name.strip() or 'untitled'} text", layer, layer.bbox) for layer in psd.descendants()
             if layer.kind == "type" and layer.is_visible() and layer.opacity]
    for stat, rows in stat_rows(psd).items():
        found += [(f"the {stat} row" + (f" {n + 1}" if len(rows) > 1 else ""), group, bbox)
                  for n, (group, _, bbox) in enumerate(rows) if bbox and group.is_visible()]
    out, seen = [], {}
    for what, layer, (x0, y0, x1, y1) in found:
        if x1 <= x0 or y1 <= y0:                # an empty text layer draws nothing in Photoshop either
            continue
        pad = fx_pad(layer) + FX_EXTRA
        box = (max(0, x0 - pad), max(0, y0 - pad), min(psd.width, x1 + pad), min(psd.height, y1 + pad))
        if box[2] > box[0] and box[3] > box[1]:
            seen[what] = seen.get(what, 0) + 1
            out.append((what if seen[what] == 1 else f"{what} ({seen[what]})", layer, box))
    return out


def _ink(layer, box: tuple) -> Optional[np.ndarray]:
    """A text layer's letters as Photoshop rasterized them (alpha past psd_edit.INK_ALPHA), a box-sized mask; None
    without stored pixels."""
    alpha = psd_edit._alpha(layer)
    if alpha is None:
        return None
    lx0, ly0 = layer.bbox[:2]
    x0, y0, x1, y1 = max(box[0], lx0), max(box[1], ly0), min(box[2], lx0 + alpha.shape[1]), min(box[3], ly0 + alpha.shape[0])
    mask = np.zeros((box[3] - box[1], box[2] - box[0]), bool)
    if x1 > x0 and y1 > y0:
        mask[y0 - box[1]:y1 - box[1], x0 - box[0]:x1 - box[0]] = alpha[y0 - ly0:y1 - ly0, x0 - lx0:x1 - lx0] > psd_edit.INK_ALPHA
    return mask


def _boxes_drawn(result: "Export", psd: PSDImage, image: Image.Image, render: Image.Image, truth: Image.Image,
                 icc: bool) -> bool:
    """
    A card drawn whole, per text and stat box against Photoshop's image (review 2026-10-23: over the whole card a blank
    text box stays under the floor). False past the floor, or for a missed text box drawn blank: more than the floor of
    its letters' own pixels (_ink) off, and hiding the layer moves no pixel of the render (the bake's blank render; a
    layer covered by a copy moves none either, but its letters show). A miss under it is kept in misses, the whole
    card's then dropped.
    """
    diff, boxes, missed = _diff(image, truth), result.numbers.setdefault("boxes", {}), {}
    for what, layer, box in _boxes(psd):
        x0, y0, x1, y1 = box
        measured = boxes[what] = _stats(diff[y0:y1, x0:x1])
        if _within(measured):
            continue
        if psd_edit._past_floor(measured):
            _refuse(result, G6_BOX.format(what=what, bad=measured["bad_pct"]), "G6")
            return False
        ink = _ink(layer, box) if layer.kind == "type" else None
        if ink is not None and ink.any():
            measured["ink"] = _stats(diff[y0:y1, x0:x1][ink])
        if "ink" in measured and psd_edit._past_floor(measured["ink"]):
            was = layer.visible
            layer.visible = False
            try:
                hidden = _render(psd, box, icc, result.numbers)
            finally:
                layer.visible = was
            if not (_diff(hidden, render.crop(box)) > TOL).any():
                measured["blank"] = True
                _refuse(result, G6_BLANK.format(what=what), "G6")
                return False
        missed[what] = measured
    if missed:
        result.misses = missed
    return True


def composite(psd: PSDImage) -> Optional[Image.Image]:
    """
    Photoshop's stored composite in the PSD's own values.

    Returns:
        RGB or RGBA of the canvas size; None without one, past 8-bit RGB, or another size
    """
    if psd.color_mode != ColorMode.RGB or psd.depth != 8 or not psd.has_preview():
        return None
    image = psd.topil(apply_icc=False)
    if image is None or image.mode not in ("RGB", "RGBA") or image.size != (psd.width, psd.height):
        return None
    return image


def convert(psd: PSDImage, image: Image.Image, icc: bool) -> Image.Image:
    """The composite as exported: converted to sRGB by a foreign embedded profile when icc, else as stored."""
    profile = psd_edit.foreign_profile(psd)
    return post_process(image, None, profile) if icc and profile is not None else image


def icc_mode(psd: PSDImage, icc: bool) -> str:
    return "as stored" if psd_edit.foreign_profile(psd) is None else ("converted" if icc else "raw")


def like_mode(image: Image.Image, mode: str) -> Image.Image:
    """image in mode: RGBA -> RGB composites over white (what a flattened export shows), RGB -> RGBA is opaque."""
    if image.mode == mode:
        return image
    if image.mode == "RGBA" and mode == "RGB":
        return Image.fromarray(psd_edit._flat(image), "RGBA").convert("RGB")   # drops alpha, one copy
    return image.convert(mode)


def dilate(mask: np.ndarray, reach: int) -> np.ndarray:
    """A square dilation by reach px (separable shifts, no scipy)."""
    out = mask.copy()
    for axis in (0, 1):
        grown = out.copy()
        for step in range(1, reach + 1):
            for shift in (step, -step):
                moved = np.roll(out, shift, axis=axis)
                if shift > 0:
                    (moved[:shift] if axis == 0 else moved[:, :shift])[...] = False
                else:
                    (moved[shift:] if axis == 0 else moved[:, shift:])[...] = False
                grown |= moved
        out = grown
    return out


def _bbox(mask: np.ndarray) -> Optional[tuple]:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def encode(image: Image.Image, like: Optional[Image.Image], old: Optional[bytes] = None) -> bytes:
    """The PNG file: like's colour chunks kept (psd_edit.save_png), banded (recompress, whatever its size; old: the
    file it replaces, band's); saved STORED for band(), at DEFLATED when band() can't take it."""
    def saved(level: int) -> bytes:
        buf = BytesIO()
        if like is not None:
            psd_edit.save_png(image, buf, like, level)
        else:
            image.save(buf, "PNG", compress_level=level)
        return buf.getvalue()
    return recompress(saved(STORED), None, old=old) or saved(DEFLATED)


def deflated(data: bytes) -> bytes:
    """A STORED PNG band() couldn't take, saved again at DEFLATED with its own colour chunks (psd_edit.save_png)."""
    image = Image.open(BytesIO(data))
    image.load()
    buf = BytesIO()
    psd_edit.save_png(image, buf, image, DEFLATED)
    return buf.getvalue()


# ========================
# Lossless recompression (owner, 2026-10-23)
# ========================
def _strip(data: bytes) -> list:
    """The chunks stripped: TEXT_CHUNKS, and sRGB when the file has none (oxipng would turn an sRGB iCCP into one)."""
    try:
        has_srgb = any(kind == b"sRGB" for kind, _ in _chunks(data))
    except ValueError:
        has_srgb = True
    return list(TEXT_CHUNKS) + ([] if has_srgb else [b"sRGB"])


def _cli(data: bytes, keep_colour: bool) -> Optional[bytes]:
    """The oxipng CLI's file (OXIPNG_FLAGS), None when it fails."""
    with TemporaryDirectory(prefix="oxipng_") as tmp:
        src, dst = f"{tmp}/in.png", f"{tmp}/out.png"
        with open(src, "wb") as fh:
            fh.write(data)
        flags = OXIPNG_FLAGS + ("--strip", b",".join(_strip(data)).decode()) + (("--nc",) if keep_colour else ())
        try:
            done = run_process([OXIPNG, *flags, "--out", dst, src], stdin=DEVNULL, capture_output=True,
                               timeout=OXIPNG_TIMEOUT + 60)
            if done.returncode != 0:
                return None
            with open(dst, "rb") as fh:
                return fh.read()
        except (OSError, SubprocessError):
            return None


def _all(data: bytes) -> list:
    """[(type, payload, the chunk's bytes)] of a PNG file; raises ValueError when it is not one."""
    if not data.startswith(SIGNATURE):
        raise ValueError("not a PNG")
    out, i = [], len(SIGNATURE)
    while i + 8 <= len(data):
        size, kind = unpack(">I4s", data[i:i + 8])
        if i + 12 + size > len(data):
            raise ValueError("truncated chunk")
        out.append((kind, data[i + 8:i + 8 + size], data[i:i + 12 + size]))
        i += 12 + size
        if kind == b"IEND":
            break
    return out


def _chunks(data: bytes) -> list:
    """[(type, payload)] of a PNG file but its image data (IDAT); raises ValueError when it is not one."""
    return [(kind, payload) for kind, payload, _ in _all(data) if kind != b"IDAT"]


def _meaning(kind: bytes, payload: bytes):
    """A chunk as read (oxipng re-deflates iCCP, zTXt and compressed iTXt): their decompressed content, else the bytes.
    An ICC profile is its data: oxipng names every one "icc" (the name is a label no reader uses; PIL drops it)."""
    if kind == b"iCCP":
        _, _, rest = payload.partition(b"\0")
        return rest[:1], zlib.decompress(rest[1:])
    if kind == b"zTXt":
        name, _, rest = payload.partition(b"\0")
        return name, rest[:1], zlib.decompress(rest[1:])
    if kind == b"iTXt":
        name, _, rest = payload.partition(b"\0")
        flag, method, rest = rest[:1], rest[1:2], rest[2:]
        language, _, rest = rest.partition(b"\0")
        translated, _, text = rest.partition(b"\0")
        return name, flag, method, language, translated, zlib.decompress(text) if flag == b"\x01" else text
    return payload


def _pixels(data: bytes, rgba: bool = False) -> tuple:
    image = Image.open(BytesIO(data))
    image.load()
    return image.mode, image.size, np.asarray(image.convert("RGBA") if rgba else image)


def _header(data: bytes) -> tuple:
    """IHDR's (width, height, bit depth, colour type); raises ValueError when it is not one."""
    if len(data) < 33 or data[12:16] != b"IHDR":
        raise ValueError("no IHDR")
    return unpack(">IIBB", data[16:26])


def same_png(a: bytes, b: bytes) -> bool:
    """
    Whether two PNG files are the same image: the same size and bit depth, the same pixels read as RGBA (an opaque RGBA
    and its RGB are the same: the bake and guard 1 read both), and every other chunk (colour, Exif...) the same, in the
    same order (iCCP, zTXt and compressed iTXt by their decompressed content, _meaning); text chunks (TEXT_CHUNKS) and
    the image data's deflate may differ.
    """
    def chunks(data: bytes) -> list:
        return [(k, _meaning(k, p)) for k, p in _chunks(data) if k != b"IHDR" and k not in TEXT_CHUNKS]

    try:
        (w_a, h_a, depth_a, type_a), (w_b, h_b, depth_b, type_b) = _header(a), _header(b)
        if (w_a, h_a, depth_a) != (w_b, h_b, depth_b) or (type_a != type_b and {type_a, type_b} != {2, 6}):
            return False
        if chunks(a) != chunks(b):
            return False
        rgba = type_a != type_b
        (_, size_a, pixels_a), (_, size_b, pixels_b) = _pixels(a, rgba), _pixels(b, rgba)
    except (ValueError, OSError, SyntaxError, zlib.error):     # not a PNG PIL or zlib can read
        return False
    return size_a == size_b and np.array_equal(pixels_a, pixels_b)


def optimize(data: bytes) -> Optional[bytes]:
    """
    oxipng's lossless recompression of an 8-bit PNG (the CLI): text chunks stripped, the bit depth kept,
    an opaque RGBA made RGB (any other colour type change: the file with the colour type kept). Unchecked: recompress
    checks it.

    Returns:
        The new file (maybe not smaller); None without oxipng, for a PNG not 8-bit, or when oxipng fails in any way
    """
    if not data.startswith(SIGNATURE) or data[12:16] != b"IHDR" or len(data) < 33 or data[24] != 8:
        return None                             # 16-bit: PIL reads 8 bits of it, so same_png could not tell (cards: 8)
    if not which(OXIPNG):
        return None
    out = _cli(data, False)
    if out is not None and len(out) >= 33 and out[24] == 8 and (out[25] in (2, 6) or out[25] == data[25]):
        return out
    return _cli(data, True)


def _chunk(kind: bytes, payload: bytes) -> bytes:
    return pack(">I", len(payload)) + kind + payload + pack(">I", zlib.crc32(kind + payload))


def _filtered(rows: np.ndarray, above: np.ndarray, step: int) -> bytes:
    """
    rows (uint8, a row of bytes each) filtered as PNG stores them (above: the row before them), each row by the filter
    type giving the fewest distinct byte pairs (oxipng's Bigrams; the smallest of three rules on the 776 card PNGs,
    2026-11-11): chosen from that row and the one above alone, so an unchanged band filters the same in the next
    version. Integers only: the same on every machine. Never change the rule (every card's next version would differ).
    """
    row = rows.astype(np.int16)
    up = np.vstack([above[None], rows[:-1]]).astype(np.int16)
    left, corner = np.zeros_like(row), np.zeros_like(row)
    left[:, step:], corner[:, step:] = row[:, :-step], up[:, :-step]
    guess = left + up - corner
    a, b, c = np.abs(guess - left), np.abs(guess - up), np.abs(guess - corner)
    paeth = np.where((a <= b) & (a <= c), left, np.where(b <= c, up, corner))
    each = (np.stack([row, row - left, row - up, row - ((left + up) >> 1), row - paeth]) & 255).astype(np.uint16)
    pairs = each[:, :, :-1] << 8 | each[:, :, 1:]
    pairs.sort(axis=2)
    kind = (np.diff(pairs, axis=2) != 0).sum(axis=2, dtype=np.int64).argmin(axis=0)
    out = np.empty((len(row), row.shape[1] + 1), np.uint8)
    out[:, 0], out[:, 1:] = kind, each[kind, np.arange(len(row))]
    return out.tobytes()


def use_cores(count: int) -> None:
    """band() from now on in this process filters and deflates on min(DEFLATES, count) threads (a pool worker: its
    share)."""
    _cores[0] = max(1, count)


def cores() -> int:
    """This process's cores for band() (use_cores)."""
    return _cores[0]


def share(workers: int) -> int:
    """A pool worker's cores (use_cores in its initializer)."""
    return max(1, (cpu_count() or 1) // workers)


def _deflate(raw: bytes, last: bool) -> bytes:
    """One band's raw deflate, as the one-stream file's: a full flush starts the next band afresh (no history, hash
    cleared), so the bands deflate apart with the same bytes."""
    deflate = zlib.compressobj(BAND_LEVEL, zlib.DEFLATED, -15, 9, zlib.Z_FILTERED)
    return deflate.compress(raw) + deflate.flush(zlib.Z_FINISH if last else zlib.Z_FULL_FLUSH)


def _threads(work: Callable, *bands: list) -> list:
    """work over each band's arguments, side by side on this process's threads (use_cores)."""
    count = min(DEFLATES, _cores[0], len(bands[0]))
    if count > 1:
        with ThreadPoolExecutor(count) as pool:
            return list(pool.map(work, *bands))
    return list(map(work, *bands))


def _bands(data: bytes, keep: Callable[[int, bytes], bool]) -> Optional[dict]:
    """band()'s file by its flush points: band n -> its IDAT payload, for each band keep(n, its filtered rows) takes
    (inflated one at a time); None when it is not one."""
    try:
        width, height, depth, kind = _header(data)
        parts = [payload for name, payload, _ in _all(data) if name == b"IDAT"]
    except ValueError:
        return None
    if depth != 8 or kind not in PIXEL_BYTES or data[28] or len(parts) != -(-height // BAND) \
            or not all(part.endswith(FLUSH) for part in parts[:-1]):
        return None
    inflate, stride, out = zlib.decompressobj(), 1 + width * PIXEL_BYTES[kind], {}
    try:
        for n, part in enumerate(parts):
            rows = inflate.decompress(part)
            if len(rows) != stride * min(BAND, height - n * BAND):
                return None
            if keep(n, rows):
                out[n] = part
    except zlib.error:
        return None
    return out if inflate.eof and not inflate.unused_data else None     # bytes after its end: not band()'s


def _kept(raw: list, old: Optional[bytes], header: tuple) -> dict:
    """Band n -> old's deflate of it (the stream's header and checksum off), for each band whose filtered rows raw
    has too: old a band() file of the same header (_bands), else none."""
    try:
        same = old is not None and _header(old) == header
    except ValueError:
        same = False
    bands = _bands(old, lambda n, rows: rows == raw[n]) if same else None
    end = len(raw) - 1
    return {n: part[2 if n == 0 else 0:len(part) - 4 if n == end else len(part)] for n, part in (bands or {}).items()}


def band(data: bytes, old: Optional[bytes] = None) -> Optional[bytes]:
    """
    An 8-bit PNG deflated in BAND-row bands, each its own IDAT ending in a full flush (_filtered's rows, zlib at
    BAND_LEVEL; the bands filter and deflate side by side, _threads): an unchanged band is the same bytes in the next
    version, so git deltas a small change (owner, 2026-11-11). Text chunks stripped, a fully opaque RGBA made RGB, every
    other chunk kept in place. Unchecked: recompress checks it.
    old: the file it replaces. A band whose filtered rows old's band has keeps old's deflate of it (a band deflates
    from its own rows alone), when this zlib deflates old's longest such band to the same bytes (else every band is
    deflated: old came from another zlib or level). Either way the same file.

    Returns:
        The new file (maybe not smaller); None for a PNG not 8-bit or one that cannot be read
    """
    try:
        width, height, depth, kind = _header(data)
        chunks = _all(data)
        if depth != 8 or kind not in PIXEL_BYTES:
            return None
        image = Image.open(BytesIO(data))
        image.load()
        pixels = np.asarray(image)
    except (ValueError, OSError, SyntaxError, zlib.error):
        return None
    if kind == 6 and pixels.ndim == 3 and pixels.shape[2] == 4 and all(k != b"sBIT" for k, _, _ in chunks) \
            and (pixels[:, :, 3] == 255).all():
        pixels, kind = pixels[:, :, :3], 2
    step = PIXEL_BYTES[kind]
    if pixels.size != height * width * step:
        return None
    rows = np.ascontiguousarray(pixels, np.uint8).reshape(height, width * step)
    zero, tops = np.zeros(width * step, np.uint8), range(0, height, BAND)
    raw = _threads(_filtered, [rows[top:top + BAND] for top in tops], [rows[top - 1] if top else zero for top in tops],
                   [step] * len(tops))
    last = [n == len(raw) - 1 for n in range(len(raw))]
    kept = _kept(raw, old, (width, height, 8, kind))
    probe = [max(kept, key=lambda n: len(kept[n]))] if kept else []    # old's zlib and level are ours: checked once
    todo = [n for n in range(len(raw)) if n not in kept] + probe
    made = dict(zip(todo, _threads(_deflate, [raw[n] for n in todo], [last[n] for n in todo])))
    if probe and made[probe[0]] != kept[probe[0]]:
        rest = [n for n in kept if n not in made]
        made.update(zip(rest, _threads(_deflate, [raw[n] for n in rest], [last[n] for n in rest])))
    parts = [made[n] if n in made else kept[n] for n in range(len(raw))]
    adler = 1
    for part in raw:
        adler = zlib.adler32(part, adler)
    parts[0] = zlib.compress(b"", BAND_LEVEL)[:2] + parts[0]       # the stream's header and its checksum
    parts[-1] += pack(">I", adler)
    idat, out = [_chunk(b"IDAT", part) for part in parts], [SIGNATURE]
    for name, _, whole in chunks:
        if name == b"IHDR":
            out.append(_chunk(name, pack(">IIBBBBB", width, height, 8, kind, 0, 0, 0)))
        elif name == b"IDAT":
            out, idat = out + idat, []
        elif name not in TEXT_CHUNKS:
            out.append(whole)
    return b"".join(out)


def banded(data: bytes) -> bool:
    """Whether a PNG is band()'s: by its flush points, an IDAT for each BAND rows ending in a full flush (the last: the
    stream's end). Photoshop's and PIL's files split their image data at byte counts, never so."""
    return _bands(data, lambda n, rows: False) is not None


def worth(before: int, after: int, minimum: float = RECOMPRESS_MIN, floor: int = RECOMPRESS_BYTES) -> bool:
    """Whether a file of before bytes recompressed to after is worth writing: more than minimum of it saved, and floor."""
    saved = before - after
    return saved > 0 and saved > minimum * before and saved >= floor


def recompress(data: bytes, minimum: Optional[float] = 0.0, floor: int = 0, committed: bool = True,
               old: Optional[bytes] = None) -> Optional[bytes]:
    """
    The PNG losslessly smaller, the result checked by same_png: a committed file banded (band), a preview by oxipng
    (optimize). A banded file is done: None.

    Args:
        data: A PNG file
        minimum: The fraction of its size it must shrink by, more than (RECOMPRESS_MIN for a pushed PNG); None: any
            size (the bot's own file: banded even when PIL's was smaller)
        floor: The bytes it must shrink by, at least (RECOMPRESS_BYTES)
        committed: False for a file never committed (card_preview's)
        old: The file it replaces (band's: its unchanged bands kept)

    Returns:
        The new file; None when it gives none, it saves too little, or it is not the same image
    """
    if committed and banded(data):
        return None
    out = band(data, old) if committed else optimize(data)
    if out is None or minimum is not None and not worth(len(data), len(out), minimum, floor) \
            or not same_png(data, out):
        return None
    return out


# ========================
# What changed between two saves
# ========================
def _layer_id(record) -> Optional[int]:
    blocks = record.tagged_blocks
    if blocks is None or Tag.LAYER_ID not in blocks:
        return None
    value = blocks.get_data(Tag.LAYER_ID)
    return int(getattr(value, "value", value))


def fingerprints(psd: PSDImage) -> dict:
    """
    {layer id (or "#index"): (sha1 of the record and its channel data, record rect)}, Photoshop's VOLATILE blocks left out:
    two saves of an unchanged layer fingerprint the same.
    """
    info = psd._record.layer_and_mask_information.layer_info
    if info is None:
        return {}
    out = {}
    for i, (record, channels) in enumerate(zip(info.layer_records, info.channel_image_data)):
        lid = _layer_id(record)
        out[lid if lid is not None else f"#{i}"] = (record_print(record, channels),
                                                    (record.left, record.top, record.right, record.bottom))
    return out


def record_print(record, channels, kept: tuple = ()) -> str:
    """sha1 of a layer record and its channel data, the VOLATILE blocks but kept's left out (fingerprints)."""
    digest = hashlib.sha1(repr((record.left, record.top, record.right, record.bottom, record.blend_mode,
                                record.opacity, record.clipping, record.flags.tobytes())).encode())
    digest.update(record.mask_data.tobytes() if record.mask_data is not None else b"")
    digest.update(record.blending_ranges.tobytes() if record.blending_ranges is not None else b"")
    for key, block in (record.tagged_blocks or {}).items():
        if bytes(key) not in VOLATILE or bytes(key) in kept:
            digest.update(bytes(key) + block.tobytes())
    for channel in channels:
        digest.update(channel.tobytes())
    return digest.hexdigest()


def _changed_ids(before: dict, after: dict) -> set:
    return {key for key in set(before) | set(after) if before.get(key, (None,))[0] != after.get(key, (None,))[0]}


def changed_layers(old: PSDImage, new: PSDImage, prints: Optional[tuple] = None) -> tuple:
    """
    The union box of the layer records that differ (each padded by its effects' reach, in both PSDs), and how many.

    Args:
        prints: (fingerprints(old), fingerprints(new)) when made already (one _unchecked call)

    Returns:
        (box or None when no record changed, number of changed records)
    """
    before, after = prints or (fingerprints(old), fingerprints(new))
    ids = _changed_ids(before, after)
    if not ids:
        return None, 0
    by_id: dict = {}
    for psd in (old, new):
        for layer in psd.descendants():
            by_id.setdefault(layer.layer_id, []).append(layer)
    boxes = []
    for key in ids:
        for layer in by_id.get(key, []):
            x0, y0, x1, y1 = layer.bbox
            if not (x1 > x0 and y1 > y0) and not layer.is_group() and layer.kind not in psd_edit.DRAWN_LAYER_KINDS:
                # an adjustment (a stat digit's exposure) acts where its mask lets it, else everywhere
                masked = layer.has_mask() and layer.mask.width and layer.mask.height and not layer.mask.disabled \
                    and layer.mask.background_color < 128
                x0, y0, x1, y1 = tuple(layer.mask.bbox) if masked else (0, 0, new.width, new.height)
            if x1 > x0 and y1 > y0:
                pad = fx_pad(layer) + FX_EXTRA
                boxes.append((x0 - pad, y0 - pad, x1 + pad, y1 + pad))
        for found in (before.get(key), after.get(key)):     # dividers and empty layers: the record rect
            if found and found[1][2] > found[1][0] and found[1][3] > found[1][1]:
                boxes.append(found[1])
    if not boxes:
        return (0, 0, 0, 0), len(ids)
    return (max(0, min(b[0] for b in boxes)), max(0, min(b[1] for b in boxes)), min(new.width, max(b[2] for b in boxes)),
            min(new.height, max(b[3] for b in boxes))), len(ids)


def xmp(psd: PSDImage) -> dict:
    """xmpMM:InstanceID and xmp:MetadataDate from the XMP resource ({} without one)."""
    if Resource.XMP_METADATA not in psd.image_resources:
        return {}
    data = psd.image_resources.get_data(Resource.XMP_METADATA)
    text = data.decode("utf-8", "replace") if isinstance(data, bytes) else str(data)
    out = {}
    for key in ("xmpMM:InstanceID", "xmp:MetadataDate"):
        found = search(key + r'="([^"]*)"', text) or search("<" + key + r">([^<]*)<", text)
        if found:
            out[key] = found.group(1)
    return out


def _when(value: str) -> Optional[datetime]:
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None


def photoshop_saved(old: Optional[PSDImage], new: PSDImage) -> bool:
    """
    Whether Photoshop saved new after old: a new xmpMM:InstanceID and a later xmp:MetadataDate (every Photoshop save
    stamps both; the fork's saves keep them). With no old PSD, unknown: False.
    """
    if old is None:
        return False
    a, b = xmp(old), xmp(new)
    if not b.get("xmpMM:InstanceID") or b.get("xmpMM:InstanceID") == a.get("xmpMM:InstanceID"):
        return False
    when_a, when_b = _when(a.get("xmp:MetadataDate", "")), _when(b.get("xmp:MetadataDate", ""))
    if when_b is None:
        return False
    if when_a is None:
        return True
    try:
        return when_b > when_a
    except TypeError:                           # one has a zone, the other not
        return when_b.replace(tzinfo=None) > when_a.replace(tzinfo=None)


# ========================
# The render (the bake's: psd_edit.render_region, merge_png)
# ========================
def _box_mask(shape: tuple, box: Optional[tuple]) -> np.ndarray:
    mask = np.zeros(shape, bool)
    if box:
        mask[box[1]:box[3], box[0]:box[2]] = True
    return mask


def _render(psd: PSDImage, box: tuple, icc: bool, numbers: dict, text: str = "preview", edited: tuple = ()) -> Image.Image:
    """psd_edit.render_region (text, edited: its), its CPU seconds added to numbers["render_s"]."""
    start = process_time()
    image = psd_edit.render_region(psd, box, icc, text, **({"edited": edited} if edited else {}))
    numbers["render_s"] = round(numbers.get("render_s", 0.0) + process_time() - start, 2)
    return image


def _edited(old: PSDImage, new: PSDImage, prints: Optional[tuple] = None) -> tuple:
    """Layer IDs of new's type layers whose record changed (Photoshop redraws them, in the text gamma; prints:
    changed_layers')."""
    records = _changed_ids(*(prints or (fingerprints(old), fingerprints(new))))
    return tuple(sorted(key for key in _type_layers(new) if key in records))


def _render_like(psd: PSDImage, like: PSDImage, box: tuple, icc: bool, numbers: dict, edited: tuple) -> Image.Image:
    """
    psd (no stored image) drawn as the bake draws an edited PSD: like's stored image its text reference (each unchanged
    type layer blended straight or in the gamma as like's is), the edited type layers pinned to the gamma. With no
    stored image to read, as psd's render record says (psd_edit.look_kwargs: a layer whose raster changed is in the
    gamma), else in the text gamma throughout.
    """
    from psd_tools.composite.composite import _TEXT_REFERENCES as kept, _text_reference as read
    reference = read(like)
    if reference is None:
        return _render(psd, box, icc, numbers, "preview", edited)
    kept[psd] = (psd._record.image_data.data, reference)
    try:
        return _render(psd, box, icc, numbers, "preview", edited)
    finally:
        kept.pop(psd, None)


def _icc_evidence(converted: Image.Image, raw: Image.Image, png: Image.Image) -> tuple:
    """
    psd_edit.icc_vote over the two renders: (share nearer raw, px) of the pixels the modes draw ICC_MOVED or more apart
    where one of them is within ICC_MOVED of the PNG (where neither is, the PNG shows another drawing: the author's change).
    """
    to_conv, to_raw = _diff(converted, png), _diff(raw, png)
    seen = (_diff(converted, raw) >= psd_edit.ICC_MOVED) & (np.minimum(to_conv, to_raw) <= psd_edit.ICC_MOVED)
    count = int(seen.sum())
    return (round(float((to_raw < to_conv)[seen].mean()), 3) if count else 0.0), count


def _raw(evidence: tuple) -> bool:
    """psd_edit.export_icc's rule: raw on ICC_MIN_PX px of evidence and an ICC_RAW_VOTE share."""
    return evidence[1] >= psd_edit.ICC_MIN_PX and evidence[0] >= psd_edit.ICC_RAW_VOTE


def _render_voted(psd: PSDImage, box: tuple, icc: bool, vote: Optional[tuple], png: Image.Image,
                  result: "Export", card: Optional[Image.Image] = None, text: str = "preview") -> tuple:
    """
    (icc, render) of box: with no vote (no stored image) on a card with a foreign profile, drawn both ways and voted as
    icc_vote votes (_icc_evidence, raw by export_icc's rule: Block_Hopper), else converted (a near tie of means drew
    Tainted_Jacob raw, review 2026-10-24); with too little evidence in box, the whole card against card first (a card of
    the PSD's size only). Else icc's alone.

    Args:
        png: The PNG over box (the old PNG, or its crop)
        card: The whole PNG (the old PNG), for a box without evidence
        text: _render's
    """
    render = _render(psd, box, icc, result.numbers, text)
    if vote is not None or psd_edit.foreign_profile(psd) is None:
        return icc, render
    other = _render(psd, box, not icc, result.numbers, text)    # no vote: icc is True (export_icc)
    converted, raw = (render, other) if icc else (other, render)
    evidence = _icc_evidence(converted, raw, png)
    result.numbers["icc_vote"] = {"raw": evidence[0], "px": evidence[1]}
    whole = (0, 0, psd.width, psd.height)
    if evidence[1] < psd_edit.ICC_MIN_PX and card is not None and card.size == whole[2:] and tuple(box) != whole:
        evidence = _icc_evidence(_render(psd, whole, True, result.numbers, text),
                                 _render(psd, whole, False, result.numbers, text), card)
        result.numbers["icc_vote_card"] = {"raw": evidence[0], "px": evidence[1]}
    return (False, raw) if _raw(evidence) else (True, converted)


def _composite_moved(old: PSDImage, new: PSDImage, before: Optional[Image.Image], composed: Image.Image, icc: bool,
                     old_png: Image.Image, truth: Image.Image) -> np.ndarray:
    """D: where Photoshop's image moved past TOL (the composites in their own values when the profile stayed, else as
    exported; the old PNG stands in for an old PSD without one)."""
    if before is not None and before.size == composed.size and psd_edit.foreign_profile(old) == psd_edit.foreign_profile(new):
        return _diff(composed, before) > TOL
    if before is not None and before.size == composed.size:
        return _diff(truth, like_mode(convert(old, before, icc), old_png.mode)) > TOL
    return _diff(truth, old_png) > TOL


# ========================
# Public API Functions
# ========================
def export(old: Optional[PSDImage], new: PSDImage, old_png: Image.Image, numbered: Optional[dict] = None,
           main: str = "", fonts: Optional[Callable] = None, kept=(), data: bool = True,
           old_file: Optional[bytes] = None) -> Export:
    """
    _export, and on a PSD with variant tags (PARTS_EDITOR.md §7) each tagged picture's own PNG made as the bake makes
    it (render_picture: drawn as that picture, the bake's gates; the stored image shows the saved picture only; a
    picture-only duplicate in numbered is the picture psd_parser.picture_numbers says), a tagged picture without its PNG
    beside main (NameN.png) rendered whole (new_picture). A numbered PNG of no tag is refused (UNTAGGED) when the card's
    PNG is made. Export.numbered: path -> (bytes, "") written, (None, "") unchanged, (b"", why) refused.
    fonts: gives MDW/Fonts for faces (card_guards.Source.fonts_for): _restyled lays out the restyled text in them.
    kept: picture PNG paths a push brought (kept as pushed): no PNG made for their tags.
    data: False leaves Export.data empty (the caller encodes the image only when it keeps it).
    old_file: old_png's file (encode: band keeps its unchanged bands).
    """
    what = _undrawn(old, new)
    if what:
        return Export("refused", G2_DRAW.format(what=what), "G2")
    tags = set(psd_edit.variants_of(new))
    tagged = picture_numbers(new, [*(numbered or {}), *kept])   # a drawn duplicate's own name too (owner 11-09)
    held = {tagged.pop(path) for path in kept if path in tagged}
    hidden = _hidden(new, 1)
    if hidden:                                  # R12: picture 1 can't show a layer tagged for it
        found = Export("refused", f"PNG not made: {hidden}; {EXPORT}", "R12")
    elif len(tags) > 1 and not _saved_as_one(old, new):   # Name.png is picture 1, whatever the PSD was saved showing
        found = _as_picture(old, new, old_png, 1, fonts)
    else:
        found = _export(old, new, old_png, fonts)
    if data and found.outcome == "re-exported":
        found.data = encode(found.image, old_png, old_file)
    for path in sorted(numbered or {}) if found.outcome == "re-exported" else ():
        if path not in tagged:
            found.numbered[path] = (b"", UNTAGGED.format(name=path.rsplit("/", 1)[-1]))
    for path, n in sorted(tagged.items()):
        found.numbered[path] = render_picture(old, new, numbered[path], n, fonts)
    if main and len(tags) > 1:
        stem = main[:len(main) - 4]
        for n in sorted(tags - {1} - set(tagged.values()) - held):
            found.numbered[f"{stem}{n}.png"] = new_picture(new, n)
    found.pictures = sorted(tags - {1}) if len(tags) > 1 else []
    return found


def render_picture(old: Optional[PSDImage], new: PSDImage, png: Image.Image, n: int,
                   fonts: Optional[Callable] = None) -> tuple:
    """A tagged PSD's picture n onto its own PNG: _unchecked drawn as that picture (variant_view).

    Returns:
        (bytes, "") made, (None, "") unchanged, (b"", why) refused"""
    what = _undrawn(old, new)
    if what:
        return b"", G2_DRAW.format(what=what)
    found = _as_picture(old, new, png, n, fonts)
    if found.outcome == "re-exported":
        return encode(found.image, png), ""
    return (None, "") if found.outcome == "current" else (b"", found.why)


def _saved_as_one(old: Optional[PSDImage], new: PSDImage) -> bool:
    """Both PSDs saved showing picture 1: the stored composite is Name.png's, so _export's cross-check holds."""
    return psd_edit.saved_view(new) == 1 and (old is None or psd_edit.saved_view(old) == 1)


def _as_picture(old: Optional[PSDImage], new: PSDImage, png: Image.Image, n: int,
                fonts: Optional[Callable] = None) -> Export:
    """_unchecked drawn as picture n (variant_view): the stored image shows the saved picture, so nothing is
    cross-checked. numbers["picture"]: n and the picture the PSD was saved showing."""
    if png.size != (new.width, new.height) or png.mode not in ("RGB", "RGBA"):
        return Export("refused", G7, "G7")
    refused = _no_composite(new)
    if refused is not None:
        return refused
    hidden = _hidden(new, n)
    if hidden:
        return Export("refused", f"PNG not made: {hidden}; {EXPORT}", "R12")
    saved = psd_edit.saved_view(new)
    with variant_view(new, n), (variant_view(old, n) if old is not None else nullcontext()):
        found = _unchecked(old, new, png, fonts)
    found.numbers["picture"] = {"drawn": n, "saved": saved}
    return found


def new_picture(new: PSDImage, n: int) -> tuple:
    """A tagged picture with no PNG yet: the whole card drawn as picture n, every text drawn (export_new unchecked)."""
    hidden = _hidden(new, n)
    if hidden:
        return b"", f"PNG not made: {hidden}; {EXPORT}"
    with variant_view(new, n):
        out = _render(new, (0, 0, new.width, new.height), True, {})
        result = Export("current", unchecked=True)
        if out.mode == "RGBA" and int(np.asarray(out)[..., 3].min()) == 255:
            out = out.convert("RGB")
        if not _texts_drawn(result, new, out, True):
            return b"", result.why
    return encode(out, None), ""


def _export(old: Optional[PSDImage], new: PSDImage, old_png: Image.Image,
            fonts: Optional[Callable] = None) -> Export:
    """
    Guard 1 on a PSD pushed without its PNG: the bake's render of the changed layers' box (R), merged into the old PNG.

    Args:
        old: The PSD before the push (None: a new PSD beside an existing PNG)
        new: The pushed PSD
        old_png: The PNG in the tree (as opened)

    Returns:
        Export: re-exported (image, data), current (numbers["png_ahead"]: the PNG already shows the new PSD; beside, no
        pixel of it past the parity threshold), or refused
        (why, gate). numbers: records, region, render_s (CPU seconds), composite_px (D), where (D outside R), png_vs_psd,
        outside (G5), baseline and png_vs_old_psd (G5/G6), cross (G6), png_ahead; with no stored image reread, and
        beside png_vs_render (the new PSD drawn against its PNG: where the PNG takes the render, never a refusal) and
        kept (at most KEPT_PX: the PNG kept, its px past BESIDE_CUT)
    """
    result = Export("current")
    if old_png.size != (new.width, new.height) or old_png.mode not in ("RGB", "RGBA"):
        return Export("refused", G7, "G7")
    composed = composite(new)
    if composed is None:                        # nothing to cross-check the render against: the bake's gates alone
        return _no_composite(new) or _unchecked(old, new, old_png, fonts)
    if old is None:
        return _beside(new, old_png, composed, result)
    before = composite(old)
    # G4: how the old PNG was exported (raw or converted), from the old pair
    result.vote = psd_edit.icc_vote(old, old_png)
    icc = psd_edit.export_icc(old, old_png)
    result.icc = icc_mode(new, icc)
    result.writer = "photoshop" if photoshop_saved(old, new) else "tool"
    truth = like_mode(convert(new, composed, icc), old_png.mode)     # Photoshop's image, as exported: cross-checks only
    shape = (new.height, new.width)
    composite_moved = _composite_moved(old, new, before, composed, icc, old_png, truth)
    # G3: the changed layers' box, rendered for both PSDs; F is where the render moved
    region, records = changed_layers(old, new)
    region = region if region and region[2] > region[0] and region[3] > region[1] else None
    inside, moved = _box_mask(shape, region), np.zeros(shape, bool)
    if region:
        base, render = _render(old, region, icc, result.numbers), _render(new, region, icc, result.numbers)
        moved[region[1]:region[3], region[0]:region[2]] = _diff(render, base) > TOL
    result.changed_px, result.box = int(moved.sum()), _bbox(moved)
    result.numbers.update(records=records, region=list(region) if region else None, composite_px=int(composite_moved.sum()),
                          where=int((composite_moved & ~inside).sum()), png_vs_psd=_stats(_diff(truth, old_png)))
    if not moved.any() and not composite_moved.any():
        return result
    # the PNG already shows the pushed PSD (pushed before it): over F nearer the new render than the old, within the bar
    # of the new render or of Photoshop's image there (a change the fork draws otherwise), and of Photoshop's image over
    # the card. Nothing to make, nothing to tell
    if moved.any():
        crop = old_png.crop(region)
        changed = moved[region[1]:region[3], region[0]:region[2]]
        to_new, to_old = _stats(_diff(render, crop)[changed]), _stats(_diff(base, crop)[changed])
        shown = _within(to_new) or _within(_stats(_diff(truth, old_png)[moved | composite_moved]))
        if shown and to_new["mean"] < to_old["mean"] and _within(result.numbers["png_vs_psd"]):
            result.numbers["png_ahead"] = {"new": to_new, "old": to_old}
            return result
    # G5: outside the change, the old PNG shows the pushed PSD (Photoshop's image: the merge keeps the old PNG there)
    outside = _stats(_diff(truth, old_png)[~(inside | composite_moved)])
    result.numbers["outside"] = outside
    if outside["px"] and not _within(outside):
        return _refuse(result, G5.format(bad=outside["bad_pct"]), "G5")
    if not moved.any():                         # Photoshop's image moved where no layer the fork draws did
        return _refuse(result, G6_UNSEEN, "G6")
    # G6: the bake's parity gate (the fork draws the old PSD over R as the old PNG shows it), then its merge
    result.numbers["baseline"] = _stats(_diff(base, crop))
    if not _within(result.numbers["baseline"]):
        if before is not None and before.size == composed.size:     # Photoshop's old image tells a stale PNG from the fork
            was = _stats(_diff(like_mode(convert(old, before, icc), old_png.mode).crop(region), crop))
            result.numbers["png_vs_old_psd"] = was
            if not _within(was):
                return _refuse(result, G5_IN.format(bad=was["bad_pct"]), "G5")
        if not _drawn(result, "baseline"):
            return _refuse(result, G6_BASE.format(bad=result.numbers["baseline"]["bad_pct"]), "G6")
    merged, _ = psd_edit.merge_png(old_png, base, render, region)
    # G6: where the render or Photoshop's image moved, the new PNG shows Photoshop's image
    result.numbers["cross"] = _stats(_diff(merged, truth)[moved | composite_moved])
    if not _within(result.numbers["cross"]):
        unseen = composite_moved & ~inside      # Photoshop's image moved outside every changed layer
        if unseen.any() and not _within(_stats(_diff(merged, truth)[unseen])):
            return _refuse(result, G6_UNSEEN, "G6")
        if not _drawn(result, "cross"):
            why = G6 if result.writer == "photoshop" else G6_STALE
            return _refuse(result, why.format(bad=result.numbers["cross"]["bad_pct"]), "G6")
    result.outcome, result.image = "re-exported", merged
    return result


def _beside(new: PSDImage, old_png: Image.Image, composed: Image.Image, result: Export) -> Export:
    """
    A new PSD beside an existing PNG (no old PSD, so no baseline). D is where Photoshop's image differs from the PNG past
    TOL. No pixel past BESIDE_CUT: the PNG already shows the PSD (pushed first), current, nothing rendered.
    Else the whole card is rendered and the PNG takes it over D only (elsewhere it already shows the PSD), then G6 (b).
    """
    result.vote = psd_edit.icc_vote(new, old_png)               # that PNG's own export
    icc = psd_edit.export_icc(new, old_png)
    result.icc, result.writer = icc_mode(new, icc), "new"
    truth = like_mode(convert(new, composed, icc), old_png.mode)
    diff = _diff(truth, old_png)
    moved = diff > TOL
    result.numbers.update(composite_px=int(moved.sum()), png_vs_psd=_stats(diff))
    if int(diff.max()) <= BESIDE_CUT:                           # export noise at most: never redrawn by the fork
        result.numbers["png_ahead"] = {"card": result.numbers["png_vs_psd"]}
        return result
    box = (0, 0, new.width, new.height)
    render = like_mode(_render(new, box, icc, result.numbers), old_png.mode)
    result.changed_px, result.box = int(moved.sum()), _bbox(moved)
    result.numbers["region"] = list(box)
    out = np.array(old_png)
    out[moved] = np.asarray(render)[moved]
    merged = Image.fromarray(out)
    result.numbers["cross"] = _stats(_diff(merged, truth)[moved])
    if not _drawn(result, "cross"):
        return _refuse(result, G6.format(bad=result.numbers["cross"]["bad_pct"]), "G6")
    if not _boxes_drawn(result, new, merged, render, truth, icc):
        return result
    result.outcome, result.image = "re-exported", merged
    return result


def _undrawn(*psds: Optional[PSDImage]) -> str:
    """The first layer of the PSDs the fork cannot draw as Photoshop does (psd_edit.undrawable), quoted; "" when none.
    G2: nothing is drawn, so nothing is made or judged from such a PSD (kofix 11-11)."""
    return next((repr(name) for psd in psds if psd is not None for name in psd_edit.undrawable(psd)), "")


def _no_composite(psd: PSDImage) -> Optional[Export]:
    """G2 for a PSD with no stored composite: refused when it is not 8-bit RGB (the fork's render is no export of it); None
    for one saved without Maximize Compatibility (rendered anyway, _unchecked)."""
    if psd.color_mode != ColorMode.RGB or psd.depth != 8:
        return Export("refused", G2_MODE, "G2")
    return None


def _type_layers(psd: PSDImage) -> dict:
    """{layer id: (name, text stripped, drawn, bbox, layer)} of every type layer (drawn: visible with some opacity)."""
    out = {}
    for layer in psd.descendants():
        if layer.kind == "type":
            try:
                text = str(layer.text or "").strip()
            except Exception:                   # an engine the reader cannot read: no text to compare
                text = ""
            out[layer.layer_id] = (layer.name.strip() or "untitled", text, layer.is_visible() and bool(layer.opacity),
                                   tuple(layer.bbox), layer)
    return out


def _rereads(old: PSDImage, new: PSDImage, prints: Optional[tuple] = None) -> list:
    """
    What the parser reads differently in the pushed PSD that must draw a change (the bake's read-back, here for a push):
    each type layer whose drawn text changed (new, edited, shown or hidden) and whose record changed past the VOLATILE
    blocks. A text edit in TySh alone (Dogma's title case under an all-caps style) draws nothing new; stat rows are left
    out, their digits read from marker layers that draw nothing (The Thin Man's 'Atk Dark/8' hidden, review 2026-10-24).

    Args:
        prints: changed_layers'

    Returns:
        [(what, box, psd, layer)], the box padded as changed_layers pads, clipped to the canvas: the layer drawn in new,
        else in old (a text hidden), and its PSD
    """
    out = []
    before, after = _type_layers(old), _type_layers(new)
    prints = prints or (fingerprints(old), fingerprints(new))
    records = _changed_ids(*prints)
    for key in sorted(set(before) | set(after)):
        was, now = before.get(key), after.get(key)
        seen = [(t[1] if t and t[2] else "") for t in (was, now)]
        if seen[0] == seen[1] or (key not in records and key in prints[0] and key in prints[1]):
            continue
        psd, (name, _, _, bbox, layer) = (new, now) if now and now[2] else (old, was)
        out.append((f"the {name} text", bbox, psd, layer))
    boxes = []
    for what, (x0, y0, x1, y1), psd, layer in out:
        box = (max(0, x0 - FX_EXTRA), max(0, y0 - FX_EXTRA), min(new.width, x1 + FX_EXTRA), min(new.height, y1 + FX_EXTRA))
        if box[2] > box[0] and box[3] > box[1]:
            boxes.append((what, box, psd, layer))
    return boxes


def _covered(psd: PSDImage, layer, box: tuple, icc: bool, numbers: dict) -> bool:
    """
    A text under the art (Wolfgang's Name under a smart object; Photoshop draws none of it either): with every visible
    layer drawn above it hidden (not its groups), hiding it moves the render of box. Visibility is restored.
    """
    order = list(psd.descendants())             # its groups come before it
    above = [other for other in order[order.index(layer) + 1:] if other.visible]
    was = layer.visible
    try:
        for other in above:
            other.visible = False
        layer.visible = True
        shown = _render(psd, box, icc, numbers)
        layer.visible = False
        hidden = _render(psd, box, icc, numbers)
    finally:
        layer.visible = was
        for other in above:
            other.visible = True
    return bool((_diff(hidden, shown) > TOL).any())


def _texts_drawn(result: Export, psd: PSDImage, render: Image.Image, icc: bool) -> bool:
    """A card drawn whole with no composite: every drawn text layer's box changes when the layer is hidden (the bake's
    blank render), or does with the layers above it hidden (_covered); False (refused, G2_BLANK) for one the render does
    not show."""
    for what, layer, box in _boxes(psd):
        if layer.kind != "type" or not str(layer.text or "").strip():
            continue
        was = layer.visible
        layer.visible = False
        try:
            hidden = _render(psd, box, icc, result.numbers)
        finally:
            layer.visible = was
        if not (_diff(hidden, render.crop(box)) > TOL).any() and not _covered(psd, layer, box, icc, result.numbers):
            _refuse(result, G2_BLANK.format(what=what), "G2")
            return False
    return True


def _unchecked(old: Optional[PSDImage], new: PSDImage, old_png: Image.Image,
               fonts: Optional[Callable] = None) -> Export:
    """
    G2 rendered anyway (owner, 2026-10-24): a PSD saved without Maximize Compatibility has no stored image, so nothing is
    compared with Photoshop's own; the bake's gates stand. With an old PSD: the changed layers' box rendered for both,
    each text _rereads() finds drawn with a change (else G2_BLANK), the baseline (the old PSD drawn against the old PNG:
    past the floor G6, a miss told), the delta merge. A new PSD beside its PNG:
    the whole card rendered; the PNG is current with no pixel past BESIDE_CUT, kept up to KEPT_PX past it, else it
    takes the render past the cut, every text drawn (_texts_drawn; no baseline, so no pixel refusal). A PNG pushed before
    its PSD is current (png_ahead): over F nearer the new render than the old, within the bar of the new render, or
    not past the floor of it with the old render past the bar (a change the fork draws a few levels off: Pandamonium's
    gradient, PoD06Rainbow_Bloon's 0.80% bad); a stale PNG is kept out by the mean (nearer the old render) and by the old
    render within its bar. The new PSD is drawn with the old one's stored image as its text reference, its edited type
    layers in the gamma (_render_like, the bake's render): drawn all in the gamma, unchanged text edges the old image
    blends straight moved F (Forsaken_City, review 2026-10-24); drawn so on both, the edited layers' blend change did not
    (Withering).
    ICC mode: the old pair's vote; with no stored image to vote, a foreign profile is drawn both ways and voted against
    the old PNG as icc_vote votes, over the box, else the whole card (_render_voted: the 21 raw exports). A text
    _rereads() finds under the art (_covered) needs no change. Refused when the colour profile changed (G2_PROFILE: no
    layer record shows it). Nothing drawn moved but a type layer's TySh (a style edit, Dogma's case, or the pass's
    subscript conversion): the PNG kept (numbers["restyled"]).
    """
    result = Export("current", unchecked=True)
    if old is None:
        return _beside_unchecked(new, old_png, result)
    if psd_edit.foreign_profile(old) != psd_edit.foreign_profile(new):
        return _refuse(result, G2_PROFILE, "G6")
    result.vote = psd_edit.icc_vote(old, old_png)
    icc = psd_edit.export_icc(old, old_png)
    result.writer = "photoshop" if photoshop_saved(old, new) else "tool"
    prints = fingerprints(old), fingerprints(new)      # once a call, never kept: a picture context changes them
    region, records = changed_layers(old, new, prints)
    region = region if region and region[2] > region[0] and region[3] > region[1] else None
    changed = _rereads(old, new, prints)
    result.numbers.update(records=records, region=list(region) if region else None, reread=[what for what, *_ in changed])
    moved = np.zeros((new.height, new.width), bool)
    if region:                                  # no vote: the old PSD drawn both ways against the old PNG
        icc, base = _render_voted(old, region, icc, result.vote, old_png.crop(region), result, old_png)
        render = _render_like(new, old, region, icc, result.numbers, _edited(old, new, prints))
        moved[region[1]:region[3], region[0]:region[2]] = _diff(render, base) > TOL
    result.icc = icc_mode(new, icc)
    result.changed_px, result.box = int(moved.sum()), _bbox(moved)
    for what, (x0, y0, x1, y1), psd, layer in changed:
        if not moved[y0:y1, x0:x1].any() and not _covered(psd, layer, (x0, y0, x1, y1), icc, result.numbers):
            return _refuse(result, G2_BLANK.format(what=what), "G2")
    if not moved.any():
        restyled = _restyled(old, new, fonts)
        if restyled:
            result.numbers["restyled"] = restyled
        return result
    crop = old_png.crop(region)
    # the PNG already shows the pushed PSD (pushed before it): over F nearer the new render than the old, within the bar
    # of it, or not past the floor of it with the old render past the bar
    changed_box = moved[region[1]:region[3], region[0]:region[2]]
    to_new, to_old = _stats(_diff(render, crop)[changed_box]), _stats(_diff(base, crop)[changed_box])
    shown = _within(to_new) or (not psd_edit._past_floor(to_new) and not _within(to_old))
    if shown and to_new["mean"] < to_old["mean"]:
        result.numbers["png_ahead"] = {"new": to_new, "old": to_old}
        return result
    result.numbers["baseline"] = _stats(_diff(base, crop))
    if not _drawn(result, "baseline"):
        return _refuse(result, G6_BASE.format(bad=result.numbers["baseline"]["bad_pct"]), "G6")
    merged, _ = psd_edit.merge_png(old_png, base, render, region)
    result.outcome, result.image = "re-exported", merged
    return result


def _restyled(old: PSDImage, new: PSDImage, fonts: Optional[Callable] = None) -> list:
    """The names of the type layers drawn in either PSD whose TySh changed (fingerprints leaves it out as VOLATILE) and
    whose glyphs the fork lays out elsewhere (in fonts' faces, else the environment's): a restyle that moves no glyph,
    normal text from sub or superscript, draws nothing new."""
    def tysh(psd):
        return {layer.layer_id: (layer.name.strip() or "untitled", layer.is_visible() and bool(layer.opacity),
                                 next((block.tobytes() for key, block in (layer._record.tagged_blocks or {}).items()
                                       if bytes(key) == b"TySh"), None), layer)
                for layer in psd.descendants() if layer.kind == "type"}
    before, after = tysh(old), tysh(new)
    keys = [key for key in sorted(set(before) & set(after))
            if (before[key][1] or after[key][1]) and before[key][2] != after[key][2]]
    return [f"the {after[key][0]} text" for key in keys
            if not psd_edit.same_glyphs(before[key][3], after[key][3], fonts)]


def shows(png: Image.Image, psd: PSDImage, other: PSDImage) -> bool:
    """
    Whether the PNG shows psd rather than other (G2's burst anchor against the PSD before the push): both drawn over
    changed_layers(other, psd)'s box, as the PNG was exported; where the renders differ the PNG is nearer psd's (mean) and
    not past the floor against it (the fork draws some changes a few levels off, and some text without the preview's
    blends: Pandamonium's gradient, Dark_Ritual's 0.93% bad; review 2026-10-24). False when they draw the same. Both
    are drawn in the text gamma unless both have a stored image or render record facts (the floor holds the PNG to
    them, not the blends).
    """
    if _undrawn(psd, other):
        return False
    with variant_view(psd, 1), variant_view(other, 1):     # the PNG is picture 1 (untagged: no change)
        return _shows(png, psd, other)


def _shows(png: Image.Image, psd: PSDImage, other: PSDImage) -> bool:
    region, _ = changed_layers(other, psd)
    if not region or region[2] <= region[0] or region[3] <= region[1]:
        return False
    scratch, crop = Export("current"), png.crop(region)
    text = "preview" if all(p.has_preview() or psd_edit.look_kwargs(p) for p in (psd, other)) else "gamma"
    icc, mine = _render_voted(psd, region, psd_edit.export_icc(psd, png), psd_edit.icc_vote(psd, png), crop, scratch,
                               png, text)
    theirs = _render(other, region, icc, scratch.numbers, text)
    moved = _diff(mine, theirs) > TOL
    if not moved.any():
        return False
    near, far = _stats(_diff(mine, crop)[moved]), _stats(_diff(theirs, crop)[moved])
    return not psd_edit._past_floor(near) and near["mean"] < far["mean"]


def _beside_unchecked(new: PSDImage, old_png: Image.Image, result: Export) -> Export:
    """_unchecked for a new PSD beside an existing PNG. No old PSD, so no baseline: the render of the whole card against
    the PNG (png_vs_render) holds the author's change too, so it only finds where the PNG takes the render; it is never a
    drawing miss and never refuses. Up to KEPT_PX px past BESIDE_CUT the PNG is kept (numbers["kept"]). The gate is
    every text drawn (_texts_drawn). ICC mode voted over the renders (_render_voted)."""
    result.vote = psd_edit.icc_vote(new, old_png)
    box = (0, 0, new.width, new.height)
    icc, render = _render_voted(new, box, psd_edit.export_icc(new, old_png), result.vote, old_png, result)
    render = like_mode(render, old_png.mode)
    result.icc, result.writer = icc_mode(new, icc), "new"
    diff = _diff(render, old_png)
    result.numbers.update(region=list(box), png_vs_render=_stats(diff))
    if int(diff.max()) <= BESIDE_CUT:
        result.numbers["png_ahead"] = {"card": result.numbers["png_vs_render"]}
        return result
    moved = diff > BESIDE_CUT
    # default 2026-10-24: a few hundred px, the fork's noise, kept; past it redrawn
    # (the replayed stale edits, 1,684 px and up, land within the bar of the author's export)
    if int(moved.sum()) <= KEPT_PX:
        result.numbers["kept"] = int(moved.sum())
        return result
    out = np.array(old_png)
    out[moved] = np.asarray(render)[moved]
    merged = Image.fromarray(out)
    result.changed_px, result.box = int(moved.sum()), _bbox(moved)
    if not _texts_drawn(result, new, render, icc):
        return result
    result.outcome, result.image = "re-exported", merged
    return result


def _refuse(result: Export, why: str, gate: str) -> Export:
    result.outcome, result.why, result.gate, result.image, result.data = "refused", why, gate, None, b""
    result.misses = {}
    return result


def _hidden(psd: PSDImage, n: int) -> str:
    """HIDDEN for picture n when hidden_tags has it (its PNG is never drawn), else ""."""
    pairs = hidden_tags(psd).get(n)
    if not pairs:
        return ""
    layers = ", ".join(f"'{name}'" for name in dict.fromkeys(layer.name for layer, _ in pairs))
    groups = [f"'{name}'" for name in dict.fromkeys(group.name for _, group in pairs)]
    return HIDDEN.format(n=n, layers=layers, groups=f"group {groups[0]} has" if len(groups) == 1
                         else f"groups {', '.join(groups)} have")


def miss_notes(found: Export) -> list:
    """The note per measure that missed the bar under the floor: "made with a pixel
    difference (the old PSD drawn against the old PNG): bad 1.35%, mean 1.00, max 79" (Defcon Panda)."""
    return ["made with a pixel difference (%s): bad %.2f%%, mean %.2f, max %d"
            % (MISSED.get(key, f"{key} against the PSD's own image"), m["bad_pct"], m["mean"], m["max"])
            for key, m in found.misses.items()]


def delta_transfer(old_base: Image.Image, new_base: Image.Image, numbered: Image.Image, moved: np.ndarray,
                   path: str) -> tuple:
    """
    A duplicate PNG (the base export with other title layers shown) updated with D's pixels from the new base PNG
    (follow).

    Returns:
        (PNG bytes, "") or (b"", refusal line) when D touches its toggled area (or it is another size)
    """
    name = path.rsplit("/", 1)[-1]
    if numbered.size != old_base.size:
        return b"", G8.format(name=name)
    toggled = dilate(_diff(numbered, old_base) > TOL, DILATE)
    if (toggled & moved).any():
        return b"", G8.format(name=name)
    out = np.array(like_mode(numbered, "RGBA"))
    new = np.asarray(like_mode(new_base, "RGBA"))
    out[moved] = new[moved]
    image = like_mode(Image.fromarray(out), numbered.mode)
    return encode(image, numbered), ""


def follow(old_main: Image.Image, new_main: Image.Image, dups: dict) -> dict:
    """
    A PSD's picture-only duplicates (card_edits.dup_pictures; owner 11-07: silent) after its main PNG changed: each takes
    the change (delta_transfer); one whose own drawing the change touches (drawn apart from the PSD:
    card_checks flags it) stays as it is.

    Args:
        dups: {path: opened PNG}

    Returns:
        {path: PNG bytes} of the duplicates that changed
    """
    if old_main.size != new_main.size:
        return {}
    moved = _diff(new_main, old_main) > TOL
    if not moved.any():
        return {}
    out = {}
    for path, image in sorted(dups.items()):
        data, _ = delta_transfer(old_main, new_main, image, moved, path)
        if data:
            out[path] = data
    return out


def drawn_apart(psd: PSDImage, main: Image.Image, dup: Image.Image) -> bool:
    """A picture-only duplicate that differs from its card's picture past TOL outside the PSD's title-region text and
    tagged layers (DILATE around): drawn by hand, so follow() never changes it."""
    if dup.size != main.size:
        return True
    keep = np.zeros((main.height, main.width), bool)
    for layer in psd.descendants():
        if (layer.kind == "type" and layer.bbox[1] < psd.height * TITLE_REGION_RATIO) or layer_tag(layer.name)[1]:
            x0, y0, x1, y1 = (max(0, int(v)) for v in layer.bbox)
            keep[y0:y1, x0:x1] = True
    return bool(((_diff(dup, main) > TOL) & ~dilate(keep, DILATE)).any())


def export_new(new: PSDImage) -> Export:
    """
    Guard 1 on a new PSD with no PNG (5.5): the fork renders the whole card, converted (Export As' default), RGBA when it
    has transparency; written unless it is past the floor against the PSD's own image, over the card or a text or stat
    box, or draws a text box blank (_boxes_drawn); a miss of the bar is told. With no stored image (G2, rendered anyway):
    written unless a text is drawn blank (_texts_drawn), unchecked.

    Returns:
        Export
    """
    what = _undrawn(new)
    if what:
        return Export("refused", G2_DRAW.format(what=what), "G2")
    composed = composite(new)
    refused = _no_composite(new) if composed is None else None
    if refused:
        return refused
    result = Export("current", icc=icc_mode(new, True), writer="new", unchecked=composed is None)
    box = (0, 0, new.width, new.height)
    out = _render(new, box, True, result.numbers)
    if out.mode == "RGBA" and int(np.asarray(out)[..., 3].min()) == 255:
        out = out.convert("RGB")
    result.changed_px, result.box = out.width * out.height, box
    if composed is None:                        # G2 rendered anyway: every text drawn, nothing cross-checked
        if not _texts_drawn(result, new, out, True):
            return result
        result.outcome, result.image, result.data = "re-exported", out, encode(out, None)
        return result
    truth = convert(new, composed, True)
    result.numbers["cross"] = _stats(_diff(out, truth))
    if not _drawn(result, "cross"):
        return _refuse(result, G6_NEW.format(bad=result.numbers["cross"]["bad_pct"]), "G6")
    if not _boxes_drawn(result, new, out, out, truth, True):
        return result
    result.outcome, result.image, result.data = "re-exported", out, encode(out, None)
    return result


def png_check(psd: PSDImage, png: Image.Image, keep: Optional[dict] = None, n: int = 1) -> dict:
    """
    R10: the PNG (picture n: 1 Name.png, N NameN.png) against its PSD's composite, converted as voted (icc_vote over this
    pair), within the bar. A PSD with no stored image (Maximize Compatibility off), or a tagged one saved showing another
    picture: the fork's render of the whole card as picture n (its render record's blends and vote, else voted over the
    renders: _render_voted), not past the parity floor ("rendered": True). keep["image"] gets what the PNG was compared
    with. A picture hiding a layer tagged for it (R12): unchecked. A layer the fork cannot draw (_undrawn): unchecked,
    "kept" (the pushed PNG stays).

    Returns:
        {"ok": bool or None (another size, not 8-bit RGB, R12's hidden tag, undrawn), "icc", "bad_pct", "mean", "max",
        "px"}
    """
    if png.size != (psd.width, psd.height):
        return {"ok": None, "why": "another size"}
    what = _undrawn(psd)
    if what:
        return {"ok": None, "why": UNDRAWN.format(what=what), "kept": True}
    hidden = _hidden(psd, n)
    if hidden:
        return {"ok": None, "why": hidden}
    composed = composite(psd) if psd_edit.saved_view(psd) == n else None   # untagged: 1
    if composed is None:
        if _no_composite(psd) is not None:
            return {"ok": None, "why": "not 8-bit RGB"}
        scratch = Export("current")
        with variant_view(psd, n):          # untagged: as saved
            icc, render = _render_voted(psd, (0, 0, psd.width, psd.height), psd_edit.export_icc(psd, png),
                                        psd_edit.icc_vote(psd, png), png, scratch, png)
        render = like_mode(render, png.mode)
        if keep is not None:
            keep["image"] = render
        measured = _stats(_diff(render, png))
        return {"ok": not psd_edit._past_floor(measured), "icc": icc_mode(psd, icc), "rendered": True, **measured}
    if composed.size != png.size:
        return {"ok": None, "why": "another size"}
    icc = psd_edit.export_icc(psd, png)
    image = like_mode(convert(psd, composed, icc), png.mode)
    if keep is not None:
        keep["image"] = image
    measured = _stats(_diff(image, png))
    return {"ok": _within(measured), "icc": icc_mode(psd, icc), **measured}


def open_png(data: bytes) -> Image.Image:
    image = Image.open(BytesIO(data))
    image.load()
    return image


def open_psd(data: bytes, rel: str = "") -> PSDImage:
    """The PSD, rendering with rel's render record facts while it has no stored image (psd_edit.use_record)."""
    psd = PSDImage.open(BytesIO(data))
    return psd_edit.use_record(psd, rel) if rel else psd


# ========================
# Module Exports
# ========================
__all__ = [
    'BAND',
    'DILATE',
    'Export',
    'KEPT_PX',
    'OUTCOMES',
    'TOL',
    'VOLATILE',
    'changed_layers',
    'composite',
    'convert',
    'delta_transfer',
    'drawn_apart',
    'follow',
    'dilate',
    'encode',
    'deflated',
    'DEFLATED',
    'STORED',
    'EXPORT',
    'G2_BLANK',
    'G2_DRAW',
    'G2_MODE',
    'G5',
    'G5_IN',
    'G6',
    'G6_BASE',
    'G6_BLANK',
    'G6_BOX',
    'G6_NEW',
    'G6_STALE',
    'G6_UNSEEN',
    'G7',
    'G8',
    'MISSED',
    'RECOMPRESS_BYTES',
    'RECOMPRESS_MIN',
    'band',
    'banded',
    'cores',
    'share',
    'use_cores',
    'export',
    'export_new',
    'miss_notes',
    'fingerprints',
    'record_print',
    'optimize',
    'like_mode',
    'open_png',
    'open_psd',
    'photoshop_saved',
    'png_check',
    'recompress',
    'shows',
    'same_png',
    'worth',
    'xmp',
]
