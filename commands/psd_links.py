"""
Linked pictures (the big pass, owner 2026-11-07): every picture smart object that is no stat bar links a file in the
card repo, stars and type icons Types/ (Types/Stars/), every other picture MDW/Linked/ ("<Card> - <layer>.<ext>", flat; a
file several PSDs share is named after the first), except one holding a fill, an adjustment or a gradient effect
(kept_embedded, owner 2026-11-08). Each link carries the file's size and one fixed date (the fork's
LINK_DATE), as Photoshop 2023 writes it (lnkE v8: the fork's SmartObject.link), so Photoshop finds every link up to date
and keeps the stored pixels; stat bars stay embedded. A link is read as repo-path strings only (the fork's
SmartObject.link_target), never from the filesystem.

    TypesIndex(files, history)                       Types/ files by git blob, ink pixels and stem; older blobs
    items(psd, vocab) -> [dict]                      a PSD's picture items (the catalogue's worker)
    kept_embedded(data) -> bool                      contents edited inside: they stay embedded
    assign(psds, types, linked) -> dict              every item's class and target (PLAN 5.1), new files named
    link_card(psd, rel, entries, read, tree, ppis) -> Linked     one PSD's pictures linked in place (5.2 step 4)
    link_pixels(layer, rel, path, data, corners)     a pixel layer made a smart object linking a Types/ file (Q4)
    ppi(data, path) / set_ppi(layers, value)         a file's resolution as Photoshop reads it, the Rslt a link stores
    place_trim(corners, old, new, old_box, new_box)  a file's quad when its ink moved (Croissant's trims, name matches)
    draw(rgba, corners, mode) -> (rgba, box)         a picture drawn on its quad as Photoshop places it
    redraw(layer, rgba, corners, mode)               a placed layer's pixels drawn again (its smart filters or warp too)
    links_of(psd, rel, tree) -> [Link]               a PSD's links as repo paths, repair() making them canonical
    link_issues(psd, rel, tree) -> [str]             what its links need (needs_normalise's cheap test)
    needs(psd) / link(psd, rel, fonts) -> Step       card_standards.normalise's link step (fonts.links: the rows, files)
    unused / duplicates / restore / repair           the guards' housekeeping (G2-G4)
    redraw_linked(...) -> Redrawn                    Card sync: a changed linked file drawn again in its users (C1-C6),
                                                     and icon glyphs a font commit changed (psd_glyphs), one rewrite

    python -m commands.psd_links redraw --local DIR --db DIR [--head SHA] [--bytes N] [--deadline SECONDS]
                                        [--out DIR] [--dry-run]           (card-sync.yml's)
    python -m commands.psd_links due --clone DIR --db DIR [--head SHA]       prints how many PSDs are due

Classes (assign): 1 the bytes of a Types file; 2 its ink pixels (raster kept, placed by place_trim); 3 that file drawn
again, anywhere on the PSD (owner 2026-11-09): an older version of it, its ink at another size (look_of), a picture
named like it that looks close, or a star or type icon named like it in its row; 4 the bytes of an MDW/Linked file; 5 a
new MDW/Linked file. Light imports: card-guards.yml and card-sync.yml check this file out with the card modules.
No Discord, network or config.
"""
from argparse import ArgumentParser
from dataclasses import dataclass, field
from functools import cache
from hashlib import sha1
from base64 import b64decode, b64encode
from io import BytesIO
from json import dump, load, loads
from math import floor
from os import environ, makedirs
from os.path import abspath, isfile, join as path_join
from posixpath import basename, dirname, join as posixpath_join, splitext
from re import IGNORECASE, compile as re_compile, sub
from subprocess import PIPE, Popen, run as run_process
from threading import Thread
from time import time
from typing import Callable, Optional
from uuid import NAMESPACE_URL, uuid5
from weakref import ref as weakref

import numpy as np
from PIL import Image
from psd_tools import PSDImage
from psd_tools.api.effects import GradientOverlay, Stroke
from psd_tools.api.layers import AdjustmentLayer, FillLayer, PixelLayer
from psd_tools.api.links import FILETYPES, LINK_DATE, comp_info, content_descriptor, link_content_id, linked_file, place
from psd_tools.constants import BlendMode, ColorMode, LinkedLayerType, Resource, StrokeFillType, Tag
from psd_tools.psd.descriptor import Descriptor, DescriptorBlock, Double, Enumerated, Integer, List, String, UnitFloat
from psd_tools.psd.linked_layer import LinkedLayer, LinkedLayers
from psd_tools.psd.tagged_blocks import SmartObjectLayerData, TaggedBlock
from psd_tools.terminology import Unit

from commands.psd_regions import badge_layers, comp_names, placed_data
from global_config import EDITS_PATH, STARS_DIR, TYPES_DIR

# ========================
# Configuration
# ========================
LINKED_DIR = "MDW/Linked"
INK_ALPHA = 32                  # place_trim: ink boxes over this alpha (P2: faint alpha moved Equip.png by 20 px)
NAME_MAX = 119                  # a new file's name, characters (under 120)
UNSAFE = re_compile(r'[\\/:*?"<>|\x00-\x1f\x7f]')
MAGIC = ((b"\x89PNG", "png"), (b"\xff\xd8\xff", "jpg"), (b"GIF8", "gif"), (b"8BPS\x00\x01", "psd"),
         (b"8BPS\x00\x02", "psb"), (b"II*\x00", "tif"), (b"MM\x00*", "tif"), (b"%PDF", "pdf"))
RASTER = ("png", "jpg", "gif", "webp")      # decoded by PIL; psd and psb by the fork's composite
BYTES, INK, REDRAW, LINKED, NEW = 1, 2, 3, 4, 5
MESH_TOL = 0.01                 # px: a warpCustom mesh this close to its quad's grid is no warp
QUAD_TOL = 0.01                 # px: corners this close make an upright rectangle
PPI_TOL = 0.01                  # a stored Rslt this close to its file's ppi is right
NOT_IN_REPO = "Links {name}, which is not in the repo: push that file."
NOT_REDRAWN = "{layer} links {name}, changed since: Card sync could not draw it again ({why}); update it in Photoshop."
SWEEP_TRAILER = "Card-sweep: linked"
GLYPHS_TRAILER = "Card-sweep: glyphs"           # psd_glyphs: icon glyphs drawn again in the same commit
EDITED_KEYS = (b"SoCo", b"GdFl", b"PtFl", b"brit", b"levl", b"curv", b"expA", b"vibA", b"hue ", b"hue2",  # fill and
               b"blnc", b"blwh", b"phfl", b"mixr", b"clrL", b"nvrt", b"post", b"thrs", b"selc", b"grdm")  # adjustments
CARDS_CAP = 60                  # Card sync redraws at most this many PSDs a run (C6; M7 sets it)
LOOK = 32                       # look_of: ink box at INK_ALPHA, premultiplied, area-resized to LOOK x LOOK
LOOK_SAME = 8.0                 # mean level apart: a Types icon at another size, no name needed (renamed copies <= 5.7)
LOOK_APART = 0.6                # ...and this share of the next Types file's (Lord Crump's sparkle: 1.8 vs 6.3)
LOOK_NAMED = 16.0               # named like a Types file: this close (an old Equip.png 12.8; other art 18.5 and up)
BLURS = (b"GsnB", "GsnB", b"MtnB", "MtnB")       # Gaussian and Motion Blur: a filter mask does not refuse them
PERSPECTIVE = (b"perspectiveWarpTransform", "perspectiveWarpTransform")
QUAD_FILTERS = (b"rigidTransform", "rigidTransform", *PERSPECTIVE)   # Puppet and Perspective Warp: on the layer's quad
# Photoshop 2023's Image Interpolation (Preferences > General): its relink and Update draw a placed layer again with it,
# not the pick a Free Transform made (probed 11-13). draw() modes past PIL's; PS_AUTO is Photoshop's default.
PS_NEAREST, PS_BILINEAR, PS_BICUBIC, PS_SMOOTHER, PS_SHARPER, PS_AUTO = range(10, 16)
# Bicubic Sharper's kernel per reduction (fitted on Photoshop 2023's probes, effectsgaps 11-13): t = 0, 1/8 .. 2.25
# output px; between two scales on log2, outside them the nearer one
SHARPER = {
    0.263: (1.0, .974, .922, .864, .784, .658, .5, .308, .09, -.155, -.295, -.347, -.333, -.266, -.193, -.1, -.045,
            -.023, -.023),
    0.369: (1.0, .963, .925, .868, .749, .629, .485, .295, .089, -.136, -.26, -.303, -.295, -.233, -.16, -.081, -.018,
            -.008, -.012),
    0.713: (1.0, .983, .936, .851, .716, .564, .405, .237, .066, -.094, -.186, -.216, -.206, -.169, -.113, -.057, -.015,
            -.002, -.005),
    0.931: (1.0, .989, .937, .841, .698, .534, .363, .198, .052, -.071, -.14, -.161, -.156, -.126, -.085, -.043, -.012,
            .001, -.001)}
# Photoshop 2023's draw of fork_draws_knockout's probe (kofix 11-11): tsly -> (left, right) pixel; None: alpha 0
KNOCKOUT_PROBE = {None: ((127, 0, 128, 255), (255, 0, 0, 255)), 0: ((0, 0, 255, 128), None)}
KNOCKOUT_TOL = 2                # levels off Photoshop's probe pixels


# ========================
# Helper Functions
# ========================
def git_blob(data: bytes) -> str:
    """The git blob sha of bytes."""
    return sha1(b"blob %d\x00" % len(data) + data).hexdigest()


def file_type(data: bytes, filename: str = "") -> str:
    """A file's type by its magic bytes, else its name's extension ("" when neither tells)."""
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    for magic, kind in MAGIC:
        if data.startswith(magic):
            return kind
    ext = splitext(filename.strip("\x00"))[1].lower().lstrip(".")
    return {"jpeg": "jpg", "tiff": "tif"}.get(ext, ext)


def _text(value) -> str:
    value = getattr(value, "value", value) or ""
    return (value.decode("latin-1") if isinstance(value, bytes) else str(value)).replace("\x00", "")


def decode(data: bytes, kind: str) -> Optional[np.ndarray]:
    """A file's pixels as straight RGBA uint8 in its own colours (psd and psb through the fork's composite), None when
    unreadable or when the fork cannot draw it (undrawable)."""
    return _decoded(data, kind)[0]


def _decoded(data: bytes, kind: str) -> tuple:
    """(decode's pixels, the file's ICC profile or None). An RGB psd or psb is read with no ICC step (in_document
    converts it once, as Photoshop places it; through sRGB clipped saturated colours, effectsgaps 11-13)."""
    try:
        if kind in ("psd", "psb"):
            doc = PSDImage.open(BytesIO(data))
            if undrawable(doc):
                return None, None
            rgb = doc.color_mode == ColorMode.RGB
            pixels = np.asarray(doc.composite(ignore_preview=True, apply_icc=not rgb).convert("RGBA"))
            return pixels, doc.image_resources.get_data(Resource.ICC_PROFILE) if rgb else None
        with Image.open(BytesIO(data)) as image:
            return np.asarray(image.convert("RGBA")), image.info.get("icc_profile")
    except Exception:
        return None, None


@cache
def fork_draws_knockout() -> bool:
    """
    Whether the installed fork draws a knockout pass-through group as Photoshop 2023 does: a red canvas under such a
    group holding half-alpha blue on its left half, Transparency Shapes Layer on and off, against Photoshop's pixels
    (KNOCKOUT_PROBE). False up to cards-20261111 (fork #707: united with the canvas, tsly unread; custombars 11-11).
    """
    try:
        for tsly, (left, right) in KNOCKOUT_PROBE.items():
            psd = PSDImage.new("RGBA", (8, 4))
            PixelLayer.frompil(Image.new("RGBA", (8, 4), (255, 0, 0, 255)), psd, "under")
            half = Image.new("RGBA", (8, 4))
            half.paste((0, 0, 255, 128), (0, 0, 4, 4))
            group = psd.create_group([PixelLayer.frompil(half, psd, "over")], name="knockout")
            group.blend_mode = BlendMode.PASS_THROUGH
            group.tagged_blocks.set_data(Tag.KNOCKOUT_SETTING, 1)
            if tsly is not None:
                group.tagged_blocks.set_data(Tag.TRANSPARENCY_SHAPES_LAYER, tsly)
            drawn = np.asarray(psd.composite(ignore_preview=True).convert("RGBA"), np.int16)
            off = drawn[2, 6, 3] if right is None else np.abs(drawn[2, 6] - right).max()
            if max(np.abs(drawn[2, 1] - left).max(), off) > KNOCKOUT_TOL:
                return False
        return True
    except Exception:                           # a fork that cannot even build the probe draws none
        return False


def undrawable(psd: PSDImage) -> list:
    """
    The names of psd's shown layers the fork cannot draw as Photoshop does (its own tree: a smart object's stored
    pixels are drawn, never its document): a knockout until fork_draws_knockout(), Transparency Shapes Layer off on a
    layer with effects (no fork spreads them over its masks). The bot draws no PSD that has one (kofix 11-11).
    """
    out = []
    for layer in psd.descendants():
        blocks = layer.tagged_blocks
        if blocks is None:
            continue
        if ((blocks.get_data(Tag.KNOCKOUT_SETTING, 0) and not fork_draws_knockout())
                or (not blocks.get_data(Tag.TRANSPARENCY_SHAPES_LAYER, 1) and layer.has_effects())) and layer.is_visible():
            out.append(layer.name)
    return out


def ink_box(rgba: np.ndarray, alpha: int = 1) -> Optional[tuple]:
    """The box of the pixels at alpha or more (x0, y0, x1, y1), None when there are none."""
    ys, xs = np.nonzero(rgba[..., 3] >= alpha)
    if not len(xs):
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def ink_key(rgba: Optional[np.ndarray]) -> Optional[tuple]:
    """Equal for two pictures with the same ink: RGBA over the alpha > 0 box, colour under alpha 0 cleared."""
    box = ink_box(rgba) if rgba is not None else None
    if box is None:
        return None
    crop = rgba[box[1]:box[3], box[0]:box[2]].copy()
    crop[crop[..., 3] == 0] = 0
    return crop.shape[1], crop.shape[0], sha1(crop.tobytes()).hexdigest()


def look_of(rgba: Optional[np.ndarray]) -> Optional[str]:
    """A picture's look, size apart (TypesIndex.match): its ink box at INK_ALPHA premultiplied, area-resized to LOOK x
    LOOK, as base64 (the catalogue's "look"); None without ink."""
    box = ink_box(rgba, INK_ALPHA) if rgba is not None and rgba.ndim == 3 and rgba.shape[2] == 4 else None
    if box is None:
        return None
    crop = rgba[box[1]:box[3], box[0]:box[2]].astype(np.float32)
    crop[..., :3] *= crop[..., 3:] / 255.0
    image = Image.fromarray(np.round(crop).astype(np.uint8), "RGBA").resize((LOOK, LOOK), Image.BOX)
    return b64encode(np.asarray(image).tobytes()).decode()


def _look(text: str) -> np.ndarray:
    return np.frombuffer(b64decode(text), np.uint8).astype(np.float32)


def stem_key(name: str) -> str:
    """A layer or file name as names match: no extension or ' copy N', letters and digits only."""
    name = sub(r"\.(png|jpe?g|gif|webp|psb|psd)$", "", name.strip(), flags=IGNORECASE)
    return sub(r"[^a-z0-9]+", "", sub(r"\s+copy(\s+\d+)?$", "", name, flags=IGNORECASE).lower())


def file_name(stem: str, layer: str, ext: str, taken: set) -> str:
    """
    A new MDW/Linked file's name, "<PSD stem> - <layer>.<ext>": no `/ \\ : * ? " < > |` or control characters, no
    trailing dot or space, under 120 characters, unique case-folded against taken (" (2)" and on added); taken gets it.
    """
    def clean(text: str) -> str:
        return sub(r"\s+", " ", UNSAFE.sub("_", text)).strip().rstrip(". ") or "layer"
    base = f"{clean(stem)} - {clean(layer)}"
    n = 1
    while True:
        tail = f" ({n})" if n > 1 else ""
        room = NAME_MAX - len(tail) - len(ext) - 1
        name = f"{base[:room].rstrip('. ')}{tail}.{ext}"
        if name.casefold() not in taken:
            taken.add(name.casefold())
            return name
        n += 1


def _bar(placed) -> bool:
    """A stat bar: a smart object whose layer comps are all numbers (psd_regions.comp_bars' test). It stays embedded."""
    names = comp_names(placed) if placed is not None else {}
    return bool(names) and all(name.isdigit() for name in names.values())


def kept_embedded(data: bytes) -> bool:
    """Contents a person edits inside (owner 2026-11-08): a PSD or PSB holding a fill or adjustment layer, or a gradient
    overlay or stroke, at any depth. Parsed only when one of their keys is in the bytes."""
    if data[:4] != b"8BPS" or not (b"GrFl" in data or any(b"8BIM" + key in data for key in EDITED_KEYS)):
        return False
    try:
        psd = PSDImage.open(BytesIO(data))
        if any(isinstance(layer, (FillLayer, AdjustmentLayer)) or any(
                isinstance(fx, GradientOverlay) or isinstance(fx, Stroke) and fx.fill_type == StrokeFillType.GRADIENT
                for fx in layer.effects) for layer in psd.descendants()):
            return True
        nested = [item.data or b"" for _, item in _items_of(psd).values() if item.kind == LinkedLayerType.DATA]
    except Exception:                       # unreadable contents: linked as any picture
        return False
    return any(kept_embedded(one) for one in nested)


def _items_of(psd: PSDImage) -> dict:
    """{uuid: (tag, LinkedLayer)} of the document's lnk2/lnk3/lnkE items."""
    out, blocks = {}, psd._record.layer_and_mask_information.tagged_blocks
    for tag in (Tag.LINKED_LAYER1, Tag.LINKED_LAYER2, Tag.LINKED_LAYER3, Tag.LINKED_LAYER_EXTERNAL):
        for item in (blocks.get_data(tag) or []) if blocks is not None and tag in blocks else []:
            out[_text(item.uuid)] = (tag, item)
    return out


def _uid(layer) -> Optional[str]:
    placed = placed_data(layer)
    return _text(placed.get(b"Idnt")) if placed is not None and b"Idnt" in placed else None


def corners_of(layer) -> list:
    """A placed layer's quad: its Trnf corners TL TR BR BL (8 floats)."""
    return [float(v) for v in placed_data(layer).get(b"Trnf") or []]


def _size_of(layer) -> tuple:
    size = placed_data(layer).get(b"Sz  ") or {}
    return float(size.get(b"Wdth", 0)), float(size.get(b"Hght", 0))


def upright(corners: list) -> bool:
    """The quad is an upright rectangle (no turn, skew or perspective)."""
    x0, y0, x1, y1, x2, y2, x3, y3 = corners
    return (abs(y0 - y1) < QUAD_TOL and abs(y2 - y3) < QUAD_TOL and abs(x0 - x3) < QUAD_TOL and abs(x1 - x2) < QUAD_TOL
            and x1 > x0 and y3 > y0)


def snapped(corners: list) -> list:
    """An upright quad as Photoshop's Update places a file of a new pixel size (S0, 11-07; 238 of 238 layers, 11-08):
    its corner and its size each rounded to whole pixels."""
    x0, y0, x1, _, _, y1, _, _ = corners
    w, h = floor(x1 - x0 + 0.5), floor(y1 - y0 + 0.5)
    left, top = floor(x0 + 0.5), floor(y0 + 0.5)
    return [float(v) for v in (left, top, left + w, top, left + w, top + h, left, top + h)]


def warped(layer) -> bool:
    """A real warp (PLAN M4): a preset warp with a bend, or a warpCustom mesh off its quad's own grid. Photoshop stores
    warpCustom on plain placements too."""
    warp = (placed_data(layer) or {}).get(b"warp") or {}
    style = getattr(warp.get(b"warpStyle"), "enum", b"warpNone")
    if style == b"warpNone":
        return False
    if style != b"warpCustom":
        return any(abs(float(warp.get(key, 0.0))) > 1e-9 for key in (b"warpValue", b"warpPerspective", b"warpPerspectiveOther"))
    mesh = ((warp.get(b"customEnvelopeWarp") or {}).get(b"meshPoints")) or {}
    bounds = warp.get(b"bounds") or {}
    xs, ys = mesh.get(b"Hrzn"), mesh.get(b"Vrtc")
    if xs is None or ys is None or not bounds:
        return True
    left, top = float(bounds[b"Left"]), float(bounds[b"Top "])
    width, height = float(bounds[b"Rght"]) - left, float(bounds[b"Btom"]) - top
    u, v = int(warp.get(b"uOrder", 4)), int(warp.get(b"vOrder", 4))
    xs, ys = [float(x) for x in xs.values], [float(y) for y in ys.values]
    if len(xs) != u * v or len(ys) != u * v:
        return True
    return any(abs(xs[r * u + c] - (left + c * width / (u - 1))) > MESH_TOL or
               abs(ys[r * u + c] - (top + r * height / (v - 1))) > MESH_TOL for r in range(v) for c in range(u))


def _filtered(layer) -> bool:
    """Smart filters: their FEid source would show the old file after a redraw (PLAN R7)."""
    blocks = layer._record.tagged_blocks
    return any(key in blocks for key in (Tag.FILTER_EFFECTS1, Tag.FILTER_EFFECTS2, Tag.FILTER_EFFECTS3)) or \
        bool((placed_data(layer) or {}).get(b"filterFX"))


def _on(desc, key: bytes = b"enab") -> bool:
    return bool(getattr(desc.get(key), "value", desc.get(key, True)))


def _plain_source(layer) -> bool:
    """No filter blocks on the layer's own record and its FEid source (if any) 8-bit RGBA: _filter_source rewrites it."""
    blocks = layer._record.tagged_blocks
    if any(key in blocks for key in (Tag.FILTER_EFFECTS1, Tag.FILTER_EFFECTS2, Tag.FILTER_EFFECTS3, Tag.FILTER_MASK)):
        return False
    item = layer.smart_object.filter_item
    return item is None or (item.depth == 8 and layer._psd.pil_mode.rstrip("A") == "RGB" and
                            all(item.channels[k].is_written for k in (0, 1, 2, -1)))


def fork_filters(layer) -> bool:
    """The fork draws the layer's smart filters on a new picture (SmartObject.can_draw_filters) and its FEid source is
    plain: none on, or one Gaussian or Motion Blur (a filter mask does not refuse: the composite applies it), Puppet
    Warp, Perspective Warp (a turned quad: at a scale the fork's place_picture is proven at), Invert or Reduce Noise
    (proven with the mask off or white)."""
    so = layer.smart_object
    if not _plain_source(layer) or not so.can_draw_filters():
        return False
    fx = so.filters
    found = [one for one in fx.get(b"filterFXList") or [] if _on(one)] if fx is not None and _on(fx) else []
    return not found or getattr(found[0].get(b"Fltr"), "classID", None) in BLURS or not _masked(so)


def _masked(so) -> bool:
    """A filter mask on that hides some of the filters: painted, or black past its rectangle."""
    if not so.filter_mask_enabled:
        return False
    try:
        mask = so.filter_mask()
    except ValueError:
        return True
    return mask is not None and (not so.filter_mask_extends_white or int(mask[1].min()) < 255)


def _filter_on(layer, classes: tuple) -> bool:
    fx = (placed_data(layer) or {}).get(b"filterFX")
    return bool(fx) and _on(fx) and any(
        _on(item) and getattr(item.get(b"Fltr"), "classID", None) in classes
        for item in fx.get(b"filterFXList") or [] if isinstance(item, Descriptor))


def _puppet(layer) -> bool:
    """A Puppet or Perspective Warp on: its mesh or quad follows the layer's quad."""
    return _filter_on(layer, QUAD_FILTERS)


def _quad_kept(layer, quad: Optional[list]) -> bool:
    """No Puppet or Perspective Warp, or quad the layer's own: a quad moved with the ink kept in place (a trim, a fit)
    would move the warp off it."""
    return quad is None or not _puppet(layer) or bool(np.allclose(quad, corners_of(layer), atol=QUAD_TOL))


def _turned_update(layer, size: tuple, boxes: Optional[tuple] = None) -> bool:
    """A file of a new size (w, h) on a turned quad under a Perspective Warp, no trim (boxes) or warp: Photoshop's
    Update follows by the affine of three corners (r7-0's oracle), the fork's update_filters writes the warp so."""
    return not boxes and not warped(layer) and _filter_on(layer, PERSPECTIVE) and not upright(corners_of(layer)) and \
        tuple(size) != _size_of(layer)


def _filter_source(layer, rgba: Optional[np.ndarray], box: tuple, corners: list) -> None:
    """The layer's FEid item (its smart filters' input, PLAN R7) drawn again: the new picture unfiltered over its quad's
    box and the canvas, as Photoshop caches it. Nothing without one."""
    from psd_tools.compression import compress
    from psd_tools.constants import Compression
    item = layer.smart_object.filter_item
    if item is None:
        return
    width, height = layer._psd.width, layer._psd.height
    xs, ys = corners[0::2], corners[1::2]
    x0, y0 = min(0, int(np.floor(min(xs)))), min(0, int(np.floor(min(ys))))
    x1, y1 = max(width, int(np.ceil(max(xs)))), max(height, int(np.ceil(max(ys))))
    plane = np.zeros((y1 - y0, x1 - x0, 4), np.uint8)
    if rgba is not None:
        plane[box[1] - y0:box[3] - y0, box[0] - x0:box[2] - x0] = (np.clip(rgba, 0, 1) * 255 + 0.5).astype(np.uint8)
    for k, channel in zip(range(4), (item.channels[0], item.channels[1], item.channels[2], item.channels[-1])):
        channel.compression = Compression.RLE
        channel.data = compress(np.ascontiguousarray(plane[..., k]).tobytes(), Compression.RLE, x1 - x0, y1 - y0, 8, 2)
    item.rectangle = (y0, x0, y1, x1)


def _kept(layer, quad: list) -> bool:
    """A trim's quad under a Puppet or Perspective Warp: the fork rewrites the warp to map the canvas as before
    (SmartObject.keep_filters), the layer's pixels kept."""
    return layer.smart_object.can_keep_filters(quad)


def fork_warp(layer) -> bool:
    """The fork draws the layer's warp on a new picture (SmartObject.can_draw_warp: a warpCustom of 4 x 4 points over
    its whole content) and no smart filters are on it."""
    return not _filtered(layer) and layer.smart_object.can_draw_warp()


def filters_on(layer, corners: Optional[list], size: Optional[tuple] = None) -> bool:
    """The fork draws the layer's smart filters on a new quad too, for a file of size (w, h) (a Mosaic's not above or
    left of the canvas, a Perspective Warp's upright or at a scale its place_picture is proven at)."""
    return layer.smart_object.can_draw_filters(corners, size)


def why_not_redrawn(layer, same_size: bool = False) -> Optional[str]:
    """Why a placed layer's pixels cannot be drawn again from its file, else None. A warp only when fork_warp draws it,
    from a file of another pixel size (not same_size) only on an upright quad (the fork's update_warp)."""
    if warped(layer) and not (fork_warp(layer) and (same_size or upright(corners_of(layer)))):
        return "a warp"
    if _filtered(layer) and not fork_filters(layer):
        return "smart filters"
    corners = corners_of(layer)
    if len(corners) != 8 or abs(_area(corners)) < 1.0:
        return "a placement the redraw cannot reproduce"
    return None


def _area(corners: list) -> float:
    xs, ys = corners[0::2], corners[1::2]
    return 0.5 * sum(xs[i] * ys[(i + 1) % 4] - xs[(i + 1) % 4] * ys[i] for i in range(4))


# ========================
# Placement
# ========================
def homography(width: float, height: float, corners: list) -> np.ndarray:
    """3x3 H taking content (0,0) (w,0) (w,h) (0,h) to the quad's corners TL TR BR BL."""
    src = ((0.0, 0.0), (width, 0.0), (width, height), (0.0, height))
    rows, rhs = [], []
    for (u, v), x, y in zip(src, corners[0::2], corners[1::2]):
        rows += [[u, v, 1, 0, 0, 0, -u * x, -v * x], [0, 0, 0, u, v, 1, -u * y, -v * y]]
        rhs += [x, y]
    h = np.linalg.solve(np.array(rows, float), np.array(rhs, float))
    return np.append(h, 1.0).reshape(3, 3)


def _apply(h: np.ndarray, u: float, v: float) -> tuple:
    x, y, w = h @ np.array([u, v, 1.0])
    return x / w, y / w


def place_trim(corners: list, old_size: tuple, new_size: tuple, old_box: tuple, new_box: tuple) -> list:
    """
    The quad a new file takes so its ink lands where the old content's did: new pixel (u, v) is old content
    (ox0 + (u - nx0) * sx, oy0 + (v - ny0) * sy), sx and sy the ink boxes' ratio (1 for a trim), mapped through the
    homography of the old content onto its quad (exact on parallelograms and on perspective quads).

    Args:
        corners: The layer's Trnf (TL TR BR BL)
        old_size, new_size: (width, height) of the old content (Sz) and of the new file
        old_box, new_box: Their ink boxes (x0, y0, x1, y1) in their own pixels

    Returns:
        The new corners (8 floats)
    """
    h = homography(old_size[0], old_size[1], corners)
    sx = (old_box[2] - old_box[0]) / (new_box[2] - new_box[0])
    sy = (old_box[3] - old_box[1]) / (new_box[3] - new_box[1])
    w, ht = new_size
    out = []
    for u, v in ((0.0, 0.0), (w, 0.0), (w, ht), (0.0, ht)):
        out += _apply(h, old_box[0] + (u - new_box[0]) * sx, old_box[1] + (v - new_box[1]) * sy)
    return [float(c) for c in out]


def _keys(t: np.ndarray, a: float) -> np.ndarray:
    t = np.abs(t)
    return np.where(t < 1, (a + 2) * t ** 3 - (a + 3) * t ** 2 + 1,
                    np.where(t < 2, a * t ** 3 - 5 * a * t ** 2 + 8 * a * t - 4 * a, 0.0))


def _kernel(mode: int, scale: float, reduce: bool) -> tuple:
    """A Photoshop mode's kernel at a side's scale: (weight of t, support); t in output px when reduced."""
    if mode == PS_AUTO:
        mode = PS_SHARPER if reduce else PS_SMOOTHER
    if mode == PS_BILINEAR:
        return (lambda t: np.clip(1 - np.abs(t), 0, None)), 1.0
    if mode == PS_SMOOTHER:                     # Keys -0.6 widened 8/7
        return (lambda t: _keys(np.asarray(t) * 7 / 8, -0.6)), 16 / 7
    if mode == PS_SHARPER and scale < 1:
        marks = sorted(SHARPER)
        x = float(np.log2(np.clip(scale, marks[0], marks[-1])))
        lo = max(m for m in marks if np.log2(m) <= x + 1e-9)
        hi = min(m for m in marks if np.log2(m) >= x - 1e-9)
        f = 0.0 if hi == lo else (x - np.log2(lo)) / (np.log2(hi) - np.log2(lo))
        table = (1 - f) * np.array(SHARPER[lo]) + f * np.array(SHARPER[hi])
        knots = np.arange(len(table)) / 8
        return (lambda t: np.interp(np.abs(t), knots, table, right=0.0)), float(knots[-1])
    return (lambda t: _keys(t, -0.75)), 2.0     # Bicubic (and Sharper enlarging)


def _taps(start: int, count: int, edge0: float, edge1: float, size: int, mode: int, reduce: bool) -> tuple:
    """Output pixels start .. start + count - 1 of a quad side [edge0, edge1] over size source pixels: (their weights,
    a sparse (count, size) float32 matrix: edges clamped, rows summing to 1; each pixel's coverage by the side)."""
    from scipy.sparse import csr_matrix
    scale = (edge1 - edge0) / size
    x = start + np.arange(count, dtype=np.float64)
    cover = np.clip(np.minimum(x + 1, edge1) - np.maximum(x, edge0), 0.0, 1.0)
    u = (x + 0.5 - edge0) / scale                # source position, pixel corners at whole numbers
    if mode == PS_NEAREST or (abs(scale - 1) < 1e-6 and abs(edge0 - round(edge0)) < 1e-6):
        index = np.clip(np.floor(u).astype(int), 0, size - 1)[:, None]
        weight = np.ones(index.shape)
    else:
        kernel, support = _kernel(mode, scale, reduce)
        shrink = min(scale, 1.0)
        reach = int(np.ceil(support / shrink)) + 1
        index = np.floor(u - 0.5).astype(int)[:, None] + np.arange(-reach, reach + 2)[None, :]
        weight = kernel((index + 0.5 - u[:, None]) * shrink)
        total = weight.sum(1, keepdims=True)
        index, weight = np.clip(index, 0, size - 1), weight / np.where(np.abs(total) > 1e-12, total, 1.0)
    rows = np.repeat(np.arange(count), index.shape[1])
    return csr_matrix((weight.ravel().astype(np.float32), (rows, index.ravel())), shape=(count, size)), cover


_FILLED: dict = {}      # id(picture) -> (its weakref, _filled's pixels)


def _filled(rgba: np.ndarray) -> np.ndarray:
    """A picture's float pixels, a clear one taking the nearest inked one's colour (Photoshop ignores clear pixels'
    RGB). Made once per picture array (never changed in place): image_mode's modes and every layer drawing it share
    it."""
    key = id(rgba)
    hit = _FILLED.get(key)
    if hit is not None and hit[0]() is rgba:
        return hit[1]
    src = rgba.astype(np.float32) / 255.0
    clear = src[..., 3] <= 0
    if clear.any() and not clear.all():
        from scipy.ndimage import distance_transform_edt
        rows, cols = distance_transform_edt(clear, return_distances=False, return_indices=True)
        src[..., :3] = src[rows, cols, :3]
    _FILLED[key] = (weakref(rgba, lambda _, key=key: _FILLED.pop(key, None)), src)
    return src


def _ps_resample(rgba: np.ndarray, corners: list, mode: int) -> tuple:
    """A picture (uint8 RGBA) on an upright quad as Photoshop 2023 draws a placed layer (effectsgaps 11-13, its probes):
    colour and alpha apart, a clear pixel taking the nearest inked one's colour, across, clipped, then down; Automatic
    sharper when the quad is smaller than the picture, else smoother. Returns (premultiplied RGBA, the quad's edge
    coverage in alpha; canvas box)."""
    src = _filled(rgba)
    height, width = src.shape[:2]
    left, top, right, bottom = corners[0], corners[1], corners[2], corners[5]
    reduce = (right - left) * (bottom - top) < width * height
    x0, y0, x1, y1 = int(np.floor(left)), int(np.floor(top)), int(np.ceil(right)), int(np.ceil(bottom))
    wx, xc = _taps(x0, x1 - x0, left, right, width, mode, reduce)
    wy, yc = _taps(y0, y1 - y0, top, bottom, height, mode, reduce)
    across = np.empty((height, x1 - x0, 4), np.float32)
    for k in range(4):
        across[..., k] = src[..., k] @ wx.T
    np.clip(across, 0.0, 1.0, out=across)
    out = np.asarray(wy @ across.reshape(height, -1), np.float32).reshape(y1 - y0, x1 - x0, 4)
    np.clip(out, 0.0, 1.0, out=out)
    out[..., :3] *= out[..., 3:]
    out *= (yc[:, None] * xc[None, :]).astype(np.float32)[..., None]
    return out, (x0, y0, x1, y1)


def draw(rgba: np.ndarray, corners: list, mode: int) -> tuple:
    """
    A picture drawn on its quad as a placed layer's pixels: premultiplied, resampled by mode (Image.NEAREST, BILINEAR,
    BICUBIC; an upright rectangle by resize over its exact box, any other quad by the inverse homography; a PS_ mode
    on an upright rectangle as Photoshop 2023 draws it, _ps_resample, on any other quad PIL's nearest or bicubic).

    Returns:
        (straight RGBA float32 over the drawn pixels, their canvas box), or (None, (0, 0, 0, 0)) when nothing shows
    """
    if mode >= PS_NEAREST and not upright(corners):
        mode = Image.NEAREST if mode == PS_NEAREST else Image.BICUBIC
    height, width = rgba.shape[:2]
    xs, ys = corners[0::2], corners[1::2]
    x0, y0, x1, y1 = int(np.floor(min(xs))), int(np.floor(min(ys))), int(np.ceil(max(xs))), int(np.ceil(max(ys)))
    if x1 <= x0 or y1 <= y0:
        return None, (0, 0, 0, 0)
    if mode >= PS_NEAREST:
        out, (x0, y0, _, _) = _ps_resample(rgba, corners, mode)
    else:
        src = rgba.astype(np.float32) / 255.0
        pre = np.dstack([src[..., :3] * src[..., 3:], src[..., 3]])
        size = (x1 - x0, y1 - y0)
        sx, sy = (corners[2] - corners[0]) / width, (corners[5] - corners[1]) / height
        margin = 8 + (int(np.ceil(max(1 / abs(sx), 1 / abs(sy)))) if upright(corners) else 0)
        padded = np.zeros((height + 2 * margin, width + 2 * margin, 4), np.float32)
        padded[margin:margin + height, margin:margin + width] = pre
        if upright(corners):
            box = ((x0 - corners[0]) / sx + margin, (y0 - corners[1]) / sy + margin,
                   (x1 - corners[0]) / sx + margin, (y1 - corners[1]) / sy + margin)
            out = np.dstack([np.asarray(Image.fromarray(np.ascontiguousarray(padded[..., k]), "F").resize(
                size, mode, box=box)) for k in range(4)])
        else:
            inverse = np.linalg.inv(homography(width, height, corners))
            shift = np.array([[1, 0, margin], [0, 1, margin], [0, 0, 1]], float) @ inverse @ \
                np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1]], float)
            shift = shift / shift[2, 2]
            coeffs = tuple(shift.flatten()[:8])
            out = np.dstack([np.asarray(Image.fromarray(np.ascontiguousarray(padded[..., k]), "F").transform(
                size, Image.Transform.PERSPECTIVE, coeffs, mode)) for k in range(4)])
    alpha = np.clip(out[..., 3], 0.0, 1.0)
    shown = np.round(alpha * 255) > 0
    rows, cols = np.flatnonzero(shown.any(1)), np.flatnonzero(shown.any(0))
    if not len(cols):
        return None, (0, 0, 0, 0)
    c0, c1, r0, r1 = int(cols[0]), int(cols[-1]) + 1, int(rows[0]), int(rows[-1]) + 1
    out, alpha = out[r0:r1, c0:c1], alpha[r0:r1, c0:c1]
    rgb = np.where(alpha[..., None] > 0, np.clip(out[..., :3], 0.0, None) / np.maximum(alpha, 1e-6)[..., None], 0.0)
    straight = np.dstack([np.clip(rgb, 0.0, 1.0), alpha]).astype(np.float32)
    return straight, (x0 + c0, y0 + r0, x0 + c1, y0 + r1)


def in_document(psd: PSDImage, rgba: np.ndarray, profile: Optional[bytes]) -> np.ndarray:
    """A file's pixels in the card's colours, as Photoshop places them: as they are in the card's own profile, else its
    profile (else sRGB) into the card's when either is not sRGB (psd_edit._make_icon's rule)."""
    from commands.psd_edit import foreign_profile
    target = foreign_profile(psd)
    if (target is None and not profile) or (profile and profile == psd.image_resources.get_data(Resource.ICC_PROFILE)):
        return rgba
    from PIL import ImageCms
    def cms(data): return ImageCms.ImageCmsProfile(BytesIO(data)) if data else ImageCms.createProfile("sRGB")
    image = Image.fromarray(rgba, "RGBA")
    out = ImageCms.profileToProfile(image.convert("RGB"), cms(profile), cms(target), outputMode="RGB")
    out.putalpha(image.getchannel("A"))
    return np.asarray(out)


def picture(psd: PSDImage, data: bytes, kind: str) -> Optional[np.ndarray]:
    """A linked file's pixels in the card's colours (decode, then in_document), None when unreadable."""
    rgba, profile = _decoded(data, kind)
    return None if rgba is None else in_document(psd, rgba, profile)


def redraw(layer, rgba: np.ndarray, corners: list, mode: int) -> tuple:
    """
    A placed layer's pixels drawn again from a file (rgba: its pixels in the card's colours) on corners at mode, its
    mask and effects kept, its smart filters drawn too by the fork (fork_filters) with their FEid source the new
    picture, a warp by the fork from the file (fork_warp: nearest, mode unused; a file of another size after its
    update_warp), a turned quad under a Perspective Warp by the fork's place_picture (Photoshop's mip resample, mode
    unused) (the link's Trnf and Sz are written by SmartObject.link or relink). Returns the canvas box drawn (old and
    new pixels').
    """
    from psd_tools.api.layers import TypeLayer      # the fork's raster writer: channels and rect, the record kept
    before, so = tuple(layer.bbox), layer.smart_object
    if warped(layer):
        out, box = so.draw_warp(rgba, corners)
    elif _filter_on(layer, PERSPECTIVE) and not upright(corners):
        out, box = so.place_picture(rgba, corners)
        out = out if out.size else None
    else:
        out, box = draw(rgba, corners, mode)
    if _filtered(layer):                        # filters before the source: a Puppet Warp samples the old one
        size = (rgba.shape[1], rgba.shape[0])
        drawn, where = so.draw_filters(out, box, corners, size=size) if out is not None else (None, box)
        _filter_source(layer, out, box, corners)
        out, box = (drawn, where) if drawn is not None and drawn.size else (None, (0, 0, 0, 0))
    TypeLayer._store_raster(layer, out if out is not None else np.zeros((0, 0, 4), np.float32), box)
    layer._invalidate_bbox()
    boxes = [b for b in (before, box) if b[2] > b[0] and b[3] > b[1]]
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)) \
        if boxes else (0, 0, 0, 0)


# ========================
# Link records (the fork's SmartObject.link, relink and psd_tools.api.links)
# ========================
def canonical(rel: str, path: str) -> dict:
    """A link's path strings as the fork writes them: relPath from the PSD's folder, fullPath = originalPath =
    LINK_ROOT + the repo path."""
    made = linked_file(path, rel, basename(path))
    return {key: _text(made[key.encode()]) for key in ("relPath", "fullPath", "originalPath")}


def _layer_of(psd: PSDImage, uuid: str):
    return next(layer for layer in psd.descendants() if layer.kind == "smartobject" and _uid(layer) == uuid)


def link_item(psd: PSDImage, uuid: str, rel: str, path: str, data: bytes, quads: Optional[dict] = None,
              pixels: Optional[tuple] = None) -> None:
    """An embedded item made a link to path (a repo file of these bytes) by the fork (SmartObject.link): every layer
    sharing it follows; quads: {old corners: new corners} per layer, pixels the file's (width, height) when not the
    embedded file's."""
    corners = (lambda old: quads[tuple(old)]) if quads else None
    _layer_of(psd, uuid).smart_object.link(path, len(data), blob=git_blob(data), psd_path=rel, pixels=pixels,
                                           corners=corners)
    set_ppi(_layers_of(psd, uuid), ppi(data, path))     # not the embedded copy's: Update would resize it


def relink(psd: PSDImage, uuid: str, rel: str, path: str, size: int, blob: str, quads: Optional[dict] = None,
           pixels: Optional[tuple] = None) -> None:
    """A link pointed at a file (G3's duplicate merge) or given its new size (Card sync): strings, size, contentID,
    and per layer its new corners (quads) and Sz (pixels)."""
    corners = (lambda old: quads[tuple(old)]) if quads else None
    _layer_of(psd, uuid).smart_object.relink(path, size, blob=blob, psd_path=rel, pixels=pixels, corners=corners)


def _new_item(uuid: str, rel: str, path: str, data: bytes) -> LinkedLayer:
    """A new lnkE item linking path, as the fork's SmartObject.link writes one (link_pixels: no embedded item to turn)."""
    return LinkedLayer(kind=LinkedLayerType.EXTERNAL, version=8, uuid=uuid, filename=basename(path) + "\x00",
                       filetype=FILETYPES.get(file_type(data, path), b"\x00\x00\x00\x00"), creator=b"\x00\x00\x00\x00",
                       filesize=len(data), open_file=comp_info(), linked_file=linked_file(path, rel, basename(path)),
                       timestamp=LINK_DATE, data=b"", child_id="\x00", mod_time=0.0, lock_state=0,
                       content_descriptor=content_descriptor(link_content_id(git_blob(data), rel, uuid)))


def _add_item(psd: PSDImage, item: LinkedLayer) -> None:
    """item appended to the document's lnkE (a new lnkE after the last lnk2/lnk3 block, where Photoshop writes it)."""
    blocks = psd._record.layer_and_mask_information.tagged_blocks
    if Tag.LINKED_LAYER_EXTERNAL in blocks:
        blocks.get_data(Tag.LINKED_LAYER_EXTERNAL).append(item)
        return
    lists = (Tag.LINKED_LAYER1, Tag.LINKED_LAYER2, Tag.LINKED_LAYER3)
    items = list(blocks.items())
    at = max((i + 1 for i, (key, _) in enumerate(items) if key in lists), default=len(items))
    items.insert(at, (Tag.LINKED_LAYER_EXTERNAL, TaggedBlock(signature=b"8BIM", key=Tag.LINKED_LAYER_EXTERNAL,
                                                            data=LinkedLayers([item]))))
    blocks.clear()
    for key, value in items:
        blocks[key] = value


def _block(items: dict, name: str = "\x00", cls: bytes = b"null", block: bool = True):
    out = (DescriptorBlock if block else Descriptor)(name=name, classID=cls)
    for key, value in items.items():
        out[key] = value
    return out


def _irb_ppi(blocks: bytes) -> Optional[float]:
    """ResolutionInfo's hRes (16.16) in Photoshop's 8BIM resource blocks, None without it."""
    at = 0
    while at + 12 <= len(blocks) and blocks[at:at + 4] == b"8BIM":
        key, name = int.from_bytes(blocks[at + 4:at + 6], "big"), blocks[at + 6]
        at += 6 + (name + 2 & ~1)
        size = int.from_bytes(blocks[at:at + 4], "big")
        if key == 0x03ED and size >= 4:
            return int.from_bytes(blocks[at + 4:at + 8], "big") / 65536
        at += 4 + (size + 1 & ~1)
    return None


def ppi(data: bytes, path: str = "") -> float:
    """
    A file's resolution as Photoshop reads it into a placed layer's Rslt (Update and Relink keep the layer's size only
    when they match): a PNG's pHYs (per metre, rounded), a PSD's or PSB's ResolutionInfo, a JPEG's Photoshop
    ResolutionInfo, else its JFIF or EXIF density; 72 when it has none.
    """
    kind, found = file_type(data, path), None
    try:
        if kind == "png":
            at = 8
            while at + 12 <= len(data) and data[at + 4:at + 8] not in (b"pHYs", b"IDAT", b"IEND"):
                at += 12 + int.from_bytes(data[at:at + 4], "big")
            if data[at + 4:at + 8] == b"pHYs" and data[at + 16] == 1:
                found = round(int.from_bytes(data[at + 8:at + 12], "big") * 0.0254)
        elif kind in ("psd", "psb"):
            at = 30 + int.from_bytes(data[26:30], "big")
            found = _irb_ppi(data[at + 4:at + 4 + int.from_bytes(data[at:at + 4], "big")])
        elif kind == "jpg":
            at = 2
            while found is None and at + 4 <= len(data) and data[at] == 0xFF and data[at + 1] not in (0xDA, 0xD9):
                size = int.from_bytes(data[at + 2:at + 4], "big")
                if data[at + 1] == 0xED and data[at + 4:at + 18] == b"Photoshop 3.0\x00":
                    found = _irb_ppi(data[at + 18:at + 2 + size])
                at += 2 + size
        if found is None and kind not in ("png", "psd", "psb"):
            with Image.open(BytesIO(data)) as image:
                found = (image.info.get("dpi") or (0,))[0]
    except Exception:
        found = None
    return float(found) if found and found > 0 else 72.0


def placed_ppi(layer) -> Optional[float]:
    """A placed layer's stored Rslt, None without one."""
    found = (placed_data(layer) or {}).get(b"Rslt")
    return float(found.value) if found is not None else None


def _ppi_kept(layer, value: float) -> bool:
    """The layer stores the file's ppi (value) as its Rslt."""
    stored = placed_ppi(layer)
    return stored is not None and abs(stored - value) <= PPI_TOL


def set_ppi(layers, value: float) -> None:
    """Each placed layer's Rslt set to its file's resolution (ppi)."""
    for layer in layers:
        placed = placed_data(layer)
        if placed is not None:
            placed[b"Rslt"] = UnitFloat(unit=Unit.Density, value=float(value))


def _placed_block(uuid: str, placed: str, corners: list, size: tuple, resolution: float = 72.0) -> DescriptorBlock:
    """A new linked layer's SoLE descriptor (Photoshop 2023's for a placed PNG, no warp)."""
    w, h = (float(v) for v in size)
    frames = lambda: _block({b"numerator": Integer(0), b"denominator": Integer(600)}, block=False)
    bounds = _block({b"Top ": Double(0.0), b"Left": Double(0.0), b"Btom": Double(h), b"Rght": Double(w)},
                    cls=b"classFloatRect", block=False)
    warp = _block({b"warpStyle": Enumerated(typeID=b"warpStyle", enum=b"warpNone"), b"warpValue": Double(0.0),
                   b"warpPerspective": Double(0.0), b"warpPerspectiveOther": Double(0.0),
                   b"warpRotate": Enumerated(typeID=b"Ornt", enum=b"Hrzn"), b"bounds": bounds,
                   b"uOrder": Integer(4), b"vOrder": Integer(4)}, cls=b"warp", block=False)
    return _block({b"Idnt": String(uuid + "\x00"), b"placed": String(placed + "\x00"), b"PgNm": Integer(1),
                   b"totalPages": Integer(1), b"Crop": Integer(1), b"frameStep": frames(), b"duration": frames(),
                   b"frameCount": Integer(1), b"Annt": Integer(16), b"Type": Integer(2),
                   b"Trnf": List([Double(float(c)) for c in corners]),
                   b"nonAffineTransform": List([Double(float(c)) for c in corners]), b"warp": warp,
                   b"Sz  ": _block({b"Wdth": Double(w), b"Hght": Double(h)}, cls=b"Pnt ", block=False),
                   b"Rslt": UnitFloat(unit=Unit.Density, value=float(resolution)), b"comp": Integer(-1),
                   b"compInfo": _block({b"compID": Integer(-1), b"originalCompID": Integer(-1)}, block=False),
                   b"ClMg": _block({b"placedLayerOCIOConversion": Enumerated(typeID=b"placedLayerOCIOConversion",
                                                                             enum=b"placedLayerOCIOConvertEmbedded")},
                                   cls=b"ClMg", block=False)})


def link_pixels(layer, rel: str, path: str, data: bytes, corners: list):
    """
    A pixel layer made a smart object linking path (a Types/ file of these bytes) placed on corners, its pixels, mask,
    effects and blending kept (the bake's type icons, Q4; a header star or icon the same ink as a Types file). The uuid
    and placed ID come from rel, path and the layer id, so the same edit makes the same bytes.

    Returns:
        The SmartObjectLayer that took the layer's place in its group
    """
    from psd_tools.api.layers import SmartObjectLayer
    psd, parent = layer._psd, layer.parent
    rgba = decode(data, file_type(data, path))
    if rgba is None:
        raise ValueError(f"{path}: not a picture")
    seed = f"{rel}|{path}|{layer.layer_id}|"
    uuid, placed = str(uuid5(NAMESPACE_URL, "item|" + seed)), str(uuid5(NAMESPACE_URL, "placed|" + seed))
    record = layer._record
    record.tagged_blocks[Tag.SMART_OBJECT_LAYER_DATA2] = TaggedBlock(
        signature=b"8BIM", key=Tag.SMART_OBJECT_LAYER_DATA2,
        data=SmartObjectLayerData(kind=b"soLD", version=4, data=_placed_block(uuid, placed, corners,
                                                                              (rgba.shape[1], rgba.shape[0]),
                                                                              ppi(data, path))))
    _add_item(psd, _new_item(uuid, rel, path, data))
    made = SmartObjectLayer(parent, record, layer._channels)
    parent._layers[parent._layers.index(layer)] = made
    psd.mark_updated()
    return made


def pixel_corners(layer, rgba: np.ndarray) -> Optional[list]:
    """The quad on which a file (rgba) draws a pixel layer's own ink pixel for pixel, when their ink is the same, else
    None."""
    own = layer.numpy()
    if own is None or own.shape[2] < 4:
        return None
    own = np.clip(np.round(own * 255), 0, 255).astype(np.uint8)
    if ink_key(own) != ink_key(rgba):
        return None
    mine, theirs = ink_box(own), ink_box(rgba)
    left, top = layer.bbox[0] + mine[0] - theirs[0], layer.bbox[1] + mine[1] - theirs[1]
    w, h = rgba.shape[1], rgba.shape[0]
    return [float(c) for c in (left, top, left + w, top, left + w, top + h, left, top + h)]


# ========================
# Types index and the catalogue (PLAN 5.1)
# ========================
class TypesIndex:
    """
    Types/ and Types/Stars/ files: by git blob, by ink pixels (ink_key), by name (stem_key, png first), by look
    (look_of); older blobs of a path that still exists (history: {blob: path}, from `git log --raw -- Types/` or
    db/links.json's `files`).
    """
    def __init__(self, files: dict, history: Optional[dict] = None):
        self.data, self.blob, self.pixels, self.inks, self.looks = {}, {}, {}, {}, {}
        self.by_blob, self.by_ink, self.by_name = {}, {}, {}
        for path in sorted(files, key=lambda p: (not p.lower().endswith(".png"), p)):
            if dirname(path) not in (TYPES_DIR, STARS_DIR) or basename(path).startswith("."):
                continue
            data = files[path]
            rgba = decode(data, file_type(data, path))
            if rgba is None:
                continue
            self.data[path], self.blob[path] = data, git_blob(data)
            self.pixels[path] = (rgba.shape[1], rgba.shape[0])
            self.inks[path] = (ink_box(rgba), ink_box(rgba, INK_ALPHA))
            look = look_of(rgba)
            if look is not None:
                self.looks[path] = _look(look)
            self.by_blob.setdefault(self.blob[path], path)
            key = ink_key(rgba)
            if key is not None:
                self.by_ink.setdefault(key, path)
            self.by_name.setdefault(stem_key(basename(path)), path)
        lower = {p.lower(): p for p in self.data}
        self.older = {blob: lower[p.lower()] for blob, p in (history or {}).items()
                      if p.lower() in lower and blob != self.blob[lower[p.lower()]]}

    def vocab(self) -> list:
        """Type icon names (lowercase Types/ stems), psd_regions.badge_layers' vocab."""
        return sorted({splitext(basename(p))[0].lower() for p in self.data if dirname(p) == TYPES_DIR})

    def match(self, blob: str, key: Optional[tuple], names: list, rows: bool, look: Optional[str] = None) -> Optional[tuple]:
        """
        (class, Types path) for a picture by its git blob, ink key, names and look (look_of), wherever it sits (owner
        2026-11-09), else None. A name needs a close look (LOOK_NAMED: a big art picture named "fire" is no fire icon;
        the Bloons' ninja stars named "star" are no star.png, 2026-11-26); a name alone counts only in a star or type
        row (rows) when either side has no look. With no name, a look within LOOK_SAME and well clear of every other
        Types file is that icon at another size.
        """
        if blob in self.by_blob:
            return BYTES, self.by_blob[blob]
        if key is not None and key in self.by_ink:
            return INK, self.by_ink[key]
        if blob in self.older:
            return REDRAW, self.older[blob]
        named = [path for path in (self.by_name.get(stem_key(name)) for name in names)
                 if path is not None and self.inks[path][1] is not None]
        if named and rows and (look is None or named[0] not in self.looks):
            return REDRAW, named[0]
        if look is None or not self.looks:
            return None
        mine = _look(look)
        apart = {path: float(np.abs(mine - their).mean()) for path, their in self.looks.items()}
        close = next((path for path in named if apart.get(path, LOOK_NAMED + 1) <= LOOK_NAMED), None)
        if close is not None:
            return REDRAW, close
        ranked = sorted(apart, key=apart.get)
        best, near = ranked[0], apart[ranked[1]] if len(ranked) > 1 else float("inf")
        return (REDRAW, best) if apart[best] <= LOOK_SAME and apart[best] <= LOOK_APART * near else None


def items(psd: PSDImage, vocab=()) -> list:
    """
    A PSD's picture items, the catalogue's worker: each smart-object item no stat bar uses, in the file order of its
    first layer, and each plain pixel layer in a star or type row (psd_regions.badge_layers: the header's).

    Returns:
        [{"uuid", "kind" (data / external), "blob", "ext", "file", "key" (ink_key or None), "look" (look_of or None),
        "layers": [{"name", "row"}]}] then [{"pixel": layer id, "key"}]
    """
    stars, icons, _ = badge_layers(psd, vocab)
    rows = {id(layer) for layer in stars + icons}
    known, out, bars = _items_of(psd), {}, set()
    for layer in psd.descendants():
        if layer.kind != "smartobject":
            continue
        uid = _uid(layer)
        if uid is None or uid not in known:
            continue
        if _bar(placed_data(layer)):
            bars.add(uid)
            continue
        entry = out.setdefault(uid, {"uuid": uid, "layers": []})
        entry["layers"].append({"name": layer.name, "row": id(layer) in rows})
    for uid in list(out):
        if uid in bars:                         # one item, a bar and a picture: it stays embedded with the bar
            del out[uid]
            continue
        tag, item = known[uid]
        entry = out[uid]
        entry["file"] = _text(item.filename)
        if item.kind == LinkedLayerType.EXTERNAL:
            entry.update(kind="external", blob=None, key=None, ext=file_type(b"", entry["file"]))
            continue
        if item.kind != LinkedLayerType.DATA or kept_embedded(item.data or b""):
            del out[uid]
            continue
        data = item.data or b""
        ext = file_type(data, entry["file"])
        rgba = decode(data, ext) if ext in RASTER else None
        entry.update(kind="data", blob=git_blob(data), ext=ext, key=ink_key(rgba), look=look_of(rgba))
    pixels = []
    for layer in stars + icons:
        if layer.kind != "pixel":
            continue
        own = layer.numpy()
        key = ink_key(np.clip(np.round(own * 255), 0, 255).astype(np.uint8)) if own is not None and own.shape[2] >= 4 else None
        if key is not None:
            pixels.append({"pixel": layer.layer_id, "key": key})
    return list(out.values()) + pixels


def assign(psds: list, types: TypesIndex, linked: dict) -> dict:
    """
    Every item's class and target in catalogue order (PLAN 5.1: cards by repo path, then MDW/Unfinished, then
    MDW/Templates; "first user" is first in it). An item takes the most cautious class its layers allow: a name-only
    match needs every layer in a star or type row, elsewhere a close look too (TypesIndex.match). New MDW/Linked files are named after their first user (file_name);
    fallback_names then gives a class 2 or 3 item the name its exact copy would take (5.2 step 9).

    Args:
        psds: [(repo path, items())] in catalogue order
        types: TypesIndex
        linked: {MDW/Linked path: blob} at the base (Croissant's names kept, Q1)

    Returns:
        {"psds": {rel: [entry + {"class", "target"}]}, "files": {new path: {"blob", "first", "ext"}}}
    """
    by_blob = {}
    for path, blob in sorted(linked.items()):
        by_blob.setdefault(blob, path)
    taken = {basename(path).casefold() for path in linked}
    files, out, made = {}, {}, set()

    def new_file(entry: dict, rel: str) -> str:
        path = by_blob.get(entry["blob"])
        if path is None:
            path = f"{LINKED_DIR}/{file_name(splitext(basename(rel))[0], entry['layers'][0]['name'], entry['ext'], taken)}"
            by_blob[entry["blob"]] = path
            files[path] = {"blob": entry["blob"], "first": rel, "ext": entry["ext"]}
        return path
    for rel, found in psds:
        rows = []
        for entry in found:
            entry = dict(entry)
            if "pixel" in entry:
                hit = types.by_ink.get(tuple(entry["key"])) if entry.get("key") else None
                if hit is not None:
                    rows.append({**entry, "class": INK, "target": hit})
                continue
            if entry["kind"] == "external":
                rows.append({**entry, "class": None, "target": None})
                continue
            if not entry.get("ext") or entry["ext"] not in FILETYPES:
                rows.append({**entry, "class": None, "target": None, "why": f"no picture type ({entry.get('ext')!r})"})
                continue
            key = tuple(entry["key"]) if entry.get("key") else None
            names = [layer["name"] for layer in entry["layers"]] + [entry["file"]]
            hit = types.match(entry["blob"], key, names, all(layer["row"] for layer in entry["layers"]), entry.get("look"))
            if hit is not None:
                entry.update({"class": hit[0], "target": hit[1]})
            else:
                path = new_file(entry, rel)
                first = (files.get(path) or {}).get("first") == rel and path not in made
                made.add(path)
                entry.update({"class": NEW if first else LINKED, "target": path})
            rows.append(entry)
        out[rel] = rows
    return {"psds": out, "files": files}


def fallback_names(catalogue: dict, linked: dict) -> None:
    """A fallback file name for every class 2 or 3 item still without one: the name its exact copy takes (dedupe by blob
    first), registered in the catalogue's files like a new one."""
    by_blob = {info["blob"]: path for path, info in catalogue["files"].items()}
    for path, blob in linked.items():
        by_blob.setdefault(blob, path)
    taken = {basename(p).casefold() for p in list(linked) + list(catalogue["files"])}
    for rel, rows in catalogue["psds"].items():
        for entry in rows:
            if entry.get("class") in (INK, REDRAW) and not entry.get("fallback") and "pixel" not in entry:
                path = by_blob.get(entry["blob"])
                if path is None:
                    name = file_name(splitext(basename(rel))[0], entry["layers"][0]["name"], entry["ext"], taken)
                    path = by_blob[entry["blob"]] = f"{LINKED_DIR}/{name}"
                    catalogue["files"][path] = {"blob": entry["blob"], "first": rel, "ext": entry["ext"], "fallback": True}
                entry["fallback"] = path


# ========================
# One PSD (PLAN 5.2 step 4)
# ========================
@dataclass
class Linked:
    """link_card's result for one PSD."""
    linked: list = field(default_factory=list)      # (uuid or pixel layer id, class, repo path)
    redrawn: list = field(default_factory=list)     # layer names whose pixels were drawn again (class 3): PNG follows
    files: dict = field(default_factory=dict)       # {MDW/Linked path: bytes}: the new files it links
    copies: list = field(default_factory=list)      # uuids taken as an exact copy instead (class 5 fallback)
    repaired: list = field(default_factory=list)    # existing links rewritten canonical
    notes: list = field(default_factory=list)       # hand notes, plain words
    left: list = field(default_factory=list)        # (uuid, why) not linked


def _layers_of(psd: PSDImage, uuid: str) -> list:
    return [layer for layer in psd.descendants() if layer.kind == "smartobject" and _uid(layer) == uuid]


def _trim_corners(layer, old: Optional[np.ndarray], new: Optional[np.ndarray], alpha: int) -> Optional[list]:
    """place_trim's quad for one layer moving from its embedded picture (old) to the target file (new), ink boxes at
    alpha."""
    if old is None or new is None:
        return None
    ob, nb = ink_box(old, alpha), ink_box(new, alpha)
    if ob is None or nb is None:
        return None
    corners = corners_of(layer)
    sw, sh = _size_of(layer)
    if (sw, sh) != (float(old.shape[1]), float(old.shape[0])):   # the content's own pixels are what Sz names
        sx, sy = sw / old.shape[1], sh / old.shape[0]
        ob = (ob[0] * sx, ob[1] * sy, ob[2] * sx, ob[3] * sy)
        sizes = (sw, sh)
    else:
        sizes = (float(old.shape[1]), float(old.shape[0]))
    return place_trim(corners, sizes, (float(new.shape[1]), float(new.shape[0])), ob, nb)


def _fit_corners(layer, old: Optional[np.ndarray], rgba: Optional[np.ndarray]) -> Optional[list]:
    """
    Class 3's quad: the target's ink box onto the old picture's, at alpha > 0 (an older version of the same art: P2's
    Infliction) or at INK_ALPHA (other art: faint alpha moved P2's Equip.png by 20 px), whichever draws nearer the
    layer's stored alpha (bicubic).
    """
    stored = layer.numpy()
    quads = [q for q in (_trim_corners(layer, old, rgba, a) for a in (1, INK_ALPHA)) if q is not None]
    if len(quads) < 2 or stored is None or stored.shape[2] < 4 or rgba is None:
        return quads[-1] if quads else None
    box = tuple(layer.bbox)

    def miss(quad: list) -> float:
        out, where = draw(rgba, quad, Image.BICUBIC)
        if out is None:
            return float("inf")
        area = (min(box[0], where[0]), min(box[1], where[1]), max(box[2], where[2]), max(box[3], where[3]))
        plane = np.zeros((area[3] - area[1], area[2] - area[0]), np.float32)
        plane[where[1] - area[1]:where[3] - area[1], where[0] - area[0]:where[2] - area[0]] = out[..., 3]
        plane[box[1] - area[1]:box[3] - area[1], box[0] - area[0]:box[2] - area[0]] -= stored[..., 3]
        return float(np.abs(plane).sum())
    return min(quads, key=miss)


def link_card(psd: PSDImage, rel: str, entries: list, read: Callable[[str], Optional[bytes]], tree: set,
              ppis: Callable[[str], Optional[float]], copies: frozenset = frozenset()) -> Linked:
    """
    One PSD's pictures linked in place by its catalogue entries (assign), its stat bars left embedded:
    classes 1, 4 and 5 keep the raster; 2 takes place_trim's quad and keeps it; 3 is drawn again from the Types file
    at psd_edit.image_mode (refused, and 2 under a Puppet or Perspective Warp its quad would move: an exact copy, class
    5, under its fallback name); a header pixel star or icon with a Types file's ink becomes a smart object linking it
    (link_pixels). Existing links are rewritten canonical (repair; one to a file the repo lacks stays, with a hand
    note). No lnk item is left without a layer.

    Args:
        psd: The open PSD (edited in place)
        rel: Its repo path
        entries: Its catalogue rows
        read: repo path -> the file's bytes (Types/, MDW/Linked/, the batch's new files), None when missing
        tree: Repo paths at the base (links_of, for existing links)
        ppis: repo path -> its file's ppi (repair's Rslt)
        copies: uuids to take as exact copies (5.2 step 9's redo)

    Returns:
        Linked
    """
    from commands.psd_edit import image_mode
    out, known = Linked(), _items_of(psd)
    for entry in entries:
        if "pixel" in entry:
            layer = next((one for one in psd.descendants() if one.kind == "pixel" and one.layer_id == entry["pixel"]), None)
            data = read(entry["target"]) if layer is not None else None
            rgba = decode(data, file_type(data, entry["target"])) if data is not None else None
            corners = pixel_corners(layer, rgba) if rgba is not None else None
            if corners is None:
                out.left.append((entry["pixel"], "its pixels are no longer the file's"))
                continue
            link_pixels(layer, rel, entry["target"], data, corners)
            out.linked.append((entry["pixel"], INK, entry["target"]))
            continue
        uid, cls = entry["uuid"], entry.get("class")
        if uid not in known:
            out.left.append((uid, "no such item"))
            continue
        if entry.get("kind") == "external":
            continue                            # repaired below
        if cls is None:
            out.left.append((uid, entry.get("why", "no target")))
            continue
        item = known[uid][1]
        data, kind, layers = item.data or b"", entry["ext"], _layers_of(psd, uid)
        if git_blob(data) != entry["blob"]:     # a stale catalogue: classes are of other bytes
            out.left.append((uid, "its picture changed since the catalogue"))
            continue
        path = entry["target"]
        if uid in copies and cls in (INK, REDRAW):
            cls, path = NEW, entry.get("fallback")
        target = read(path) if path else None
        if cls in (LINKED, NEW) and target is None and path and git_blob(data) == entry["blob"]:
            target = data                       # a new file: the embedded bytes (written below)
        if target is None:
            out.left.append((uid, f"{path} is missing"))
            continue
        if cls in (BYTES, LINKED, NEW) and git_blob(target) != entry["blob"]:
            out.left.append((uid, f"{path} changed since the catalogue"))   # no new size over an old raster (5.1)
            continue
        if cls in (INK, REDRAW):
            (old, old_icc), (new, new_icc) = _decoded(data, kind), _decoded(target, file_type(target, path))
            if cls == INK and old is not None and new is not None and ink_key(old) != ink_key(new):
                out.left.append((uid, f"{path} changed since the catalogue"))
                continue
            quads = [_trim_corners(layer, old, new, 1) if cls == INK else _fit_corners(layer, old, new) for layer in layers]
            wh = None if new is None else (new.shape[1], new.shape[0])
            why = next((why for layer, quad in zip(layers, quads) for why in [
                ("a warp" if warped(layer) else    # a fit's quad is no Update's
                 (why_not_redrawn(layer) or (not filters_on(layer, quad, wh) and "smart filters")) if cls == REDRAW else
                 None) or
                (not _quad_kept(layer, quad) and "smart filters")] if why), None)
            if None in quads or why:
                path = entry.get("fallback")
                if not path:
                    out.left.append((uid, why or "its ink box"))
                    continue
                cls, target, quads = NEW, (read(path) or data), None
                out.copies.append(uid)
            pixels = None
            if quads is not None:
                pixels = (new.shape[1], new.shape[0])
                drawn = in_document(psd, new, new_icc) if cls == REDRAW else None
                was = in_document(psd, old, old_icc) if cls == REDRAW and old is not None else None    # card colours
                for layer, corners in zip(layers, quads):
                    if cls == REDRAW:
                        redraw(layer, drawn, corners, image_mode(layer, was, relink=True))
                        out.redrawn.append(layer.name)
                quads = {tuple(corners_of(layer)): corners for layer, corners in zip(layers, quads)}
        else:
            quads = pixels = None
        if cls in (LINKED, NEW) and path.startswith(LINKED_DIR + "/") and read(path) is None:
            out.files[path] = target            # every user writes the new files it links
        link_item(psd, uid, rel, path, target, quads, pixels)
        out.linked.append((uid, cls, path))
    out.repaired, notes = repair(psd, rel, set(tree) | {path for _, _, path in out.linked}, ppis)
    out.notes += notes
    return out


@dataclass
class Link:
    """One linked item of a PSD (links_of)."""
    uuid: str
    path: Optional[str]                 # the repo path, None when it cannot be placed
    name: str                           # the file name it records
    size: int                           # the size it records
    content: str                        # its contentID ("" when Photoshop made it)
    canonical: bool                     # LINK_DATE, its file's name and the fork's strings (canonical())


def links_of(psd: PSDImage, rel: str, tree) -> list:
    """A PSD's links as repo paths (the fork's links.place: relPath from rel's folder, then the absolute forms cut at
    /TTSCardMaker/, case-blind against tree), every lnkE item a layer uses."""
    used = {_uid(layer) for layer in psd.descendants() if layer.kind == "smartobject"}
    out = []
    for uid, (_, item) in _items_of(psd).items():
        if item.kind != LinkedLayerType.EXTERNAL or uid not in used:
            continue
        path = place(item.linked_file, rel, tree)
        strings = {_text(k): _text(v) for k, v in (item.linked_file or {}).items()}
        good = path is not None and tuple(item.timestamp or ()) == LINK_DATE and _text(item.filename) == basename(path) \
            and all(strings.get(k) == v for k, v in canonical(rel, path).items())
        content = _text((item.content_descriptor or {}).get(b"contentID", ""))
        out.append(Link(uid, path, _text(item.filename), int(item.filesize), content, good))
    return out


def ppis_of(read: Callable[[str], Optional[bytes]], seen: Optional[dict] = None) -> Callable[[str], Optional[float]]:
    """repo path -> its file's ppi through read (None: read lacks it or fails), each path read once (seen: a cache
    shared by the readers of one tree, LinkContext.ppis)."""
    seen = {} if seen is None else seen

    def find(path: str) -> Optional[float]:
        if path not in seen:
            try:
                data = read(path)
            except Exception:                   # unread: its Rslt is not judged
                data = None
            seen[path] = ppi(data, path) if data is not None else None
        return seen[path]
    return find


def ppi_off(psd: PSDImage, link: Link, ppis: Optional[Callable[[str], Optional[float]]]) -> Optional[float]:
    """The file's ppi when one of the link's layers stores another Rslt (Photoshop's Update and Relink would resize
    it), else None."""
    want = ppis(link.path) if ppis is not None and link.path else None
    if want is None:
        return None
    stored = [placed_ppi(layer) for layer in _layers_of(psd, link.uuid)]
    return want if any(value is not None and abs(value - want) > PPI_TOL for value in stored) else None


def repair(psd: PSDImage, rel: str, tree, ppis: Optional[Callable[[str], Optional[float]]] = None) -> tuple:
    """
    Every link's strings, name and date made canonical (the fork's SmartObject.relink with no size: a size off the
    file's means a redraw is due, Card sync's C1); with ppis (repo path -> its file's ppi), every layer's Rslt its
    file's (ppi_off).

    Returns:
        ([repaired file names], [hand notes for links the repo lacks])
    """
    done, notes = [], []
    for link in links_of(psd, rel, tree):
        if link.path is None:
            notes.append(NOT_IN_REPO.format(name=link.name))
            continue
        want = ppi_off(psd, link, ppis)
        if not link.canonical:
            _layer_of(psd, link.uuid).smart_object.relink(link.path, psd_path=rel)
        if want is not None:
            set_ppi(_layers_of(psd, link.uuid), want)
        if not link.canonical or want is not None:
            done.append(link.name)
    return done, notes


def link_issues(psd: PSDImage, rel: str, tree, ppis: Optional[Callable[[str], Optional[float]]] = None) -> list:
    """
    What a PSD's links need (the cheap test of A5's needs_normalise and the guards' plan step; nothing decoded): an
    embedded picture that is no stat bar nor kept_embedded, a linked stat bar (it goes back to embedded), a link to
    re-date or rewrite (repair), a link the repo lacks (a hand note), an lnk item no layer uses.

    Returns:
        ["embedded: <layer>", "linked bar: <layer>", "repair: <file>", "missing: <file>", "orphan: <uuid>"]; with ppis
        (repo path -> its file's ppi), a layer storing another Rslt is a repair too (ppi_off)
    """
    known, used, out = _items_of(psd), set(), []
    placed = [layer for layer in psd.descendants() if layer.kind == "smartobject"]
    bars = {_uid(layer) for layer in placed if _bar(placed_data(layer))}     # an item a bar shares stays embedded (items)
    for layer in placed:
        uid = _uid(layer)
        used.add(uid)
        item = known.get(uid, (None, None))[1]
        if item is None:
            continue
        bar = _bar(placed_data(layer))
        if item.kind == LinkedLayerType.DATA and uid not in bars and file_type(item.data[:16] if item.data else b"",
                                                                               _text(item.filename)) in FILETYPES \
                and not kept_embedded(item.data or b""):
            out.append(f"embedded: {layer.name}")
        elif item.kind == LinkedLayerType.EXTERNAL and bar:
            out.append(f"linked bar: {layer.name}")
    for link in links_of(psd, rel, tree):
        if link.path is None:
            out.append(f"missing: {link.name}")
        elif not link.canonical or ppi_off(psd, link, ppis) is not None:
            out.append(f"repair: {link.name}")
    out += [f"orphan: {uid}" for uid in sorted(set(known) - used)]
    return list(dict.fromkeys(out))


# ========================
# The normalise fix's link step (card_standards.needs_normalise, normalise)
# ========================
NEEDS = ("embedded: ", "repair: ")      # the link_issues link() acts on (a linked bar, a missing file, an orphan: notes)


class Step(list):
    """link()'s result as card_standards.normalise reads it: the layers linked or repaired, then files, redraws, left
    ("layer: why") and hand notes."""

    def __init__(self, *args):
        super().__init__(*args)
        self.files, self.redraws, self.left, self.notes = {}, [], [], []


def needs(psd: PSDImage) -> list:
    """What link() would do: an embedded picture, a link to make canonical (judged from psd.repo_path, which the
    readers set; without it, embedded pictures alone), its Rslt judged too when they set psd.link_ppi (ppis_of)."""
    rel = getattr(psd, "repo_path", "")
    found = link_issues(psd, rel, None, getattr(psd, "link_ppi", None))
    return [one for one in found if one.startswith(NEEDS if rel else NEEDS[:1])]


def link(psd: PSDImage, rel: str, fonts) -> Step:
    """
    normalise's link step: link_card over the PSD's catalogue rows from fonts.links (card_guards.LinkContext: entries,
    read, tree, redraw; the guards' and the sweep's), class 3 as exact copies when it says redraw is off. Without
    fonts.links, nothing linked.
    """
    ctx, out = getattr(fonts, "links", None), Step()
    if ctx is None:
        return out
    entries = ctx.entries(rel)
    copies = frozenset() if ctx.redraw else frozenset(e["uuid"] for e in entries if e.get("class") == REDRAW)
    done = link_card(psd, rel, entries, ctx.read, set(ctx.tree), ppis_of(ctx.read, getattr(ctx, "ppis", None)), copies)
    named = {}
    for layer in psd.descendants():
        named.setdefault(_uid(layer) if layer.kind == "smartobject" else None, []).append(layer.name)
        named.setdefault(layer.layer_id, []).append(layer.name)
    out += [name for key, _, _ in done.linked for name in named.get(key, [])] + done.repaired
    out.files, out.redraws, out.notes = dict(done.files), list(done.redrawn), list(done.notes)
    out.left = [f"{(named.get(key) or [key])[0]}: {why}" for key, why in done.left]
    return out


# ========================
# Housekeeping (PLAN G2-G4)
# ========================
def records_of(links: dict) -> tuple:
    """db/links.json (PSD paths beside "files") as ({PSD path: record}, files)."""
    files = links.get("files") or {}
    return {rel: record for rel, record in links.items() if rel != "files"}, files


def unused(links: dict, tree: dict, pushed=(), read=()) -> list:
    """
    MDW/Linked files no PSD links (G2), to delete silently. Used: every link in db/links.json at `after`, every link of
    the PSDs read directly (read: [(rel, [Link])]: the pushed ones), and a file named like a link no rule places
    (case-blind). Any PSD or PSB in the tree without a record at its blob, or one the fork could not read, blocks every
    deletion. A file added or changed in this push is never deleted on it; Types/ never.

    Args:
        links: db/links.json's {path: {"blob", "links": [{"path", "name"}]} or {"blob", "error"}}
        tree: {repo path: blob} at after
        pushed: Paths added or changed in this push

    Returns:
        The paths to delete, sorted ([] when anything blocks)
    """
    direct, (links, _) = {rel: found for rel, found in read}, records_of(links)
    used, names = set(), set()
    for rel, blob in tree.items():
        if not rel.lower().endswith((".psd", ".psb")):
            continue
        if rel in direct:
            found = [{"path": link.path, "name": link.name} for link in direct[rel]]
        else:
            record = links.get(rel)
            if record is None or record.get("blob") != blob or record.get("error"):
                return []
            found = record.get("links") or []
        for link in found:
            if link.get("path"):
                used.add(link["path"].lower())
            else:
                names.add(basename(link.get("name") or "").lower())
    pushed = set(pushed)
    return sorted(path for path in tree if path.startswith(LINKED_DIR + "/") and path not in pushed
                  and path.lower() not in used and basename(path).lower() not in names)


def duplicates(tree: dict, pushed=()) -> dict:
    """
    {duplicate: kept} for each pushed MDW/Linked file with the same git blob as another MDW/Linked or Types/ file (G3):
    kept is the Types file, else one not pushed now (the older), else the first by path. Look-alikes are not here.
    """
    groups = {}
    for path, blob in tree.items():
        if path.startswith((LINKED_DIR + "/", TYPES_DIR + "/")):
            groups.setdefault(blob, []).append(path)
    pushed, out = set(pushed), {}
    for paths in groups.values():
        if len(paths) < 2 or not any(p in pushed and p.startswith(LINKED_DIR + "/") for p in paths):
            continue
        kept = sorted(paths, key=lambda p: (not p.startswith(TYPES_DIR + "/"), p in pushed, p))[0]
        out.update({p: kept for p in paths if p != kept and p.startswith(LINKED_DIR + "/")})
    return out


def restore(size: int, history: list) -> Optional[str]:
    """The blob to put back for a link to an MDW/Linked path missing at after (G4): the path's last blob when its size is
    the link's (history: [(blob, size)] oldest first), else None (a hand note)."""
    return history[-1][0] if history and history[-1][1] == size else None


# ========================
# Card sync: a changed linked file drawn again in its users (PLAN section 8)
# ========================
@dataclass
class Redrawn:
    """redraw_linked's result."""
    files: dict = field(default_factory=dict)       # {repo path: bytes} PSDs and PNGs to commit
    cards: list = field(default_factory=list)       # PSD paths written
    due: list = field(default_factory=list)         # PSD paths still due (capped or skipped): Leftover work chains
    notes: dict = field(default_factory=dict)       # {PSD path: [hand note]} layers left as they are
    lines: list = field(default_factory=list)       # the report
    records: list = field(default_factory=list)     # psd_edit.records_of per PSD written: the data's records
    linked: list = field(default_factory=list)      # PSD paths written with a linked picture drawn again
    glyphs: list = field(default_factory=list)      # PSD paths written with icon glyphs drawn again (psd_glyphs)
    flagged: dict = field(default_factory=dict)     # {PSD path: hand note} glyphs left as they are (Card Edits.json)
    refused: dict = field(default_factory=dict)     # {PSD path: _refusal} links left as they are (db/links.json)


REDRAW_VERSION = 1          # bump when redraw_linked can draw more: what it refused is tried again


@cache
def redraw_tools() -> str:
    """What draws here: REDRAW_VERSION and the psd-tools release requirements-cards.txt pins (the Actions install it by
    name: the package itself doesn't say). A refusal holds for it alone."""
    with open(path_join(dirname(dirname(abspath(__file__))), "requirements-cards.txt"), encoding="utf-8") as fh:
        pin = next(line for line in fh if line.startswith("psd-tools"))
    return f"{REDRAW_VERSION} {pin.strip().rpartition('@')[2]}"


def _refusal(rel: str, tree: dict, links: dict, pngs: list) -> dict:
    """What redraw_linked could not do on a PSD ({linked path: why}; pngs: its pictures' and duplicates'), as the data keeps
    it in its db/links.json record (card_data.gather_links; worded by card_checks.link_notes): at these blobs."""
    return {"blob": tree[rel], "pngs": {path: tree[path] for path in pngs}, "by": redraw_tools(),
            "links": {path: [tree[path], why] for path, why in links.items()}}


def _left(record: dict, rel: str, tree: dict) -> dict:
    """{linked path: its blob} of a record's refused links that would be refused again: the PSD's PNGs and the tools as
    they were (the record is at the PSD's blob)."""
    found = record.get("refused")
    if not found or found["by"] != redraw_tools() or any(tree.get(p) != blob for p, blob in found["pngs"].items()):
        return {}
    main, numbered = _pictures(tree, rel)
    if {main, *numbered} - {"", *found["pngs"]}:    # a new picture
        return {}
    return {path: blob for path, (blob, _) in found["links"].items()}


def due_links(links: dict, tree: dict, sizes: dict) -> dict:
    """
    C1: {PSD path: [(link record, current blob)]} whose file changed, read off main's tree (no diff range: a capped run
    loses nothing): a size off the file's, or a drawn-from blob older than the file's of the same size. A link to a
    missing file is G4's; a link Photoshop made (no `drawn`) of the same size is never due (R21). A PSD whose record is
    not at its blob is skipped, and a file it was refused with (_left).
    """
    out = {}
    for rel, record in sorted(links.items()):
        if record.get("error") or tree.get(rel) != record.get("blob"):
            continue
        left = _left(record, rel, tree)
        for link in record.get("links") or []:
            path = link.get("path")
            if not path or path not in tree or left.get(path) == tree[path]:
                continue
            blob = tree[path]
            size = sizes.get(path)
            if size is None:
                continue
            drawn = link.get("drawn")
            if link.get("size") != size or (drawn and drawn != blob):
                out.setdefault(rel, []).append((link, blob))
    return out


def redraw_psd(psd: PSDImage, rel: str, tree: dict, read_blob: Callable[[str], Optional[bytes]], seen: dict,
               settled: Optional[dict] = None) -> tuple:
    """
    C4 on one PSD, per link whose file changed: the size it records is not the file's, or its contentID says it was
    drawn from an older blob of the path (a same-size edit; a link Photoshop made of the file's size is never due, R21).
    Per layer: (i) the drawn-from file's pixels equal the new file's: size, Sz and contentID only; (ii) the same ink at a
    new size (a trim): place_trim's quad, raster kept, a Puppet or Perspective Warp's map on the canvas kept (the fork's
    keep_filters); (iii) else drawn again at psd_edit.image_mode, the new file at the old one's scale round the same
    centre, whole pixels when upright and resized (snapped), as Photoshop updates a link (a warp: the fork's
    update_warp, the mesh kept, the new file in its snapped box; a turned quad under a Perspective Warp: the fork's
    update_filters, the affine of three corners). Refused (a warp fork_warp does not draw or, resized, not upright or at
    another ppi, smart filters redraw does not draw, on the old quad or the new (a turned Perspective Warp resized: as
    update_filters writes it, at the file's ppi only), a trim under a warp or under a Puppet or Perspective Warp the
    fork cannot keep, a quad the redraw cannot reproduce): the link stays as it is, with a hand note.

    Args:
        tree: {repo path: blob} at the head
        read_blob: blob sha -> bytes (None when the clone lacks it)
        seen: db/links.json's files, {repo path: {blob: size}}: the path's blobs so far
        settled: Filled with {linked path: why it was left as it is, "" when it was not}; none for a link judged without
            a file of its (not fetched: tried again)

    Returns:
        (changed: bool, pixels: bool (a raster was drawn again: the PNG may move), notes)
    """
    from commands.psd_edit import image_mode
    changed = pixels = False
    notes = []

    def settle(link, sure: bool, why: str = "", layers: list = ()) -> None:
        if why:
            notes.append(NOT_REDRAWN.format(layer=layers[0].name, name=basename(link.path), why=why))
        if sure and settled is not None:
            settled[link.path] = why
    for link in links_of(psd, rel, tree):
        if link.path is None or link.path not in tree:
            continue
        blob, known = tree[link.path], seen.get(link.path) or {}
        ours = next((b for b in [blob, *known] if link_content_id(b, rel, link.uuid) == link.content), None)
        size = known.get(blob)                  # known sizes first: no file is read for a link that is not due
        if size is None:
            new = read_blob(blob)
            if new is None:
                continue
            size = len(new)
        if link.size == size and (ours is None or ours == blob):
            continue
        new = read_blob(blob)
        if new is None:
            continue
        old_blob = ours or next((b for b, size in known.items() if size == link.size and b != blob), None)
        old = read_blob(old_blob) if old_blob else None
        sure = old is not None or not old_blob
        kind = file_type(new, link.path)
        new_rgba, new_icc = _decoded(new, kind)
        layers = _layers_of(psd, link.uuid)
        if new_rgba is None:
            settle(link, sure, "it is no picture", layers)
            continue
        old_rgba, old_icc = _decoded(old, file_type(old, link.path)) if old is not None else (None, None)
        size = (new_rgba.shape[1], new_rgba.shape[0])
        same = old_rgba is not None and old_rgba.shape == new_rgba.shape and np.array_equal(old_rgba, new_rgba)
        trim = not same and old_rgba is not None and ink_key(old_rgba) == ink_key(new_rgba)
        boxes = (ink_box(old_rgba), ink_box(new_rgba)) if trim else None
        # a trim's new quad would move a warp's mesh; a Puppet or Perspective Warp's map the fork keeps (nothing drawn);
        # a Mosaic's grid is proven on the canvas only; a warp's Update is proven at its file's ppi only, a turned
        # Perspective Warp's too
        dpi = ppi(new, link.path)
        why = next((w for layer in layers for w in [None if same else why_not_redrawn(layer, size == _size_of(layer)) or
                                                    (trim and _puppet(layer) and
                                                     not _kept(layer, new_quad(layer, size, boxes)) and
                                                     "smart filters") or
                                                    (trim and warped(layer) and "a warp") or
                                                    (warped(layer) and size != _size_of(layer) and
                                                     not _ppi_kept(layer, dpi) and "a warp") or
                                                    (not (trim and _puppet(layer)) and
                                                     not (layer.smart_object.can_update_filters(*size, dpi)
                                                          if _turned_update(layer, size, boxes) else
                                                          filters_on(layer, new_quad(layer, size, boxes), size)) and
                                                     "smart filters")] if w), None)
        if why:
            settle(link, sure, why, layers)
            continue
        drawn = in_document(psd, new_rgba, new_icc) if not same and not trim else None
        was = None if drawn is None or old_rgba is None else in_document(psd, old_rgba, old_icc)    # card colours
        quads = {}
        for layer in layers:
            corners = corners_of(layer)
            quads[tuple(corners)] = quad = corners if same else new_quad(layer, size, boxes)
            if trim and _puppet(layer):
                layer.smart_object.keep_filters(quad)
            if not same and not trim and warped(layer) and size != _size_of(layer):    # Sz, bounds: as Update
                quads[tuple(corners)] = quad = list(layer.smart_object.update_warp(*size, dpi))
            elif not same and _turned_update(layer, size, boxes):                       # PuX, vertices: as Update
                quads[tuple(corners)] = quad = list(layer.smart_object.update_filters(*size, dpi))
            if not same and not trim:
                redraw(layer, drawn, quad, image_mode(layer, was, relink=size != _size_of(layer)))
                pixels = True
        relink(psd, link.uuid, rel, link.path, len(new), blob, quads, size)
        set_ppi(layers, ppi(new, link.path))    # Photoshop's Update keeps the quad only at the file's ppi
        settle(link, sure)
        changed = True
    return changed, pixels, notes


def new_quad(layer, size: tuple, boxes: Optional[tuple] = None) -> list:
    """The quad redraw_psd gives a placed layer for a file of size (w, h): a trim's (boxes: the old and new ink boxes)
    by place_trim, a warp's resized its own snapped (Photoshop's Update fills the mesh's box), a turned Perspective
    Warp's resized the affine of the old quad's TL TR BL (Photoshop's Update: a parallelogram round (TR + BL) / 2), else
    the new file at the old one's scale round the same centre, whole pixels when upright and resized (snapped), as
    Photoshop updates a link."""
    corners, (w0, h0) = corners_of(layer), _size_of(layer)
    if warped(layer) and not boxes and tuple(size) != (w0, h0):
        return snapped(corners)
    if _turned_update(layer, size, boxes):
        (x0, y0, x1, y1, _, _, x3, y3), (w, h) = corners, size
        u, v = np.array([x1 - x0, y1 - y0]) / w0, np.array([x3 - x0, y3 - y0]) / h0
        tl = np.array([x1 + x3, y1 + y3]) / 2 - (u * w + v * h) / 2
        return [float(c) for c in (*tl, *(tl + u * w), *(tl + u * w + v * h), *(tl + v * h))]
    if boxes:
        return place_trim(corners, (w0, h0), size, *boxes)
    dx, dy = (size[0] - w0) / 2, (size[1] - h0) / 2
    quad = place_trim(corners, (w0, h0), size, (0, 0, w0, h0), (dx, dy, dx + w0, dy + h0))
    return snapped(quad) if upright(quad) and (dx or dy) else quad  # same size: kept


def _git_bytes(clone: str, blobs: list) -> dict:
    """{blob: bytes} read from a clone in one cat-file --batch (never a lazy fetch); a missing one is left out."""
    if not blobs:
        return {}
    proc = Popen(["git", "-C", clone, "cat-file", "--batch"], stdin=PIPE, stdout=PIPE,
                 env={**environ, "GIT_NO_LAZY_FETCH": "1"})
    out = {}

    def feed():                                 # beside the reads: a long list would fill both pipes
        proc.stdin.write("".join(f"{b}\n" for b in blobs).encode())
        proc.stdin.close()
    writer = Thread(target=feed, daemon=True)
    writer.start()
    for blob in blobs:
        head = proc.stdout.readline().split()
        if len(head) < 3 or head[1] != b"blob":
            continue
        data = proc.stdout.read(int(head[2]))
        proc.stdout.read(1)
        out[blob] = data
    writer.join()
    proc.wait()
    return out


def fetch_blobs(clone: str, blobs: list) -> None:
    """The blobs a blobless clone lacks, fetched in batches (8 a fetch, 4 at a time: the guards' Pushed blobs step)."""
    wanted = [b for b in dict.fromkeys(blobs) if b]
    if not wanted:
        return
    env = {**environ, "GIT_NO_LAZY_FETCH": "1"}
    check = run_process(["git", "-C", clone, "cat-file", "--batch-check"], input="".join(f"{b}\n" for b in wanted),
                        capture_output=True, text=True, env=env)
    missing = [line.split()[0] for line in check.stdout.splitlines() if line.endswith(" missing")]
    if missing:
        run_process(["xargs", "-P", "4", "-n", "8", "git", "-C", clone, "-c", "fetch.negotiationAlgorithm=noop", "fetch",
                     "-q", "--no-tags", "--no-write-fetch-head", "--recurse-submodules=no", "--filter=blob:none",
                     "origin"], input="\n".join(missing) + "\n", text=True, env=env)


def _tree_at(clone: str, head: str) -> dict:
    """{repo path: blob} at head (trees only: nothing fetched)."""
    listing = run_process(["git", "-C", clone, "ls-tree", "-r", "-z", head], capture_output=True, text=True, check=True,
                          env={**environ, "GIT_NO_LAZY_FETCH": "1"})    # -z: non-ASCII paths unquoted
    tree = {}
    for line in listing.stdout.split("\0"):
        meta, _, path = line.partition("\t")
        parts = meta.split()
        if len(parts) == 3 and parts[1] == "blob":
            tree[path] = parts[2]
    return tree


def _pictures(tree: dict, rel: str) -> tuple:
    """A PSD's PNGs as card_bake's png_for finds them: (Name.png in the tree's case or "", the numbered NameN.png
    beside it that are no other PSD's)."""
    folder, name = dirname(rel), basename(rel)[:len(basename(rel)) - 4]
    lower = {p.lower() for p in tree}
    main, numbered = "", []
    for path in tree:
        if dirname(path) != folder or not path.lower().endswith(".png"):
            continue
        base = basename(path)[:len(basename(path)) - 4]
        if base.lower() == name.lower():
            main = path
        elif base[:len(name)].lower() == name.lower() and base[len(name):].isdigit() and \
                posixpath_join(folder, base + ".psd").lower() not in lower:
            numbered.append(path)
    return main, sorted(numbered)


def due_count(clone: str, links: dict, head: str = "HEAD", details: Optional[dict] = None) -> int:
    """Card sync's Linked due: how many PSDs redraw_linked would draw again (C1), from the clone's trees and links.json
    alone (nothing fetched: a file whose size neither knows counts its users as due); with details (db/psd_details.json),
    the PSDs whose icon glyphs are due too (psd_glyphs.due: the icon font's blobs fetched)."""
    tree = _tree_at(clone, head)
    records, seen = records_of(links)
    linked = {link["path"] for record in records.values() for link in record.get("links") or [] if link.get("path")}
    sizes = {path: (seen.get(path) or {}).get(tree[path]) for path in linked if path in tree}
    unknown = [path for path, size in sizes.items() if size is None]
    if unknown:
        check = run_process(["git", "-C", clone, "cat-file", "--batch-check"], input="".join(f"{tree[p]}\n" for p in unknown),
                            capture_output=True, text=True, env={**environ, "GIT_NO_LAZY_FETCH": "1"})
        known = {parts[0]: int(parts[2]) for parts in map(str.split, check.stdout.splitlines()) if len(parts) == 3}
        sizes.update({path: known[tree[path]] for path in unknown if tree[path] in known})
    due = set(due_links(records, tree, sizes))
    due |= {rel for rel, record in records.items() if not record.get("error") and tree.get(rel) == record.get("blob")
            and any(link.get("path") in sizes and sizes[link["path"]] is None for link in record.get("links") or [])}
    if details:
        from commands import psd_glyphs
        edits = _git_bytes(clone, [tree[EDITS_PATH]]).get(tree[EDITS_PATH]) if EDITS_PATH in tree else None
        due |= set(psd_glyphs.due(clone, head, tree, details, edits))
    return len(due)


def redraw_linked(clone: str, links: dict, head: str = "HEAD", cards: int = CARDS_CAP, budget: int = 1 << 30,
                  until: float = 0.0, details: Optional[dict] = None,
                  fonts_dir: str = "", cleared: Optional[dict] = None) -> Redrawn:
    """
    Card sync's Linked redraw (C1-C6): the PSDs whose linked files changed, drawn again at head (C4: redraw_psd), their
    PNGs re-exported only where the drawing moved past png_export.TOL (C5: png_export.export, main and numbered
    pictures; a refusal lands neither). Users in repo path order (C2), blobs fetched in batches (C3). At most `cards`
    PSDs, none started past `until` (epoch seconds) or once `budget` bytes are written; the rest stay due. With details
    and fonts_dir (MDW/Fonts at head), the PSDs whose icon glyphs a font commit changed too (psd_glyphs), in the same
    rewrite: a refusal (theirs, or of their PNGs) is a hand flag in Card Edits.json (flagged).

    Args:
        clone: The card repo's checkout (blobless is enough)
        links: db/links.json ({PSD path: record}, "files": {repo path: {blob: size}})
        details: db/psd_details.json (psd_glyphs.due's texts)
        fonts_dir: The fonts the glyphs are drawn in (its stoogedings.ttf the tree's, else no glyph is drawn)
        cleared: db/card_checks.json's "cleared" (people's flags that went: psd_glyphs.flag)

    Returns:
        Redrawn (the files of commit R on head; nothing is committed here)
    """
    import commands.png_export as png_export
    from commands.psd_edit import offline_parser, records_of as rewrite_records, save_psd, use_record
    from commands.psd_parser import picture_numbers
    tree = _tree_at(clone, head)
    stems = {d: sorted(splitext(basename(p))[0].lower().replace(" ", "_") for p in tree
                       if dirname(p) == d and p.lower().endswith(".png")) for d in (TYPES_DIR, STARS_DIR)}
    parser = offline_parser(stems[TYPES_DIR], stems[STARS_DIR], None)     # the type rows (records_of's spots)
    from commands.card_edits import dup_pictures
    edits = _git_bytes(clone, [tree[EDITS_PATH]]).get(tree[EDITS_PATH]) if EDITS_PATH in tree else None
    dups = dup_pictures(list(tree), loads(edits).get("cards") if edits else None)   # they follow their PNG (silent)
    records, seen = records_of(links)
    linked = sorted({link["path"] for record in records.values() for link in record.get("links") or [] if link.get("path")})
    sizes = {path: (seen.get(path) or {}).get(tree[path]) for path in linked if path in tree}
    unknown = [tree[p] for p, size in sizes.items() if size is None]
    fetch_blobs(clone, unknown)
    got = _git_bytes(clone, unknown)
    sizes.update({p: len(got[tree[p]]) for p, size in sizes.items() if size is None and tree[p] in got})
    seen = {**seen, **{p: {**(seen.get(p) or {}), tree[p]: size} for p, size in sizes.items() if size is not None}}
    due = due_links(records, tree, sizes)
    out, written = Redrawn(), 0
    glyphs, olds = _glyphs_due(clone, head, tree, details, fonts_dir, edits, out)
    order = sorted(set(due) | set(glyphs))
    for n, rel in enumerate(order):
        if len(out.cards) >= cards or (until and time() > until) or written >= budget:
            out.due += order[n:]
            break
        main, numbered_pngs = _pictures(tree, rel)
        mine = [p for p in dups.get(rel, []) if p in tree]     # its picture-only duplicates
        pngs = ([main] if main else []) + numbered_pngs + mine
        wanted = [tree[rel]] + [tree[p] for p in pngs] + [blob for _, blob in due.get(rel, [])]
        for link, blob in due.get(rel, []):     # C3: the blob each was drawn from, else the file's blobs of its size
            drawn = link.get("drawn")
            wanted += [drawn] if drawn and drawn != blob else \
                [b for b, size in (seen.get(link["path"]) or {}).items() if size == link.get("size") and b != blob]
        fetch_blobs(clone, wanted)
        blobs = _git_bytes(clone, list(dict.fromkeys(wanted)))
        if tree[rel] not in blobs:
            out.due.append(rel)
            continue

        def read_blob(blob: str) -> Optional[bytes]:
            if blob not in blobs:                   # one not fetched above
                fetch_blobs(clone, [blob])
                blobs.update(_git_bytes(clone, [blob]))
            return blobs.get(blob)
        raw = blobs[tree[rel]]
        old, new = use_record(PSDImage.open(BytesIO(raw)), rel), PSDImage.open(BytesIO(raw))
        settled: dict = {}
        changed, moved, notes = redraw_psd(new, rel, tree, read_blob, seen, settled) if rel in due else (False, False, [])
        if notes:
            out.notes[rel] = notes
        data = None
        if changed:
            buf = BytesIO()
            save_psd(new, buf)                  # stripped (A1): the export below reads the saved PSD
            data = buf.getvalue()
        drawn = []
        if rel in glyphs:                       # psd_glyphs: on top of the links, one rewrite
            from commands import psd_glyphs
            try:
                done, drawn = _glyph_redraw(data or raw, glyphs[rel], fonts_dir, olds[glyphs[rel].was])
            except Exception as error:          # a refusal or the engine's: left as it is, flagged
                out.flagged[rel] = psd_glyphs.note(error)
            else:
                data = done if drawn else data
        if data is None:
            if settled:
                out.refused[rel] = _refusal(rel, tree, settled, pngs)
            continue
        moved = moved or bool(drawn)
        files = {rel: data}
        png = png_export.open_png(blobs[tree[main]]) if main and tree[main] in blobs else None
        found = rewrite_records(old, PSDImage.open(BytesIO(files[rel])), rel, parser, png, basename(rel)[:len(basename(rel)) - 4])
        after = use_record(PSDImage.open(BytesIO(files[rel])), rel, (found.get("render") or {}).get(rel))
        if moved and main:
            if any(tree[p] not in blobs for p in pngs):     # C5: the PSD lands only with its PNGs
                out.due.append(rel)
                continue
            pictured = picture_numbers(after, numbered_pngs + mine)   # a duplicate it draws: a picture (owner 11-09)
            numbered = {p: png_export.open_png(blobs[tree[p]]) for p in numbered_pngs + [p for p in mine if p in pictured]}
            found_png = png_export.export(old, after, png, numbered, main, old_file=blobs.get(tree[main]))
            refused = [why for data, why in (found_png.numbered or {}).values() if data == b""]
            if found_png.outcome not in ("re-exported", "current") or refused:
                why = found_png.why or (refused or [found_png.outcome])[0]
                out.notes.setdefault(rel, []).append(f"Its pictures could not be drawn again ({why}): export them in Photoshop.")
                if drawn and rel not in out.flagged:    # not due again at this blob
                    from commands import psd_glyphs
                    out.flagged[rel] = psd_glyphs.NOTE.format(why="its PNG could not follow")
                if settled and not drawn:       # with glyphs: maybe theirs, the links are tried alone next time
                    why = why.removeprefix("PNG not made: ").removesuffix(f"; {png_export.EXPORT}")
                    out.refused[rel] = _refusal(rel, tree, {path: own or why for path, own in settled.items()}, pngs)
                continue
            if found_png.outcome == "re-exported":
                files[main] = found_png.data
                files.update(png_export.follow(png, found_png.image, {p: png_export.open_png(blobs[tree[p]])
                                                                       for p in mine if p not in pictured}))
            files.update({path: data for path, (data, _) in (found_png.numbered or {}).items() if data})
        out.files.update(files)
        out.cards.append(rel)
        if changed:
            out.linked.append(rel)
        if drawn:
            out.glyphs.append(rel)
        if found:
            out.records.append(found)
        written += sum(len(data) for data in files.values())
        extra = sorted(basename(p) for p in files if p != rel)
        out.lines.append(f"- {rel}" + (f" (icon glyphs: {', '.join(drawn)})" if drawn else "")
                         + (f" (+ {', '.join(extra)})" if extra else ""))
    if out.flagged and edits is not None:       # hand flags at the blob each card lands at (psd_glyphs.due skips them)
        from commands import psd_glyphs
        text = edits.decode("utf-8")
        for rel, note in sorted(out.flagged.items()):
            text = psd_glyphs.flag(text, rel, git_blob(out.files[rel]) if rel in out.files else tree[rel], note, cleared)
            out.notes.setdefault(rel, []).append(note)
            out.lines.append(f"- {rel}: icon glyphs left for Photoshop (hand flag)")
        if text.encode("utf-8") != edits:
            out.files[EDITS_PATH] = text.encode("utf-8")
    if olds:
        from shutil import rmtree
        rmtree(dirname(next(iter(olds.values()))), ignore_errors=True)
    return out


def _glyphs_due(clone: str, head: str, tree: dict, details: Optional[dict], fonts_dir: str, edits: Optional[bytes],
                out: Redrawn) -> tuple:
    """redraw_linked's psd_glyphs.due ({} without details or fonts_dir, or when fonts_dir's icon font is not the tree's)
    and {font blob: a file of it} for the fonts the due PSDs were drawn with."""
    if details is None or not fonts_dir:
        return {}, {}
    from tempfile import mkdtemp
    from commands import psd_glyphs
    here = path_join(fonts_dir, basename(psd_glyphs.FONT_FILE))
    if psd_glyphs.FONT_FILE not in tree or not isfile(here) or git_blob(open(here, "rb").read()) != tree[psd_glyphs.FONT_FILE]:
        out.lines.append(f"- icon glyphs: {here} is not the tree's icon font, none drawn")
        return {}, {}
    glyphs = psd_glyphs.due(clone, head, tree, details, edits)
    olds, work = {}, mkdtemp(prefix="glyphs-") if glyphs else ""
    for blob, data in _git_bytes(clone, sorted({d.was for d in glyphs.values()})).items():
        olds[blob] = path_join(work, f"stoogedings-{blob[:12]}.ttf")
        with open(olds[blob], "wb") as fh:
            fh.write(data)
    return {rel: d for rel, d in glyphs.items() if d.was in olds}, olds


def _glyph_redraw(data: bytes, found, fonts_dir: str, was_path: str) -> tuple:
    """psd_glyphs.redraw on a PSD's bytes: (its new bytes, the layers drawn again)."""
    from tempfile import TemporaryDirectory
    from commands import psd_glyphs
    with TemporaryDirectory(prefix="glyph-") as work:
        path, out_path = path_join(work, "in.psd"), path_join(work, "out.psd")
        with open(path, "wb") as fh:
            fh.write(data)
        names = psd_glyphs.redraw(path, out_path, fonts_dir, found, was_path)
        if not names:
            return data, []
        with open(out_path, "rb") as fh:
            return fh.read(), names


# ========================
# The command lines
# ========================
def redraw_message(found: Redrawn) -> str:
    """Commit R's message: what was drawn again, the cards, one Card-sweep trailer per kind (silent)."""
    glyphs = bool(found.glyphs or found.flagged)
    parts = (["linked pictures"] if found.linked or not glyphs else []) + (["icon glyphs"] if found.glyphs else [])
    subject = f"Card sync: {' and '.join(parts)} redrawn" if parts else "Card sync: icon glyphs left for Photoshop"
    trailers = ([SWEEP_TRAILER] if found.linked or not glyphs else []) + ([GLYPHS_TRAILER] if glyphs else [])
    return f"{subject}\n\n" + "\n".join(found.lines) + "\n\n" + "\n".join(trailers)


def catalogue_order(paths: list) -> list:
    """Catalogue order (PLAN 5.1): cards by repo path, then MDW/Unfinished, then MDW/Templates."""
    rank = lambda p: 2 if p.startswith("MDW/Templates/") else 1 if p.startswith("MDW/Unfinished/") else 0
    return sorted(paths, key=lambda p: (rank(p), p))


def main(args: Optional[list] = None) -> int:
    parser = ArgumentParser(prog="python -m commands.psd_links", description="Linked pictures: Card sync's redraw")
    sub_ = parser.add_subparsers(dest="command", required=True)
    red = sub_.add_parser("redraw", help="Card sync: PSDs whose linked files changed drawn again (C1-C6)")
    red.add_argument("--checkout", "--local", required=True, help="the card repo's checkout (blobless is enough)")
    red.add_argument("--db", required=True, help="the data's db folder (its links.json)")
    red.add_argument("--head", default="HEAD", help="the commit to read the PSDs at and commit R on")
    red.add_argument("--bytes", type=int, default=1 << 30, help="bytes written at most")
    red.add_argument("--deadline", type=float, default=0.0, help="epoch seconds: no PSD started past it")
    red.add_argument("--out", default="", help="a folder for redraw.json (due: the PSDs still due)")
    red.add_argument("--dry-run", action="store_true", help="commit nothing")
    due = sub_.add_parser("due", help="Card sync's Linked due: prints how many PSDs a redraw would draw again")
    due.add_argument("--clone", required=True, help="the card repo's checkout (its trees; nothing fetched)")
    due.add_argument("--db", required=True, help="the data's db folder (its links.json)")
    due.add_argument("--head", default="HEAD", help="the commit to read")
    opts = parser.parse_args(args)
    with open(posixpath_join(opts.db, "links.json"), encoding="utf-8") as fh:
        links = load(fh)
    details, cleared = None, {}                 # psd_glyphs' texts (the data's psd_details.json), people's flags that went
    if isfile(posixpath_join(opts.db, "psd_details.json")):
        with open(posixpath_join(opts.db, "psd_details.json"), encoding="utf-8") as fh:
            details = load(fh)
    if isfile(posixpath_join(opts.db, "card_checks.json")):
        with open(posixpath_join(opts.db, "card_checks.json"), encoding="utf-8") as fh:
            cleared = load(fh).get("cleared") or {}
    if opts.command == "due":
        print(due_count(opts.clone, links, opts.head, details))
        return 0
    fonts_dir = (environ.get("PSD_TOOLS_FONT_DIRS") or "").split(":")[0] or path_join(opts.checkout, "MDW", "Fonts")
    found = redraw_linked(opts.checkout, links, opts.head, budget=opts.bytes, until=opts.deadline, details=details,
                          fonts_dir=fonts_dir, cleared=cleared)
    commit = ""
    if found.files and not opts.dry_run:
        from commands.git_commit import local_commit
        env = {**environ, "GIT_NO_LAZY_FETCH": "1"}
        head = run_process(["git", "-C", opts.checkout, "rev-parse", opts.head], capture_output=True, text=True,
                           env=env, check=True).stdout.strip()
        commit = local_commit(opts.checkout, head, found.files, redraw_message(found))
    print(f"## Linked redraw\n\n{len(found.cards)} PSDs drawn again" + (f" ({len(found.glyphs)} with icon glyphs)" if found.glyphs else "")
          + (f", commit {commit[:8]}" if commit else "") + (f", {len(found.due)} still due" if found.due else "") + "\n")
    print("\n".join(found.lines))
    for rel, notes in sorted(found.notes.items()):
        for note in notes:
            print(f"- {rel}: {note}")
    if opts.out:
        makedirs(opts.out, exist_ok=True)
        with open(posixpath_join(opts.out, "redraw.json"), "w", encoding="utf-8") as fh:
            dump({"due": len(found.due), "cards": found.cards, "left": found.due, "commit": commit, "notes": found.notes,
                  "glyphs": found.glyphs, "flagged": found.flagged}, fh, indent=1)
        records = (found.records if commit else []) + ([{"refused": found.refused}] if found.refused else [])
        if records and not opts.dry_run:        # card-sync.yml's Bake records hands them to the data (card_data --records)
            with open(posixpath_join(opts.out, "records.json"), "w", encoding="utf-8") as fh:
                dump(records, fh)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
