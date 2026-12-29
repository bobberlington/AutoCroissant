"""
The edit pipeline's driver (docs/EDIT_PIPELINE_DESIGN.md sections 4, 5, 8-11): bake the PSD-kind edits of
TTSCardMaker's site/Card Edits.json into the card PSDs and PNGs, one commit per run.

    python -m commands.card_bake --repo MichaelJSr/TTSCardMaker --head <sha> --local <clone> [--dry-run] [--card <Name>]
                                 [--pending] [--verdicts <db/verdicts.json>]
    run(repository, head, dry_run, card, pending_only, local=, verdicts=) -> (markdown report, commit shas: one at most)
    pending(repository, head, local, verdicts) -> the cards a live run has work for

Input: one tree snapshot at head and blobs by sha (the card folders are never checked out). A website-only field (the
entry's `_site`, owner 2026-10-25) is never baked, dropped or given a verdict: it stays in the file. Per card named in the
file with a PSD-kind field: fetch its PSD and official PNG (gate `blob`), classify the edits against a fresh offline parse
(psd_edit.classify), apply them with every gate (psd_edit.apply_jobs; an ability edit also makes its FX layers again,
Effect Layers.jsx's Update all: section 7 idea 14, BUG 2).
Then one commit B in the local clone (land, --local below): every baked card's PSD and PNG and the file rewritten with
the baked and redundant fields removed (a Python port of edit.js editsFile). The verdicts live on the data branch
(db/verdicts.json, docs/Finished/session-2026-10-26/CARD_SYNC_VERDICTS.md): the run writes them, with its bake events, to the work dir's
verdicts.json and bake-events.json (records()), split into what needs no main commit (a refusal: none of its own; its
website-only fields still move to `_site` in the run's commit) and what holds only once the commit lands; Card sync
merges them into the data (card_data --verdicts, --events). A verdict is read from --verdicts.
--local (card-sync.yml's stage 1, docs/Campaigns/DATA_BUILD_ACTION.md 6.3; the GitHub API mode deleted 2026-11-12): the
tree and blobs come from a local clone (blobless is enough; a blob it lacks by REST) and the run's commit B is made there
on head, pushed by no one here; a checkout at head moves to B, and the report says where HEAD is. A --head the clone
lacks is a failed run (a report, exit 1, no B).
A name edit with `_rename` (the editor's "Also rename the card's files", owner 2026-10-25) also renames the card's PSD and
PNGs in that commit (plan_rename), with Renamed trailers and the files keyed by the card (rename_edits, side_files).
Refusals are data: one bad card never blocks another, and a refused stars or types edit never blocks its card's other
fields (they bake; the refused field stays in the file, its refused verdict on the PSD the commit leaves). A
content problem (text that won't fit, a typed badge or token, a styled word, a font stand-in) never refuses (owner
2026-10-24): it bakes, told in the commit line, the report and the baked verdict's reason (psd_edit's notes). A run
bakes at most MAX_BAKES cards and starts none after BUDGET (the rest are refused `capped` and wait for the next run).
On a GitHub runner POOL_MIN or more cards bake on every core (bake_pool); they come back in file order, so all else holds.
The report goes to stdout, the artifacts (edited PSD, merged PNG, before/after/diff crops, the rewritten file) to the
work dir. The runner supplies the token
(GITHUB_TOKEN, or config.GIT_TOKEN on the bot), the fonts (PSD_TOOLS_FONT_DIRS; else the checkout's MDW/Fonts) and the
work dir (RUNNER_TEMP).
No Discord or config imports; --dry-run commits nothing. GitHub, git and runner failures (a 5xx,
a rate limit, no text engine) are reported but never written as a verdict; such a card error, or a commit that failed,
exits 1 (failure()). A face no file holds is drawn in the fork's stand-in, told (psd_edit.font_map); a `font` verdict
(the stand-in itself missing) holds until MDW/Fonts changes.
"""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from hashlib import sha1
from json import dumps, loads
from multiprocessing import parent_process
from multiprocessing.connection import wait as wait_fds
from os import _exit, cpu_count, environ, getpid, makedirs, pathsep, remove, replace
from os.path import abspath, basename, dirname, exists, expanduser, isdir, join, splitext
from re import IGNORECASE, escape, findall, fullmatch
from subprocess import CalledProcessError, TimeoutExpired, run as run_process
from sys import stderr
from tempfile import mkdtemp
from threading import Thread
from time import perf_counter
from traceback import format_exc
from typing import Callable, Optional

from PIL import Image
from psd_tools import PSDImage, __version__ as PSD_TOOLS_VERSION
from requests import RequestException

import commands.ability_place as ability_place
import commands.github_api as github_api
import commands.png_export as png_export
import commands.psd_edit as psd_edit
from commands.card_edits import (ORDER, RENAME, SITE, CardAuthors, CardDates, CardEdits, CardRatings,
                                 changed_words, color_text, dump_edits, dup_pictures, quoted)
from commands.card_models import RENAMED, card_name, file_stem
from commands.git_commit import (API_TIMEOUT, AUTHOR, GIT_TIMEOUT, NO_LAZY, Transient, api, checkout_head, commit_info, git,
                                 local_commit, plural)
from commands.github_api import blob_sha, token_from_env
from commands.psd_edit import Refusal, Refused
from commands.psd_parser import layer_tag, name_key, picture_numbers, shown_in, variant_view
from global_config import (AUTHORS_PATH, CARD_BRANCH, CARD_REPO, CREATED_PATH, EDITS_PATH, FONT_DIRS_ENV,
                           ICON_MANIFEST_PATH, LOCAL_DIR_LOC, RATINGS_PATH, RULES_PATH, STARS_DIR, TYPES_DIR)

# ========================
# Configuration
# ========================
SUBJECT = "Card edits"                          # the run's commit: "Card edits: 5 baked, 20 redundant, 4 refused"
EDIT_BY = "Edit-by"                             # trailer key per editor credited (TTSCardMaker build_site.EDIT_BY)
NO_PNG = "no PNG beside the PSD"
RULES = "2026-10-26"        # a refused verdict's rules: one written under older ones is tried again (10-24: content
#   refused; 10-26: Lane 2's bars, titles and website-only fields)
MAX_BAKES = 40                                  # PSD edits per run; the rest wait for the next run (a title took ~30 s)
BUDGET = timedelta(minutes=40)                  # no card starts later: the commit lands within the job's 60 min
TRANSIENT = ("head-moved", "edit-changed", "capped")   # try-again refusals: not a verdict for the editor
EXCLUDE_FOLDERS = ("Markers", "MDW")            # not cards (card_data.EXCLUDE_FOLDERS)
WORK_ENV = "RUNNER_TEMP"                        # the Action's temp dir; the work dir is card-bake/ in it
WORK_NAME = "card-bake"
VERDICTS_OUT = "verdicts.json"                  # in the work dir: {"schema", "cards": no main commit needed, "landed": with it}
RECORDS_OUT = "records.json"                    # in the work dir: the baked PSDs' look facts before the strip (a list)
EVENTS_OUT = "bake-events.json"                 # in the work dir: {"events": [...], "landed": [...]} (changelog kinds)
FIELDS = frozenset(CardEdits.TYPES)            # ORDER (edit.js FIELDS) and PUNCTUATION live in card_edits
KIND = CardEdits.KIND
BOT_BY = AUTHOR["name"]                         # the bot's _by (changelog.BOT)
PREFETCH_WORKERS = 4                            # blob downloads at once (Snapshot.prefetch)
BLOBS_ENV = "CARD_BLOBS_DIR"                    # card_preview_reads' blobs read, a file each by sha (card-preview.yml)
POOL_MIN = 3                                    # cards due before a runner bakes them side by side (pool_size)


# ========================
# Data
# ========================
@dataclass
class Card:
    """One card named in the edits file with a PSD-kind field: what the run did with it."""
    name: str                                   # the PSD stem with spaces
    key: str                                    # CardAuthors.key
    fields: dict                                # its PSD-kind fields and values (the job key, section 5)
    rel: str = ""                               # PSD repo path ("" when the card has none)
    psd_sha: str = ""
    png: str = ""                               # official PNG repo path
    png_sha: str = ""
    jobs: dict = field(default_factory=dict)
    redundant: list = field(default_factory=list)
    refusal: Optional[Refusal] = None
    transient: bool = False                     # the refusal is a runner or GitHub failure: no verdict for the editor
    baked: Optional[psd_edit.Baked] = None
    new_psd_sha: str = ""
    files: dict = field(default_factory=dict)   # {repo path: bytes}: the baked PSD and PNG for the commit
    expect: dict = field(default_factory=dict)  # {repo path: blob sha}: what its PSD and PNG must still be at the commit
    commit: Optional[str] = None                # the run's commit, when the card is in it
    included: bool = False                      # in the commit land made (or would make: a dry run)
    dropped: list = field(default_factory=list)     # fields removed from the file
    creatures: bool = False                     # the entry has a creatures list: a baked stat is creature 1's (its rows),
    #   the rest prints on a bar per creature (psd_edit.classify)
    shared: dict = field(default_factory=dict)  # creature n (2...) -> {stat: value} a creature 1 bake changed too (a
    #   shared bar: Pix's HP, Twin Emperors' shared health), for its creatures list
    listed: list = field(default_factory=list)  # the entry's creatures list: a value set apart from the print stays
    title_anchor: int = 0                       # px an earlier bake of this PSD moved its title on (R4, its verdict)
    ability_fit: float = 1.0                    # the scale an earlier bake of this PSD set its Ability at (its verdict)
    title_fit: float = 1.0                      # ...and its title at (fit_title)
    title_was: Optional[list] = None            # ...from the card maker's title boxes (psd_edit Edit.was)
    title_fits: dict = field(default_factory=dict)  # ...a split title's parts': {layer id: [fit, was]} (Edit.fits)
    ability_fits: dict = field(default_factory=dict)    # ...the stacked Ability boxes': {layer id: [fit, risen, lifted]}
    ability_moved: int = 0                      # px it moved its Ability across (outline_on)
    site: dict = field(default_factory=dict)    # field -> why: website only now, the card image can't print it (classify)
    by: object = None                           # the entry's _by: who asked for its fields (Edit-by trailers)
    verdict: Optional[dict] = None              # its verdict (baked or refused), for the data's verdicts.json
    partial: list = field(default_factory=list)  # Refusals of its stars or types edit while its other fields bake
    fonts: str = ""                             # a `font` refusal's Snapshot.fonts_key: final only while MDW/Fonts holds
    pngs: str = ""                              # a PNG refusal's Snapshot.pngs_key: final only while the PNGs hold
    note: str = ""
    traceback: str = ""
    seconds: float = 0.0
    parts: Optional[psd_edit.PartsPlan] = None  # its `parts` sorted (plan_parts): outcomes per layer, skipped ones
    part_drop: list = field(default_factory=list)   # part keys the commit takes out of the entry
    pictures: dict = field(default_factory=dict)    # a PSD with variant tags: picture n -> its PNG repo path (§9)
    view: Optional[int] = None                  # bake this picture only (a preview of a variant's page)
    every: bool = False                         # a picture page's colours (select): every picture showing them too
    dup: str = ""                               # a picture-only duplicate's PNG: its entry's name bakes there (dup_view)
    views: dict = field(default_factory=dict)   # picture n -> its Baked (the saved picture's is `baked`)
    moves: dict = field(default_factory=dict)   # a stars edit's move into its "N Stars" folder: old path -> new path
    moved_to: str = ""                          # that folder
    move_notes: list = field(default_factory=list)  # the folder created, the printed stars not redrawn
    rename: bool = False                        # the entry's `_rename` (CardEdits.renames): its files take its name
    renames: dict = field(default_factory=dict) # that rename: old path -> new file name (plan_rename; after any move)
    renamed: str = ""                           # the card's new name
    relocated: dict = field(default_factory=dict)   # the commit's moves and renames: old path -> new path
    colors: list = field(default_factory=list)  # its `colors` sorted (psd_edit.plan_colors): [(colour, outcome)]
    colors_done: list = field(default_factory=list)  # the `colors` the commit takes out (baked, or printed already)
    colors_kept: list = field(default_factory=list)  # the printed ones refused: they stay, with the verdict
    records: dict = field(default_factory=dict)     # psd_edit.records_of before the bake strips it: the data's records


@dataclass
class Report:
    """The run's head lines and cards, rendered in tts_save._render style."""
    repository: str
    head: str
    dry_run: bool
    work: str
    lines: list = field(default_factory=list)   # head lines after the repo line
    note: str = ""                              # why the run stopped early or committed nothing, if so
    cards: list = field(default_factory=list)
    commit: Optional[str] = None                # the run's one commit
    subject: str = ""                           # its subject (a dry run's: what it would be)
    local: str = ""                             # --local's clone: the commit is made there, not pushed
    traceback: str = ""                         # when the commit failed outside a card's steps
    commit_failed: bool = False                 # land raised: nothing committed although cards had shares
    error: str = ""                             # the run stopped before any card (--local: a --head the clone lacks)
    checkout: Optional[str] = None              # --local, after B: the clone's HEAD ("" bare or unborn, "?" unreadable)
    text: str = ""                              # the rendered report
    seconds: float = 0.0


@dataclass
class Share:
    """One card's part of the run's commit (land): its files, the blobs they rely on, its change to the edits file."""
    card: Card
    files: dict                                 # {repo path: bytes} ({} for a file-only share)
    expect: dict                                # {repo path: blob sha} these paths must still hold at H'
    rewrite: Callable[[str], Optional[str]]     # edits file text -> new text, None when unchanged; raises Refused to stay out
    out: Optional[Refusal] = None               # why the last attempt left it out
    included: bool = False                      # in the last attempt's commit
    side: dict = field(default_factory=dict)    # {repo path: text -> new text or None}: other files keyed by the card (a rename)


class Snapshot:
    """The card repo at one commit: the tree, the PSDs by card key and where the edits file is."""

    def __init__(self, repository: str, head: str, info: dict, tree: dict, local: str = ""):
        self.repository, self.head, self.info, self.tree, self.local = repository, head, info, tree, local
        self.lower = {path.lower() for path in tree}
        self.psds: dict = {}
        for path in tree:
            if path.lower().endswith(".psd") and not any(folder in EXCLUDE_FOLDERS for folder in path.split("/")):
                self.psds[CardAuthors.key(card_name(path))] = path
        self.edits_path = EDITS_PATH if EDITS_PATH in tree else None
        self._ahead: dict = {}                  # sha -> Future of fetch_verified (prefetch)

    def sha(self, path: str) -> str:
        """The blob sha of a path in the tree."""
        return self.tree[path][1]

    def fetch(self, sha: str, path: str = "") -> bytes:
        """fetch_verified, from the local clone first (a prefetched blob: its download, raising as fetch_verified)."""
        ahead = self._ahead.pop(sha, None)
        if ahead is None:
            return fetch_verified(self.repository, sha, path, self.local)
        data = ahead.result()
        if path:
            _save(path, data)
        return data

    def ahead(self, path: str):
        """A path's prefetched download (a Future of its bytes; fetch still takes it), or None."""
        return self._ahead.get(self.tree[path][1]) if path in self.tree else None

    def prefetch(self, paths) -> None:
        """Start these paths' blobs downloading side by side (fetch takes each once); "" or a path not in the tree is
        skipped."""
        for path in paths:
            sha = self.tree[path][1] if path in self.tree else ""
            if sha and sha not in self._ahead:
                self._ahead[sha] = _pool().submit(fetch_verified, self.repository, sha, "", self.local)

    def fonts_key(self) -> str:
        """MDW/Fonts' top-level files (what the Action installs) as 8 hex digits: a `font` verdict holds while they do."""
        prefix = psd_edit.FONTS_DIR + "/"
        entries = sorted(f"{path} {sha}" for path, (_, sha) in self.tree.items()
                         if path.startswith(prefix) and "/" not in path[len(prefix):])
        return sha1("\n".join(entries).encode("utf-8")).hexdigest()[:8]

    def pngs_key(self, rel: str, key: str) -> str:
        """The PNGs a `duplicate` or no-PNG refusal rests on, by path, as 8 hex digits: the verdict holds while they do."""
        if rel:
            png, duplicates = self.png_for(rel)
            paths = [png, *duplicates]
        else:
            paths = [self.duplicate_of(key)]
        return sha1("\n".join(paths).encode("utf-8")).hexdigest()[:8]

    def duplicate_of(self, key: str) -> str:
        """The PSD a numbered PNG keyed like this card was exported from (A_Snack2.png -> A_Snack.psd), or ""."""
        for path in self.tree:
            if path.lower().endswith(".png") and CardAuthors.key(card_name(path)) == key:
                number = fullmatch(r"(.+?)(\d+)", path[:len(path) - 4])
                if number and (number.group(1) + ".psd").lower() in self.lower:
                    return number.group(1) + ".psd"
        return ""

    def drawn_of(self, key: str, cards: Optional[dict] = None) -> str:
        """The PSD a picture-only duplicate keyed like this card is a picture of (Gust of Trees -> Gust_of_Wind.psd, its
        Card Edits.json dup_of), or ""."""
        return next((psd for psd, pngs in self.dup_pictures(cards).items() for png in pngs
                     if CardAuthors.key(card_name(png)) == key), "")

    def dup_pictures(self, cards: Optional[dict] = None) -> dict:
        """card_edits.dup_pictures of the tree: {PSD path: [picture-only duplicates]}; Card Edits.json read once (cards:
        its "cards", read already)."""
        if "_dups" not in self.__dict__:
            try:
                if cards is None:
                    cards = loads(self.fetch(self.sha(self.edits_path))).get("cards") if self.edits_path else None
            except Exception:                   # unread: no duplicate follows this run
                print(format_exc(), file=stderr)
                cards = None
            self._dups = dup_pictures(list(self.tree), cards)
        return self._dups

    def png_for(self, rel: str) -> tuple:
        """
        The card's official PNG and the numbered duplicates exported from its PSD.

        Args:
            rel: PSD repo path

        Returns:
            (PNG path with the tree's case, or "", sorted duplicate PNG paths such as A_Snack2.png)
        """
        stem = rel[:len(rel) - 4]
        folder, name = dirname(rel), basename(stem)
        png, duplicates = "", []
        for path in self.tree:
            if dirname(path) != folder or not path.lower().endswith(".png"):
                continue
            base = basename(path)[:len(basename(path)) - 4]
            if base.lower() == name.lower():
                png = path
            else:
                number = fullmatch(escape(name) + r"(\d+)", base, IGNORECASE)
                if number and (stem + number.group(1) + ".psd").lower() not in self.lower:
                    duplicates.append(path)
        return png, sorted(duplicates)


# ========================
# GitHub
# ========================
_POOL: list = []
_worker: dict = {}                              # a pool worker's bake_card arguments (_init_worker)


def _pool() -> ThreadPoolExecutor:
    """The prefetch threads (one pool a process)."""
    if not _POOL:
        _POOL.append(ThreadPoolExecutor(PREFETCH_WORKERS, thread_name_prefix="prefetch"))
    return _POOL[0]


def _tree(repository: str, tree_sha: str) -> dict:
    """{path: (mode, blob sha)} of a whole tree."""
    data = api(repository, "GET", f"git/trees/{tree_sha}?recursive=1").json()
    if data.get("truncated"):
        raise Transient(f"tree {tree_sha[:8]} is truncated")
    return {entry["path"]: (entry.get("mode", "100644"), entry["sha"]) for entry in data.get("tree", [])
            if entry.get("type") == "blob"}


def snapshot_at(repository: str, head: str) -> Snapshot:
    """The card repo at a commit (two API reads: the commit and its tree)."""
    info = commit_info(repository, head)
    return Snapshot(repository, head, info, _tree(repository, info["tree"]["sha"]))


def _git_local(clone: str, *args: str) -> str:
    """git in a local clone, never a lazy fetch; raises Transient."""
    try:
        return git(clone, *args, env={**environ, **NO_LAZY}).decode("utf-8")
    except CalledProcessError as error:
        raise Transient(f"git {error.cmd[3]} in {clone} failed: {(error.stderr or b'').decode('utf-8', 'replace').strip()}") from error
    except (TimeoutExpired, OSError) as error:
        raise Transient(f"git in {clone} failed: {error}") from error


def _local_blob(clone: str, sha: str) -> Optional[bytes]:
    """A blob from a clone's object store, None when it lacks it (a blobless clone)."""
    try:
        done = run_process(["git", "-C", clone, "cat-file", "blob", sha], capture_output=True, timeout=GIT_TIMEOUT,
                           env={**environ, **NO_LAZY})
    except (TimeoutExpired, OSError):
        return None
    return done.stdout if done.returncode == 0 else None


def local_snapshot(repository: str, clone: str, head: str = "") -> Snapshot:
    """The card repo at a commit of a local clone (head "" = its HEAD): git ls-tree, no API, never truncated."""
    head = _git_local(clone, "rev-parse", "--verify", f"{head or 'HEAD'}^{{commit}}").strip()
    tree = {}
    for line in _git_local(clone, "ls-tree", "-r", "-z", head).split("\0"):
        meta, _, path = line.partition("\t")
        if path and meta.split(" ")[1] == "blob":
            tree[path] = (meta.split(" ")[0], meta.split(" ")[2])
    info = {"sha": head, "tree": {"sha": _git_local(clone, "rev-parse", f"{head}^{{tree}}").strip()}}
    return Snapshot(repository, head, info, tree, clone)


def _kept_blob(sha: str) -> Optional[bytes]:
    """BLOBS_ENV's file of sha when it hashes to sha, else None."""
    folder = environ.get(BLOBS_ENV, "")
    if not folder:
        return None
    try:
        with open(join(folder, sha), "rb") as fh:
            data = fh.read()
    except OSError:
        return None
    return data if blob_sha(data) == sha else None


def fetch_verified(repository: str, sha: str, path: str = "", local: str = "") -> bytes:
    """
    A blob's bytes by sha, checked against the tree (gate blob) and written to path when given.

    Args:
        repository: owner/name of the card repo
        sha: The blob sha the tree lists
        path: Where to write the bytes ("" keeps them in memory only)
        local: A clone whose object store is read first (never a lazy fetch); a blob in github_api.PENDING_ENV's list is
            waited for. BLOBS_ENV's file of sha comes before it.

    Returns:
        The bytes; raises Refused("blob") when they don't hash to sha
    """
    data = _kept_blob(sha)
    if data is None and local:
        data = _local_blob(local, sha)
        if data is None:
            data = github_api.pending_blob(local, sha)
        if data is not None and blob_sha(data) != sha:
            raise Refused("blob", f"blob {sha[:8]} hashes to {blob_sha(data)[:8]} in {local}")
    if data is None:
        try:
            data = github_api.fetch_verified(repository, sha, timeout=API_TIMEOUT)
        except ValueError as error:
            raise Refused("blob", str(error)) from error
    if path:
        _save(path, data)
    return data


def _save(path: str, data: bytes) -> None:
    """A blob to its file in one step (temp file, then rename): pool workers share templates/ and Types/."""
    makedirs(dirname(path), exist_ok=True)
    temp = f"{path}.{getpid()}"
    with open(temp, "wb") as fh:
        fh.write(data)
    replace(temp, path)


# ========================
# Card Edits.json (the edit.js editsFile port: dump_edits is card_edits')
# ========================
def rewrite_entry(entry: dict, drop=(), psd: Optional[dict] = None, keep: bool = False,
                  part_drop=(), creature=None, site=(), colors_done=()) -> Optional[dict]:
    """
    One card's entry as the pipeline leaves it: the dropped fields gone, "_psd" replaced (None removes it), fields
    in ORDER, then the other keys in their order ("_psd" where it was, else last), "_by", "_at" (edit.js editsFile's
    layout; _by/_at are kept as they are).

    Args:
        entry: The card's entry as parsed from the file
        drop: Fields to remove
        psd: The "_psd" verdict to write, None to remove it
        keep: When no field is left, keep the verdict alone (a bake's flags, shown on the card page)
        part_drop: Keys of `parts` to remove (baked, redundant, skipped, deleted: PARTS_EDITOR.md §4.11); a derived
            name or ability goes with the last part of its field, `parts` with its last key
        creature: [{stat: value} per creature] the card now prints (a dict: creature 1's): its entries in the
            `creatures` list take them (the card's stats are creature 1's, a bar it shares may change another's; a
            dropped stat would leave the list's old value showing; owner 2026-10-26)
        site: Fields that are website only from now on (classify's site: the card image can't print them), added to
            `_site` (CardEdits.SITE_FIELDS' order)
        colors_done: Colours to take out of `colors` (baked, printed already); the field goes with its last one

    Returns:
        The entry, or None when no field is left and no kept verdict: the entry goes whole, its _-keys with it
        (section 5 step 10)
    """
    entry, drop = dict(entry), list(drop)
    if colors_done and isinstance(entry.get("colors"), list):
        entry["colors"] = [one for one in entry["colors"] if one not in colors_done]
        drop += [] if entry["colors"] else ["colors"]
    if isinstance(creature, dict):
        creature = [creature]
    if creature and any(creature) and isinstance(entry.get("creatures"), list) \
            and all(isinstance(one, dict) for one in entry["creatures"]):
        entry["creatures"] = [{**one, **(creature[n] if n < len(creature) else {})} for n, one in enumerate(entry["creatures"])]
    if site:
        had = entry.get(SITE) if isinstance(entry.get(SITE), list) else []
        entry[SITE] = [f for f in CardEdits.SITE_FIELDS if f in set(had) | set(site)]
    if part_drop and isinstance(entry.get("parts"), dict):
        fields_of = lambda parts: {p.get("field") for p in parts.values() if isinstance(p, dict)}
        left = {k: v for k, v in entry["parts"].items() if k not in part_drop}
        drop += sorted(fields_of(entry["parts"]) - fields_of(left)) + ([] if left else ["parts"])
        entry["parts"] = left
    current = {k: v for k, v in entry.items() if k not in drop and k not in ("_by", "_at")}
    fields = [f for f in ORDER if f in current]
    if not fields:
        return {"_psd": dict(psd)} if keep and psd is not None else None
    out = {f: current[f] for f in fields}
    others = [k for k in current if k not in FIELDS]    # their order, "_psd" where it was
    if psd is not None and "_psd" not in others:
        others.append("_psd")
    for key in others:
        if key != "_psd":
            out[key] = current[key]
        elif psd is not None:
            out["_psd"] = dict(psd)
    for key in ("_by", "_at"):
        if key in entry:
            out[key] = entry[key]
    return out


def rewrite_edits(text: str, name: str, drop=(), psd: Optional[dict] = None, keep: bool = False,
                  part_drop=(), creature=None, site=(), colors_done=()) -> Optional[str]:
    """
    Card Edits.json with one card's entry rewritten (matched like edit.js: keys compared as CardAuthors.key).

    Args:
        text: The file
        name: Card name
        drop: Fields to remove
        psd: The "_psd" verdict to write, None to remove it
        keep: rewrite_entry's
        part_drop: rewrite_entry's

    Returns:
        The new text (dump_edits), or None when the entry is absent or unchanged: a file is never reformatted alone
    """
    data = loads(text)
    cards = data.get("cards")
    if not isinstance(cards, dict):
        return None
    key = next((k for k in cards if CardAuthors.key(k) == CardAuthors.key(name)), None)
    if key is None or not isinstance(cards[key], dict):
        return None
    entry = rewrite_entry(cards[key], drop, psd, keep, part_drop, creature, site, colors_done)
    if entry == cards[key]:
        return None
    if entry is None:
        del cards[key]
    else:
        cards[key] = entry
    return dump_edits(data)


def psd_fields(fields: dict, site=()) -> dict:
    """The PSD-kind fields of an entry with a value (the job key, section 5), but its website-only ones (`_site`, and
    their part edits; a website-only stat on every creature): never baked."""
    out = {k: v for k, v in fields.items() if KIND.get(k) == "psd" and v is not None and k not in site}
    if site and out.get("creatures"):
        out["creatures"] = [{k: v for k, v in one.items() if k not in site} for one in out["creatures"]]
    if site and isinstance(out.get("parts"), dict):
        out["parts"] = {k: p for k, p in out["parts"].items() if not isinstance(p, dict) or p.get("field") not in site}
        if not out["parts"]:
            del out["parts"]
    return out


def _wanted_at(text: str, name: str) -> dict:
    """A card's fields to bake in a file text (psd_fields of its entry), {} when it has none."""
    edits, key = CardEdits.parse(text), CardAuthors.key(name)
    return psd_fields(edits.cards.get(key) or {}, edits.site(key))


def _same_verdict(a: Optional[dict], b: Optional[dict]) -> bool:
    strip = lambda v: {k: x for k, x in (v or {}).items() if k != "at"}
    return strip(a) == strip(b)


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ========================
# Commits (steps 10-11)
# ========================
def land(shares: list, message: Callable[[list], str], dry_run: bool, local: Snapshot, out_path: str = "") -> Optional[str]:
    """
    Step 10 for the whole run: one commit B in --local's clone on its snapshot's head H with every share that holds
    there: a share whose paths no longer hold the blobs it read stays out (head-moved), as does one whose rewrite raises
    (edit-changed); the others' rewrites apply in turn to the edits file at H.

    Args:
        shares: [Share]; sets their `out` and `included`
        message: The included shares -> commit message (subject, then any trailers)
        dry_run: Write out_path, commit nothing
        local: --local's snapshot: the commit is made in its clone (local_commit)
        out_path: Where the rewritten file goes for the artifacts

    Returns:
        The commit's sha, None when nothing was committed (dry run, or no share had anything to write);
        raises Refused("head-moved") when H has no edits file
    """
    head, tree = local.head, local.tree
    edits_path = EDITS_PATH if EDITS_PATH in tree else None
    if edits_path is None:
        raise Refused("head-moved", f"no {EDITS_PATH} on {CARD_BRANCH} `{head[:8]}`")
    text = local.fetch(tree[edits_path][1]).decode("utf-8")
    new_text, files = text, {}
    for share in shares:
        share.out, share.included = None, False
        moved = [path for path, sha in share.expect.items() if tree.get(path, ("", ""))[1] != sha]
        if moved:
            share.out = Refusal("head-moved", f"{moved[0]} changed on {CARD_BRANCH} `{head[:8]}` meanwhile")
            continue
        taken = [path for path in share.files if path in files]
        if taken:                               # a duplicate's entry and its PSD's: the next run bakes the later one
            share.out = Refusal("head-moved", f"{taken[0]} is in this run's commit already: the next run bakes it")
            continue
        try:
            rewritten = share.rewrite(new_text)
        except Refused as refused:
            share.out = refused.refusal
            continue
        if rewritten is None and not share.files:
            continue                            # nothing of its own to write (an unchanged verdict)
        new_text = new_text if rewritten is None else rewritten
        files.update(share.files)
        share.included = True
    included = [share for share in shares if share.included]
    if not included:
        return None
    sides = side_files(local, included)         # a rename's other files keyed by the card
    if out_path:
        makedirs(dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8", newline="") as fh:
            fh.write(new_text)
        for path, data in sides.items():
            with open(join(dirname(out_path), basename(path)), "wb") as fh:
                fh.write(data)
    if dry_run:
        return None
    payload = {**files, **({edits_path: new_text.encode("utf-8")} if new_text != text else {}), **sides}
    if not payload:
        return None                             # the rewrites gave back the files as they are
    return local_commit(local.local, head, payload, message(included))


# ========================
# Per card (section 5)
# ========================
def _work_dir() -> str:
    base = environ.get(WORK_ENV)
    if base:
        path = join(base, WORK_NAME)
        makedirs(path, exist_ok=True)
        return path
    return mkdtemp(prefix=f"{WORK_NAME}_")


def _fonts_dir(snapshot: Optional[Snapshot] = None) -> str:
    """FONT_DIRS_ENV's first dir, else the checkout's MDW/Fonts."""
    dirs = environ.get(FONT_DIRS_ENV, "")
    if dirs:
        return dirs.split(pathsep)[0]
    return join(snapshot.local if snapshot is not None and snapshot.local else expanduser(LOCAL_DIR_LOC), psd_edit.FONTS_DIR)


def vocabulary(snapshot: Snapshot):
    """The icon vocabulary from the tree (Types/, Types/Stars/, the stoogedings manifest), as card_data builds it."""
    all_types = [splitext(basename(p))[0].lower() for p in snapshot.tree
                 if p.startswith(TYPES_DIR) and "Stars" not in p and "." in p]
    stars = [splitext(basename(p))[0].lower().replace(" ", "_") for p in snapshot.tree
             if p.startswith(STARS_DIR + "/") and p.lower().endswith(".png")]
    manifest = None
    if ICON_MANIFEST_PATH in snapshot.tree:
        manifest = loads(snapshot.fetch(snapshot.sha(ICON_MANIFEST_PATH)).decode("utf-8"))
    parser = psd_edit.offline_parser(all_types, stars, manifest)
    held: dict = {}                             # sha -> bytes: each placed title's file read once a run

    def linked(path: str) -> Optional[bytes]:   # placed titles
        if path not in snapshot.tree:
            return None
        sha = snapshot.sha(path)
        if sha not in held:
            held[sha] = snapshot.fetch(sha)
        return held[sha]
    parser.linked = linked
    parser.blob = snapshot.fetch                # a star undo's PSD before its shrink (psd_edit._blob_psd)
    return parser


def types_icons(snapshot: Snapshot, work: str, parser, names: list, printed: Optional[list] = None) -> str:
    """
    The Types/ PNGs a types edit may make icons from, fetched into the work dir (once a run): the types it adds to
    the ones the card prints.

    Returns:
        The folder (psd_edit.apply_jobs' types_dir)
    """
    folder = join(work, TYPES_DIR)
    wanted = set(Counter(psd_edit.canonical_type(parser, name) for name in names)
                 - Counter(psd_edit.canonical_type(parser, name) for name in printed or []))
    for path, (_, sha) in snapshot.tree.items():
        if (dirname(path) == TYPES_DIR and path.lower().endswith(".png")
                and psd_edit.canonical_type(parser, splitext(basename(path))[0]) in wanted
                and not exists(join(folder, basename(path)))):
            snapshot.fetch(sha, join(folder, basename(path)))
    return folder


def select(edits: CardEdits, snapshot: Snapshot, only: Optional[str] = None) -> list:
    """
    The cards the run looks at: every entry with a PSD-kind field not website only (one card with --card). A
    picture-only duplicate's entry with a name alone (no `_rename`) takes its PSD (dup_view: Gust of Trees, 11-13);
    a picture page's colours alone (A Snack2's, Stubborn Queen's) take it as that picture (Card.every).

    Args:
        edits: The parsed edits file
        snapshot: The tree the cards' PSDs are looked up in
        only: A card name (matched like the authors file), None for every card

    Returns:
        [Card] in the file's order; a card without a PSD keeps rel ""
    """
    cards = []
    for key, fields in edits.cards.items():
        if only is not None and key != CardAuthors.key(only):
            continue
        wanted = psd_fields(fields, edits.site(key))
        if not wanted:
            continue
        rel, view, page = snapshot.psds.get(key, ""), None, ""
        if not rel and derived_picture(edits, snapshot, key, wanted):
            continue                            # its PSD's entry holds the parts: this picture's name and ability follow
        if not rel and set(wanted) == {"colors"} and not edits.renames(key):
            rel, view = picture_of(snapshot, key) or ("", None)     # a numbered picture's page: as that picture
            page = next((p for p in snapshot.png_for(rel)[1] if CardAuthors.key(card_name(p)) == key), "") if rel else ""
            rel, view = (rel, view) if page else ("", None)
        rel, dup = (rel, "") if rel else dup_entry(snapshot, key, wanted, edits.renames(key), edits.cards)
        name = card_name(dup or page or rel) if rel else " ".join(word[:1].upper() + word[1:] for word in key.split())
        cards.append(Card(name, key, wanted, rel, snapshot.sha(rel) if rel else "", creatures=bool(fields.get("creatures")),
                          listed=list(fields["creatures"]) if isinstance(fields.get("creatures"), list) else [],
                          by=edits.meta.get(key, {}).get("_by"), dup=dup, view=view,
                          every=bool(dup or page) and "colors" in wanted))
        cards[len(cards) - 1].rename = edits.renames(key)
    return cards


def dup_entry(snapshot: Snapshot, key: str, wanted: dict, renames: bool = False, cards: Optional[dict] = None,
              alone: bool = True) -> tuple:
    """(its PSD, its PNG) for a picture-only duplicate's entry with a name or colours alone, no `_rename` (dup_view bakes
    it; select), else ("", ""); alone False: with any fields (card_preview.resolve: the website sends its PSD entry's too)."""
    if (alone and not set(wanted) <= {"name", "colors"}) or not wanted or renames:
        return "", ""
    return next(((psd, png) for psd, pngs in snapshot.dup_pictures(cards).items() for png in pngs
                 if CardAuthors.key(card_name(png)) == key), ("", ""))


def derived_picture(edits: CardEdits, snapshot: Snapshot, key: str, wanted: dict) -> bool:
    """A numbered PNG's or drawn duplicate's entry (A Snack2, Stubborn Queen) holding only the derived name or ability of
    its PSD's part edits (PARTS_EDITOR.md §3 Variants), and any colours: the PSD's bake drops them with the parts; never
    baked on their own (the colours bake once they are gone)."""
    original = snapshot.duplicate_of(key) or snapshot.drawn_of(key, edits.cards)
    rest = set(wanted) - {"colors"}
    return bool(original) and bool(rest) and rest <= {"name", "ability"} \
        and bool((edits.cards.get(CardAuthors.key(card_name(original))) or {}).get("parts"))


def plan_move(snapshot: Snapshot, card: Card, parsed: dict, psd, parser) -> dict:
    """
    A stars edit on a card starred by its folder (PARTS_EDITOR.md §4.8, owner 10-25): the card's PSD and every PNG of it
    move into the matching "N Stars" folder (an existing one in any case, else created and told); its printed stars
    are redrawn where the PSD draws them in a layout the bake knows (else told, the move still made). A file of the
    same name there is impossible: refused. Fills card.moves, moved_to, move_notes.

    Returns:
        The jobs apply_jobs bakes (the stars only when they are redrawn)
    """
    jobs = dict(card.jobs)
    target = psd_edit.star_target(card.rel, jobs["stars"]) if "stars" in jobs else None
    if not target:
        return jobs
    low = target.lower() + "/"
    folder = next((path[:len(low) - 1] for path in snapshot.tree if path.lower().startswith(low)), target)
    pngs = [card.png] + [png for n, png in sorted(card.pictures.items()) if n != 1]
    moves = {path: f"{folder}/{basename(path)}" for path in [card.rel] + pngs}
    taken = [new for new in moves.values() if new.lower() in snapshot.lower]
    if taken:
        raise Refused("unsupported-card", f"stars: {taken[0]} is already there: the card can't move into {folder!r}", "stars")
    card.moves, card.moved_to = moves, folder
    if folder == target and not any(path.lower().startswith(low) for path in snapshot.tree):
        card.move_notes.append(f"created the folder {folder!r}")
    try:
        psd_edit.plan_stars(psd, parsed, jobs["stars"], parser)
    except Refused as refused:                  # the move stands; the printed stars stay as they are, told
        card.move_notes.append(f"the printed stars are not redrawn: {refused.why.removeprefix('stars: ')}")
        del jobs["stars"]
    return jobs


# ========================
# Renaming a card's files (the editor's "Also rename the card's files", owner 2026-10-25)
# ========================
def plan_rename(snapshot: Snapshot, card: Card, claimed: frozenset = frozenset()) -> None:
    """
    A name edit with `_rename`: the card's PSD and every PNG of it (its pictures NameN.png too) take the name's file stem
    (card_models.file_stem), in the folder a stars move takes them to. Impossible, refused (the name's alone, as a
    stars move's): a name with nothing a file name can hold, another card's file of that name (any case), a name another
    card of the run renames to (claimed: their card keys). Fills card.renames and card.renamed; nothing when the stem is
    the file's already.
    """
    name = card.fields.get("name")
    if not card.rename or not isinstance(name, str) or not ({"name", "parts"} & set(card.jobs) or "name" in card.redundant):
        return
    stem = file_stem(name)
    if not stem:
        raise Refused("unsupported-card", f"name: {name!r} has nothing a file name can hold: the files can't take it", "name")
    old_stem = basename(card.rel)[:len(basename(card.rel)) - 4]
    if stem == old_stem:
        return
    files = {card.rel: stem + card.rel[len(card.rel) - 4:]}
    for n, png in [(1, card.png)] * bool(card.png) + [(n, p) for n, p in sorted(card.pictures.items()) if n != 1]:
        if n == 1 or fullmatch(escape(old_stem) + r"\d+", basename(png)[:len(basename(png)) - 4], IGNORECASE):
            files[png] = stem + ("" if n == 1 else str(n)) + png[len(png) - 4:]   # a drawn duplicate keeps its name
    keys = {CardAuthors.key(card_name(new)) for new in files.values()}
    if keys & claimed:
        raise Refused("unsupported-card", f"name: another card of this run takes the name {name!r}: the files can't take it", "name")
    for path in snapshot.tree:
        if path in files or not path.lower().endswith((".psd", ".png")) or path.startswith(TYPES_DIR + "/") \
                or any(folder in EXCLUDE_FOLDERS for folder in path.split("/")):
            continue
        if CardAuthors.key(card_name(path)) in keys:
            raise Refused("unsupported-card", f"name: {path} already has that name: the files can't take it", "name")
    card.renames, card.renamed = files, card_name(stem)


def _moved_to(card: Card, old: str) -> str:
    """Where one of the card's files goes: its stars move's folder, its rename's file name."""
    path = card.moves.get(old, old)
    folder = path[:path.rfind("/") + 1]
    return folder + card.renames.get(old, path[len(folder):])


def renamed_pairs(relocated: dict) -> list:
    """[(old card name, new card name)] of files renamed (old path -> new path): a card's, then its pictures' (A Snack2 ->
    Snack Attack2)."""
    pairs = {card_name(old): card_name(new) for old, new in relocated.items()}
    return [(old, new) for old, new in pairs.items() if old != new]


def _renamed_names(card: Card) -> list:
    """renamed_pairs of a rename bake's files."""
    return renamed_pairs(card.relocated) if card.renames else []


def _keyed(names: dict, key: str) -> Optional[str]:
    """The key of a dict naming that card (CardAuthors.key), or None."""
    return next((k for k in names if CardAuthors.key(k) == key), None)


def rename_edits(text: str, card: Card) -> Optional[str]:
    """
    Card Edits.json after a card's files were renamed (rename_entries), `_rename` gone. No rename (the files had the name
    already): only `_rename` goes, once the name left the entry.

    Returns:
        The new text, or None when unchanged
    """
    pairs = _renamed_names(card)
    if pairs:
        return rename_entries(text, {card.key}, pairs)
    data = loads(text)
    cards = data.get("cards")
    if not isinstance(cards, dict):
        return None
    before = dump_edits(data)
    k = _keyed(cards, card.key)
    if k is not None and isinstance(cards[k], dict) and "name" not in cards[k]:
        cards[k] = {f: v for f, v in cards[k].items() if f != RENAME}
    out = dump_edits(data)
    return out if out != before else None


def rename_entries(text: str, own: set, pairs: list) -> Optional[str]:
    """
    Card Edits.json with renamed cards' entries (and their pictures') under the new names: a card's own (own: its
    CardAuthors.key) without `_rename`, the old name an alias unless only its letter case changed (so /query and the
    site's search still find it; the bot's field under another's _by: _bot); a dup_of naming one takes its new name.

    Returns:
        The new text, or None when unchanged
    """
    data = loads(text)
    cards = data.get("cards")
    if not isinstance(cards, dict):
        return None
    before = dump_edits(data)
    for old, new in pairs:
        k = _keyed(cards, CardAuthors.key(old))
        entry = dict(cards.pop(k)) if k is not None and isinstance(cards[k], dict) else None
        if CardAuthors.key(old) in own:
            entry = entry if entry is not None else {}
            entry.pop(RENAME, None)
            aliases = list(entry.get("aliases") or [])
            if old.lower() not in (a.lower() for a in aliases) and old.lower() != new.lower():
                if "aliases" not in entry and entry.get("_by") not in (None, BOT_BY):
                    entry["_bot"] = list(entry.get("_bot") or []) + ["aliases"]
                entry["aliases"] = aliases + [old]
            entry.setdefault("_by", BOT_BY)
            entry.setdefault("_at", _now())
        if entry is None:
            continue
        there = _keyed(cards, CardAuthors.key(new))
        if there is not None:                   # an entry under the new name already: the card's fields win
            entry = {**cards.pop(there), **entry}
        entry = rewrite_entry(entry)
        if entry is not None:
            cards[new] = entry
    follow = {CardAuthors.key(old): new for old, new in pairs}
    for k, entry in cards.items():              # a dup_of naming a renamed card follows it
        target = entry.get("dup_of") if isinstance(entry, dict) else None
        if isinstance(target, str) and follow.get(CardAuthors.key(target), target) != target:
            cards[k] = {**entry, "dup_of": follow[CardAuthors.key(target)]}
    out = dump_edits(data)
    return out if out != before else None


def rename_authors(text: str, pairs: list) -> Optional[str]:
    """Card Authors.txt with the renamed cards' [cards] lines under their new names (the line stays where it is)."""
    lines, section, changed = text.split("\n"), None, False
    new = dict((CardAuthors.key(old), name) for old, name in pairs)
    for i, line in enumerate(lines):
        bare = line.strip()
        if bare.startswith("[") and bare.endswith("]"):
            section = bare.strip("[]").strip().lower()
            continue
        left, sep, right = line.partition("=")
        if section == "cards" and sep and not bare.startswith("#") and CardAuthors.key(left) in new:
            lines[i] = new[CardAuthors.key(left)] + " =" + right
            changed = True
    return "\n".join(lines) if changed else None


def _rename_keys(text: str, pairs: list, merge: Callable) -> Optional[str]:
    """A {"cards": {name: value}} file (dump_edits' layout) with the renamed cards' keys moved; merge(theirs, ours) when
    the new name had one."""
    data = loads(text)
    cards = data.get("cards")
    if not isinstance(cards, dict):
        return None
    changed = False
    for old, new in pairs:
        k = _keyed(cards, CardAuthors.key(old))
        if k is None:
            continue
        value = cards.pop(k)
        there = _keyed(cards, CardAuthors.key(new))
        cards[new] = merge(cards.pop(there), value) if there is not None else value
        changed = True
    return dump_edits(data) if changed else None


def _earlier(theirs, ours):
    """Creation dates: a hand entry, else the earlier day."""
    pick = [e for e in (theirs, ours) if isinstance(e, dict) and e.get("from") == "hand"] or \
        sorted((e for e in (theirs, ours) if isinstance(e, dict)), key=lambda e: str(e.get("date")))
    return pick[0] if pick else ours


def rename_paths(text: str, paths: dict) -> Optional[str]:
    """TTS/decks.json with the renamed files' paths (JSON strings, the file's own spelling) replaced."""
    out = text
    for old, new in paths.items():
        out = out.replace(dumps(old, ensure_ascii=False), dumps(new, ensure_ascii=False))
    return out if out != text else None


RENAME_SIDES = (EDITS_PATH, AUTHORS_PATH, CREATED_PATH, RATINGS_PATH, RULES_PATH)     # follow_renames' files
BY_PATH = (RULES_PATH, ability_place.INDEX_FILE)  # keyed by path: they follow a rename that keeps the card's name too


def follow_renames(texts: dict, relocated: dict) -> dict:
    """
    The files keyed by card files renamed outside the bake (the guards', a batch's: old path -> new path), as the
    bake's rename leaves them: Card Edits.json's entries (rename_entries: each PSD's card the own one), Card Authors.txt,
    Card Creation Dates.json, Card Ratings.json, TTS/decks.json. texts: {path: text} of those (RENAME_SIDES) at the
    commit's parent, and this repo's ability_index.json (ability_place.INDEX_FILE) when a batch passes it. The files keyed
    by path (BY_PATH) follow a rename that keeps the card's name too. The TTS save and the data follow the commit's
    Renamed trailers (rename_trailers).

    Returns:
        {path: new text} of those that changed
    """
    pairs = renamed_pairs(relocated)
    own = {CardAuthors.key(card_name(old)) for old in relocated if old.lower().endswith(".psd")}
    sides = {EDITS_PATH: lambda text: rename_entries(text, own, pairs), AUTHORS_PATH: lambda text: rename_authors(text, pairs),
             CREATED_PATH: lambda text: _rename_keys(text, pairs, _earlier),
             RATINGS_PATH: lambda text: _rename_keys(text, pairs, lambda a, b: CardRatings.order(list(a) + list(b))),
             RULES_PATH: lambda text: rename_paths(text, relocated),
             ability_place.INDEX_FILE: lambda text: ability_place.rename_index(text, relocated)}
    out = {}
    for path, text in texts.items():
        new = sides[path](text) if path in sides and (pairs or path in BY_PATH) else None
        if new is not None and new != text:
            out[path] = new
    return out


def rename_trailers(relocated: dict) -> list:
    """The commit's "Renamed: <old path> -> <new path>" trailers, one per file (card_models.RENAMED)."""
    return [f"{RENAMED}: {old} -> {new}" for old, new in sorted(relocated.items())]


def _rename_share(card: Card, share: Share) -> Share:
    """A moved or renamed card's share: TTS/decks.json with its new paths (side), a stars move's too (its decks list it
    by path); a rename's, the edits file's rename after its own rewrite (unticked meanwhile: left out, edit-changed) and
    the other files keyed by the card: Card Authors.txt, Card Creation Dates.json, Card Ratings.json. The TTS save
    follows at the Card sync's save step (tts_save, the Renamed trailers)."""
    if card.relocated:
        share.side = {RULES_PATH: lambda text: rename_paths(text, card.relocated)}
    if not card.rename or not (card.relocated and card.renames or "name" in card.dropped):
        return share
    own = share.rewrite

    def rewrite(text: str) -> Optional[str]:
        if card.renames and not CardEdits.parse(text).renames(card.key):
            raise Refused("edit-changed", f"the rename changed on {CARD_BRANCH} meanwhile: not touched")
        out = own(text)
        return rename_edits(out if out is not None else text, card) or out
    pairs = _renamed_names(card)
    share.rewrite = rewrite
    if pairs:                                   # none: a rename keeping the card's name
        share.side.update({AUTHORS_PATH: lambda text: rename_authors(text, pairs),
                           CREATED_PATH: lambda text: _rename_keys(text, pairs, _earlier),
                           RATINGS_PATH: lambda text: _rename_keys(text, pairs, lambda a, b: CardRatings.order(list(a) + list(b)))})
    return share


def side_files(tip: Snapshot, shares: list) -> dict:
    """The other files the included shares rewrite (side), at H': {path: bytes} of the ones that changed."""
    out = {}
    for path in sorted({path for share in shares for path in share.side}):
        if path not in tip.tree:
            continue
        text = new = tip.fetch(tip.tree[path][1]).decode("utf-8")
        for share in shares:
            if path in share.side:
                new = share.side[path](new) or new
        if new != text:
            out[path] = new.encode("utf-8")
    return out


def first_type_spot(snapshot: Snapshot, work: str, card: Card, parsed: dict, psd, parser) -> Optional[tuple]:
    """psd_edit.template_icon() of the card's template, when it prints no type icon (its first goes at the template's
    spot, owner 10-25); the templates fetched and opened once a run."""
    if psd_edit.type_row(psd, parser, card.name)[0]:
        return None
    found = card_template(snapshot, work, card, parsed)
    return psd_edit.template_icon(found[0], psd, parser, found[1]) if found else None


def card_template(snapshot: Snapshot, work: str, card: Card, parsed: dict) -> Optional[tuple]:
    """(the card kind's template opened, its name) (psd_edit.template_for), or None; fetched and opened once a run."""
    path = psd_edit.template_for(parsed["card"].get("type"), card.rel)
    if not path or path not in snapshot.tree:
        return None
    cache = snapshot.__dict__.setdefault("templates", {})
    if path not in cache:
        local = join(work, "templates", basename(path))
        snapshot.fetch(snapshot.sha(path), local)
        cache[path] = PSDImage.open(local)
    return cache[path], basename(path)[:len(basename(path)) - 4]


def pictures_of(psd, card: Card, duplicates: list, dups=()) -> dict:
    """
    The pictures of a PSD with variant tags: {n: PNG repo path}, NameN.png for each tag n (§9), a picture-only duplicate
    (dups) for the tag picture_numbers gives it (Gust_of_Trees.png, owner 11-09); {} for an untagged PSD.
    Raises Refused("unsupported-card") for a tag without its PNG.
    """
    numbers = psd_edit.variants_of(psd)
    if len(numbers) < 2:
        return {}
    stem = basename(card.rel[:len(card.rel) - 4])
    found = {int(m.group(1)): path for path in duplicates
             for m in [fullmatch(escape(stem) + r"(\d+)", basename(path)[:len(basename(path)) - 4], IGNORECASE)] if m}
    found.update({n: path for path, n in picture_numbers(psd, [*duplicates, *dups]).items() if path in dups})
    missing = [n for n in numbers if n != 1 and n not in found]
    if missing:
        raise Refused("unsupported-card", f"picture {missing[0]} has no PNG ({stem}{missing[0]}.png): export it")
    return {1: card.png, **{n: found[n] for n in numbers if n != 1}}


def picture_of(snapshot: Snapshot, key: str) -> Optional[tuple]:
    """(PSD path, picture n) of a numbered PNG keyed so (A_Snack2.png -> A_Snack.psd, 2), else None."""
    original = snapshot.duplicate_of(key)
    for path in snapshot.tree if original else ():
        number = fullmatch(r"(.+?)(\d+)", path[:len(path) - 4]) if path.lower().endswith(".png") else None
        if number and CardAuthors.key(card_name(path)) == key and (number.group(1) + ".psd").lower() == original.lower():
            return original, int(number.group(2))
    return None


def dup_view(psd, card: Card) -> int:
    """The picture a duplicate's entry bakes (select()): its PSD's one tagged '<entry name> #N', whose PNG is the
    duplicate's (Gust of Trees #2: Gust_of_Trees.png, owner 11-13); else Refused("unsupported-card")."""
    found = {n for layer in psd.descendants() for base, tags in [layer_tag(layer.name)]
             if tags and name_key(base) == name_key(card.name) for n in tags}
    if len(found) != 1 or card.pictures.get(min(found)) != card.dup:
        raise Refused("unsupported-card", f"no picture of {basename(card.rel)} tagged '{card.name} #N' prints "
                                          f"{basename(card.dup)} (PARTS_EDITOR.md §9)")
    return found.pop()


def _views(card: Card, record: dict, numbers: list, jobs: Optional[dict] = None, psd=None,
           titles: Optional[dict] = None) -> list:
    """The pictures an edit shows in (§4.9): a part's (None: every one) and its followers'; colours, those showing
    their layers (as card.view shows them); the name, those printing picture 1's title (titles: {n: printed name}); any
    other field, every one. card.view: that picture only, but colours' pictures with card.every."""
    every, out, shown = set(numbers), set(), set()
    found = psd_edit.record_parts(record)
    for name, value in (card.jobs if jobs is None else jobs).items():
        if name == "colors" and psd is not None:
            shown = psd_edit.color_views(psd, value, card_name(card.rel), numbers, card.view)
            out |= shown
            continue
        if name == "name" and titles:           # a picture with its own title (Stubborn Queen's) keeps it
            mine = name_key(titles.get(card.view if card.dup else 1) or "")     # a duplicate's entry: its picture's
            out |= {n for n in numbers if name_key(titles.get(n) or "") == mine}
            continue
        if name != "parts":
            out |= every
            continue
        for key in value:
            if key == psd_edit.ADD_ABILITY:     # untagged: every picture
                out |= every
                continue
            shown = found[key][2].get("variants")
            out |= set(shown) if shown else every
            for f in record.get("follow") or []:
                if f["id"] == int(key) or int(key) in f.get("of", ()):
                    out |= set(f["variants"]) if f.get("variants") else every
    if card.view is not None:
        out &= {card.view} | (shown if card.every else set())
    return sorted(out)


def bake_pictures(card: Card, psd, parsed: dict, parser, folder: str, fonts_dir: str, colors, types_dir,
                  jobs: Optional[dict] = None, target: str = "", template: Optional[tuple] = None,
                  ability_from: Optional[tuple] = None) -> psd_edit.Baked:
    """
    A tagged PSD's bake (§4.9): one apply_jobs per picture the edit shows in, each as that picture (variant_view)
    onto its own PNG, the saved picture's first (its run writes the PSD); every run's PSD must
    hold the same layer records. A stars, types or stat edit whose value differs by picture is impossible; a name edit
    with another field showing in a picture of its own title bakes alone (OWN_TITLE): next run, or now if the rest is
    refused (bake_card).

    Returns:
        The first run's Baked (card.views: every picture's)
    """
    old_psd = join(folder, "old", basename(card.rel))
    jobs, numbers = card.jobs if jobs is None else jobs, sorted(card.pictures)
    parses, titles = {}, {}
    for n in numbers:
        with variant_view(psd, n):
            parses[n] = psd_edit.parse_card(parser, old_psd, card.rel, psd)
            titles[n] = psd_edit.read_name(psd, psd_edit._card_name(parses[n]), getattr(parser, "linked", None),
                                           card.rel) if "name" in jobs else None
    for name in jobs:
        if name in psd_edit.ICON_FIELDS + psd_edit.STAT_FIELDS and len({repr(parses[n]["card"].get(name)) for n in numbers}) > 1:
            raise Refused("unsupported-card", f"{name}: its layers differ by picture: edit it in Photoshop", name)
    record = psd_edit.card_parts(psd, card.rel, card.name, parser) if "parts" in jobs else {}
    saved = psd_edit.saved_view(psd)
    views = sorted(_views(card, record, numbers, jobs, psd, titles), key=lambda n: n != saved)
    if not views:
        raise Refused("unsupported-card", "the edit shows in no picture")
    own = [n for n in views if "name" in jobs and n not in _views(card, record, numbers, {"name": jobs["name"]}, psd, titles)]
    if own:                                     # its run would retitle that picture: the name waits for the next run
        raise Refused("unsupported-card", OWN_TITLE.format(n=own[0]), "name")
    card.views, first = {}, None
    for n in views:
        out = join(folder, "new" if first is None else f"new{n}")
        makedirs(out, exist_ok=True)
        baked = psd_edit.apply_jobs(old_psd, join(folder, "old", basename(card.pictures[n])), target or card.rel, jobs,
                                    parses[n], parser, out, fonts_dir, colors, types_dir=types_dir, psd=psd, view=n,
                                    template=template, ability_from=ability_from, title_anchor=card.title_anchor,
                                    ability_fit=card.ability_fit, color_view=card.view, title_fit=card.title_fit,
                                    title_was=card.title_was, title_fits=card.title_fits,
                                    ability_fits=card.ability_fits, ability_moved=card.ability_moved)
        if first is None:
            first = baked
        elif psd_edit.layer_records(baked.psd_path) != psd_edit.layer_records(first.psd_path):
            raise Refused("bytes", f"picture {n}'s bake made other layers than picture {views[0]}'s")
        card.views[n] = baked
    first.fx_notes = _view_notes(card.views)
    return first


def _view_notes(views: dict) -> list:
    """Every picture run's notes, an edit's only from a picture that shows its layer (§4.9: Name #2's gates as picture
    2, never picture 1's layers under it)."""
    out = []
    for n, baked in views.items():
        own = {note for edit in baked.edits for note in edit.notes}
        out += [note for edit in baked.edits if not edit.layers or shown_in(edit.layers[0], n) for note in edit.notes]
        out += [note for note in baked.fx_notes if note not in own]
    return list(dict.fromkeys(out))


def load_verdicts(path: str) -> dict:
    """The data's db/verdicts.json as {card key: verdict}; {} when the path is "" or missing (no card data yet)."""
    if not path or not exists(path):
        return {}
    with open(path, encoding="utf-8") as fh:
        data = loads(fh.read())
    cards = data.get("cards") if isinstance(data, dict) else None
    if not isinstance(cards, dict):
        raise ValueError(f"{path}: not a verdicts file")
    return cards


def verdict_of(verdicts: Optional[dict], key: str) -> Optional[dict]:
    """A card's verdict on the data branch (db/verdicts.json), or None."""
    return verdicts.get(key) if verdicts else None


MOVED = r"name: moved ([+-]\d+) px to stay on the card"
OWN_TITLE = "name: picture {n} prints its own title: the name bakes alone next run"     # never final (bake_pictures)
ANCHOR = "title_moved"                          # a baked verdict's: the px its bake moved the title on
FIT = "ability_fit"                             # a verdict's: the scale a bake set the Ability at (fit_below), under 1
TITLE_FIT = "title_fit"                         # ...and the title at (fit_title)
TITLE_WAS = "title_was"                         # ...from the card maker's title boxes (psd_edit Edit.was)
TITLE_FITS = "title_fits"                       # ...a split title's parts' (psd_edit Edit.fits)
ABILITY_FITS = "ability_fits"                   # ...the stacked Ability boxes' (Edit.fits)
ABILITY_MOVED = "ability_moved"                 # ...the px the Ability stands across from its place (Edit.moved)


def title_anchor(verdict: Optional[dict], psd_sha: str) -> int:
    """The px a baked verdict says its bake moved the title on (R4), while the PSD is still the one it baked; else 0."""
    if not (isinstance(verdict, dict) and verdict.get("state") == "baked" and psd_sha
            and verdict.get("psd") == psd_sha[:8]):
        return 0
    if isinstance(verdict.get(ANCHOR), int):
        return verdict[ANCHOR]
    found = findall(MOVED, str(verdict.get("reason", "")))     # a verdict from before the soft notes went
    return int(found[len(found) - 1]) if found else 0


def ability_fit(verdict: Optional[dict], psd_sha: str, key: str = FIT, least: float = psd_edit.FIT_MIN) -> float:
    """The scale a verdict says a bake set the Ability (key TITLE_FIT: the title) at against the card maker's size,
    while the PSD is still the one it was written on; else 1."""
    fit = verdict.get(key) if isinstance(verdict, dict) and psd_sha and verdict.get("psd") == psd_sha[:8] else None
    return float(fit) if isinstance(fit, (int, float)) and least <= fit < 1 else 1.0


def title_was(verdict: Optional[dict], psd_sha: str) -> Optional[list]:
    """The card maker's title boxes a verdict keeps with its TITLE_FIT, on that PSD; else None."""
    boxes = verdict.get(TITLE_WAS) if isinstance(verdict, dict) and psd_sha and verdict.get("psd") == psd_sha[:8] \
        else None
    ok = isinstance(boxes, list) and boxes and all(
        isinstance(box, list) and len(box) == 4 and all(isinstance(v, int) for v in box) for box in boxes)
    return boxes if ok else None


def title_fits(verdict: Optional[dict], psd_sha: str) -> dict:
    """A split title's parts a verdict says a bake set smaller, on that PSD: {layer id: [fit, the card maker's boxes]}."""
    found = verdict.get(TITLE_FITS) if isinstance(verdict, dict) and psd_sha and verdict.get("psd") == psd_sha[:8] \
        else None
    out = {}
    for key, one in (found.items() if isinstance(found, dict) else ()):
        fit = ability_fit({"psd": psd_sha[:8], TITLE_FIT: one[0]}, psd_sha, TITLE_FIT, psd_edit.TITLE_MIN) \
            if isinstance(one, list) and len(one) == 2 else 1.0
        boxes = title_was({"psd": psd_sha[:8], TITLE_WAS: one[1]}, psd_sha) if fit < 1 else None
        if boxes:
            out[str(key)] = [fit, boxes]
    return out


def ability_fits(verdict: Optional[dict], psd_sha: str) -> dict:
    """The stacked Ability boxes a verdict says a bake set smaller, on that PSD: {layer id: [fit, its blank rows scaled
    too, px it was moved up]}."""
    found = verdict.get(ABILITY_FITS) if isinstance(verdict, dict) and psd_sha and verdict.get("psd") == psd_sha[:8] \
        else None
    return {str(key): one for key, one in (found.items() if isinstance(found, dict) else ())
            if isinstance(one, list) and [type(v) for v in one] == [float, bool, int] and psd_edit.FIT_MIN <= one[0] < 1}


def ability_moved(verdict: Optional[dict], psd_sha: str) -> int:
    """The px a verdict says a bake moved the Ability across, on that PSD; else 0."""
    px = verdict.get(ABILITY_MOVED) if isinstance(verdict, dict) and psd_sha and verdict.get("psd") == psd_sha[:8] else None
    return px if type(px) is int else 0


def remember(card: "Card", verdict: Optional[dict]) -> None:
    """What the card's verdict says an earlier bake of its PSD left: a moved or smaller title or Ability."""
    card.title_anchor = title_anchor(verdict, card.psd_sha)
    card.title_fits = title_fits(verdict, card.psd_sha)
    card.ability_fits = ability_fits(verdict, card.psd_sha)
    card.ability_moved = ability_moved(verdict, card.psd_sha)
    card.ability_fit = ability_fit(verdict, card.psd_sha)
    card.title_fit = ability_fit(verdict, card.psd_sha, TITLE_FIT, psd_edit.TITLE_MIN)
    card.title_was = title_was(verdict, card.psd_sha) if card.title_fit < 1 else None
    if card.title_was is None:                  # a title's fit holds only with them
        card.title_fit = 1.0


def final(snapshot: Snapshot, card: Card, verdicts: Optional[dict] = None) -> bool:
    """
    Whether the card's verdict is final (pending's rule): refused for exactly its PSD-kind values on the PSD blob the
    tree holds; a `font` verdict only while MDW/Fonts holds, a `duplicate` or no-PNG one only while its PNGs do; one
    written before RULES never: it bakes now. verdicts: the data's (verdict_of).
    """
    verdict = verdict_of(verdicts, card.key)
    if not (isinstance(verdict, dict) and verdict.get("state") == "refused" and verdict.get("for") == card.fields
            and verdict.get("psd") == card.psd_sha[:8] and str(verdict.get("rules", "")) >= RULES):
        return False
    reason = str(verdict.get("reason", ""))
    if reason.startswith("font:") and verdict.get("fonts") != snapshot.fonts_key() or OWN_TITLE.split("}")[1] in reason:
        return False
    return not ((reason.startswith("duplicate:") or reason == f"unsupported-card: {NO_PNG}")
                and verdict.get("pngs") != snapshot.pngs_key(card.rel, card.key))


def _misses(card: Card) -> str:
    """'; stars not baked: unsupported-card: stars: ...' per stars or types edit refused beside the bake; "" for none."""
    return "".join(f"; {r.field} not baked: {r.code}: {r.why}" for r in card.partial)


def _fx_notes(card: Card) -> str:
    """'; Ability FX: Blazing deleted: its words left the ability' per FX layer an ability bake deleted, renamed or cut
    again (BUG 2), for the commit line and the website's verdict as for the report; "" for none."""
    return "".join(f"; {note}" for note in psd_edit.real_notes(getattr(card.baked, "fx_notes", None) or []))


def _describe(card: Card) -> str:
    """'hp 5 -> 8, name 'White CLot' -> 'White Clot'': the jobs for the commit subject and the report."""
    parts = []
    for name, value in card.jobs.items():
        edit = next((edit for edit in (card.baked.edits if card.baked else []) if edit.field == name), None)
        old = edit.old if edit else None
        if name == "parts":
            parts += _describe_parts(card)
        elif name == "ability":                 # both sides the layer's own text: breaks and icons as the card spells them
            parts.append(f"ability {changed_words(*map(psd_edit.normalize_ability, (old, edit.new)))}"
                         if isinstance(old, str) else "ability")
        elif name == "colors":
            parts += [color_text(one) for one, how in card.colors if how == "baked"] or ["colors"]
        elif name == "types":
            parts.append(f"types {', '.join(old) if old else 'none'} -> {', '.join(value)}" if old is not None
                         else f"types -> {', '.join(value)}")
        elif name == "stars" and card.moved_to:
            was = psd_edit.star_folder(card.rel)
            parts.append(f"stars {was[1] if was else old} -> {value} (moved to {basename(card.moved_to)}"
                         + "".join(f"; {note}" for note in card.move_notes) + ")")
        elif name == "name":
            parts.append(f"name {old!r} -> {value!r}" if old is not None else f"name -> {value!r}")
        elif name == "creatures":
            parts += [f"creature {n} {stat} {was.get(stat)} -> {now}" if was else f"creature {n} {stat} -> {now}"
                      for n, (was, stats) in enumerate(zip(old or [{}] * len(value), value), 1) for stat, now in stats.items()]
        else:
            parts.append(f"{name} {old} -> {value}" if old is not None else f"{name} -> {value}")
    if card.renamed:
        parts.append(f"renamed: {card.name} -> {card.renamed}")
    return ", ".join(parts)


def _gone_fields(card: Card) -> list:
    """The fields whose last part edit the commit takes out (their derived name or ability goes, §4.11)."""
    parts = card.fields.get("parts") or {}
    fields_of = lambda keys: {parts[k]["field"] for k in keys if k in parts}
    return sorted(fields_of(parts) - fields_of(set(parts) - set(card.part_drop)))


def _parts_settled(card: Card) -> list:
    """The part keys a run takes out of the entry without baking them: redundant (done in Photoshop) and skipped."""
    plan = card.parts
    return [key for key, how in (plan.outcome.items() if plan is not None else ()) if how in ("redundant", "skipped")]


def _part_verdict(card: Card) -> None:
    """
    The `parts` side of a card's verdict (PARTS_EDITOR.md §3, §4.11): each part key's outcome (baked, deleted,
    redundant, skipped) in `_psd.parts`, the skipped ones' texts in `_psd.skipped` (the site's Redo), and the keys the
    commit takes out of the entry (Card.part_drop; an added ability that waits stays). A run that baked nothing but
    settled parts writes a baked verdict on the PSD as it is, its reason the count skipped.
    """
    plan = card.parts
    if plan is None:
        return
    baked = (card.jobs.get("parts") or {}) if card.baked is not None else {}
    outcome = {key: "deleted" if job.get("delete") else "baked" for key, job in baked.items()}
    outcome.update({key: how for key, how in plan.outcome.items() if how in ("redundant", "skipped")})
    card.part_drop = sorted(outcome)
    if not outcome:
        return
    skipped = {key: plan.skipped[key] for key, how in outcome.items() if how == "skipped" and key in plan.skipped}
    told = f"{plural(len(skipped), 'layer')} skipped (changed in Photoshop)" if skipped else ""
    if card.verdict is None:
        card.verdict = {"state": "baked", "psd": card.psd_sha[:8],
                        "reason": told or "already on the card", "at": _now()}
    elif told:
        card.verdict["reason"] = "; ".join(r for r in (card.verdict.get("reason"), told) if r)
    card.verdict["parts"] = dict(sorted(outcome.items()))
    if skipped:
        card.verdict["skipped"] = skipped


def _keep_fits(card: Card) -> None:
    """The scales the card's texts print at, and how far its Ability moved, into its verdict: where the next Ability or
    title edit starts from."""
    if card.verdict is None:
        return
    for key, fit, was in ((FIT, getattr(card.baked, "fit", None), card.ability_fit),
                          (TITLE_FIT, getattr(card.baked, "title_fit", None), card.title_fit)):
        fit = was if fit is None else fit
        if fit < 1:
            card.verdict[key] = round(fit, 6)
    boxes = card.title_was if getattr(card.baked, "title_fit", None) is None else card.baked.title_was
    if TITLE_FIT in card.verdict and boxes:
        card.verdict[TITLE_WAS] = boxes
    parts = {**card.title_fits, **(getattr(card.baked, "title_fits", None) or {})}
    parts = {key: [round(fit, 6), was] for key, (fit, was) in parts.items() if fit < 1 and was}
    if parts:
        card.verdict[TITLE_FITS] = parts
    parts = {**card.ability_fits, **(getattr(card.baked, "ability_fits", None) or {})}
    parts = {key: [round(fit, 6), *more] for key, (fit, *more) in parts.items() if fit < 1}
    if parts:
        card.verdict[ABILITY_FITS] = parts
    moved = getattr(card.baked, "ability_moved", None)
    moved = card.ability_moved if moved is None else moved
    if moved:
        card.verdict[ABILITY_MOVED] = moved


ORDINAL = ("1st", "2nd", "3rd")


def _nth(k: int) -> str:
    return ORDINAL[k - 1] if k <= len(ORDINAL) else f"{k}th"


def _describe_parts(card: Card) -> list:
    """"ability (3rd layer) 'heal 2 HP' -> 'heal 3 HP'", "4th ability layer deleted": a parts bake's lines."""
    out, plan = [], card.parts
    was = {key: text for edit in (card.baked.edits if card.baked else []) if isinstance(edit.old, dict)
           for key, text in edit.old.items()}     # the PSD's text, not the editor's `was`
    for key, job in (card.jobs.get("parts") or {}).items():
        field_name, _, k, n = plan.where.get(key, (job["field"], "", 0, 1)) if plan is not None else (job["field"], "", 0, 1)
        what = "title" if field_name == "name" else "ability"
        place = f" ({_nth(k)} layer)" if n > 1 and k else ""
        if key == psd_edit.ADD_ABILITY:
            out.append(f"ability layer added {quoted(job['text'].split())}")
        elif job.get("delete"):
            out.append(f"{_nth(k) + ' ' if n > 1 and k else ''}{what} layer deleted")
        else:
            out.append(f"{what}{place} {changed_words(was.get(key, job.get('was') or ''), job['text'])}")
    return out


def editors(card: Card) -> list:
    """
    The logins whose baked fields the commit prints: _by (one login, or {field: login}), sorted, deduplicated.
    """
    if not card.jobs and not card.renamed:      # nothing printed (redundant only): no credit
        return []
    by = card.by
    logins = [by.get(f) for f in card.jobs] if isinstance(by, dict) else [by]
    return sorted({x.strip() for x in logins if isinstance(x, str) and len(x.split()) == 1})   # a login: one word


def _message(cards: list) -> str:
    """
    The run's commit message: "Card edits: 5 baked, 20 redundant, 4 refused", one line per baked card, then one
    "Edit-by: <login>" trailer per baked card and editor, sorted (build_site.EDIT_BY counts them as that editor's cards).

    Args:
        cards: The cards in the commit
    """
    baked = [c for c in cards if (c.jobs or c.renamed) and not c.refusal]
    redundant = [c for c in cards if not c.jobs and not c.renamed and not c.refusal and (c.dropped or c.part_drop or not c.site)]
    site = [c for c in cards if c.site]          # a refused card's too: its website-only fields alone (share_of)
    refused = [c for c in cards if c.refusal and not c.site]
    counts = [f"{len(group)} {word}" for group, word in ((baked, "baked"), (redundant, "redundant"),
                                                         (site, "website only"), (refused, "refused")) if group]
    lines = [f"- {c.name}: {_describe(c)}{_misses(c)}{_fx_notes(c)}" for c in baked]
    lines += [f"- {c.name}: website only: {'; '.join(c.site.values())}" for c in site]
    trailers = [f"{EDIT_BY}: {login}" for login in sorted(login for c in baked for login in editors(c))]
    trailers += [f"{RENAMED}: {old} -> {new}" for c in baked if c.renames for old, new in c.relocated.items()]
    return "\n\n".join(part for part in (f"{SUBJECT}: " + ", ".join(counts), "\n".join(lines), "\n".join(trailers)) if part)


def _printed_already(snapshot: Snapshot, card: Card, parser, folder: str, duplicates: list, chart=None) -> bool:
    """
    The redundancy check before the duplicate and no-PNG gates: when the PSD already prints every PSD-kind value of the
    entry (NME Stock's name), the values are dropped like any redundant field (no PNG is needed for that) and the
    card goes no further, its boxes settled as a bake's (card.parts for _part_verdict: a skipped one told; its pictures'
    entries lose the derived fields too). False when one would need a bake (the gate refuses it then).
    """
    old_psd = join(folder, "old", basename(card.rel))
    snapshot.fetch(card.psd_sha, old_psd)
    psd = PSDImage.open(old_psd)                # one open for the parse and classify
    parsed = psd_edit.parse_card(parser, old_psd, card.rel, psd)
    classified = psd_edit.classify(parsed, card.fields, psd, parser, chart=chart() if chart and "colors" in card.fields else None,
                                   color_view=card.view)
    if classified.jobs or classified.refusals or not classified.redundant:
        return False
    card.redundant = [f for f in classified.redundant if f != "parts"]
    card.parts = classified.parts
    card.expect = {card.rel: card.psd_sha, **({card.png: snapshot.sha(card.png)} if card.png else {})}
    card.colors_done = [one for one, how in classified.colors if how == "redundant"]
    card.dropped = [f for f in card.redundant if f != "colors"]
    stem = basename(card.rel)[:len(basename(card.rel)) - 4]
    card.pictures = {**({1: card.png} if card.png else {}),
                     **{int(basename(p)[len(stem):len(basename(p)) - 4]): p for p in duplicates}}
    return True


def _rename_printed(snapshot: Snapshot, card: Card, folder: str, claimed: frozenset) -> None:
    """A printed name's rename on a card without PNG or with numbered PNGs (tagged or not): every file takes it."""
    plan_rename(snapshot, card, claimed)
    for png in card.renames:
        if png != card.rel:
            card.expect[png] = snapshot.sha(png)
            snapshot.fetch(card.expect[png], join(folder, "old", basename(png)))
    _relocate(card, folder)


def _smaller(path: str, committed: bool = True, old: str = "") -> bytes:
    """A baked PNG file's bytes, recompressed losslessly (png_export.recompress: XMP stripped, an opaque card as RGB;
    docs/Finished/session-2026-10-25/SMALLER_PNG_PUSHES.md) and written back, so the artifacts show what is committed.
    A committed one (saved STORED: bake_card) banded whatever its size (old: the PNG it replaces, its unchanged bands
    kept), else at DEFLATED; a preview's (committed False) by oxipng, when smaller."""
    with open(path, "rb") as fh:
        data = fh.read()
    before = None
    if committed and old and exists(old):
        with open(old, "rb") as fh:
            before = fh.read()
    smaller = png_export.recompress(data, None if committed else 0.0, committed=committed, old=before)
    if smaller is None and committed and not png_export.banded(data):
        smaller = png_export.deflated(data)     # band() couldn't take it: never an 8-11 MB stored file
    if smaller is None:
        return data
    with open(path, "wb") as fh:
        fh.write(smaller)
    return smaller


def bake_card(snapshot: Snapshot, card: Card, parser, fonts_dir: str, chart: Callable[[], Optional[dict]], work: str,
              claimed: frozenset = frozenset(), lean: bool = False) -> None:
    """
    Section 5 for one card up to the commit: the duplicate and blob gates, classify, apply with every gate.
    Fills the Card in place (its files, expect, verdict and dropped fields for land); a Refused becomes its refusal,
    any other exception its "error".

    Args:
        snapshot: The tree at the run's head
        card: select()'s Card, filled in place
        parser: vocabulary()'s offline parser
        fonts_dir: MDW/Fonts for the text engine
        chart: Returns status_fills() of the status chart, or None when the tree has none (fetched once)
        work: The run's work dir (the card's artifacts go in a folder named after it)
        claimed: Card keys the run's earlier cards rename to (plan_rename)
        lean: A preview's: no duplicate PNGs, artifact crops or parse.json
    """
    started = perf_counter()
    folder = join(work, card.name.replace("/", "_"))
    level = psd_edit.PNG_LEVEL
    if not lean:                                # _smaller deflates the merged PNG again (band)
        psd_edit.PNG_LEVEL = png_export.STORED
    try:
        if not card.rel:
            original = snapshot.duplicate_of(card.key)
            if original:
                card.pngs = snapshot.pngs_key("", card.key)
                raise Refused("duplicate", f"a numbered PNG exported from `{original}`")
            original = snapshot.drawn_of(card.key)
            if original:                        # its other fields go to its PSD's entry (the website's, as A Snack2's)
                raise Refused("unsupported-card", f"a picture of `{original}`: its name alone bakes from here")
            raise Refused("unsupported-card", "no PSD in the card repo")
        card.png, duplicates = snapshot.png_for(card.rel)
        if not card.png or duplicates:
            card.pngs = snapshot.pngs_key(card.rel, card.key)
            if not card.dup and _printed_already(snapshot, card, parser, folder, duplicates, chart):   # nothing to bake
                if card.rename:                 # its files still take the name
                    _rename_printed(snapshot, card, folder, claimed)
                _part_verdict(card)
                _keep_fits(card)
                return
        if not card.png:
            raise Refused("unsupported-card", NO_PNG)
        dups = snapshot.dup_pictures().get(card.rel, [])
        old_psd = join(folder, "old", basename(card.rel))
        fetched = bool(duplicates) and not card.dup     # _printed_already's fetch
        if duplicates or dups or card.dup:      # a PSD with variant tags bakes each picture (§4.9); untagged, refused
            if not fetched:
                snapshot.fetch(card.psd_sha, old_psd)
                fetched = True
            tagged = PSDImage.open(old_psd)
            if duplicates or picture_numbers(tagged, dups):     # a drawn duplicate's picture (owner 11-09)
                card.pictures = pictures_of(tagged, card, duplicates, dups)
            if not card.pictures and duplicates:
                raise Refused("duplicate", "numbered PNGs share the PSD: " + ", ".join(basename(p) for p in duplicates)
                              + " (tag the variant layers: PARTS_EDITOR.md §9)")
            if card.dup:                        # a duplicate's entry: its picture alone
                card.view = dup_view(tagged, card)
        if card.view is not None and card.view not in (card.pictures or {1: card.png}):
            raise Refused("unsupported-card", f"no picture {card.view}")
        card.png_sha = snapshot.sha(card.png)
        old_png = join(folder, "old", basename(card.png))
        snapshot.prefetch([card.png] + [png for n, png in card.pictures.items() if n != 1])   # beside the PSD
        if not fetched:
            snapshot.fetch(card.psd_sha, old_psd)
        snapshot.fetch(card.png_sha, old_png)
        for n, png in card.pictures.items():
            if n != 1:
                snapshot.fetch(snapshot.sha(png), join(folder, "old", basename(png)))

        psd = psd_edit.frozen(PSDImage.open(old_psd))   # one open for the parse, classify and apply_jobs (it edits a copy)
        with variant_view(psd, card.view if card.dup else None):     # a duplicate's entry: as its picture
            parsed = psd_edit.parse_card(parser, old_psd, card.rel, psd)
            template = first_type_spot(snapshot, work, card, parsed, psd, parser) if "types" in card.fields else None
            classified = psd_edit.classify(parsed, card.fields, psd, parser, template,
                                           chart() if "colors" in card.fields else None,   # status words keep its colours
                                           color_view=card.view)
        card.jobs, card.redundant = dict(classified.jobs), [f for f in classified.redundant if f != "parts"]
        card.site = dict(classified.site)       # the picture's title, a stat past its rows: website only (owner 10-26)
        card.parts = classified.parts
        card.partial = [r for r in classified.refusals if r.field in psd_edit.PARTIAL_FIELDS]
        card.colors = classified.colors
        settled = _parts_settled(card)          # redundant or skipped boxes: out of the entry, baked or not
        if len(card.partial) < len(classified.refusals) or (card.partial and not card.jobs and not card.redundant
                                                            and not settled):
            first, *rest = classified.refusals      # per card all-or-nothing (section 10), but for stars and types
            card.partial = []
            raise Refused(first.code, "; ".join([first.why] + [f"{r.code}: {r.why}" for r in rest]))
        if not card.jobs and not card.redundant and not settled:
            return                              # (a website-only field alone: share_of marks it)

        card.expect = {card.rel: card.psd_sha, card.png: card.png_sha,
                       **{png: snapshot.sha(png) for png in card.pictures.values()}}
        try:                                    # a stars edit on a card starred by its folder moves it
            bake = plan_move(snapshot, card, parsed, psd, parser)
        except Refused as refused:              # that field's alone, as a stars refusal is
            if not (set(card.jobs) - {"stars"}) and not card.redundant and not settled:
                raise
            card.partial.append(refused.refusal)
            del card.jobs["stars"]
            bake = dict(card.jobs)
        try:                                    # the name's files too, when asked (owner 10-25)
            plan_rename(snapshot, card, claimed)
        except Refused as refused:              # the name stays in the file, refused; the rest bakes
            if not (set(card.jobs) - {"name"}) and not [f for f in card.redundant if f != "name"] and not settled:
                raise
            card.partial.append(refused.refusal)
            card.jobs.pop("name", None)
            bake.pop("name", None)
            card.redundant = [f for f in card.redundant if f != "name"]
        if bake:
            if psd.has_preview():               # its look before the save strips the stored image (the render record)
                card.records = psd_edit.records_of(psd, None, card.rel, png=Image.open(old_png))
            colors = chart() if {"ability", "parts", "colors"} & set(bake) else None
            if {"ability", "parts", "colors"} & set(bake) and colors is None:
                raise Transient(f"no status chart ({psd_edit.STATUS_CHART}) in the tree")
            new_dir = join(folder, "new")
            makedirs(new_dir, exist_ok=True)
            types_dir = types_icons(snapshot, work, parser, card.jobs["types"], parsed["card"].get("types")) \
                if "types" in card.jobs else None
            target = card.moves.get(card.rel, card.rel) if "stars" in bake else card.rel
            added = card_template(snapshot, work, card, parsed) \
                if psd_edit.ADD_ABILITY in psd_edit.parts_jobs(card.jobs) else None
            aside = None                        # a name OWN_TITLE set aside: [refusal, value, renames, renamed]
            while True:                         # a stars or types refusal leaves the card's other fields to bake
                try:
                    if card.pictures:
                        card.baked = bake_pictures(card, psd, parsed, parser, folder, fonts_dir, colors, types_dir,
                                                   bake, target, template, added)
                    else:
                        card.baked = psd_edit.apply_jobs(old_psd, old_png, target, bake, parsed, parser, new_dir,
                                                         fonts_dir, colors, types_dir=types_dir,
                                                         psd=psd, template=template, ability_from=added,
                                                         title_anchor=card.title_anchor,
                                                         ability_fit=card.ability_fit, title_fit=card.title_fit,
                                                         title_was=card.title_was, title_fits=card.title_fits,
                                                         ability_fits=card.ability_fits,
                                                         ability_moved=card.ability_moved)
                    break
                except Refused as refused:
                    if aside is None and refused.field == "name" and OWN_TITLE.split("}")[1] in refused.why:
                        aside = [refused.refusal, card.jobs.pop("name"), card.renames, card.renamed]
                        bake.pop("name", None)
                        card.renames, card.renamed = {}, ""
                        continue
                    if not aside and (refused.field not in card.jobs or (len(card.jobs) == 1 and not card.redundant)):
                        if not card.partial:
                            raise
                        earlier, card.partial = card.partial, []    # the card's reason names them too
                        raise Refused(refused.code, "; ".join([refused.why] + [f"{r.code}: {r.why}" for r in earlier])) from refused
                    for one in [refused.field] if refused.field in card.jobs else list(card.jobs):
                        card.partial.append(Refusal(refused.code, refused.why, one))
                        del card.jobs[one]
                        bake.pop(one, None)
                        if one == "stars":      # not baked: not moved either
                            card.moves, card.moved_to, card.move_notes = {}, "", []
                        if one == "name":       # not baked: not renamed either
                            card.renames, card.renamed = {}, ""
                    if not bake and aside:      # the rest refused: the name bakes alone now
                        card.jobs["name"] = bake["name"] = aside[1]
                        card.renames, card.renamed = aside[2], aside[3]
                        aside = False
                        continue
                    if not bake:
                        break
            if aside:                           # the rest baked: the name alone next run (never final)
                card.partial.append(aside[0])
        if card.baked is not None:
            titled = "name" in card.jobs or any(isinstance(part, dict) and part.get("field") == "name"
                                                for part in (card.jobs.get("parts") or {}).values())
            if card.title_anchor and not titled:    # the title stays moved: its verdict keeps saying so
                card.baked.fx_notes.append(f"overflow: name: moved {card.title_anchor:+d} px to stay on the card")
            card.shared = shared_creatures(parsed["card"].get("creatures"), card.baked.reparse["card"].get("creatures"),
                                           card.jobs, card.listed)
            with open(card.baked.psd_path, "rb") as fh:
                psd_bytes = fh.read()
            card.new_psd_sha = blob_sha(psd_bytes)
            card.files = {card.rel: psd_bytes, card.png: _smaller(card.baked.png_path, not lean, old_png)}
            if card.views:                      # each picture the edit shows in: its own PNG
                card.files = {card.rel: psd_bytes}
                for n, baked in card.views.items():
                    card.files[card.pictures[n]] = _smaller(baked.png_path, not lean,
                                                            join(folder, "old", basename(card.pictures[n])))
                old_png = join(folder, "old", basename(card.pictures[next(iter(card.views))]))
            for path, data in (getattr(card.baked, "files", None) or {}).items():     # a placed title's file
                card.files[path] = data
                card.expect[path] = snapshot.sha(path)
            if not lean:
                _follow_dups(snapshot, card, folder)
                crops = psd_edit.artifacts(Image.open(old_png), Image.open(card.baked.png_path), card.baked.region)
                for name, image in crops.items():
                    image.save(join(folder, f"{name}.png"))
                with open(join(folder, "parse.json"), "w", encoding="utf-8") as fh:
                    fh.write(dumps({"old": parsed["card"], "new": card.baked.reparse["card"], "jobs": card.jobs,
                                    "validator": card.baked.reparse["validator"], "fx": card.baked.fx}, indent=1, ensure_ascii=False))
            card.verdict = {"state": "baked", "for": card.jobs, "psd": card.new_psd_sha[:8],
                            "reason": _describe(card) + _fx_notes(card), "at": _now()}
            moved = findall(MOVED, " ".join(getattr(card.baked, "fx_notes", None) or []))
            if moved:
                card.verdict[ANCHOR] = int(moved[len(moved) - 1])
        _relocate(card, folder)
        card.dropped = [f for f in list(card.jobs) + card.redundant if f not in ("parts", "colors")]   # a baked or printed name goes too
        done = ("baked", "redundant") if "colors" in card.jobs and card.baked is not None else ("redundant",)
        card.colors_done = [one for one, how in card.colors if how in done]
        card.colors_kept = [one for one in card.fields.get("colors") or [] if one not in card.colors_done]
        if card.partial:                        # what stays in the file: refused on the PSD this commit leaves; FX notes told
            card.verdict = {"state": "refused", "for": {r.field: card.colors_kept if r.field == "colors" else card.fields[r.field]
                                                        for r in card.partial},
                            "psd": (card.new_psd_sha or card.psd_sha)[:8], "rules": RULES,
                            "reason": "; ".join(dict.fromkeys(f"{r.code}: {r.why}" for r in card.partial))
                                      + _fx_notes(card), "at": _now()}
        _part_verdict(card)                     # per layer: the boxes leave the entry, skipped ones told
        _keep_fits(card)
    except Refused as refused:
        card.refusal = refused.refusal
        if refused.code == "font":              # retried once MDW/Fonts changes (pending)
            card.fonts = snapshot.fonts_key()
    except Transient as error:                  # the runner's or GitHub's: reported, no verdict
        card.refusal, card.transient = Refusal("error", str(error)), True
    except Exception as error:                  # noqa: BLE001 - one bad card never blocks another
        card.refusal = Refusal("error", f"{type(error).__name__}: {error}")
        card.transient = isinstance(error, (RequestException, ImportError))   # a 5xx, or a package the runner lacks
        card.traceback = format_exc()
    finally:
        card.seconds = perf_counter() - started
        psd_edit.PNG_LEVEL = level


def _follow_dups(snapshot: Snapshot, card: Card, folder: str) -> None:
    """The card's picture-only duplicates take its PNG's change in the same commit (png_export.follow, owner 11-07,
    silent); one drawn apart from the PSD stays as it is (card_checks flags it)."""
    dups = [path for path in snapshot.dup_pictures().get(card.rel, [])
            if path not in card.files and path not in card.pictures.values()]   # a picture is drawn, never follows
    if not dups or not card.files.get(card.png):
        return
    old = Image.open(join(folder, "old", basename(card.png)))
    made = png_export.follow(old, png_export.open_png(card.files[card.png]),
                             {path: png_export.open_png(snapshot.fetch(snapshot.sha(path))) for path in dups})
    for path, data in made.items():
        card.files[path], card.expect[path] = data, snapshot.sha(path)


def status_chart(snapshot: Snapshot, work: str) -> Callable[[], Optional[dict]]:
    """bake_card's chart: status_fills() of the tree's status chart, read once, or None when it has none."""
    colors: list = []

    def chart() -> Optional[dict]:
        if not colors:
            if psd_edit.STATUS_CHART not in snapshot.tree:
                colors.append(None)
            else:
                path = join(work, basename(psd_edit.STATUS_CHART))
                snapshot.fetch(snapshot.sha(psd_edit.STATUS_CHART), path)
                colors.append(psd_edit.status_fills(PSDImage.open(path)))
        return colors[0]
    return chart


def cap_refusal(cards: list, started: float) -> Optional[Refusal]:
    """The `capped` refusal of a card not started, once the run is at MAX_BAKES or past BUDGET, else None."""
    baked = sum(1 for c in cards if c.baked)
    if baked >= MAX_BAKES or perf_counter() - started >= BUDGET.total_seconds():
        return Refusal("capped", f"{baked} cards baked in {(perf_counter() - started) / 60:.0f} min "
                                 f"(at most {MAX_BAKES} or {BUDGET.seconds // 60} min a run)")
    return None


def pool_size(due: int) -> int:
    """Processes for the run's bakes: every core on a GitHub runner when POOL_MIN cards are due, else 1 (serial)."""
    if environ.get("GITHUB_ACTIONS") != "true" or due < POOL_MIN:
        return 1
    return max(1, min(cpu_count() or 1, due))


def name_clashes(cards: list) -> set:
    """One name, one card, before a pool starts: the keys, in file order, of the cards whose `_rename` may take a name
    an earlier card's may (digits aside: NameN.png). They bake after the pool, seeing which earlier renames held."""
    names, clashes = set(), set()
    for card in cards:
        name = card.fields.get("name")
        if card.rename and isinstance(name, str):
            stem = CardAuthors.key(file_stem(name)).rstrip("0123456789 ")
            if stem in names:
                clashes.add(card.key)
            names.add(stem)
    return clashes


def exit_with_parent() -> None:
    """A pool worker exits once the run that made it is gone (killed); in the run's own process (Inline), nothing."""
    parent = parent_process()
    if parent is not None:
        Thread(target=lambda: (wait_fds([parent.sentinel]), _exit(1)), daemon=True).start()


def _init_worker(repository: str, head: str, info: dict, tree: dict, local: str, fonts_dir: str, work: str,
                 cores: int = 0) -> None:
    token_from_env()        # a spawned worker (forkserver on 3.14) starts without the run's header
    exit_with_parent()
    if cores:
        png_export.use_cores(cores)             # its share for band()'s threads
    snapshot = Snapshot(repository, head, info, tree, local)
    _worker.update(snapshot=snapshot, parser=vocabulary(snapshot), fonts_dir=fonts_dir,
                   chart=status_chart(snapshot, work), work=work)


def _pooled(card: Card) -> Card:
    """bake_card in a worker. A Baked's Edits hold the open PSD: what the report reads of them goes back, not it."""
    bake_card(card=card, **_worker)
    for baked in [card.baked, *card.views.values()]:
        if baked is not None:
            baked.edits = [psd_edit.Edit(edit.field, edit.old, edit.new, [], [], None) for edit in baked.edits]
    return card


def _try_again(card: Card, error: Exception) -> None:
    card.refusal = Refusal("error", f"its bake worker stopped ({type(error).__name__}): the next run tries again")
    card.transient = True


def bake_pool(cards: list, snapshot: Snapshot, fonts_dir: str, work: str, started: float, workers: int) -> set:
    """
    bake_card on several processes. The cards go out in file order as workers free up and each comes back over its
    Card; cap_refusal() is asked per card, and while the cards running could reach MAX_BAKES the next one waits to see. A
    worker killed: the cards not finished get a try-again `error`; the finished ones land.

    Returns:
        The keys of the cards settled; the others (name_clashes) are left to run_report's loop
    """
    clashes = name_clashes(cards)
    waiting = [c for c in cards if c.key not in clashes]
    running: dict = {}                          # Future -> its Card
    settled: set = set()
    try:
        with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(
                snapshot.repository, snapshot.head, snapshot.info, snapshot.tree, snapshot.local, fonts_dir, work,
                png_export.share(workers))) as pool:
            while waiting or running:
                while waiting and len(running) < workers:
                    if running and sum(1 for c in cards if c.baked) + len(running) >= MAX_BAKES:
                        break
                    waiting[0].refusal = cap_refusal(cards, started)
                    if waiting[0].refusal:
                        settled.add(waiting.pop(0).key)
                        continue
                    running[pool.submit(_pooled, waiting[0])] = waiting[0]
                    waiting.pop(0)
                for future in wait(running, return_when=FIRST_COMPLETED).done:
                    card = running.pop(future)
                    try:
                        vars(card).update(vars(future.result()))
                    except Exception as error:  # noqa: BLE001 - killed, or a Card that won't pickle
                        _try_again(card, error)
                    settled.add(card.key)
    except BrokenProcessPool as error:          # the next submit: the cards still out and those not sent
        for card in cards:
            if card.key not in settled:
                _try_again(card, error)
                settled.add(card.key)
    return settled


def _relocate(card: Card, folder: str) -> None:
    """A stars move's or rename's files: the PSD and its PNGs added at the new folder or name, deleted here."""
    card.relocated = {old: _moved_to(card, old) for old in dict.fromkeys(list(card.moves) + list(card.renames))}
    if not card.relocated:
        return
    if card.baked is None:
        card.new_psd_sha = card.psd_sha
        card.verdict = {"state": "baked", "for": card.jobs, "psd": card.psd_sha[:8], "reason": _describe(card), "at": _now()}
    for old, new in card.relocated.items():
        if old not in card.files:
            with open(join(folder, "old", basename(old)), "rb") as fh:
                card.files[old] = fh.read()
        card.files[new], card.files[old] = card.files[old], None
        card.expect[new] = ""                   # nothing there at the commit
    if card.moves:
        card.verdict["moved"] = card.moved_to
    if card.renames:
        card.verdict["renamed"] = card.renamed


def _kept(card: Card) -> bool:
    """A bake's flags (FX notes, skipped layers, a folder move): its verdict stays once no field is left."""
    return bool(_fx_notes(card)) or bool((card.verdict or {}).get("skipped")) or bool(card.moved_to) or bool(card.renamed)


def share_of(card: Card) -> Optional[Share]:
    """
    A card's part of the run's commit: a baked card's PSD, PNG and dropped fields, a redundant card's dropped fields
    (the verdicts live on the data branch). A refusal makes no main commit of its own (its verdict is records()'): a
    refused card's share only moves its website-only fields to `_site` (no PSD, PNG or dropped field), when its
    refusal is a lasting one; else None, as for a card with nothing to write. At H' a card whose edit changed stays
    out (edit-changed: never remove a value you did not render).
    """
    if card.refusal is not None:
        if not card.site or not _lasting(card):
            return None

        def site_only(text: str) -> Optional[str]:
            if _wanted_at(text, card.name) != card.fields:
                raise Refused("edit-changed", f"the edit changed on {CARD_BRANCH} meanwhile: not touched")
            return rewrite_edits(text, card.name, site=card.site)
        return Share(card, {}, {}, site_only)
    if not card.dropped and not card.part_drop and not card.site and not card.colors_done:
        return None

    def drop(text: str) -> Optional[str]:
        if _wanted_at(text, card.name) != card.fields:
            raise Refused("edit-changed", f"the edit changed on {CARD_BRANCH} meanwhile: not touched")
        out = rewrite_edits(text, card.name, card.dropped, None, False, card.part_drop, _creature_one(card), card.site,
                            card.colors_done)
        gone = _gone_fields(card)
        for n, png in sorted(card.pictures.items()):    # the other pictures' entries: their derived name/ability
            if n != 1 and gone:
                site = CardEdits.parse(out or text).site(CardAuthors.key(card_name(png)))
                mine = [f for f in gone if f not in site]    # a website-only one stays
                out = (rewrite_edits(out or text, card_name(png), mine) or out) if mine else out
        return out
    return _rename_share(card, Share(card, card.files, card.expect, drop))


def shared_creatures(before: Optional[list], after: Optional[list], jobs: dict, listed=()) -> dict:
    """Creature n (1-based, 2...) -> {stat: value} for the other creatures a stat bake changed as well (a bar they share
    with creature 1: psd_edit._creatures_after's rule, read off the re-parse), but where the entry's creatures list
    (listed) sets the stat apart from what the card printed: the editor's, website only, it stays."""
    if not before or not after or len(before) != len(after):
        return {}
    out: dict = {}
    for stat in jobs:
        if stat in psd_edit.STAT_FIELDS:
            for n in range(1, len(after)):
                mine = listed[n] if n < len(listed) and isinstance(listed[n], dict) else {}
                if after[n].get(stat) != before[n].get(stat) and mine.get(stat) in (None, before[n].get(stat)):
                    out.setdefault(n + 1, {})[stat] = after[n].get(stat)
    return out


def _creature_one(card: Card) -> list:
    """The stats the card prints after the run (baked or already printed) per creature, for its creatures list: creature
    1's, then any other a shared bar changed ([{stat: value}, ...]; [] for a card without one)."""
    if not card.creatures:
        return []
    one = {f: card.fields[f] for f in card.dropped if f in psd_edit.STAT_FIELDS and f in card.fields}
    count = max([1] + list(card.shared))
    return [one] + [card.shared.get(n, {}) for n in range(2, count + 1)]


def _lasting(card: Card) -> bool:
    """A refusal that is a verdict (records() writes it), not a try-again one or a runner error."""
    return card.refusal is not None and card.refusal.code not in TRANSIENT and not card.transient


def refusal_verdict(card: Card) -> dict:
    """A refused card's verdict on the PSD it was tried on, for its fields but the website-only ones (share_of moves
    them to `_site`: select() then wants the rest, so final() holds)."""
    return {"state": "refused", "for": psd_fields(card.fields, card.site), "psd": card.psd_sha[:8], "rules": RULES,
            **({"fonts": card.fonts} if card.fonts else {}),
            **({"pngs": card.pngs} if card.pngs else {}),
            **({FIT: card.ability_fit} if card.ability_fit < 1 else {}),
            **({TITLE_FIT: card.title_fit, TITLE_WAS: card.title_was} if card.title_fit < 1 else {}),
            **({TITLE_FITS: card.title_fits} if card.title_fits else {}),
            **({ABILITY_FITS: card.ability_fits} if card.ability_fits else {}),
            **({ABILITY_MOVED: card.ability_moved} if card.ability_moved else {}),
            "reason": f"{card.refusal.code}: {card.refusal.why}", "at": _now()}


def records(report: Report, edits: CardEdits, verdicts: Optional[dict]) -> tuple:
    """
    The run's verdicts and bake events for the data branch (CARD_SYNC_VERDICTS.md), written to the work dir:
    verdicts.json {"schema": 1, "cards": {key: verdict}, "landed": {key: verdict or None}} and bake-events.json
    {"events": [...], "landed": [...]}. "cards"/"events": refusals, true without a main commit (a verdict unchanged since
    the data's is left out, so a re-check tells nothing again). "landed": the cards in the run's commit, true only once
    it lands on main: the verdict the entry would have held (None removes the data's), a `baked` event per printed card.
    Try-again refusals and runner errors write nothing.

    Returns:
        (verdicts doc, events doc)
    """
    cards, landed, events, baked = {}, {}, [], []
    for card in report.cards:
        before = verdict_of(verdicts, card.key)
        if card.refusal is not None:
            if not _lasting(card):
                continue
            card.verdict = refusal_verdict(card)
            if not _same_verdict(before, card.verdict):
                cards[card.key] = card.verdict
                events.append({"kind": "bake-refused", "card": card.name, "reason": card.verdict["reason"]})
            continue
        if not card.included:
            continue
        entry = rewrite_entry(edits.cards.get(card.key, {}), card.dropped, card.verdict, _kept(card), card.part_drop,
                              _creature_one(card), card.site, card.colors_done)
        now = (entry or {}).get("_psd")
        if card.renamed:                        # the verdict goes with the card to its new name
            if before is not None:
                landed[card.key] = None
            landed[CardAuthors.key(card.renamed)] = now
        elif not (before is None and now is None) and not _same_verdict(before, now):
            landed[card.key] = now
        if card.jobs or card.renamed:
            pngs = sorted(p for p, data in card.files.items() if data is not None and p.lower().endswith(".png"))
            fields = [f for f in card.jobs if f != "parts"] or (["parts"] if card.jobs else ["name"])
            baked.append({"kind": "baked", "card": card.renamed or card.name, "fields": fields,
                          "reason": _describe(card) + _misses(card) + _fx_notes(card), "pngs": pngs})
    doc = {"schema": 1, "cards": cards, "landed": landed}
    told = {"events": events, "landed": baked}
    found = [card.records for card in report.cards if card.records and card.included]
    for name, data in ((VERDICTS_OUT, doc), (EVENTS_OUT, told), (RECORDS_OUT, found)):
        with open(join(report.work, name), "w", encoding="utf-8") as fh:
            fh.write(dumps(data, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    return doc, told


def land_cards(report: Report, dry_run: bool, local: Snapshot) -> None:
    """
    Land the run's cards in one commit (land, in --local's clone) and record the outcome on them. A card left out gets
    its try-again refusal; when the commit itself fails, the baked and redundant cards get that failure and the run is
    failed (main exits 1). A refused card is in it only for its website-only fields (share_of) and keeps its refusal
    either way (records()). Fenced like a card's steps: the report always comes out.
    """
    shares = [s for s in (share_of(c) for c in report.cards) if s]
    if not shares:
        return
    try:
        report.commit = land(shares, lambda included: _message([s.card for s in included]), dry_run, local,
                             join(report.work, basename(EDITS_PATH)))
    except Exception as error:                  # noqa: BLE001
        if isinstance(error, Refused):
            failure = error.refusal
        else:
            failure = Refusal("error", str(error) if isinstance(error, Transient) else f"{type(error).__name__}: {error}")
            if not isinstance(error, (Transient, RequestException)):
                report.traceback = format_exc()
        report.note, report.commit_failed = f"Nothing committed: {failure.code}: {failure.why}", True
        for s in shares:
            if s.card.refusal is None:          # a refused card's verdict needs no commit: it stays
                s.card.refusal, s.card.transient = failure, True
            else:
                s.card.note = f"website only not moved: {failure.code}"
        return
    if report.commit:
        try:
            bare = git(local.local, "rev-parse", "--is-bare-repository", env={**environ, **NO_LAZY}).decode().strip() == "true"
            report.checkout = "" if bare else checkout_head(local.local, {**environ, **NO_LAZY})
        except (CalledProcessError, TimeoutExpired, OSError):
            report.checkout = "?"
    included = [s for s in shares if s.included]
    if included:
        report.subject = _message([s.card for s in included]).split("\n", 1)[0]
    for s in shares:
        if s.out is not None and s.card.refusal is not None:
            s.card.note = f"website only not moved: {s.out.code}: {s.out.why}"
        elif s.out is not None:
            s.card.refusal, s.card.transient = s.out, True
        elif s.included:
            s.card.included, s.card.commit = True, report.commit


# ========================
# Report
# ========================
def _card_line(card: Card, dry_run: bool) -> str:
    where = f" `{card.rel}`" if card.rel else ""
    fields = _describe(card) if card.jobs else ", ".join(f"{f} {card.fields[f]!r}" for f in card.fields)
    line = f"**{card.name}**{where}: {fields}"
    if card.refusal:
        line += f": {card.refusal.code}: {card.refusal.why}"
    if card.baked:
        parity = "; ".join("%s %.2f%% bad, mean %.2f" % (f, m["bad_pct"], m["mean"]) for f, m in card.baked.parity.items())
        line += f"; parity {parity}{_misses(card)}; {card.baked.flag_bytes} flag bytes, {card.baked.changed_pixels} pixels"
        line += _fx_notes(card)
        icons = psd_edit.real_notes([f"{f}: {how}" for f, how in getattr(card.baked, "icons", {}).items() if how])
        if icons:
            line += f"; {'; '.join(icons)}"
    elif card.partial:
        line += _misses(card)
    if card.redundant:
        line += f"; already on the card: {', '.join(card.redundant)}"
    if card.site:
        line += f"; website only: {'; '.join(card.site.values())}"
    if card.commit:
        line += f"; committed `{card.commit[:8]}`"
    elif (not card.refusal or card.included) and (card.dropped or card.colors_done or card.baked or card.site):
        line += "; not committed (dry run)" if dry_run else "; nothing to commit"
    if card.note:
        line += f"; {card.note}"
    return line + f" ({card.seconds:.1f} s)"


def render(report: Report) -> str:
    """The markdown report (tts_save._render style)."""
    lines = ["# Card edits", "",
             f"- Repo: `{report.repository}` {CARD_BRANCH} `{report.head[:8]}`" + (" (dry run)" if report.dry_run else ""),
             f"- Local: `{report.local}`: the commit is made there, nothing pushed"]
    lines += report.lines
    if report.note:
        lines += ["", f"**{report.note}**"]
    baked = [c for c in report.cards if c.baked and not c.refusal]
    redundant = [c for c in report.cards if c.redundant and not c.jobs and not c.refusal]
    refused = [c for c in report.cards if c.refusal and c.refusal.code not in ("error", "capped")]
    errors = [c for c in report.cards if c.refusal and c.refusal.code == "error"]
    capped = [c for c in report.cards if c.refusal and c.refusal.code == "capped"]
    if report.cards and not baked:
        lines += ["", "**Nothing baked.**"]

    def section(title, cards):
        if cards:
            lines.extend(["", f"## {title} ({len(cards)})"] + [f"- {_card_line(c, report.dry_run)}" for c in cards])
    section("Baked", baked)
    section("Redundant (dropped from the file)", redundant)
    section("Refused", refused)
    section("Errors", errors)
    section("Next run (capped)", capped)
    for card in errors:
        if card.traceback:
            lines += ["", f"<details><summary>{card.name}</summary>", "", "```", card.traceback.rstrip(), "```", "</details>"]
    if report.commit:
        lines += ["", f"One local commit: `{report.commit}` {report.subject} (not pushed)."]
        if report.checkout == report.commit:
            lines.append("The checkout is on it.")
        elif report.checkout == "?":
            lines.append("**The checkout's HEAD couldn't be read.**")
        elif report.checkout:
            lines.append(f"**The checkout is not on it:** HEAD is `{report.checkout[:8]}` (not --head), so check out "
                         f"`{report.commit[:8]}` before reading its tree.")
        else:
            lines.append("No checkout moved (a bare clone or an unborn HEAD).")
    elif report.subject and report.dry_run:
        lines += ["", f"Would commit: {report.subject}."]
    if report.traceback:
        lines += ["", "<details><summary>commit</summary>", "", "```", report.traceback.rstrip(), "```", "</details>"]
    lines += ["", f"Took {report.seconds:.0f} s."]
    return "\n".join(lines) + "\n"


# ========================
# Public API Functions
# ========================
def failure(report: Report) -> str:
    """Why the run needs a person (main exits 1; card-sync.yml tells Discord): the commit failed, or a card errored."""
    if report.error or report.commit_failed:
        return report.error or report.note
    errors = [c.name for c in report.cards if c.refusal and c.refusal.code == "error"]
    return f"{plural(len(errors), 'card')} with an error: {', '.join(errors)}" if errors else ""


def run(repository: str = CARD_REPO, head: str = "", dry_run: bool = False, card: Optional[str] = None,
        pending_only: bool = False, *, local: str, verdicts: str = "") -> tuple:
    """
    Bake the PSD-kind edits at head and land everything in one commit B in the local clone (run_report).

    Returns:
        (markdown report, commit shas: one at most); raises on a failure outside a card's steps and the commit
    """
    report = run_report(repository, head, dry_run, card, pending_only, local=local, verdicts=verdicts)
    return report.text, [report.commit] if report.commit else []


def run_report(repository: str = CARD_REPO, head: str = "", dry_run: bool = False, card: Optional[str] = None,
               pending_only: bool = False, *, local: str, verdicts: str = "") -> Report:
    """
    run() as a Report: at most MAX_BAKES cards baked and none started after BUDGET; the rest are refused `capped`
    (try-again: pending next run).

    Args:
        repository: owner/name of the card repo
        head: The commit whose tree and edits file are the snapshot ("" = the clone's HEAD)
        dry_run: Write the artifacts, commit nothing
        card: Restrict the run to one card (matched like the authors file)
        pending_only: Skip the cards with a final verdict (the schedule: pending()'s cards only, so refused cards
            cost no time from BUDGET); a dispatch re-checks them
        local: A clone of the card repo (blobless is enough): the tree and blobs from it, head "" = its HEAD, and the
            commit B made there on head, not pushed (a checkout at head moves to it)
        verdicts: The data's db/verdicts.json ("" or missing: none yet)

    Returns:
        The Report, its text rendered and written to the work dir's report.md; the verdicts and bake events beside it
        (records())
    """
    started = perf_counter()
    token_from_env()                            # the Action has no config.py: github_api's fetches take the token from the environment
    work = _work_dir()
    for name in (VERDICTS_OUT, EVENTS_OUT, RECORDS_OUT):    # a reused work dir: no earlier run's records
        if exists(join(work, name)):
            remove(join(work, name))
    local = abspath(expanduser(local))
    try:
        snapshot = local_snapshot(repository, local, head)
    except Transient as error:
        snapshot = None                         # card-sync goes on from main's head: no B
        report = Report(repository, head, dry_run, work, local=local)
        report.error = report.note = f"Nothing baked: {error}"
    if snapshot is not None:
        head = snapshot.head
        report = Report(repository, head, dry_run, work, local=local)
    report.lines.append(f"- Work dir: `{work}`")
    if snapshot is None:
        pass
    elif snapshot.edits_path is None:
        report.note = f"No {EDITS_PATH} at `{head[:8]}`."
    else:
        text = snapshot.fetch(snapshot.sha(snapshot.edits_path)).decode("utf-8")
        try:
            edits = CardEdits.parse(text)
        except ValueError as error:
            edits = None
            report.note = f"{snapshot.edits_path} isn't JSON: {error}"
        if edits is not None:
            snapshot.dup_pictures(edits.cards)  # its duplicates from this read (bake_card's pictures)
            known = load_verdicts(verdicts)
            cards = select(edits, snapshot, card)
            for one in cards:
                remember(one, verdict_of(known, one.key))
            named = len(cards)
            if pending_only:
                cards = [c for c in cards if not final(snapshot, c, known)]
            report.lines.append(f"- Edits: `{snapshot.edits_path}` `{snapshot.sha(snapshot.edits_path)[:8]}`: "
                                f"{plural(len(edits.cards), 'card')}, {named} with PSD fields"
                                + (f" (--card {card})" if card else "")
                                + (f", {named - len(cards)} refused before (not re-checked)" if named > len(cards) else ""))
            if card and not cards:
                report.note = f"No entry with a PSD field for {card!r}."
            if cards:
                fonts = _fonts_dir(snapshot)
                report.lines.append(f"- Runner: psd-tools {PSD_TOOLS_VERSION}; fonts `{fonts}`"
                                    + ("" if isdir(fonts) else " (missing)"))
                parser = vocabulary(snapshot)
                chart = status_chart(snapshot, work)
                workers = pool_size(len(cards))
                settled = bake_pool(cards, snapshot, fonts, work, started, workers) if workers > 1 else set()
                claimed: set = set()            # the card keys earlier cards rename to: one name, one card
                for one in cards:
                    if one.key not in settled:
                        one.refusal = cap_refusal(cards, started)
                        if one.refusal:
                            continue
                        bake_card(snapshot, one, parser, fonts, chart, work, frozenset(claimed))
                    if one.renames and one.refusal is None:
                        claimed.update(CardAuthors.key(card_name(new)) for new in one.renames.values())
                waiting = sum(1 for c in cards if c.refusal and c.refusal.code == "capped")
                if waiting:
                    report.lines.append(f"- Capped: {plural(waiting, 'card')} wait for the next run")
                report.cards = cards
                land_cards(report, dry_run, snapshot)
                records(report, edits, known)
    report.seconds = perf_counter() - started
    report.text = render(report)
    with open(join(work, "report.md"), "w", encoding="utf-8") as fh:
        fh.write(report.text)
    return report


def _pending(repository: str, head: str, local: str, verdicts: str = "") -> tuple:
    """(snapshot, pending's Cards) at head."""
    token_from_env()
    snapshot = local_snapshot(repository, local, head)
    if snapshot.edits_path is None:
        return snapshot, []
    edits = CardEdits.parse(snapshot.fetch(snapshot.sha(snapshot.edits_path)).decode("utf-8"))
    known = load_verdicts(verdicts)
    return snapshot, [card for card in select(edits, snapshot) if not final(snapshot, card, known)]


def pending(repository: str, head: str, local: str, verdicts: str = "") -> list:
    """
    The schedule's change gate: the cards a live run has work for at head, i.e. a PSD-kind edit
    without a final verdict (final(); build_site.apply_edits shows a refusal by the same rule); a baked field leaves the
    file. So new, changed and redundant edits, try-again refusals (head-moved, edit-changed, capped, runner errors), refused cards whose PSD changed since, `font` refusals whose MDW/Fonts changed and `duplicate` or no-PNG
    refusals whose PNGs changed are pending, and after a complete live run nothing is.

    Args:
        local: A clone of the card repo to read the tree from (local_snapshot; head "" = its HEAD)
        verdicts: The data's db/verdicts.json (load_verdicts)

    Returns:
        Card names in the file's order ([] when nothing is pending or the file is missing); raises ValueError when the
        file isn't JSON (the gate step fails and Discord is told)
    """
    return [card.name for card in _pending(repository, head, local, verdicts)[1]]


def main(args: Optional[list] = None) -> int:
    """The command line: run() with the Action's flags, the report on stdout; exit 1 when failure() names a reason."""
    parser = ArgumentParser(prog="python -m commands.card_bake",
                            description="Bake the PSD-kind edits of site/Card Edits.json into the card PSDs and PNGs, "
                                        "in one commit (docs/EDIT_PIPELINE_DESIGN.md).")
    parser.add_argument("--repo", default=CARD_REPO, help=f"owner/name of the card repo (default {CARD_REPO})")
    parser.add_argument("--head", default="", help="commit to read the tree and edits file at (default: --local's HEAD)")
    parser.add_argument("--dry-run", action="store_true", help="write the artifacts, commit nothing")
    parser.add_argument("--card", default=None, help="only this card (matched like the authors file)")
    parser.add_argument("--pending", action="store_true", help="skip cards whose refused verdict still holds (the schedule)")
    parser.add_argument("--local", required=True, metavar="CLONE",
                        help="read the tree and blobs from this clone of the card repo (--head default: its HEAD) and make "
                             "the commit there, pushing nothing; a checkout at --head moves to it (the card sync)")
    parser.add_argument("--verdicts", default="", metavar="FILE",
                        help="the data branch's db/verdicts.json (the verdicts --pending keeps to); the run's own go to the "
                             "work dir's verdicts.json and bake-events.json")
    options = parser.parse_args(args)
    report = run_report(options.repo, options.head, options.dry_run, options.card, options.pending, local=options.local,
                        verdicts=options.verdicts)
    print(report.text, end="")
    why = failure(report)
    if why:
        print(f"card_bake: {why}", file=stderr)
    return 1 if why else 0


if __name__ == "__main__":
    raise SystemExit(main())


# ========================
# Module Exports
# ========================
__all__ = [
    'Card',
    'ORDER',
    'Report',
    'Share',
    'Snapshot',
    'Transient',
    'bake_card',
    'bake_pool',
    'dump_edits',
    'editors',
    'failure',
    'fetch_verified',
    'final',
    'follow_renames',
    'land',
    'land_cards',
    'load_verdicts',
    'local_snapshot',
    'main',
    'pending',
    'pool_size',
    'psd_fields',
    'records',
    'refusal_verdict',
    'rename_trailers',
    'render',
    'rewrite_edits',
    'rewrite_entry',
    'run',
    'run_report',
    'select',
    'share_of',
    'verdict_of',
    'vocabulary',
]
