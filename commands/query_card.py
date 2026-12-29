from collections import Counter
from copy import copy
from dataclasses import dataclass
from datetime import date, datetime, time as dt_time, timedelta
from difflib import get_close_matches, SequenceMatcher
from discord import AllowedMentions, Embed, File, Interaction
from discord.utils import escape_markdown
from hashlib import sha256
from io import BytesIO
from itertools import groupby
from json import dumps, loads
from operator import eq, ge, gt, le, lt
from os.path import basename, dirname, splitext
from threading import Lock
from requests import get
from requests.exceptions import RequestException
from typing import Optional
from unicodedata import category, normalize
from numpy import array, flatnonzero, int32, maximum, minimum, where, zeros
from pandas import DataFrame, Index, Series, concat, to_numeric
from re import Pattern, compile, escape, IGNORECASE, MULTILINE, search, split
from urllib.parse import quote

from global_config import CARD_REPO, CARD_TREE_JSON, EDITS_PATH, SITE_URL, TIMEZONE
from commands.card_edits import NO_CARD_FOLDERS, CardAuthors, art_list
from commands.card_db import write_text
from commands.card_history import start as version_start
from commands.card_models import item_types, picture_only, site_cards, stats_db, straight
from commands.github_api import blob_text, fetch_tree
from commands.repo_history import blob_at, commit_before, pinned_ref, raw_url, raw_url_at, renamed_from
from commands.rulebook import label as chapter_label
from commands.type_emojis import TOKEN_PATTERN, render_type_tokens
from commands.utils import BREAK_LEN, queue_file as _queue_file, queue_message as _queue_message

# ========================
# Configuration
# ========================
DEFAULT_MATCH_RATIO = 0.6
AS_OF_PATTERN = compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})$")   # /query as_of: YYYY-MM-DD
DATE_PATTERN = compile(r"^(created)\s*(<=|>=|==|<|>)\s*(\d{4}(?:-\d{2}){0,2})$")   # created>=2025, created == 2023-10
FIELD_PATTERN = compile(r"^(\w+)\s*(<=|>=|==|!=|<|>|~|=)\s*(.*)$")   # a condition: field, operator, value
NOT_TERM = compile(r"(?:^|[&|])\s*!")                    # a term starting with ! (search.js NOT_TERM)
NUMBER_FIELDS = ("hp", "def", "atk", "spd", "stars", "total")
STAT_TERMS = ("hp", "def", "atk", "spd", "total")         # per creature on a card with several
URL_PATTERN = compile(r"https?://[^\s<>\[\]\"'`]+")    # art.js URL_RE
TEXT_FIELDS = ("type", "subtype", "series", "subseries", "author", "types", "name", "alias", "ability", "path", "created")
FIELD_HINTS = {"attack": "atk", "defense": "def", "health": "hp", "speed": "spd", "star": "stars", "aliases": "alias"}
VALUE_HINTS = {"type": "creature", "subtype": "attack", "series": "kirby", "subseries": "door", "types": "fire",
               "name": "knight", "alias": "clot", "ability": "heal", "path": "items", "created": "2025"}   # 'series~' alone
NO_TERM = "Give text or a condition to search for: fire | ice, hp>5 & type==creature."   # '|' or '&' alone
# type==: the website's Kind labels too, dots and a closing s aside (search.js KIND_NAMES); creatures stays as stored
KIND_NAMES = {"field card": ("field",), "minion": ("minion",), "item": ("item",), "auxiliary item": ("aux item",),
              "auxiliary creature": ("creatures",), "nme item": ("nme",), "nme": ("nme",), "buff": ("buff",),
              "debuff": ("debuff",), "status": ("buff", "debuff"), "status effect": ("buff", "debuff")}
SYNONYMS = {"damage": "dmg", "dmg": "damage", "defense": "def", "def": "defense", "speed": "spd", "spd": "speed",
            "health": "hp", "hp": "health", "star points": "sp", "sp": "star points", "primary field": "pf",
            "pf": "primary field", "secondary field": "sf", "sf": "secondary field", "counter damage": "cdmg",
            "cdmg": "counter damage"}                    # either finds both (rulebook)
TIMINGS = {"on your turn": "oyt", "at any time": "aat", "beginning of turn": "bot", "end of turn": "endt",
           "beginning of global turn": "bogt", "end of global turn": "endgt", "on first summon": "ofs", "on summon": "os",
           "on death": "od", "while on field": "wof", "perpetual": "(p)"}   # a timing's words also find its tag
SHORT = {"sp": "star points", "sf": "secondary field",   # typed alone: a word (os, not 'cost')
         **{tag: words for words, tag in TIMINGS.items() if tag != "(p)"}}
AFTER_NUMBER = {"attack": "atk", "atk": "attack"}       # only after a number (+1 attack: +1 ATK); attack alone stays a word
SYNONYM_WORDS = compile(r"\b(" + "|".join(sorted([*SYNONYMS, *TIMINGS], key=len, reverse=True))   # longest first
                        + "".join(r"|(?<=[\d%] )" + word for word in AFTER_NUMBER) + r")\b")
BULLET = compile(r"^[-•*]\s+")                           # a rulebook line's own bullet: the reply adds one
EMOJI = compile(r"(<a?:\w+:\d+>)")                     # Discord emoji markup: never bolded inside
MAX_CONTENT = 2000                                       # Discord's message length limit
URL_MAX = 512                                            # Discord's longest link-button url (else no message)
SNIPPET = 200                                            # /query_rulebook: a longer line is cut around the match
OPENING = 400                                            # /query_rulebook: a section titled the text, its first characters
BAN_LIST = "Constructed ban list"                        # the website's (cards.json banlist): a rulebook section
BAN_NAMES = frozenset(("constructedbanlist", "banlist"))  # its own names (squash): /query, /query_rulebook answer with it
KIND_WORDS = {"creature": "a creature", "creatures": "an auxiliary creature", "minion": "a minion", "item": "an item",
              "aux item": "an auxiliary item", "nme": "an N.M.E. item", "field": "a field card",
              "buff": "a buff card", "debuff": "a debuff card"}   # a kind in a sentence (app.js KIND_LABEL)
TERM_CAPS = compile(r"[^a-z]*[A-Z][^a-z]*")              # a term in capitals (CDMG): no s after it (terms.js CAPS)
BOOK_QUOTES = str.maketrans("\u201c\u201d", '""')          # /query_rulebook: curly " as straight (app.js bookFold)
TIMING_TAG = compile(r"\(?(?:(-?\d+)/)?(\d+)(cd|gcd|u|pg|pt|pgt)\)?", IGNORECASE)   # (2PG), -1/3cd (TTS xTag, app.js)
DURATION = compile(r"(\d+)t(\d*)", IGNORECASE)          # a status duration as cards print it: 2T, 2T1 (TTS duration)
STATUS_RULE = "[X]T[Y]"                                  # Status Effects' SYNTAX line: how a duration reads
ABBREVIATION = compile(r"(?:^|(?<=\. ))\(?([A-Z]+(?:/[A-Z]+)*)\)?\s*=\s*([^.\n]+)", MULTILINE)   # "SP = Star Points." (app.js)
LIST_NUMBER = compile(r"(?:\d+\./)*(\d+|[a-z])[.)]\s", IGNORECASE)   # a line's own number in its list (2. 1) A. 2./3.)
SMALL_WORDS = frozenset(("a an the of to in on is are be do does can how what when who which many much i my it its you "
                         "your and or with for if there").split())   # /query_rulebook's words apart: left out (app.js)
PUNCT = "[.'\u2019]"                                      # what a word typed without them also finds (loose)
ABBR_END = r"(?:(?<=\.[a-z])\.)?"                          # after the last letter: only an abbreviation's '.' (N.M.E.)
WORD_END = r"(?:['\u2019]|(?<=\.[a-z])\.)?"                 # before the next word: a ' or ABBR_END, never a sentence's end
JOIN = "[.'\u2019-]"                                     # PUNCT with loose's hyphen: a '-' too
HYPHEN = r"(?<![.'\u2019])-"                              # or a lone '-' as two words' gap, just after a letter
AS_OF_EDITS_NOTE = ("Database edits (website, Discord) are versions of their own only since late October "
                    "2026: an older version shows those it had when it was replaced.")
REGISTRY = ("git_files", "card_keys", "blobs", "ambiguous_names", "_spaced", "_edits", "_edit_names", "_edits_text",
            "_renamed", "choices", "_live", "site_ids", "_site_etag", "banlist", "banned",
            "morgue", "lost", "thumb_tag", "tops", "terms")   # populate_files builds aside, swaps in
NOT_CARDS = ("MDW/", "Types/")                           # icons, old pages, linked files: found by exact name only
UNFINISHED = "MDW/Unfinished/"                           # cards not finished: not in play
TREE_VERSION = 1                                         # CARD_TREE_JSON's layout
WEB_NORM = compile(r"[\s_\-.'\u2019]+")                    # what the website's norm() drops (site/assets/text.js)
NAME_NORM = compile(r"[\s_\-.'\u2019!?,:\u2122\u00ae\u00a9]+")  # autocomplete: WEB_NORM and ! ? , : TM (R) (C)
NO_MENTIONS = AllowedMentions.none()                     # replies quote the typed text: never ping
SERIES_THE = compile(r"^\s*the\s+", IGNORECASE)         # a series typed without its leading The (search.js squashed)
SERIES_NUMBER = compile(r"\s+(?:[ivx]+|\d+)$", IGNORECASE)   # or its closing number: Dark Souls III, Pikmin 2
SERIES_PARTS = compile(r"[:/]+")                         # or one part: Undertale/Deltarune, YIIK: A Postmodern RPG
SERIES_STOP = frozenset(("the", "of", "and", "at", "a", "an", "in", "to", "vs", "series"))   # search.js STOP
DIGITS = compile(r"[0-9]+\Z")                          # a number word: series_words keeps it
ICON = compile(r"\[([0-9a-z_ ]+)(?::(?:no|tint|sticker|glow|darkglow))?\]", IGNORECASE)   # [fire], [fire:no] (text.js)
ICON_SPELLED = {"darkmatter": "dark matter", "buffstack": "buff stack", "debuffstack": "debuff stack",
                "debuffupgrade": "debuff upgrade"}   # joined type names as words (search.js ICON_SPELLED)
ICON_TOKEN = compile(r"\[[^\[\]\n]{1,52}\]")               # any [token]: no debuff's name in it (textcolor.js TOKEN)
CANT_AFFECT = compile(r"can['\u2019]?t affect\s+((?:\[[\w ]+\][\s,]*(?:(?:and|or)\s+)?)+)")   # a debuff's types (immune.js)
IMMUNE_TO = compile(r"\bimmun(?:e|ity) to\b([^.\n]*)")   # to the sentence's end
DEBUFF_STARS = compile(r"(\d+)[\s-]*stars?( and below| or (?:below|lower))?\s+debuffs\b|\b(?:all|any)\s+debuffs\b")
SPELL_WORD = compile(r"[a-z]+")                          # respell's words: a-z runs of 4+ letters
SPELL_FIELD = compile(r"\s*[<>=~]")                      # after a condition's field name


def typed(text: str, quotes: bool = False) -> str:
    """text with straight apostrophes, as the data's (straight): phones type curly ones; quotes: straight double quotes
    too (/query_ability's syntax; the rulebook prints curly ones)."""
    text = straight(text).replace("\u2018", "'")
    return text.replace("\u201c", '"').replace("\u201d", '"') if quotes else text


def loose(text: str, char=escape, gap: Optional[str] = None, hyphen: bool = False) -> str:
    """text as a regex (search.js loose): a word typed without ' \u2019 or . also finds one printed between its letters
    (cant: can't), a ' or an abbreviation's . at its end (nme shop: N.M.E. shop; never 'other. Creature'); digits never
    (05 is not 0.5); a word typed with one is exact. char: a character's regex; gap: a space run's (else itself);
    hyphen: - too, and a lone - between two words' letters (multihit, multi hit: multi-hit)."""
    punct, words, out = JOIN if hyphen else PUNCT, split(r"(\s+)", text), []
    for at, word in enumerate(words):
        if at % 2:
            space = gap or escape(word)
            joined = hyphen and words[at - 1][-1:].isalpha() and words[at + 1][:1].isalpha()
            out.append(f"(?:{space}|{HYPHEN})" if joined else space)
            continue
        plain = not search(punct, word)
        for i, ch in enumerate(word):
            out.append(char(ch))
            if plain and ch.isalpha():
                after = word[i + 1:i + 2]
                out.append(punct + "?" if after.isalpha() else "" if after else
                           WORD_END if at + 1 < len(words) else ABBR_END)
    return "".join(out)


def squash(text: str) -> str:
    """text as letters and digits only, accents dropped (search.js squash): "Mom's Knife" -> momsknife."""
    return "".join(ch for ch in normalize("NFD", text).lower() if ch.isalnum())


def icon_words(text: str) -> str:
    """text with each icon token as its word ([machine] machine, [offensive_minion] offensive minion, [fire:no] fire);
    a joined type name both ways, a line each ([darkmatter] darkmatter, dark matter); "" when it has none (search.js
    iconWords)."""
    words, n = ICON.subn(lambda m: m[1].replace("_", " "), text or "")
    spelled = ICON.sub(lambda m: ICON_SPELLED.get(m[1].lower(), m[1].replace("_", " ")), text) if n else ""
    return words if spelled == words else f"{words}\n{spelled}"


def immunities(df: DataFrame, names: Series) -> tuple:
    """(the debuffs' names, the names each card of df stops), as WEB_NORM leaves them: a creature by its types, as the
    debuff cards print them ("can't affect [fire]"), any card by "immune to Poison" or "immune to 3 star and below
    debuffs" in its ability, for itself or what it equips (immune.js setImmunities). names: each card's shown name."""
    norm = lambda text: WEB_NORM.sub("", str(text).lower())
    kinds, types, stars = (df[c] if c in df else Series(None, index=df.index, dtype=object)
                           for c in ("type", "types", "stars"))
    debuff = kinds.eq("debuff")
    debuffs = names[debuff].map(norm)
    levels = dict(zip(debuffs, to_numeric(stars[debuff], errors="coerce")))
    by_type = {}
    for name, ability in zip(debuffs, df["ability"][debuff]):
        for run in CANT_AFFECT.findall(ability):
            for icon in ICON.findall(run):
                by_type.setdefault(norm(icon), set()).add(name)
    longest = sorted((str(name).lower().split() for name in names[debuff]), key=lambda words: -len(" ".join(words)))
    named = compile("(?<![a-z])(?:" + "|".join(r"\s+".join(map(escape, words)) for words in longest) + ")(?![a-z])")
    stops = []
    for kind, each, ability in zip(kinds, types, df["ability"]):
        got = set()
        if kind in ("creature", "minion", "creatures") and isinstance(each, (list, tuple)):
            got.update(*(by_type.get(norm(t), ()) for t in each))
        for said in IMMUNE_TO.findall(ability):
            got.update(map(norm, named.findall(ICON_TOKEN.sub("[]", said))))
            for star, below in DEBUFF_STARS.findall(said):
                got.update(name for name, level in levels.items()
                           if not star or level == int(star) or (below and level < int(star)))
        stops.append(got)
    return set(levels), stops


def kind_values(value: str) -> tuple:
    """The type values type==value finds: a Kind label's (field cards: field; status effect: buff, debuff), else value
    (search.js kindValues)."""
    label = " ".join(value.replace(".", "").split())
    return KIND_NAMES.get(label) or (label.endswith("s") and KIND_NAMES.get(label[:-1])) or (value,)


def series_names(series) -> frozenset:
    """What a plain term may be to find a series' cards, squashed (search.js squashed)."""
    if not isinstance(series, str):
        return frozenset()
    names = {squash(v) for part in (series, *SERIES_PARTS.split(series))
             for v in (part, SERIES_NUMBER.sub("", SERIES_THE.sub("", part)))}
    return frozenset(names - {""})


def series_words(text) -> tuple:
    """text's words as the series fallback compares them (search.js seriesWords): case and accents aside, apostrophes
    kept ('dont' is not Don't Starve), stopwords and words under 3 letters left out, numbers kept ("freddy's 2")."""
    if not isinstance(text, str):
        return ()
    text = "".join(ch if ch.isalnum() or ch == "'" else " " for ch in normalize("NFD", typed(text)).lower()
                   if not category(ch).startswith("M"))
    return tuple(w for w in (w.strip("'") for w in text.split())
                 if (len(w) > 2 or DIGITS.match(w)) and w not in SERIES_STOP)


def _holds(words: tuple, run: tuple) -> bool:
    """Whether run is a run of words."""
    return any(words[i:i + len(run)] == run for i in range(len(words) - len(run) + 1))


def series_note(note: tuple) -> str:
    """A series, type or term fallback's note (search.js seriesNote): No card's text has “x”: the series A and B; the
    type nme (types==nme); the cards printing the term Life steal."""
    text, ser, sub, kinds, *printed = note
    both = lambda xs: xs[0] if len(xs) < 2 else ", ".join(xs[:-1]) + " and " + xs[-1]
    kinds = [f"{t} (types=={t})" for t in kinds]
    return f"No card's text has \u201c{text}\u201d: " + " and ".join(
        f"the {kind} {both(xs)}" for kind, xs in (("series", ser), ("subseries", sub),
                                                 ("types" if len(kinds) > 1 else "type", kinds),
                                                 ("cards printing", printed)) if xs)


def ban_list_text(banlist: dict) -> str:
    """The ban list as its file reads (build_site.py parse_banlist): notes, then "Group:" lines, each card "Name - reason"."""
    lines = list(banlist.get("notes") or [])
    for group in banlist.get("groups") or []:
        lines += ["", f"{group.get('title', '')}:"] + ban_lines(group)
    return "\n".join(lines).strip()


def ban_lines(group: dict) -> list:
    """A ban list group's cards as its file reads them: "Name - reason"."""
    return [e.get("name", "") + (f" - {e['reason']}" if e.get("reason") else "") for e in group.get("entries") or []]


def ban_list_part(banlist: dict, text: str) -> Optional[list]:
    """The ban list's [(group title or "", [lines])] for text that is one of its names (BAN_NAMES: its notes, then every
    group) or a group's heading (that group), letters and digits compared (squash); else None."""
    key, groups = squash(text), banlist.get("groups") or []
    if not key or not groups:
        return None
    if key in BAN_NAMES:
        notes = list(banlist.get("notes") or [])
        return [("", notes)] * bool(notes) + [(g.get("title", ""), ban_lines(g)) for g in groups]
    return next(([(g.get("title", ""), ban_lines(g))] for g in groups if squash(g.get("title", "")) == key), None)


def _term_key(text: str) -> str:
    """text as the terms index compares it: any case, spaces and hyphens alike (terms.js termKey)."""
    return " ".join(split(r"[\s-]+", typed(text).lower())).strip()


def term_words(terms: dict) -> dict:
    """cards.json's terms by what is typed for them, {_term_key: (name, term)}: a term's name and other spellings, an s
    after one not in capitals too, the first term's when two share it; none for a term without words (terms.js termNamed)."""
    found = {}
    for name, term in terms.items():
        for word in (name, *term.get("also", ())) if term.get("x") else ():
            more = search(r"[a-rt-z]$", word, IGNORECASE) and not TERM_CAPS.fullmatch(word)
            for form in (word, word + "s") if more else (word,):
                found.setdefault(_term_key(form), (name, term))
    found.pop("", None)
    return found


def _pairs(text: str) -> set:
    """search.js suggest()'s letter pairs: the text lowercased, a space at each end."""
    text = f" {text.lower()} "
    return {text[i:i + 2] for i in range(len(text) - 1)}


BAN_CHOICE = (BAN_LIST.lower(), f"{BAN_LIST} (rulebook)", BAN_LIST, NAME_NORM.sub("", BAN_LIST.lower()),
              frozenset(_pairs(BAN_LIST)), "#banlist", True)      # autocomplete's row for it (/query only, as a chapter)


def spell_counts(texts, each: bool = True) -> Counter:
    """Each 4+ letter word of texts: how many texts hold it (each), else how often it is printed (search.js)."""
    counts = Counter()
    for text in texts:
        words = [w for w in SPELL_WORD.findall(str(text).lower()) if len(w) > 3]
        counts.update(set(words) if each else words)
    return counts


def edits(a: str, b: str, cap: int) -> int:
    """a to b's Damerau distance (two letters swapped: one edit), cap + 1 once past cap (search.js)."""
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    before, row = None, list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cur[j] = min(row[j] + 1, cur[j - 1] + 1, row[j - 1] + (a[i - 1] != b[j - 1]))
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                cur[j] = min(cur[j], before[j - 2] + 1)
        if min(cur) > cap:
            return cap + 1
        before, row = row, cur
    return min(row[len(b)], cap + 1)


def respell(text: str, counts: Counter, held) -> Optional[str]:
    """text, lowercased, with each 4+ letter word that held(word) refuses swapped for the counted word one edit away (two
    at 7+ letters), the most counted first, then A-Z; a field's name (hp>, has:) stays. None if none is (search.js)."""
    text, out, at = text.lower(), [], 0
    for m in SPELL_WORD.finditer(text):
        word = m.group()
        if len(word) < 4 or text[m.start() - 1:m.start()] == ":" or SPELL_FIELD.match(text, m.end()) or held(word):
            continue
        cap = 1 if len(word) < 7 else 2
        best = min(((edits(word, w, cap), -n, w) for w, n in counts.items() if abs(len(w) - len(word)) <= cap),
                   default=(cap + 1,))
        if best[0] <= cap:
            out += [text[at:m.start()], best[2]]
            at = m.end()
    return "".join(out) + text[at:] if out else None


def _creature_stat(creature: dict, column: str) -> Optional[int]:
    """One creature's hp/def/atk/spd or total (search.js NUM): None when it has none."""
    got = [v for k, v in creature.items() if (k == column or column == "total") and isinstance(v, int) and v >= 0]
    return sum(got) if got else None


class QueryError(ValueError):
    """A /query_ability query that can't run; the message says why (an unknown field, a bad value)."""


class _NameIndex:
    """closest()'s view of one key list: stems, base names, and letter counts bounding every name's quick_ratio."""

    def __init__(self, keys: list):
        self.keys = list(keys)                              # a copy: the caller may change its list
        self.stems: dict = {}                               # name -> key: no folder (creatures/panda), a plain key first
        for k in keys:
            stem = k[:len(k) - 4] if k.endswith(".png") else k
            self.stems.setdefault(stem[stem.rfind("/") + 1:], k)
        self.names = list(self.stems)
        self.column = {c: i for i, c in enumerate(sorted({c for s in self.names for c in s}))}
        self.counts = zeros((len(self.names), len(self.column)), dtype=int32)
        for row, s in enumerate(self.names):
            for c, n in Counter(s).items():
                self.counts[row, self.column[c]] = n
        self.lengths = array([len(s) for s in self.names], dtype=int32)

    def closest(self, key: str, ratio: float) -> Optional[str]:
        """CardRepository.closest over these keys."""
        stem = key[:len(key) - 4] if key.endswith(".png") else key
        if len(stem) >= 3:
            whole = compile(f"(?:^|_){escape(stem)}(?![^\\W_])").search   # a whole word first: rogue, not Rogueport
            hits = [(not whole(s), not s.startswith(stem), len(s), s) for s in self.names
                    if s.startswith(stem) or "_" + stem in s]
            if hits:
                return self.stems[min(hits)[3]]
        wanted = zeros(len(self.column), dtype=int32)
        for c in stem:
            col = self.column.get(c)
            if col is not None:                             # a letter no name has matches nothing
                wanted[col] += 1
        total = self.lengths + len(stem)
        bound = where(total > 0, 2.0 * minimum(self.counts, wanted).sum(axis=1) / maximum(total, 1), 1.0)
        names = self.names                                  # quick_ratio: get_close_matches drops the rest anyway
        best = get_close_matches(stem, [names[i] for i in flatnonzero(bound >= ratio)], n=1, cutoff=ratio)
        if best and SequenceMatcher(None, stem, best[0]).ratio() > ratio:
            return self.stems[best[0]]
        return None


@dataclass
class CardRepository:
    """Manages card repository state and operations."""

    repository: str = CARD_REPO
    match_ratio: float = DEFAULT_MATCH_RATIO

    def __post_init__(self):
        self.git_files: dict[str, str] = {}
        self.card_keys: list[str] = []                   # git_files keys of card PNGs: what guesses pick from
        self.tops: frozenset = frozenset()               # the tree's top folders, lowercase (creatures, mdw, n.m.e)
        self.blobs: dict[str, str] = {}                  # png path -> blob sha, for commit-pinned links
        self.site_ids: dict[str, tuple[str, str]] = {}   # png file name -> (website card id, embed color)
        self.banlist: dict = {}                          # the website's Constructed ban list (cards.json)
        self.banned: dict[str, str] = {}                 # website card id -> ban reason (duplicate pictures too)
        self.terms: dict[str, tuple[str, dict]] = {}     # the terms index (cards.json terms): term_words
        self.morgue: dict[str, Optional[float]] = {}     # retired cards (cards.json morgue): png path -> retired stamp
        self.lost: dict[str, dict] = {}                  # the Morgue's cards with no PNG: NAME_NORM name -> entry
        self._live: frozenset = frozenset()              # autocomplete's names, NAME_NORM: they beat a lost one
        self.thumb_tag = ""                              # cards.json thumbs["360"]: the website's card pictures (grids)
        self._tree: Optional[dict] = None                # last tree, reused while GitHub says 304
        self._tree_etag = ""
        self._tree_lock = Lock()                         # held while _tree/_tree_etag change; type emojis wait on it
        self._edit_names: tuple = ("", {})               # (Card Edits.json blob sha, names)
        self._edits = None                               # that file, parsed (CardEdits)
        self._edits_text = ""                            # and its text, for CARD_TREE_JSON
        self._saved = ("", "", "")                       # (repository, ETag, Card Edits.json sha) CARD_TREE_JSON holds
        self._site_etag = ""
        self.ambiguous_names: dict[str, tuple[str, ...]] = {}
        self._spaced: dict[str, str] = {}                # underscore key -> the space-named file it stands for
        self._renamed: dict[str, tuple] = {}             # an old name's key -> (today's key, old name, today's name)
        self.choices: tuple = ()                         # autocomplete: (lowercase, shown, value), replaced whole
        self.cards_dff: DataFrame = DataFrame()
        self.pictures_dff: DataFrame = DataFrame()       # second pictures (duplicate_of): found by their own names
        self._was: dict = {}                             # card name -> the names renamed into it (website's was)
        self._before: dict = {}                          # card name -> Created "before" year (Pep Drink: 2020)
        self.rulebook_dff: DataFrame = DataFrame()
        self._lowered: tuple = (None, [])                # (cards_dff, [(label, length, matcher)]) for the fuzzy step
        self._fuzzy_lock = Lock()                        # the matchers are shared: one search at a time
        self._indexes: tuple = ()                        # closest()'s _NameIndex for the last two key lists
        self._hay: tuple = (None, "", None, [], [], None, [], None, None, None)   # (cards_dff, Card Edits.json sha, haystack,
        # squashed names, series and subseries names; pictures' names haystack, their squashed names, pictures_dff;
        # the haystack with abilities as printed only; with names only)
        self._types: tuple = (None, {})                  # (cards_dff, its types by squashed name) for _type_names
        self._immune: tuple = (None, set(), [])          # (cards_dff, *immunities) for _immune_to
        self._spell: tuple = (None, Counter(), None, Counter())   # (haystack, its words; rulebook_dff, its words)

    def populate_files(self) -> int:
        """
        Fetch and populate file listings from GitHub repository.

        Returns:
            HTTP status code (200 for success)
        """
        repo = self.repository
        with self._tree_lock:                                   # _tree and _tree_etag change together
            tree, etag, status, why = self._fetch_tree(repo)
            if tree is None:                                    # keep the last good tree (B7)
                print(f"Card list: GitHub tree fetch for {repo} failed ({why}); "
                      f"keeping the last good list ({len(self.git_files)} entries)")
                return status
            self._tree, self._tree_etag = tree, etag or ""     # an ETag must match _tree
        self._build(tree)
        self._save_tree()
        return status

    def _build(self, tree: dict, site: bool = True) -> None:
        """The registry from tree, built aside and swapped in whole (site: the website's card ids too)."""
        new = copy(self)                                        # built aside: lookups never see a half-built list
        new.git_files, new.blobs, new.ambiguous_names, new._spaced = {}, {}, {}, {}

        # Process PNG files from repository
        for item in tree.get("tree", []):
            path: str = item.get("path", "")
            if not path.endswith(".png") or (not path.startswith(NOT_CARDS)
                                             and any(f in NO_CARD_FOLDERS for f in path.split("/"))):
                continue                                        # site/, TTS/: the website's own pictures, no card

            new.blobs[path] = item.get("sha", "")
            new._add_file_to_registry(path)

        # Add Card Edits.json's names and aliases to the registry
        new._populate_edit_names()
        new._populate_titles()
        new.card_keys = [k for k, p in new.git_files.items() if not p.startswith(NOT_CARDS)]
        new.tops = frozenset(p.split("/", 1)[0].lower().replace(" ", "_") for p in new.git_files.values())
        new._populate_renames()
        if site:
            new._populate_site_ids()
        for name in REGISTRY:                                   # swapped in whole
            setattr(self, name, getattr(new, name))

    def _save_tree(self) -> None:
        """The tree, its ETag and Card Edits.json's text into CARD_TREE_JSON when one changed (a failed write is logged)."""
        with self._tree_lock:
            tree, etag = self._tree or {}, self._tree_etag
            pairs = [[item.get("path", ""), item.get("sha", "")] for item in tree.get("tree", [])]
        sha = next((s for p, s in pairs if p == EDITS_PATH), "")
        edits = [sha, self._edits_text] if sha and self._edit_names[0] == sha else None
        key = (self.repository, etag, edits[0] if edits else "")
        if key == self._saved:
            return
        body = {"version": TREE_VERSION, "repository": self.repository, "etag": etag,
                "truncated": bool(tree.get("truncated")), "tree": pairs, "edits": edits}
        text = dumps(body, separators=(",", ":"), sort_keys=True)
        try:
            write_text(CARD_TREE_JSON, dumps({"sha256": sha256(text.encode()).hexdigest(), "body": body},
                                             separators=(",", ":")))
            self._saved = key
        except OSError as e:
            print(f"Card list: could not save {CARD_TREE_JSON}: {e}")

    def load_saved(self) -> int:
        """
        The card list from CARD_TREE_JSON, no network (startup, before GitHub's tree): only while no tree is loaded.
        A file that is not this repository's, or does not read or check out, is ignored; the next fetch rewrites it.

        Returns:
            The card list's entries, or 0 when the file was not used
        """
        if self._tree is not None:
            return 0
        try:
            with open(CARD_TREE_JSON, encoding="utf-8") as f:
                saved = loads(f.read())
            body = saved["body"]
            text = dumps(body, separators=(",", ":"), sort_keys=True)
            if sha256(text.encode()).hexdigest() != saved["sha256"] or body["version"] != TREE_VERSION:
                raise ValueError("checksum or version")
            edits, pairs = body["edits"], body["tree"]
            tree = {"tree": [{"path": p, "sha": s} for p, s in pairs], "truncated": bool(body["truncated"])}
            if not all(isinstance(p, str) and isinstance(s, str) for p, s in pairs) \
                    or not isinstance(body["etag"], str) \
                    or edits is not None and not (isinstance(edits[0], str) and isinstance(edits[1], str)):
                raise ValueError("not a tree")
        except FileNotFoundError:
            return 0
        except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as e:
            print(f"Card list: ignoring {CARD_TREE_JSON} ({type(e).__name__}: {e}); GitHub's tree replaces it")
            return 0
        if body["repository"] != self.repository:
            return 0
        parsed = None
        if edits is not None:
            from commands.psd_analyzer import CardEdits
            try:
                parsed = CardEdits.parse(edits[1])
            except ValueError:                                  # read again from GitHub
                edits = None
        with self._tree_lock:
            if self._tree is not None:                          # GitHub's came first
                return 0
            self._tree, self._tree_etag = tree, body["etag"]
            if parsed is not None:
                self._edits, self._edit_names, self._edits_text = parsed, (edits[0], parsed.names()), edits[1]
        self._saved = (body["repository"], body["etag"], edits[0] if edits else "")
        self._build(tree, site=False)                           # the website's ids: with GitHub's tree
        print(f"Card list: {len(self.git_files)} entries from the saved tree")
        return len(self.git_files)

    def _fetch_tree(self, repo: str) -> tuple:
        """
        GET repo's tree, with the cached ETag (hold _tree_lock).

        Returns:
            (tree, its ETag, 200, "") or (None, "", status (0: no reply or not a tree), why)
        """
        etag = self._tree_etag if self._tree and self._tree_etag else ""
        try:
            response = fetch_tree(repo, etag)
            if response.status_code == 304:                 # unchanged: free, and no download
                return self._tree, etag, 200, ""
            if response.status_code != 200:
                return None, "", response.status_code, f"HTTP {response.status_code}"
            body = response.json()
        except (RequestException, ValueError) as e:         # ValueError: a body that isn't JSON
            return None, "", 0, f"{type(e).__name__}: {e}"
        if not isinstance(body, dict):
            return None, "", 0, "not a tree"
        return body, response.headers.get("ETag", ""), 200, ""

    def current_tree(self) -> tuple:
        """
        The tree for other readers (type emojis), fetched with the card list's ETag. A newer tree is kept for the
        card list (its next fetch is a 304), so the fallback is never older than what a reader last got.

        Returns:
            (tree, "") or, when GitHub failed, (the last good tree, why); raises when there is no tree yet
        """
        if self._tree is None:                                  # startup: the saved tree's ETag (304: no download)
            self.load_saved()
        with self._tree_lock:
            tree, etag, _, why = self._fetch_tree(self.repository)
            if tree is not None:
                self._tree, self._tree_etag = tree, etag
                return tree, ""
            if self._tree is None:
                raise RuntimeError(f"GitHub tree fetch for {self.repository} failed ({why})")
            return self._tree, why

    def _add_file_to_registry(self, path: str) -> None:
        """Add a file path to the registry, handling duplicates; a name with spaces also under underscores (aliases,
        titles and the Card Edits.json lookups build underscore keys)."""
        png_filename = basename(path).lower()
        if png_filename in self._spaced and self._spaced[png_filename] == self.git_files.get(png_filename):
            del self.git_files[png_filename]            # a file of that name: no longer a space-named one's lookup
            self._spaced.pop(png_filename, None)

        if png_filename in self.git_files:
            # Handle duplicate filenames by prefixing with top-level folder
            new_filename = self._get_prefixed_name(path, png_filename)
            old_path = self.git_files[png_filename]
            old_filename = self._get_prefixed_name(old_path, png_filename)

            self.git_files[old_filename] = old_path
            # In case both filenames are the same, set the new second to make sure something maps to it...
            self.git_files[new_filename] = path

            # Track ambiguous names
            if png_filename not in self.ambiguous_names:
                self.ambiguous_names[png_filename] = (old_filename,)
            if old_filename not in self.ambiguous_names[png_filename]:
                self.ambiguous_names[png_filename] = (*self.ambiguous_names[png_filename], old_filename)
            self.ambiguous_names[png_filename] = (*self.ambiguous_names[png_filename], new_filename)
        else:
            self.git_files[png_filename] = path
        key = png_filename.replace(" ", "_")
        if " " in png_filename and key not in self.git_files:   # a file named with spaces: underscore lookups find it
            self.git_files[key] = self._spaced[key] = path

    def other_cards(self, key: str) -> list:
        """An ambiguous name's cards (folder-prefixed keys) when one is not key's file: icons and MDW/ files left out."""
        path = self.git_files.get(key)
        cards = [k for k in self.ambiguous_names.get(key, ()) if not self.git_files.get(k, "").startswith(NOT_CARDS)]
        return cards if any(self.git_files.get(k) != path for k in cards) else []

    @staticmethod
    def _get_prefixed_name(path: str, filename: str) -> str:
        """Get filename prefixed with top-level folder."""
        return f"{path.partition('/')[0]}/{filename}".lower()

    def _parse_stat_query(self, ability: str) -> Optional[DataFrame]:
        """
        Run a condition on a card field (hp>10, type==creature, series~kirby, created>=2025, total>=25).

        Args:
            ability: Query term (lowercase)

        Returns:
            DataFrame of matching cards, or None when the term is not a condition

        Raises:
            QueryError: An unknown field, or a value the field can't compare
        """
        found = FIELD_PATTERN.match(ability.strip().lower())
        if not found:
            return None
        column, operator, value = found.groups()
        value = value.strip()
        column = "alias" if column == "aliases" else column     # the website takes both
        if operator == "=":                              # a known field's lone = reads as ==; else text
            if column not in NUMBER_FIELDS + TEXT_FIELDS and column not in self.cards_dff.columns:
                return None
            operator = "=="
        if operator == "!=":
            raise QueryError(f"For 'not', put ! before the condition: !{column}=={value}.")
        extra = column not in NUMBER_FIELDS and column not in TEXT_FIELDS and column in self.cards_dff.columns
        if column not in NUMBER_FIELDS and column not in TEXT_FIELDS and not extra:
            hint = FIELD_HINTS.get(column) or next(iter(get_close_matches(column, NUMBER_FIELDS + TEXT_FIELDS, 1, 0.6)), "")
            raise QueryError(f"Unknown field '{column}'{f' (did you mean {hint}?)' if hint else ''}. Fields: "
                             f"{', '.join(NUMBER_FIELDS)} (numbers); {', '.join(TEXT_FIELDS)} (== or ~). "
                             f"To search the text itself, put it in quotes.")
        col = self._field(column)
        kept = None
        if column in NUMBER_FIELDS or (extra and operator != "~" and value.lstrip("-").isdigit()):   # any column too
            if operator == "~" or not value.lstrip("-").isdigit():
                raise QueryError(f"{column} takes a number: {column}>5, {column}==3.")
            if col is not None:
                number = int(value)
                meets = {"<": lt, "<=": le, "==": eq, ">=": ge, ">": gt}[operator]
                kept = meets(to_numeric(col, errors="coerce"), number)
                if column in STAT_TERMS and "creatures" in self.cards_dff:   # several creatures: any one (search.js)
                    each = self.cards_dff["creatures"]
                    many = each.map(lambda cs: isinstance(cs, list) and len(cs) > 0).astype(bool)
                    if many.any():
                        kept[many] = each[many].map(lambda cs: any(
                            (v := _creature_stat(x, column)) is not None and meets(v, number) for x in cs)).astype(bool)
        elif column == "created" and DATE_PATTERN.match(f"created{operator}{value}"):
            if col is not None:                          # at the precision given: created>=2025, created==2023-10
                before = col.index.isin(list(self._before))  # "before 2020" (no day): only < or <= it meets (search.js)
                last = Series({k: f"{y - 1}-12-31" for k, y in self._before.items()}, dtype=object).reindex(col.index)
                day = col.where(~before, last).where(col.notna(), "").astype(str).str[:len(value)]
                kept = col.notna() & {"<": day < value, "<=": day <= value, "==": day == value, ">=": day >= value,
                                      ">": day > value}[operator]
                if operator not in ("<", "<="):
                    kept &= ~before
        elif operator in ("==", "~"):
            if not value:                                # else '' finds every card with the field (website: none)
                hint = VALUE_HINTS.get(column)
                raise QueryError(f"{column}{operator} takes a value" + (f": {column}{operator}{hint}." if hint else "."))
            value = value.strip('"')
            if column in ("alias", "subtype", "types"):  # any one alias, item type or type (search.js)
                fold = squash if column == "types" and squash(value) else str.lower   # a type: letters and digits
                value = fold(value.replace("_", " ") if column == "types" else value)   # (dark matter, n.m.e.)
                same = (lambda a: a == value) if operator == "==" else (lambda a: value in a)
                kept = col.map(lambda names: any(same(fold(a)) for a in names)).astype(bool)
            else:
                kinds = kind_values(value) if column == "type" else (value,)   # type==field card, ==status effect
                for part in (col, self._field("subseries") if column == "series" else None):   # series: a subseries too
                    if part is not None:
                        text = part.where(part.notna(), "").astype(str).str.lower()
                        hit = part.notna() & (text.isin(kinds) if operator == "==" else text.str.contains(value, regex=False))
                        kept = hit if kept is None else kept | hit
        else:
            raise QueryError(f"{column} takes == or ~" + (" or a date: created>=2025, created<2021-06." if column == "created" else "."))
        return self.cards_dff[kept] if kept is not None else self.cards_dff.iloc[0:0]

    def _field(self, column: str) -> Optional[Series]:
        """A field over cards_dff: a column, the stat total, or the name players see (printed title, else name)."""
        df = self.cards_dff
        if column == "total":                            # as the website: missing stats count 0, no stats at all: none
            stats = [c for c in ("hp", "def", "atk", "spd") if c in df]
            return df[stats].apply(to_numeric, errors="coerce").sum(axis=1, min_count=1) if stats else None
        if column == "name":
            names = Series(df.index, index=df.index)
            return df["display_name"].where(df["display_name"].notna(), names) if "display_name" in df else names
        if column == "alias":                            # the website's aliases, a list each (build_site): Card Edits', then
            names, out = self._edit_names[1], []         # the file name; none the shown name (WEB_NORM)
            for label, shown in self._field("name").items():
                seen, got = {WEB_NORM.sub("", str(shown).lower())}, []
                for alias in (*names.get(CardAuthors.key(str(label)), ()), str(label)):
                    key = WEB_NORM.sub("", alias.lower())
                    if alias.strip() and key not in seen:
                        seen.add(key)
                        got.append(alias)
                out.append(got)
            return Series(out, index=df.index, dtype=object)
        if column == "subtype":                          # an item's item types, each (Salt: heal, infliction)
            kinds, subs, types = (df[c] if c in df else [None] * len(df) for c in ("type", "subtype", "types"))
            return Series([item_types(*x) for x in zip(kinds, subs, types)], index=df.index, dtype=object)
        if column == "types":                            # the whole list, then each type; _ as a space (search.js)
            each = df["types"] if "types" in df else [None] * len(df)
            return Series([[" ".join(v).replace("_", " "), *(t.replace("_", " ") for t in v)]
                           if isinstance(v, (list, tuple)) and v else [] for v in each], index=df.index, dtype=object)
        return df[column] if column in df else None

    def _haystack(self, printed: bool = False) -> Series:
        """What a text term searches, lowercased (as the website): name, printed title, website names and aliases, old
        names (renamed into it), ability (its line breaks and space runs as one space), then on a line of its own the
        ability with its icons as words (icon_words), so no phrase spans the two. printed: without that line. Second
        pictures: their names."""
        df, sha, pictures = self.cards_dff, self._edit_names[0], self.pictures_dff
        if self._hay[0] is not df or self._hay[1] != sha:
            names, was = self._edit_names[1], self._was
            titles = lambda f: f["display_name"] if "display_name" in f else [None] * len(f)
            parts = lambda label, title: [str(label)] + ([title] if isinstance(title, str) else []) + \
                list(names.get(CardAuthors.key(str(label)), [])) + list(was.get(label, ()))
            flat = lambda p: "\n" + "\n".join(map(squash, p)) + "\n"
            series = [df[c] if c in df else [None] * len(df) for c in ("series", "subseries")]
            rows, prints, flats, names_only = [], [], [], []
            for label, title, ability in zip(df.index, titles(df), df["ability"]):
                p = parts(label, title)
                text = " ".join(ability.split()) if isinstance(ability, str) else ""
                prints.append("\n".join(p + [text]).lower())
                words = icon_words(text)
                rows.append(f"{prints[-1]}\n{words.lower()}" if words else prints[-1])
                flats.append(flat(p))
                names_only.append("\n".join(p).lower())
            pics = [parts(label, title) for label, title in zip(pictures.index, titles(pictures))]
            self._hay = (df, sha, Series(rows, index=df.index, dtype=object), flats,
                         [series_names(s) | series_names(u) for s, u in zip(*series)],
                         Series(["\n".join(p).lower() for p in pics], index=pictures.index, dtype=object),
                         [flat(p) for p in pics], pictures, Series(prints, index=df.index, dtype=object),
                         Series(names_only, index=df.index, dtype=object))
        return self._hay[8 if printed else 2]

    def _plain_matches(self, text: str, pictures: bool = False, whole: bool = False):
        """Cards a plain term also finds (search.js compile): its letters in a name or alias (3 letters or fewer, or
        whole: a whole name), or a series' or subseries' name, so 'moms knife' and 'hollow knight' find their cards.
        pictures: second pictures' names instead."""
        self._haystack()
        term = squash(text)
        probe = term if len(term) > 3 and not whole else "\n" + term + "\n"
        if pictures:
            return array([bool(term) and probe in flat for flat in self._hay[6]], dtype=bool)
        return array([bool(term) and (probe in flat or term in series) for flat, series in zip(*self._hay[3:5])], dtype=bool)

    def _with_pictures(self, found, pattern: str, plain: str = "") -> DataFrame:
        """cards_dff's found rows, then the second pictures whose own names hold pattern (plain: or its letters), as the
        website lists them (Breakfast); never by ability or a condition (counted once)."""
        rows, hay, pictures = self.cards_dff[found], self._hay[5], self._hay[7]
        if pictures is None or not len(pictures):
            return rows
        hit = hay.str.contains(pattern, na=False).values
        if plain:
            hit = hit | self._plain_matches(plain, pictures=True)
        return concat([rows, pictures[hit]]) if hit.any() else rows

    @staticmethod
    def _text_pattern(text: str) -> str:
        """A regex for a text term: the text (loose: cant finds can't, auto equip auto-equip), each SYNONYMS word also
        finding its other (damage DMG, SP star points...), a timing's words its tag (on death: (OD)), an AFTER_NUMBER word
        after a number too (+1 attack: +1 ATK); a SHORT one alone: as a word, or its words."""
        if text in SHORT:
            return f"(?:(?<![a-z]){text}(?![a-z])|{SHORT[text]})"
        parts = SYNONYM_WORDS.split(text)
        out = []
        for i, part in enumerate(parts):
            if i % 2 == 0:
                out.append(loose(part, hyphen=True))
                continue
            other = SYNONYMS.get(part) or TIMINGS.get(part) or AFTER_NUMBER[part]
            other = escape(other) if other[0] == "(" else r"\b" + other + r"\b" if len(other) < len(part) else other      # dmg as a word, not in "admg"
            out.append("(?:" + part + "|" + other + ")")
        return "".join(out)

    @staticmethod
    def _split_unquoted(text: str, sep: str) -> list[str]:
        """text split on sep, except inside "double quotes" (subseries=="mario & luigi")."""
        parts, start, quoted = [], 0, False
        for i, ch in enumerate(text):
            if ch == '"':
                quoted = not quoted
            elif ch == sep and not quoted:
                parts.append(text[start:i])
                start = i + 1
        parts.append(text[start:])
        return parts

    def _terms(self, text: str, sep: str) -> list[str]:
        """text's sep parts, blank ones dropped as search.js ('fire || ice', 'fire |'); none left: a QueryError."""
        parts = [part.strip() for part in self._split_unquoted(text, sep)]
        if len(parts) > 1:
            parts = [part for part in parts if part]
            if not parts:
                raise QueryError(NO_TERM)
        return parts

    def _whole(self, text: str) -> Optional[tuple]:
        """The cards and second pictures a name, alias, old name or (sub)series is text, squashed (search.js named): typed
        with & or | ('Kirby & The Amazing Mirror', 'Mario & Luigi'); None if none, or with quotes or a !term."""
        if '"' in text or NOT_TERM.search(text):
            return None
        hit = self._plain_matches(text, whole=True)
        pics = self._plain_matches(text, pictures=True, whole=True)
        return (hit, pics) if hit.any() or pics.any() else None

    def _named(self, found: DataFrame, whole: Optional[tuple]) -> DataFrame:
        """found and whole's cards (_whole), once each."""
        if whole is None:
            return found
        more = concat([self.cards_dff[whole[0]], self._hay[7][whole[1]]])
        return concat([found, more[~more.index.isin(found.index)]])

    def _by_series(self, text: str, notes: Optional[list]) -> Optional[DataFrame]:
        """A plain term no card has, as whole words of series' or subseries' names ('spongebob', 'five nights'): their
        cards, noting (text, series, subseries) in notes (search.js bySeries); else None."""
        run, df = series_words(text), self.cards_dff
        if all(DIGITS.match(w) for w in run):            # a word, not only numbers
            return None
        found = lambda c: sorted(v for v in (df[c].dropna().unique() if c in df else ())
                                 if isinstance(v, str) and _holds(series_words(v), run))
        ser = found("series")
        sub = [v for v in found("subseries")                # none a found series already holds
               if v not in ser and (df["subseries"].eq(v) & ~df["series"].isin(ser)).any()]
        if not ser and not sub:
            return None
        if notes is not None:
            notes.append((text, ser, sub, ()))
        names = {*ser, *sub}
        hit = zeros(len(df), dtype=bool)
        for column in ("series", "subseries"):
            if column in df:
                hit |= df[column].isin(names).values
        return df[hit]

    def _type_names(self, text: str) -> set:
        """The types text is the name of, squashed ('defensive minion', 'N.M.E.', 'debuff stack': the font's aliases
        too) (search.js typeNames)."""
        df = self.cards_dff
        if self._types[0] is not df:
            names, each = {}, df["types"] if "types" in df else ()
            for t in {t for ts in each if isinstance(ts, (list, tuple)) for t in ts}:
                names.setdefault(squash(t), set()).add(t)
            self._types = (df, names)
        term = squash(text)
        return set(self._types[1].get(term, ())) if term else set()

    def _by_type(self, text: str, notes: Optional[list]) -> Optional[DataFrame]:
        """A plain term no card has that is a type's name (_type_names): that type's cards, noting (text, (), (), types)
        (search.js byType); else None."""
        df, names = self.cards_dff, self._type_names(text)
        each = df["types"] if "types" in df else ()
        if not names:
            return None
        if notes is not None:
            notes.append((text, (), (), sorted({t.replace("_", " ") for t in names})))
        return df[each.map(lambda ts: isinstance(ts, (list, tuple)) and any(t in names for t in ts)).astype(bool)]

    def _by_term(self, text: str, notes: Optional[list]) -> Optional[DataFrame]:
        """A plain term no card has that is a term of the terms index or a spelling (term_words: 'life steal', 'negating'):
        the cards that have it without its s ('unequips': unequip), else whose ability prints that term (whole words, the
        longest first; abilities are lowercase here, so PF is found as pf too), noting (text, (), (), (), what they print)
        (search.js byTerm); else None."""
        df, terms = self.cards_dff, self.terms
        name = terms.get(_term_key(text), ("",))[0]
        if not name:
            return None
        one, printed = text[:-1], f"\u201c{text[:-1]}\u201d"
        cards = self.ability_search_engine(one, near=False, by_series=False) if text.endswith("s") else df[:0]
        if cards.empty:
            words = "|".join(r"(?:[^\S\n]+|-)".join(map(escape, key.split(" "))) for key in sorted(terms, key=len, reverse=True))
            word, printed = compile(rf"(?<![a-z0-9_'\u2019])(?:{words})(?![a-z0-9_])"), f"the term {name}"
            cards = df[df["ability"].map(lambda a: any(terms[_term_key(w)][0] == name for w in word.findall(a))).astype(bool)]
        if cards.empty:
            return None
        if notes is not None:
            notes.append((text, (), (), (), printed))
        return cards

    def _immune_to(self, name: str) -> DataFrame:
        """The cards immune to the debuff name is, else to one it starts (froz), or to any (immune.js immuneTest)."""
        df, held = self.cards_dff, self._immune
        if held[0] is not df:
            held = self._immune = (df, *immunities(df, self._field("name")))
        _, names, stops = held
        name = WEB_NORM.sub("", name[1:-1] if len(name) > 1 and name[0] == name[-1] == '"' else name)
        meant = names if name == "any" else {name} & names or {n for n in names if n.startswith(name)}
        return df[[not meant.isdisjoint(got) for got in stops]]

    def ability_search_engine(self, ability: str, near: bool = True, notes: Optional[list] = None,
                              by_series: bool = True) -> DataFrame:
        """
        Search for cards by ability text or column values.

        Supports:
        - OR queries: "ability1 | ability2"
        - AND queries: "ability1 & ability2"
        - NOT queries: "!ability"
        - Exact matches: '"exact text"' or "'exact text'"
        - Numeric comparisons: "hp>5", "stars<=3", "def==10"
        - String exact match: "type==creature", "subtype==attack"
        - String contains: "type~aux", "series~kirby"
        - Quoted values keep & and |: 'subseries=="mario & luigi"'
        - Immune to a debuff, by type or ability: "immune:poison", "immune:any"
        - A series, a subseries or a name without punctuation: "hollow knight", "moms knife"; with & or | too:
          "kirby & the amazing mirror" also finds that subseries' cards

        Args:
            ability: Search query string
            near: a text term no card has finds the closest abilities (attrs near); inside &, | and ! it finds nothing,
                as on the website
            notes: gets (term, series, subseries, types) for each text term no card has that finds series' cards by
                words or a type's cards by its name, and a fifth, what they print, when it finds a term's cards
            by_series: such a term may find those cards (off in a name typed with & or |: 'mario & luigi')

        Returns:
            DataFrame of matching cards
        """
        ability = " ".join(typed(ability, quotes=True).split())     # a space finds a line break

        # Handle OR queries
        queries = self._terms(ability, "|")
        if len(queries) > 1:
            whole = self._whole(ability)
            by_series = by_series and whole is None
            results = [self.ability_search_engine(q, near=False, notes=notes, by_series=by_series) for q in queries]
            combined = concat(results)
            combined = combined[~combined.index.duplicated(keep='first')]
            return self._named(combined, whole)

        # Handle AND queries
        queries = self._terms(queries[0], "&")
        if len(queries) > 1:
            whole = self._whole(ability)
            by_series = by_series and whole is None
            result = self.ability_search_engine(queries[0], near=False, notes=notes, by_series=by_series)
            for q in queries[1:]:
                part = self.ability_search_engine(q, near=False, notes=notes, by_series=by_series)
                result = result[result.index.isin(part.index)]
            return self._named(result, whole)
        ability = queries[0]                            # 'fire |' is 'fire'

        # NOT: any term, conditions too (!type==creature)
        if ability.startswith("!"):
            inner = self.ability_search_engine(ability[1:].strip(), near=False, notes=notes, by_series=by_series)
            return self.cards_dff[~self.cards_dff.index.isin(inner.index)]

        if ability.lower() == "has:alias":               # search.js FLAGS
            return self.cards_dff[self._field("alias").astype(bool)]
        if ability.lower().startswith("immune:") and (debuff := ability[7:].strip().lower()):
            return self._immune_to(debuff)

        # Conditions on fields
        stat_result = self._parse_stat_query(ability)
        if stat_result is not None:
            return stat_result

        # Text: names, aliases and ability, a name without its punctuation, a (sub)series (as the website); "quoted" as
        # whole words; 'quoted' also as whole words, beside what it finds as typed (a series, a name)
        hay = self._haystack()
        edge = lambda ch: r"\b" if ch.isalnum() or ch == "_" else ""   # a word's edge; a tag's ( and ) are their own
        whole = lambda term: edge(term[:1]) + escape(term) + edge(term[-1:])
        if len(ability) > 1 and ability.startswith('"') and ability.endswith('"'):
            pattern = whole(ability.strip('"'))
            return self._with_pictures(hay.str.contains(pattern, na=False).values, pattern)
        pattern = self._text_pattern(ability)
        if len(ability) > 2 and ability[0] == ability[-1] == "'":
            pattern = f"(?:{whole(ability[1:-1])})|(?:{pattern})"
        if self._type_names(ability):                   # a type's name: abilities as printed (else its type's cards)
            hay = self._haystack(printed=True)
        found = hay.str.contains(pattern, na=False).values | self._plain_matches(ability)
        if ability in SHORT:                            # a word in an ability, anywhere in a name (sp: Battle Spear)
            pattern = ability
            found = found | self._hay[9].str.contains(pattern, na=False).values
        exact_matches = self._with_pictures(found, pattern, ability)
        if not len(exact_matches) and by_series:              # a series by words, else a type by name, else a term
            for fallback in (self._by_series, self._by_type, self._by_term):
                cards = fallback(ability, notes)
                if cards is not None:
                    return cards
        if len(exact_matches) or not near:
            return exact_matches
        # nothing has the text: near-whole abilities (a pasted ability with a typo), closest first
        close = self._fuzzy_labels(ability).sort_values(ascending=False, kind="stable")
        results = self.cards_dff.loc[close.index]
        if len(results):
            results.attrs = {"near": True}
        return results

    def ability_hits(self, text: str) -> int:
        """How many cards' abilities hold text as a /query_ability text term (lowercased, spaces as one, DMG damage...,
        icons as words but for a type's name: _haystack)."""
        df, term = self.cards_dff, " ".join(typed(text, quotes=True).split()).lower()
        if not term or "ability" not in df:
            return 0
        printed = bool(self._type_names(term))
        read = lambda a: a if printed or not (words := icon_words(a)) else f"{a}\n{words}"
        abilities = df["ability"].map(lambda a: read(" ".join(a.split())))
        return int(abilities.str.contains(self._text_pattern(term), na=False).sum())

    def term_hits(self, text: str) -> tuple:
        """(how many cards /query_ability text finds as a term of the terms index, what they print): _by_term; (0, "") when
        it finds others."""
        notes = []
        if _term_key(text) not in self.terms or "ability" not in self.cards_dff:
            return 0, ""
        found = len(self.ability_search_engine(text.lower(), near=False, notes=notes))
        return (found, notes[0][4]) if notes and len(notes[0]) > 4 else (0, "")

    def _fuzzy_labels(self, ability: str) -> Series:
        """Cards whose SequenceMatcher ratio with the query beats match_ratio: their ratios, in frame order."""
        frame = self.cards_dff
        la, cut = len(ability), self.match_ratio
        keep, ratios = [], []
        with self._fuzzy_lock:
            if self._lowered[0] is not frame:                   # one matcher per card (its ability as b), per frame
                self._lowered = (frame, [(label, len(text), SequenceMatcher(None, "", text))
                                         for label, text in ((k, v.lower()) for k, v in frame["ability"].items())])
            for label, lb, matcher in self._lowered[1]:
                if la + lb and 2.0 * min(la, lb) / (la + lb) <= cut:   # ratio()'s upper bound: can't match
                    continue
                matcher.set_seq1(ability)
                if matcher.quick_ratio() > cut:                 # quick_ratio bounds ratio
                    ratio = matcher.ratio()
                    if ratio > cut:
                        keep.append(label)
                        ratios.append(ratio)
        return Series(ratios, index=Index(keep, dtype=frame.index.dtype), dtype=float)

    def suggest(self, query: str, n: int = 5) -> list:
        """The website's "did you mean" (search.js suggest): up to n (name, title) of its cards (duplicates too, not
        hidden ones) whose printed title, else name, shares query's letter pairs by over 0.35 (Dice), best first."""
        wanted, found = _pairs(query), []
        try:
            cards = list(stats_db.stats.items())
        except RuntimeError:                                     # /update_stats writing meanwhile
            return []
        for name, card in cards:
            title = getattr(card, "display_name", None) or name
            got = _pairs(title)
            score = 2.0 * len(wanted & got) / (len(wanted) + len(got))
            if score > 0.35 and not getattr(card, "hidden", False):     # ties: the website's order (plain duplicates last)
                last = bool(getattr(card, "duplicate_of", None) and not getattr(card, "variant_of", None))
                found.append((-score, last, name.lower(), name, title))
        return [(name, title) for *_, name, title in sorted(found)[:n]]

    def _holding(self, word: str) -> bool:
        """respelled's held: whether a card has the word as typed, a series' or type's too (_by_term's: another word)."""
        notes = []
        return not self.ability_search_engine(word, near=False, notes=notes).empty and not any(len(n) > 4 for n in notes)

    def respelled(self, text: str) -> Optional[tuple]:
        """A search no card meets with its misspelled words swapped for the cards' (respell; ties: on the most cards,
        second pictures aside): (that search, the cards it finds), or None (app.js respelled)."""
        hay = self._haystack()
        if self._spell[0] is not hay:
            self._spell = (hay, spell_counts(hay), *self._spell[2:])
        fixed = respell(text, self._spell[1], self._holding)
        try:
            found = len(self.ability_search_engine(fixed, near=False)) if fixed else 0
        except QueryError:
            found = 0
        return (fixed, found) if found else None

    def book_respelled(self, text: str) -> Optional[tuple]:
        """A rulebook search no line meets with its misspelled words swapped for the chapters' (respell; ties: the most
        printed; a word the ban list holds stays): (that search, its pages as rulebook_lines), or None unless a chapter
        has it (app.js bookRespell)."""
        book = self.rulebook_dff
        if self._spell[2] is not book:
            self._spell = (*self._spell[:2], book, spell_counts(book["ability"] if "ability" in book else (), each=False))
        fixed = respell(text, self._spell[3], lambda word: not self.rulebook_search_engine(word).empty)
        pages = rulebook_lines(self.rulebook_search_engine(fixed), fixed) if fixed else []
        return (fixed, pages) if any(name != BAN_LIST for name, *_ in pages) else None

    def rulebook_search_engine(self, search_text) -> DataFrame:
        """
        Search rulebook entries for matching text.

        Args:
            search_text: Text to search for (case-insensitive; a straight or curly " finds either; loose; a Whole: its
                words, whole), or a tuple of texts (any of them)

        Returns:
            DataFrame of matching rulebook entries
        """
        pages, bans = self.rulebook_dff, ban_list_text(self.banlist)
        if bans:                                                   # the ban list: one more section
            pages = concat([pages, DataFrame({"ability": [bans]}, index=[BAN_LIST])])
        texts = search_text if isinstance(search_text, tuple) else (search_text,)
        words = [text.translate(BOOK_QUOTES).split() for text in texts]
        if not all(words):
            return pages
        # any spaces or line breaks between the words; nme N.M.E.; icons as words ([defensive_minion]: _book_at)
        pattern = compile("|".join(_book_pattern(t) if isinstance(t, Whole) else loose(" ".join(w), gap=r"\s+", hyphen=True)
                                   for t, w in zip(texts, words)), IGNORECASE)
        held = lambda t: isinstance(t, str) and _book_at(pattern, t.translate(BOOK_QUOTES)) is not None
        return pages[pages["ability"].map(held).astype(bool)]

    def _populate_edit_names(self) -> None:
        """Website aliases and names from the card repo's Card Edits.json (EDITS_PATH)."""
        from commands.psd_analyzer import CardEdits
        shas = {item.get("path", ""): item.get("sha", "") for item in (self._tree or {}).get("tree", [])}
        path = EDITS_PATH if shas.get(EDITS_PATH) else None
        if path is None:
            return
        sha = shas[path]
        if self._edit_names[0] != sha:                           # download only when the file changed
            try:
                text = blob_text(self.repository, sha)
                edits = CardEdits.parse(text)
            except Exception as e:
                print(f"Could not read {path}: {e}")
            else:
                self._edits, self._edit_names, self._edits_text = edits, (sha, edits.names()), text
        # a failed read keeps the last good names
        for card, extra in self._edit_names[1].items():
            self._add_lookup(card, extra)

    def _populate_titles(self) -> None:
        """Printed titles the parser read (display_name), so /query finds "Black Clot" as well as Clot_Black."""
        try:
            cards = list(stats_db.stats.items())
        except RuntimeError:                                     # /update_stats writing meanwhile: after it, again
            return
        for name, card in cards:
            title = getattr(card, "display_name", None)
            if title and title != name:
                self._add_lookup(name, [title])

    def _add_lookup(self, card: str, extra: list) -> None:
        """More names that find card's PNG (first come, first kept). Registry keys are lowercase."""
        key = self._key_of(card)
        if key:
            for name in extra:
                self.git_files.setdefault(f"{name.strip().lower().replace(' ', '_')}.png", self.git_files[key])

    def _key_of(self, card: str) -> Optional[str]:
        """The registry key of a card's PNG (its file name, else a folder-prefixed one), or None."""
        target = f"{card.replace(' ', '_')}.png".lower()
        if target in self.git_files:
            return target
        return next((k for k in self.git_files if k.endswith("/" + target)), None)

    def _png_key(self, psd: str) -> Optional[str]:
        """The registry key of the PNG beside a PSD path (any letter case), or None."""
        png = splitext(psd)[0].lower() + ".png"
        return next((k for k, p in self.git_files.items() if p.lower() == png), None)

    def _populate_renames(self) -> None:
        """Old names of renamed cards (their archive's renamed_to, followed to a card of today, else to the PNG beside
        the PSD it moved into MDW/) and the autocomplete list."""
        try:
            archived, cards = stats_db.archived(), dict(stats_db.stats)
        except RuntimeError:                                     # /update_stats writing meanwhile: after it, again
            return
        renamed = {}
        for name, record in archived.items():
            target, tag = rename_end(name, archived, cards)
            if target in cards:
                key, now = self._key_of(target), getattr(cards[target], "display_name", None) or target
            else:                                                # Pandiety: MDW/Unfinished/6 Stars/Pandeity.png
                key = self._png_key(tag["moved_to"]) if tag.get("moved_to") else None
                now = splitext(basename(tag.get("moved_to") or ""))[0].replace("_", " ")
            old = getattr(record, "display_name", None) or name
            for spelling in (name, old):                         # Pizza (item) and its printed Pizza
                old_key = self._normalize_card_name(spelling)
                if key and old_key not in self.git_files:        # a name of today wins
                    renamed.setdefault(old_key, (key, old, now))
        self._renamed = renamed
        self._populate_choices(cards)

    def _populate_choices(self, cards: dict) -> None:
        """Autocomplete's names: cards (printed titles first), website names and aliases, renamed cards' old names; for
        /query, rulebook chapters and series."""
        found, shown_as = {}, {}

        def add(value: str, shown: str) -> None:
            value = value.strip()
            if value and len(value) <= 100 and value.lower() not in found:
                found[value.lower()] = (shown[:100], value)

        for name, card in cards.items():
            title = getattr(card, "display_name", None)
            shown_as[CardAuthors.key(name)] = title or name      # Card Edits.json's keys, as players know the card
            if getattr(card, "hidden", False) or self._key_of(name) is None or picture_only(card):
                continue                                # a variant, a marked PSD: its own title
            add(title or name, title or name)
            if title and title.lower() != name.lower():
                add(name, f"{name} ({title})")
        for card, extra in self._edit_names[1].items():
            shown = shown_as.get(card, card)
            for alias in extra:
                add(alias, alias if alias.lower() == shown.lower() else f"{alias} ({shown})")
        for key, old, now in self._renamed.values():
            if not self.git_files.get(key, "").startswith(NOT_CARDS):     # retired, unfinished: not offered
                add(old, f"{old} (now {now})")
        rows = []
        self._live = frozenset(NAME_NORM.sub("", value.lower()) for _, value in found.values())
        for shown, value in found.values():                     # card: one per PNG for the near matches
            key = self._normalize_card_name(value)
            card = self.git_files.get(key) or self.git_files.get(self._renamed.get(key, ("",))[0]) or key
            low = shown.lower()
            rows.append((low, shown, value, NAME_NORM.sub("", low), frozenset(_pairs(value)), card, False))
        for c in stats_db.rulebook:                              # /query only
            title, value = c["title"], chapter_label(c)
            rows.append((title.lower(), f"{value} (rulebook chapter)", value, NAME_NORM.sub("", title.lower()),
                         frozenset(_pairs(title)), "#" + c["id"], True))
        df = self.cards_dff
        known = series_known(df)
        for name in sorted(known):                               # /query only, as chapters: a series /query answers
            said = None if name.strip().lower() in found else series_found(df, squash(name), known)
            if said and said[0] == [name] and len(name) <= 100:
                _, kind, parent, n = said
                shown = f"{name} ({kind}{f' of {parent}' if parent else ''}, {n} card{'s' * (n != 1)})"
                rows.append((name.lower(), shown[:100], name, NAME_NORM.sub("", name.lower()), frozenset(_pairs(name)),
                             "@" + name, True))
        self.choices = tuple(sorted(rows, key=lambda r: r[:3]))

    def name_choices(self, current: str, chapters: bool = False) -> list:
        """
        Autocomplete for a card-name option (on the event loop: reads the choices tuples only).

        Args:
            current: What is typed so far
            chapters: The rulebook chapters, the ban list and series too (/query)

        Returns:
            Up to 25 (shown, value): names starting with it, then with a word that does (it as a whole word before
            both, 3+ letters, as closest()), then holding it (a chapter or series named so: first); then names holding
            it without spaces and punctuation; none: up to 5 near spellings (3+ letters; one per card)
        """
        text = " ".join(typed(current).lower().replace("_", " ").split())
        choices = self.choices                                   # one read: a rebuild swaps it whole
        if self.banlist.get("groups"):                           # the ban list, once the website's is read
            choices += (BAN_CHOICE,)
        if not text:
            return [(c[1], c[2]) for c in choices if not c[6]][:25]
        ranked = []
        for c in choices:
            at = c[0].find(text)
            if at < 0 or c[6] and not chapters:
                continue
            if c[6]:                                             # a chapter, series: after the cards, unless typed whole
                rank = 0 if c[0] == text else 3
            else:
                rank = 0 if at == 0 else 1 if c[0][at - 1] in " (-." else 2
            end = at + len(text)
            whole = len(text) >= 3 and rank < 2 and not c[0][end:end + 1].isalnum()     # 3+ letters, as closest()
            ranked.append((not whole, rank, len(c[0]), c[6], c[:3]))
        ranked.sort()
        found = [(r[4][1], r[4][2]) for r in ranked[:25]]
        squeezed = NAME_NORM.sub("", text)
        if len(found) < 25 and squeezed:                         # Moms Knife, WX 78
            have = {value for _, value in found}
            more = sorted((not c[3].startswith(squeezed), len(c[3]), c[:3]) for c in choices
                          if squeezed in c[3] and c[2] not in have and (chapters or not c[6]))
            found += [(m[2][1], m[2][2]) for m in more[:25 - len(found)]]
        if not found and len(squeezed) >= 3:                     # search.js suggest(): Dice over letter pairs
            want, near, cards = _pairs(text), [], set()
            for c in choices:
                score = 2.0 * len(want & c[4]) / (len(want) + len(c[4]))
                if score > 0.35 and (chapters or not c[6]):
                    near.append((-score, c[:3], c[5]))
            for _, c, card in sorted(near):
                if card not in cards and len(found) < 5:
                    cards.add(card)
                    found.append((c[1], c[2]))
        return found

    def _populate_site_ids(self) -> None:
        """Website card ids, for "Card page" links (the Morgue's too), the ban list and the terms index."""
        try:
            reply = get(f"{SITE_URL}/data/cards.json", timeout=30,
                        headers={"If-None-Match": self._site_etag} if self.site_ids and self._site_etag else {})
            if reply.status_code == 304:                         # unchanged since the last look
                return
            reply.raise_for_status()
            body = reply.json()
            cards, morgue, banlist = site_cards(body), body.get("morgue") or [], body.get("banlist") or {}
            tag = str((body.get("thumbs") or {}).get("360") or "")
            banned = {e["id"]: e.get("reason") or "" for g in banlist.get("groups") or [] for e in g.get("entries") or []
                      if e.get("id")}
            for c in cards:                                      # a duplicate picture: its card's ban (app.js derive)
                if c.get("dup") in banned:
                    banned.setdefault(c["id"], banned[c["dup"]])
            terms = term_words(body.get("terms") or {})
            self._site_etag = reply.headers.get("ETag", "")
        except Exception as e:
            print(f"Could not read the website's cards: {e}")
            return
        ids = {basename(c["png"]).lower(): (c["id"], c.get("color") or "") for c in cards if c.get("png")}
        for c in morgue:                                     # live cards' names first
            if c.get("png"):
                ids.setdefault(basename(c["png"]).lower(), (c["id"], c.get("color") or ""))
        self.site_ids, self.morgue = ids, {c["png"]: c.get("retired") for c in morgue if c.get("png")}
        self.lost = {}
        for c in morgue:                                     # lost before the repo (in-jokes: their live card answers)
            if c.get("lost") and c.get("name") and not c.get("png") and not c.get("live"):
                self.lost.setdefault(NAME_NORM.sub("", typed(c["name"]).lower()), c)
        self.thumb_tag = tag
        self.banlist, self.banned, self.terms = banlist, banned, terms

    def site_url(self, filename: str) -> Optional[str]:
        """The card's page on the website, for a registry file name (aliases included)."""
        path = self.git_files.get(filename.lower())
        found = self.site_ids.get(basename(path).lower()) if path else None
        return f"{SITE_URL}/c/{found[0]}/" if found else None

    def prep_dataframes(self) -> None:
        """The query tables from the card database."""
        from commands.psd_analyzer import get_stats_as_dict

        cards_df = DataFrame.from_dict(get_stats_as_dict()).transpose()

        if not cards_df.empty:
            for column in ("subseries", "created"):     # database-only fields: absent until a card has one
                if column not in cards_df:
                    cards_df = cards_df.assign(**{column: None})
            if "hidden" in cards_df:                    # hidden on the website
                cards_df = cards_df[cards_df["hidden"] != True]
            pictures = cards_df.iloc[0:0]
            if "duplicate_of" in cards_df:              # same card as its original: a picture, by its own names
                pictures = cards_df[cards_df["duplicate_of"].notna()]
                cards_df = cards_df[cards_df["duplicate_of"].isna()]
            self._before = {n: c.created["before"] for n, c in stats_db.stats.items()
                            if (getattr(c, "created", None) or {}).get("before")}
            try:
                self._was = renamed_into(stats_db.old_stats, stats_db.stats)
            except RuntimeError:                        # /update_stats writing meanwhile
                self._was = {}
            self.pictures_dff = pictures[pictures["ability"].notna()]   # before cards_dff: _haystack keys on it

            frame = cards_df[cards_df["ability"].notna()].copy()
            frame["ability"] = frame["ability"].str.lower()
            self.cards_dff = frame

            print(f"Loaded {len(self.cards_dff)} cards")
        # the rulebook: its chapters (db/rulebook.json), as written: /query_rulebook quotes their lines
        chapters = stats_db.rulebook
        self.rulebook_dff = DataFrame({"ability": [c["text"] for c in chapters], "title": [c["title"] for c in chapters],
                                       "sections": [c.get("sections") for c in chapters]}, index=[chapter_label(c) for c in chapters])
        print(f"Loaded {len(self.rulebook_dff)} rulebook chapters")
        self._populate_renames()                        # renamed cards and autocomplete follow the new stats

    def _normalize_card_name(self, query: str) -> str:
        """Normalize card name for searching."""
        card = typed(query).replace(" ", "_").lower()
        return card if card.endswith(".png") else f"{card}.png"

    def _find_closest_match(self, query: str) -> Optional[str]:
        """Find closest matching card filename (lookup's key)."""
        return self.lookup(query)[0]

    def lookup(self, query: str) -> tuple:
        """
        A card name's registry key, and how it was found.

        Args:
            query: Card name, printed title, alias or a renamed card's old name

        Returns:
            (key, "exact" | "renamed" | "guess", the old name when renamed) or (None, "", "")
        """
        key = self._normalize_card_name(" ".join(query.split()))
        if key in self.git_files:
            return (key, "exact", "")
        renamed = self._renamed.get(key)
        if renamed:
            return (renamed[0], "renamed", renamed[1])
        cut, top = key.rfind("/"), key[:key.find("/")]
        if cut > 0 and key[cut + 1] not in "_." and (top in self.tops or query.strip().lower().endswith(".png")):
            found, how, old = self.lookup(key[cut + 1:])       # a typed path (Creatures/Pizza.png): its file name
            path = self.git_files.get(found, "") if found else ""
            if found and self._normalize_card_name(path).startswith(key[:cut + 1]):    # in the typed folder: as found
                return (found, how, old)
            if found and not path.startswith(NOT_CARDS):         # another folder: a guess, never an icon
                return (found, "guess", "")
        found = self.closest(key, self.card_keys)
        return (found, "guess", "") if found else (None, "", "")

    def lost_card(self, query: str) -> Optional[dict]:
        """The Morgue entry (cards.json) of a card lost before the repo named query (NAME_NORM aside), unless a live
        card, alias or old name reads so too."""
        key = NAME_NORM.sub("", typed(query).lower())
        return self.lost.get(key) if key not in self._live else None

    def closest(self, key: str, keys: list) -> Optional[str]:
        """
        The best guess for a key among keys: a name starting with it or with a word that does (3+ letters; it as a
        whole word first, then starting so, then the shortest, a plain key before its folder-prefixed ones), else the
        most similar name above match_ratio, compared without ".png" (it raised every score) and the folder
        ('creatures' was Panda).
        """
        for index in self._indexes:                             # one per key list, kept while it is unchanged
            if index.keys == keys:
                return index.closest(key, self.match_ratio)
        index = _NameIndex(keys)
        self._indexes = (index,) + self._indexes[:1]
        return index.closest(key, self.match_ratio)

    def get_card_url(self, filename: str) -> Optional[str]:
        """
        Get full GitHub URL for a card.

        Args:
            filename: Card filename (with or without .png extension)

        Returns:
            Full URL to the card image

        Raises:
            KeyError: If card is not found
        """
        # Normalize filename - replace spaces with underscores
        if not filename.endswith('.png'):
            filename = f"{filename}.png"
        filename = filename.replace(' ', '_').lower()

        if filename not in self.git_files:
            filename = filename.replace('_', ' ')
            if filename not in self.git_files:
                print(f"Card not found: {filename}")
                return

        path = self.git_files[filename]
        return raw_url(self.repository, path, self.blobs.get(path))     # pinned to the card's last commit


# ========================
# Discord Command Functions
# ========================
def queue_message(interaction: Interaction, content: str, **kwargs) -> None:
    """utils.queue_message, pinging nobody."""
    _queue_message(interaction, content, allowed_mentions=NO_MENTIONS, **kwargs)


def queue_file(interaction: Interaction, file: File, **kwargs) -> None:
    """utils.queue_file, pinging nobody."""
    _queue_file(interaction, file, allowed_mentions=NO_MENTIONS, **kwargs)


def _stats_card(filename: str):
    """The stats entry for a registry file name (aliases resolve to their PNG)."""
    from commands.psd_analyzer import card_name, stats_db
    path = card_repo.git_files.get(filename.lower())
    return stats_db.stats.get(_stats_name(card_name(path))) if path else None


def _stats_name(name: str) -> str:
    """The database's name for a PNG's card name: the PSD's spelling when the two differ only in letter case
    (Grand_Doomer.png, grand_doomer.psd); the name itself otherwise."""
    from commands.psd_analyzer import stats_db
    if name in stats_db.stats or name in stats_db.old_stats:
        return name
    key = name.lower()
    try:
        return next((n for n in [*stats_db.stats, *stats_db.old_stats] if n.lower() == key), name)
    except RuntimeError:                                 # /update_stats writing meanwhile
        return name


def query_name(interaction: Interaction, query: str, as_of: Optional[str] = None) -> None:
    """
    Query and display a card by name.

    Args:
        interaction: Discord interaction
        query: Card name to search for
        as_of: A date (YYYY-MM-DD): the card as it was at the end of that day, from its stored versions
    """
    if as_of and as_of.strip():
        _query_as_of(interaction, query, as_of)
        return

    closest, how, old = card_repo.lookup(query)
    card = how in ("exact", "renamed") and not card_repo.git_files.get(closest, "").startswith(NOT_CARDS)
    chapter = None if card else _chapter(query)      # a chapter before a type icon (Negation)
    if chapter:                                         # a chapter's title, not a card's: the chapter, not a guess
        _post_chapter(interaction, query, chapter)
        return
    if not card and squash(query) in BAN_NAMES and card_repo.banlist.get("groups"):     # 'ban list': it, not a guess
        _post_ban_list(interaction, query)
        return
    series = None if card else _series(query)          # a series' name: its cards, not a guess or a star icon
    if series:
        print(f"Search series: /query {query!r}")
        label = "Its" if series[1] == 1 else "Their"
        text = " ".join(typed(query, quotes=True).split())
        queue_message(interaction, series[0], links=[(f"{label} cards on the website", search_link("cards", text))])
        return
    sections = [] if how in ("exact", "renamed") else _sections(query)
    if sections:                                        # a section's title, not a card's or icon's: its place on the website
        print(f"Search section: /query {query!r} -> {chapter_label(sections[0][0])}")
        links = [(chapter_label(c), f"{SITE_URL}/#/rules/{c['id']}/{slug}") for c, _, slug in sections]
        title, (said, more) = sections[0][1], _ability_note(query)
        text = (f"**{title}** is a section of **{links[0][0]}**: {links[0][1]}" if len(links) == 1 else
                f"**{title}** is a section of {len(links)} rulebook chapters:\n"
                + "\n".join(f"- **{n}**: {u}" for n, u in links)) + said
        text, more = _term_after(query, text, more)
        queue_message(interaction, text, links=more)
        return
    lost = None if how in ("exact", "renamed") else card_repo.lost_card(query)
    if lost:                                            # The Morgue's, before a guess
        print(f"Search Morgue: /query {query!r} -> {lost['name']}")
        _post_lost(interaction, lost)
        return
    chapter = None if card else _offered_chapter(query)    # a word of its title no card name holds ('shop')
    if chapter:
        _post_chapter(interaction, query, chapter, *_ability_note(query))      # the pointer a guess had
        return
    term = None if how in ("exact", "renamed") else _term(query)
    if term:                                            # a term of the terms index: its words, not a guess
        print(f"Search term: /query {query!r}")
        said, more = _ability_note(query)
        queue_message(interaction, term[0] + said.replace(" · ", "\n", 1), links=term[1] + (more or []))
        return
    if not closest:
        print(f"Search miss: /query {query!r}")         # misses that could become aliases
        said, more = _ability_note(query)
        queue_message(interaction, "No card found!" + said, links=more)
        return
    note, more = None, None
    if how == "renamed":
        note = f"**{_label(closest)}** (renamed from {old})"
    elif how == "guess":
        print(f"Search guess: /query {query!r} -> {_label(closest)}")
        note = f"Closest match: **{_label(closest)}**"
    gone = _out_of_play(closest)                        # The Morgue, MDW/Unfinished: never as if in play
    if gone:
        note = f"{note or f'**{_label(closest)}**'} {gone}"
    if how == "guess":                                  # maybe ability text: /query_ability's cards too
        said, more = _ability_note(query)
        note += said
    _post_card(interaction, closest, note=note, more=more)


def _term(text: str) -> Optional[tuple]:
    """('**Counter damage** (terms index): <its words>', its button, (chapter, section title) the words are from) when text
    is a term of the terms index or one of its spellings (term_words); a term with a text of its own: its place on the
    Terms page, None. None for any other text."""
    name, term = card_repo.terms.get(_term_key(text), ("", {}))
    if not name:
        return None
    see = "" if term.get("text") else str(term.get("see") or "")
    place = next(((chapter_label(c), title) for c in stats_db.rulebook if see
                  for _, _, title, slug in c.get("sections") or () if f"{c['id']}/{slug}" == see), None)
    lines = [("- " if BULLET.match(line) else "") + render_type_tokens(BULLET.sub("", line), escape=True)
             for line in term["x"].split("\n")]
    link = (" · ".join(place)[:80], f"{SITE_URL}/#/rules/{see}") if place else (
        "Terms index", f"{SITE_URL}/#/terms/{quote(name, safe='')}")
    return (f"**{escape_markdown(name)}** (terms index):" + ("\n" if BULLET.match(term["x"]) else " ") + "\n".join(lines),
            [link], place)


def _term_first(text: str, shown: list) -> tuple:
    """/query_rulebook's start for a term (_term) whose own section is not among the lines shown (rulebook_lines' pages): its
    words and a blank line, its button; ("", []) otherwise."""
    term = _term(text)
    if not term or any((name, title) == term[2] for name, groups, _ in shown for title, _ in groups):
        return "", []
    return term[0] + "\n\n", term[1]


def _term_after(query: str, text: str, more: Optional[list]) -> tuple:
    """A section's or chapter's reply (text, its buttons) with the words of the term query is (_term) on the next line, its
    button first unless text has that link; as given for any other query."""
    term = _term(query)
    if not term:
        return text, more
    return f"{text}\n{term[0]}", [link for link in term[1] if link[1] not in text.split()] + (more or []) or None


def _ability_note(query: str) -> tuple:
    """(' · N cards have "query" in their ability: /query_ability query', its website button) when cards' abilities hold
    query, ' · N cards print the term Life steal: ...' when only its other spellings; else ("", None)."""
    hits, printed = card_repo.ability_hits(query), ""
    if not hits:
        hits, printed = card_repo.term_hits(query)
    if not hits:
        return "", None
    text = " ".join(typed(query, quotes=True).split())
    shown = text if len(text) <= 60 else text[:59].rsplit(" ", 1)[0] + "…"      # a button label holds 80
    said = escape_markdown(shown)
    have = (f"print{'s' * (hits == 1)} {escape_markdown(printed)}" if printed else
            f"{'have' if hits > 1 else 'has'} \"{said}\" in {'their' if hits > 1 else 'its'} ability")
    return (f" · {hits} card{'s' * (hits > 1)} {have}: /query_ability {said}",
            [(f'Cards with "{shown}"', search_link("cards", text))])


def _out_of_play(key: str) -> str:
    """'is retired: ...' for a Morgue card (cards.json morgue), 'is unfinished (<folder>): ...' for one in MDW/Unfinished/,
    with its archive's archived_text (the PSD moved there); "" for any other key."""
    path = card_repo.git_files.get(key, "")
    if path not in card_repo.morgue and not path.startswith(UNFINISHED):
        return ""
    png = path.lower()
    try:
        tags = [t for t in (getattr(r, "archived", None) or {} for r in stats_db.archived().values())
                if splitext(t.get("moved_to") or "")[0].lower() + ".png" == png]
    except RuntimeError:                                 # /update_stats writing meanwhile
        tags = []
    tag = max(tags, key=lambda t: t.get("at") or 0.0) if tags else None
    if path in card_repo.morgue:                         # the website's words (app.js)
        when = card_repo.morgue[path] or (tag or {}).get("at")
        text = f"is retired: in MDW/The Morgue{f' since {_day(when)}' if when else ''}, out of play."
    else:
        text = f"is unfinished ({dirname(path)}): not in play."
    said = archived_text(tag) if tag else ""
    return f"{text} {said[:1].upper()}{said[1:]}." if said else text


def _post_lost(interaction: Interaction, entry: dict) -> None:
    """A Morgue card lost before the repo: its picture and page, in the website's words (app.js card facts)."""
    name, pic = entry["name"], str(entry.get("pic") or "")
    lost = entry.get("lost")
    fact = ("Idea, never played" if lost == "idea" else "Joke card" if lost != "played" else
            "Played, lost before this repo" if entry.get("inGit") else "Played, lost before git")
    if entry.get("first"):
        fact += f" · {'in the old repo' if entry.get('firstOld') else 'first posted'} {entry['first']}"
    if entry.get("firstCh"):
        fact += f" in #{entry['firstCh']}"
    for when, channel in entry.get("also") or ():      # the same picture posted again (owner 11-21)
        fact += f" · also posted {when}" + (f" in #{channel}" if channel else "")
    page = f"{SITE_URL}/c/{quote(str(entry['id']))}/" if entry.get("id") else None
    embed = Embed(title=name[:256], url=page)
    if pic:                                             # a URL (the history branch's) or a path on the site
        embed.set_image(url=pic if pic.startswith(("https://", "http://")) else f"{SITE_URL}/{quote(pic, safe='/%')}")
    queue_message(interaction, f"**{escape_markdown(name)}** is in The Morgue: {escape_markdown(fact)}; out of play.",
                  embed=embed, links=[("Card page", page)] if page else None)


def _chapter(query: str) -> Optional[dict]:
    """The rulebook chapter titled or labelled query ("15. Minions", the autocomplete's; case, spaces aside), or None."""
    squeeze = lambda name: "".join(name.lower().split())
    text = squeeze(query)
    found = (c for c in stats_db.rulebook if text in (squeeze(c["title"]), squeeze(chapter_label(c))))
    return next(found, None) if text else None


def _sections(query: str) -> list:
    """The rulebook sections titled query (_title_key), [(chapter, title, slug)], one per anchor."""
    text, found = _title_key(query), {}
    for c in stats_db.rulebook if text else ():
        for _, _, title, slug in c.get("sections") or ():
            if _title_key(title) == text:
                found.setdefault((c["id"], slug), (c, title, slug))
    return list(found.values())


def _offered_chapter(query: str) -> Optional[dict]:
    """The chapter with a word of its title starting with query (3+ letters; hyphens as spaces; the shortest title)
    when no card name holds it ('shop': 5. Shops), or None: no match inside a word ('emty' stays Empty's guess)."""
    text = " ".join(typed(query).lower().replace("_", " ").replace("-", " ").split())
    typed_as = " ".join(typed(query).lower().replace("_", " ").split())            # as the autocomplete reads it
    if len(text) < 3 or any(text in c[0] or typed_as in c[0] for c in card_repo.choices if not c[6]):
        return None
    titles = ((" " + c["title"].lower().replace("-", " "), c) for c in stats_db.rulebook)
    found = [(len(t), c) for t, c in titles if " " + text in t]
    return min(found, key=lambda f: f[0])[1] if found else None


def _post_chapter(interaction: Interaction, query: str, chapter: dict, said: str = "", more: Optional[list] = None):
    """'**15. Minions** is a rulebook chapter: <its page>', then said (more: its buttons) and a term's words (_term_after)."""
    print(f"Search chapter: /query {query!r} -> {chapter_label(chapter)}")
    page = f"{SITE_URL}/#/rules/{chapter['id']}"
    text, more = _term_after(query, f"**{chapter_label(chapter)}** is a rulebook chapter: {page}{said}", more)
    queue_message(interaction, text, links=more)


def _post_ban_list(interaction: Interaction, query: str) -> None:
    """'**Constructed ban list** is in the rulebook: <its page>', then each group: its cards, those of one reason together
    ('Marx, Fawful (antifun)'), in one message."""
    print(f"Search ban list: /query {query!r}")
    lines = [f"**{BAN_LIST}** is in the rulebook: {SITE_URL}/#/rules/banlist"]
    for group in card_repo.banlist.get("groups") or []:
        why = {}
        for e in group.get("entries") or []:
            why.setdefault(e.get("reason") or "", []).append(escape_markdown(e.get("name", "")))
        cards = (", ".join(names) + (f" ({escape_markdown(reason)})" if reason else "") for reason, names in why.items())
        lines.append(f"**{escape_markdown(group.get('title', ''))}**: {' · '.join(cards)}")
    queue_message(interaction, "\n".join(lines))


def series_known(df: DataFrame) -> dict:
    """series_names of each series and subseries name in df."""
    subs = df["subseries"] if "subseries" in df else []
    return {n: series_names(n) for n in {*df["series"], *subs} if isinstance(n, str)} if "series" in df else {}


def series_found(df: DataFrame, term: str, known: dict) -> Optional[tuple]:
    """(names, kind, its one series or None, n) when term (squashed) names a series or subseries as a search term does
    (series_names): the series, else subseries, it names (the one typed, else each it is part of) and the n cards that
    term finds by it; None otherwise."""
    if not term or "series" not in df:
        return None
    subs = df["subseries"] if "subseries" in df else [None] * len(df)
    hit = lambda name: term in known.get(name, ())
    cards = [(s, u) for s, u in zip(df["series"], subs) if hit(s) or hit(u)]
    if not cards:
        return None
    top = sorted({s for s, _ in cards if hit(s)})
    names = top or sorted({u for _, u in cards if hit(u)})
    names = [n for n in names if squash(n) == term][:1] or names     # the name typed, else each it is part of
    parents = {s for s, u in cards if u in names and isinstance(s, str)}
    return names, "series" if top else "subseries", None if top or len(parents) != 1 else min(parents), len(cards)


def _series(query: str) -> Optional[tuple]:
    """('**Hollow Knight** is a series: 68 cards', 1 name) when query names a series or subseries as a search term does
    (series_found), with the cards that term finds by it; None otherwise."""
    df = card_repo.cards_dff
    found = series_found(df, squash(query), series_known(df))
    if not found:
        return None
    names, kind, parent, n = found
    kind += f" of {escape_markdown(parent)}" if parent else ""
    bold = [f"**{escape_markdown(name)}**" for name in names]
    said = " and ".join([", ".join(bold[:-1]), bold[-1]] if len(bold) > 1 else bold)
    return (f"{said} {'is a' if len(names) == 1 else 'are'} {kind}: {n} card{'s' * (n != 1)}", len(names))


def _label(key: str) -> str:
    """A registry key's card as players know it: its printed title, else its name."""
    card = _stats_card(key)
    if card is not None:
        return getattr(card, "display_name", None) or card.name
    return splitext(basename(card_repo.git_files.get(key, key)))[0].replace("_", " ")


def trim_url(url: str) -> str:
    """A matched URL without its trailing punctuation, or a ")" it doesn't open (art.js trimUrl)."""
    while True:
        cut = url.rstrip(".,;:!?")
        cut = cut[:len(cut) - 1] if cut.endswith(")") and cut.count(")") > cut.count("(") else cut
        if cut == url:
            return url
        url = cut


def art_text(text: str) -> str:
    """An artwork source as one Discord line: each http(s) URL a masked link named by its host, the rest escaped."""
    out, at = [], 0
    for found in URL_PATTERN.finditer(text):
        url = trim_url(found.group(0))
        host = url.split("/")[2] if url.count("/") >= 2 else url
        target = url.replace("(", "%28").replace(")", "%29")
        out.append(escape_markdown(text[at:found.start()]) + f"[{escape_markdown(host.removeprefix('www.'))}]({target})")
        at = found.start() + len(url)
    out.append(escape_markdown(text[at:]))
    return " ".join("".join(out).split())


def _post_card(interaction: Interaction, closest: str, url: Optional[str] = None, note: Optional[str] = None,
               more: Optional[list] = None, others: bool = True) -> None:
    """The card's image (in an embed with its series, created date, notes... when it has data) and any ambiguity;
    url: an image other than today's (/query as_of); note: a line above it (a guess, a rename); more: buttons after
    'Card page'; others: False leaves out the ambiguity line (a search result)."""
    url, page = url or card_repo.get_card_url(closest), card_repo.site_url(closest)
    links = ([("Card page", page)] if page else []) + (more or []) or None
    card = _stats_card(closest)
    shown = getattr(card, "display_name", None) if card else None
    subseries = getattr(card, "subseries", None) if card else None
    found = card_repo.site_ids.get(basename(card_repo.git_files.get(closest, "")).lower())
    ban = card_repo.banned.get(found[0]) if found else None   # "": banned, no reason given
    extra = [("Banned in constructed" + (f": {escape_markdown(ban)}" if ban else "")) if ban is not None else "",
             f"Same card as {card.duplicate_of}" if card and getattr(card, "duplicate_of", None) else "",
             getattr(card, "note", None) or "" if card else ""]
    arts = art_list(getattr(card, "art", None)) if card else []   # a card's artwork sources
    extra += [f"Artwork source{f' #{i}' if len(arts) > 1 else ''}: {art_text(source)}" for i, source in enumerate(arts, 1)]
    if card:                                            # every card with data: an embed
        extra.insert(0, " · ".join(s for s in (card.series, subseries) if s))      # "Series · Subseries"
        extra.append(_created(card))
        embed = Embed(title=shown or card.name, url=page, description="\n".join(e for e in extra if e) or None,
                      color=int(found[1][1:], 16) if found and found[1] else None)
        embed.set_image(url=url)
        queue_message(interaction, note, embed=embed, links=links)
    else:
        queue_message(interaction, f"{note}\n{url}" if note else url, links=links)

    # Notify if name is ambiguous
    options = card_repo.other_cards(closest) if others else None
    if options:
        queue_message(interaction, "Ambiguous name found. If this wasn't the card you wanted, try:\n" + "\n".join(options))


def _created(card) -> str:
    """'Created <date>' ('Created before 2020': a physical card photo's), or "" when the card has none."""
    created = getattr(card, "created", None) if card else None
    if not created:
        return ""
    return f"Created before {created['before']}" if created.get("before") else f"Created {created['date']}"


# ========================
# /query as_of
# ========================
def parse_as_of(text: str, today: date) -> tuple:
    """
    An as_of date, read in TIMEZONE.

    Args:
        text: The date, YYYY-MM-DD
        today: Today in TIMEZONE

    Returns:
        (the day, its end as epoch seconds, "") or (None, 0.0, why not)
    """
    found = AS_OF_PATTERN.match(text.strip())
    try:
        day = date(int(found.group(1)), int(found.group(2)), int(found.group(3))) if found else None
    except ValueError:                                   # 2026-02-30, month 13...
        day = None
    if day is None:
        return (None, 0.0, "That isn't a date: use YYYY-MM-DD, e.g. 2026-02-01.")
    if day > today:
        return (None, 0.0, f"{day.isoformat()} is in the future (today is {today.isoformat()}, {TIMEZONE.key}).")
    return (day, datetime.combine(day + timedelta(days=1), dt_time(0), tzinfo=TIMEZONE).timestamp(), "")


def version_at(versions: list, end: float) -> Optional[int]:
    """Index of the latest version (oldest first) started before end (_since); None when all are later."""
    found = None
    for i, card in enumerate(versions):
        if _since(card) < end:
            found = i
    return found


def _since(card) -> float:
    """When a version starts: its `version` record's from (a duplicate dropped, its data kept: card_history.carry),
    else its timestamp."""
    return version_start(card)[0] or 0.0


def renamed_into(old_stats: dict, stats: dict) -> dict:
    """{card name: the names renamed into it}, along the archive tags' renamed_to chains; a name that is a card again
    keeps its own history. As TTSCardMaker site/build/build_site.py renamed_into (0.1 ms: not cached)."""
    to = {}
    for name, versions in old_stats.items():
        tag = getattr(versions[len(versions) - 1], "archived", None) if versions and name not in stats else None
        if isinstance(tag, dict) and isinstance(tag.get("renamed_to"), str) and tag["renamed_to"] != name:
            to[name] = tag["renamed_to"]
    into = {}
    for name in to:
        seen, end = {name}, to[name]
        while end in to and end not in seen:
            seen.add(end)
            end = to[end]
        into.setdefault(end, []).append(name)
    return into


def rename_end(name: str, archived: dict, cards: dict) -> tuple:
    """(where name's renamed_to chain over archived ends: a card of today, else the name it stops at; its last tag)."""
    target, seen, tag = name, set(), {}
    while target not in cards and target in archived and target not in seen:
        seen.add(target)
        tag = getattr(archived[target], "archived", None) or {}
        target = tag.get("renamed_to") or ""
    return target, tag


def history_of(name: str) -> list:
    """name's old versions: those of the names renamed into it (by start), then its own old_stats. The card data keeps
    each name's apart; were it to carry them across a rename itself, they would count twice."""
    from commands.psd_analyzer import stats_db
    old = stats_db.old_stats
    carried = [v for n in renamed_into(old, stats_db.stats).get(name, ()) for v in old.get(n) or []]
    return sorted(carried, key=_since) + list(old.get(name) or [])


def _day(stamp) -> str:
    """A stamp's date in TIMEZONE."""
    if not stamp:
        return "an unknown date"
    return datetime.fromtimestamp(stamp, TIMEZONE).date().isoformat()


def _approx(card) -> str:
    """Said of legacy versions (no blob): their dates can't be checked against git."""
    known = bool(getattr(card, "timestamp", 0.0))
    return " (date approximate)" if known and not getattr(card, "blob_sha", None) else ""


def archived_text(tag: dict) -> str:
    """'archived on <date> (PSD deleted in <commit>)', or moved to MDW/...; 'by' for a backfill (deleted earlier)."""
    commit = tag.get("commit")
    gone = f"PSD moved to {tag['moved_to'].rsplit('/', 1)[0]}" if tag.get("moved_to") else "PSD deleted"
    deleted = f"{gone} in {commit[:7]}" if commit else gone
    if tag.get("renamed_to"):
        deleted += f", renamed to {tag['renamed_to']}"
    return f"archived {'by' if tag.get('backfill') else 'on'} {_day(tag.get('at'))} ({deleted})"


def history_match(query: str) -> Optional[tuple]:
    """(registry file name or None, card name) for query, archived cards included (their PNG may be gone; a renamed
    one's name finds its card of today, as /query): /query as_of."""
    found = _history_lookup(query)
    return found[:2] if found else None


def _history_lookup(query: str) -> Optional[tuple]:
    """history_match's (key, name), and whether it was a guess."""
    from commands.psd_analyzer import card_name, stats_db
    try:
        records = stats_db.archived()
    except RuntimeError:                                 # /update_stats writing meanwhile
        records = {}
    archived = {card_repo._normalize_card_name(name): name for name in records}
    key = card_repo._normalize_card_name(query)
    guess = key not in card_repo.git_files and key not in archived
    if guess:
        key = card_repo.closest(key, card_repo.card_keys + list(archived))     # /query's guess
        if not key:
            return None
    if key in card_repo.git_files:
        return (key, _stats_name(card_name(card_repo.git_files[key])), guess)
    name = archived[key]
    end = rename_end(name, records, stats_db.stats)[0]   # renamed: its card of today, as /query
    now = card_repo._key_of(end) if end in stats_db.stats else None
    return (now, end, guess) if now else (None, name, guess)


def _query_as_of(interaction: Interaction, query: str, as_of: str) -> None:
    """
    /query as_of: the card at the end of that day in TIMEZONE. Its versions are history_of's (oldest first) then the
    current card (a variant picture's after its picture 1's from before them); each runs from its start (_since) to
    the next one's, the last of an archived card to its archive.

    Args:
        interaction: Discord interaction
        query: Card name to search for
        as_of: The date, YYYY-MM-DD
    """
    from commands.psd_analyzer import _format_metadata, stats_db
    day, end, why = parse_as_of(as_of, datetime.now(TIMEZONE).date())
    if why:
        queue_message(interaction, why)
        return
    found = _history_lookup(query)
    if found is None:
        print(f"Search miss: /query {query!r} as_of")
        queue_message(interaction, "No card found!")
        return
    key, name, guess = found
    shown = _label(key) if key else name                # its printed title, as /query
    title = lambda n: getattr(stats_db.stats.get(n), "display_name", None) or n
    label = f"**{shown}**"
    if guess:
        print(f"Search guess: /query {query!r} as_of -> {shown}")
    current = stats_db.stats.get(name)
    copy = current is not None and picture_only(current)
    if copy:
        # a copy: its original's history (a variant picture: its own, below; a marked PSD: its own)
        label = f"**{shown}** (same card as {title(current.duplicate_of)})"
        name = current.duplicate_of
        current = stats_db.stats.get(name)
    label = f"Closest match: {label}" if guess else label
    versions = history_of(name)
    if current is not None:
        versions.append(current)
    if not versions:
        queue_message(interaction, f"{label} has no stored card data.")
        return
    picture1, theirs = getattr(current, "variant_of", None), []
    starts = [t for t in map(_since, versions) if t]
    if picture1 and starts:          # a variant picture: before its own, its picture 1's (the same card then, owner 10-25)
        theirs = [v for v in history_of(picture1) if 0 < _since(v) < min(starts)]
        versions = theirs + versions
    index = version_at(versions, end)
    if index is not None and index < len(theirs):
        label = f"{label} (same card as {title(picture1)})"
    head = f"{label} as of {day.isoformat()} (end of day, {TIMEZONE.key}): "
    if index is None:
        _before_versions(interaction, head, key, versions[0], end, own=not copy and not theirs)
        return
    card = versions[index]
    which = f"version {index + 1} of {len(versions)}"
    since = f"from {_day(_since(card))}{_approx(card)}"
    tag = None if current is not None else getattr(versions[len(versions) - 1], "archived", None)
    if tag and index + 1 == len(versions) and end > (tag.get("at") or 0):     # no at: archived after its last version
        line = f"{head}{archived_text(tag)}. Its last version ({which}), {since}:"
    elif card is current:
        line = f"{head}the current card ({which}), {since}."
    else:
        until = ""
        if index + 1 < len(versions):
            until = f" until {_day(_since(versions[index + 1]))}"
        elif tag:
            until = f" until it was {archived_text(tag)}"
        line = f"{head}{which}, {since}{until}."
    line = f"{line}\n{AS_OF_EDITS_NOTE}"

    if card is current and key:                          # the current card: its image of that day
        url, said = _image_at(card_repo.git_files.get(key), end, card.timestamp)
        queue_message(interaction, f"{line}\n{said}" if said else line)
        _post_card(interaction, key, url)
        return
    page = card_repo.site_url(key) if key else None      # an older version: its stored data, its image of that day
    links = [("Card page", page)] if page else []
    pngs = [card_repo.git_files.get(key)] if copy or picture1 else []      # its own: its PSD's PNG is another picture
    if card.path and not (picture1 and index >= len(theirs)):
        pngs.append(_pngs_beside(card.path)[-1])
    path, found = next((at for at in (_png_at(png, end) for png in pngs) if at[1]), (None, None))
    picture = {}
    if found is not None:
        url = raw_url_at(card_repo.repository, path, found[0])
        links.append((f"Image ({_day(found[1])})", url))
        picture["embed"] = Embed(title=shown, url=page).set_image(url=url)
    queue_message(interaction, f"{line}\n```{_format_metadata(card, name)}```", links=links or None, **picture)


def _png_at(png: Optional[str], end: float) -> tuple:
    """A PNG before end under the name it had that day: (path, repo_history.commit_before of it), or (None, None)."""
    path, found = png, None
    while path and (found := commit_before(card_repo.repository, path, end)) is None:
        path = renamed_from(card_repo.repository, path)
    return (path, found) if found else (None, None)


def _pngs_beside(psd: Optional[str]) -> list:
    """The PNG beside a version's PSD as spelled there, then as the registry spells it when only the letter case
    differs (Grand_Doomer.png beside grand_doomer.psd; a case-only rename since)."""
    png = splitext(psd or "")[0] + ".png"
    known = card_repo.git_files.get(basename(png).lower(), "")
    return list(dict.fromkeys([png] + ([known] if known.lower() == png.lower() else [])))


def _before_versions(interaction: Interaction, head: str, key: Optional[str], first, end: float, own: bool) -> None:
    """
    as_of before the oldest stored version: the card's picture that day from the card repo (the PNG beside its oldest
    version, else today's PNG; never a file missing that day) with its Card page, else the sentence, its Created date
    and the Card page.
    Archived cards (no key): the sentence alone.

    Args:
        interaction: Discord interaction
        head: The reply's start ("**name** as of <day> (end of day, <zone>): ")
        key: The card's registry file name, or None
        first: Its oldest stored version
        end: The as_of moment
        own: Whether the versions are the card's own (not a copy's original's, nor a variant's picture 1's)
    """
    oldest = f"the oldest is from {_day(_since(first))}{_approx(first)}"
    if key is None:
        queue_message(interaction, f"{head}no stored version is that old; {oldest}.")
        return
    pngs = (_pngs_beside(first.path) if own and first.path else []) + [card_repo.git_files.get(key)]
    pngs = list(dict.fromkeys(p for p in pngs if p))     # its oldest version's first: today's may be a moved-back file
    for png in pngs:
        found = commit_before(card_repo.repository, png, end, present=True)
        if found is not None:                            # that day's PNG, never today's: the data is not that old
            queue_message(interaction, f"{head}no stored card data is that old; {oldest}. "
                                       f"Its picture that day (from {_day(found[1])}):")
            _post_card(interaction, key, raw_url_at(card_repo.repository, png, found[0]))
            return
    created, page = _created(_stats_card(key)), card_repo.site_url(key)   # its page lists its pictures
    queue_message(interaction, f"{head}no stored version is that old; {oldest}." + (f" {created}." if created else ""),
                  links=[("Card page", page)] if page else None)


def _image_at(png: Optional[str], end: float, read: float) -> tuple:
    """
    The current card's image as of end (a carried start reaches back before today's PNG): the newest commit of its PNG
    before end, from the history clone (repo_history.commit_before), under the name it had that day.

    Args:
        png: The card's PNG path
        end: The as_of moment
        read: When the card's PSD was read (its timestamp): without the clone, a day before it says it can't tell

    Returns:
        (raw url, or None for today's image; a line saying which image it is, or "" when it is today's and that day's)
    """
    path, found = _png_at(png, end)
    if found is None:
        return (None, "Image: today's (that day's is not known)." if end <= (read or 0.0) else "")
    sha, at, later = found
    if not later or path != png and blob_at(sha, path) == card_repo.blobs.get(png):   # only renamed since
        return (None, "")
    return (raw_url_at(card_repo.repository, path, sha), f"Image: as of {_day(at)} (it has changed since).")


def search_link(route: str, text: str) -> str:
    """The website's search for text (route: cards, rules); a long paste cut at a word end to fit URL_MAX."""
    head = f"{SITE_URL}/#/{route}?q="
    if len(head + quote(text)) <= URL_MAX:
        return head + quote(text)
    room, n = URL_MAX - len(head + quote('"')), 0
    while room >= len(quote(text[n])):                  # quote() encodes each character on its own
        room, n = room - len(quote(text[n])), n + 1
    cut = text[:n]
    if text[n] != " " and " " in cut:                   # at a word end
        cut = cut[:cut.rfind(" ")]
    cut = cut.rstrip()
    return head + quote(cut + '"' * (text.endswith('"') and cut.count('"') % 2))   # a cut "phrase" closed


def respelled_link(route: str, text: str) -> tuple:
    """A respelled search's button: its text on the website (a button's label: at most 80 characters)."""
    label = f"'{text}' on the website"
    return (label if len(label) <= 80 else "The suggested search on the website", search_link(route, text))


def query_ability(interaction: Interaction,
                  ability: str,
                  limit: int = -1) -> None:
    """
    Query cards by ability text or column values (excludes rulebook entries).

    Supports multiple query types:
    - Text search: "damage", "draw"
    - Numeric comparisons: "hp>5", "stars<=3", "def==10"
    - String exact match: "type==creature", "subtype==attack"
    - String contains: "type~aux", "series~kirby"
    - Combinations: "type==creature & hp>7"

    Args:
        interaction: Discord interaction
        ability: Search query string
        limit: Maximum number of results to display (-1 for all)
        filter_raids: Whether to filter out raid cards

    Note:
        This function does not search rulebook entries.
    """
    if card_repo.cards_dff.empty:
        queue_message(interaction, "No card data yet. Run `/update_stats` first.")
        return

    results = _search(interaction, ability)
    if results is None:
        return

    total_results = len(results)
    results_to_show = total_results if limit < 0 else min(limit, total_results)

    text = typed(ability, quotes=True).strip()
    links = [("All results on the website", search_link("cards", text))]
    if not total_results:                                # one reply: the website's "did you mean", each a Card page
        names = []
        for label, title in card_repo.suggest(text):
            page, title = card_repo.site_url(card_repo._key_of(label) or ""), escape_markdown(title)
            names.append(f"[{title.replace('[', '(').replace(']', ')')}](<{page}>)" if page else title)
        fix = card_repo.respelled(text)                  # 'peircing': piercing's cards
        said = f" Did you mean '{fix[0]}' ({fix[1]} card{'s' * (fix[1] != 1)})?" if fix else ""
        more = f"\n{'Or one of these cards' if fix else 'Did you mean'}: {', '.join(names)}?" if names else ""
        links = [respelled_link("cards", fix[0])] + links if fix else links
        queue_message(interaction, f"No cards match '{ability}'.{said}{more}", links=links)
        return

    found = f"Found {total_results} result{'s' * (total_results != 1)} for '{ability}'!"
    if results.attrs.get("series"):                       # a term no card has: a series', type's or term's cards
        found = "".join(f"{series_note(n)}.\n" for n in results.attrs["series"]) + found
    if results.attrs.get("near"):                         # no card has the text: the closest abilities
        found = f"No card has the text '{ability}'; " + (f"{total_results} cards have a similar ability, closest first:"
                                                           if total_results > 1 else "1 card has a similar ability:")
    rows = _site_order(results, ability)[:results_to_show]
    shown = [name for name, _ in rows]
    done = f"Displayed {results_to_show} of {total_results} result{'s' * (total_results != 1)} for '{ability}'."
    if len(shown) > 1:
        post_grids(interaction, shown, found, done, links, labels=[title for _, title in rows])
        return

    note = f"{found}\n{done}" if results_to_show < total_results else found
    key = card_repo._normalize_card_name(shown[0]) if shown else ""
    key = key if key in card_repo.git_files else key.replace("_", " ")
    if key in card_repo.git_files:                       # one card: as /query posts it
        _post_card(interaction, key, note=note, more=links, others=False)
    else:                                                # limit 0, or its PNG not in the tree: its name
        queue_message(interaction, "\n".join([note, *shown]), links=links)


def _site_order(results: DataFrame, query: str) -> list:
    """(name, printed title) per result, in the website's order: a card whose title, name, website name/alias or old name
    is the query first (search.js exactFirst), then A-Z by title (grid.js nameKey). Near matches keep their order
    (closest first)."""
    norm = lambda text: WEB_NORM.sub("", text.lower())
    query = typed(query, quotes=True).strip()
    query = norm(query[1:-1] if len(query) > 1 and query[0] == query[-1] == '"' else query)
    titles, edits, was = results.get("display_name", [None] * len(results)), card_repo._edit_names[1], card_repo._was
    rows = []
    for label, title in zip(results.index, titles):
        name = basename(label)                           # index: the card's name
        title = title if isinstance(title, str) and title else name
        spellings = (title, name, *edits.get(CardAuthors.key(name), ()), *was.get(name, ()))   # Card Edits names, aliases
        rows.append((not (query and query in map(norm, spellings)), title.lower(), title, name))
    if not results.attrs.get("near"):
        rows.sort()
    return [(name, title) for _, _, title, name in rows]


def post_grids(interaction: Interaction, names: list, first: str, last: str, links: Optional[list] = None,
               labels: Optional[list] = None) -> None:
    """
    Many cards as grid images (card_grid), one per message with its cards listed (number, name, website page): one
    message per PER_GRID cards instead of one per card. first heads the first message, last ends the last (with links).
    labels: what each card is listed as (its printed title), else its name.
    """
    from commands.card_grid import PER_GRID, THUMB_W, grids, prune

    cards, lines, tag = [], [], card_repo.thumb_tag
    for number, (name, label) in enumerate(zip(names, labels or names), 1):
        key = card_repo._normalize_card_name(name)
        path = card_repo.git_files.get(key) or card_repo.git_files.get(key.replace("_", " "))
        page = card_repo.site_url(key)
        blob = card_repo.blobs.get(path, "") if path else ""
        thumb = f"{SITE_URL}/thumbs/{blob[:16]}-{THUMB_W}-{tag}.avif" if blob and tag else ""
        pinned = bool(blob and pinned_ref(card_repo.repository, path, blob))   # a branch link can lag (CDN): not cached
        cards.append((f"{number}. {label}", card_repo.get_card_url(name) if path else None, blob, thumb, pinned))
        shown = escape_markdown(label).replace("[", "(").replace("]", ")")
        lines.append(f"**{number}.** [{shown}](<{page}>)" if page else f"**{number}.** {shown}")
    for at, image in enumerate(grids(cards)):
        text = "\n".join(lines[at * PER_GRID:(at + 1) * PER_GRID])
        if at == 0:
            text = f"{first}\n{text}"
        end = at == (len(cards) - 1) // PER_GRID
        if end and len(text) + len(last) < MAX_CONTENT:
            text, last = f"{text}\n{last}", ""
        kwargs = {"links": links} if end and links and not last else {}
        queue_file(interaction, File(BytesIO(image), filename=f"cards-{at + 1}.jpg"), content=text, **kwargs)
    if last:
        queue_message(interaction, last, links=links)
    if card_repo.blobs:
        prune(set(card_repo.blobs.values()))


def query_ability_num_occur(interaction: Interaction, ability: str) -> None:
    """
    Query the number of cards matching an ability.

    Args:
        interaction: Discord interaction
        ability: Ability search query
    """
    if card_repo.cards_dff.empty:
        queue_message(interaction, "No card data yet. Run `/update_stats` first.")
        return

    results = _search(interaction, ability)
    if results is None:
        return
    n = len(results)
    if results.attrs.get("series"):
        queue_message(interaction, "".join(f"{series_note(x)}.\n" for x in results.attrs["series"])
                      + f"Found {n} card{'s' * (n != 1)} matching '{ability}'.")
    elif results.attrs.get("near"):
        queue_message(interaction, f"No card has '{ability}'; {n} card{'s have' if n > 1 else ' has'} a similar ability.")
    else:
        queue_message(interaction, f"Found {n} card{'s' * (n != 1)} matching '{ability}'.")


def _search(interaction: Interaction, ability: str) -> Optional[DataFrame]:
    """/query_ability's search; a query it can't run is answered here (None). Misses are logged, for aliases."""
    notes = []
    try:
        results = card_repo.ability_search_engine(ability.strip().lower(), notes=notes)
    except QueryError as e:
        print(f"Search error: /query_ability {ability!r}")
        queue_message(interaction, str(e))
        return None
    if results.empty:
        print(f"Search miss: /query_ability {ability!r}")
    elif notes:                                           # each term found by series' words (series_note)
        results.attrs = {**results.attrs, "series": notes}
    return results


def query_rulebook(interaction: Interaction,
                   search_text: str,
                   limit: int = -1) -> None:
    """
    Search the rulebook: the matching lines under their chapter names, chapters with the text at a word start first.

    Args:
        interaction: Discord interaction
        search_text: Text to search for in rulebook
        limit: Maximum number of chapters to show (-1 for all)
    """
    if card_repo.rulebook_dff.empty:
        queue_message(interaction, "No card data yet, or no rulebook chapters. Run `/update_stats` first.")
        return
    text = " ".join(typed(search_text).split())
    if not text:
        queue_message(interaction, "Give a word or phrase to search the rulebook for.")
        return

    find, said, link, note = text, f"'{text}' is", text, ""
    book = card_repo.rulebook_search_engine("")["ability"]
    tag = x_row(text, book)
    dur = not tag and duration_rule(text, book)
    if tag and not card_repo.rulebook_search_engine(tag[1]).empty:
        if tag[3]:                                   # '(1GCD)': its row's lines first ((XGCD) | Global cooldown...)
            find, said = (tag[1], tag[0]), f"'{tag[0]}' (its row {tag[1]}, with {tag[2]}) is"
        else:                                        # '(2PG)': the book's (XPG) row
            find = link = tag[1]
            said = f"'{tag[0]}' is not printed in the rulebook; its row {tag[1]}, with {tag[2]}, is"
    elif dur and not card_repo.rulebook_search_engine(STATUS_RULE).empty:   # '2T1 Stuffed': the rule's line first
        word, says, rest = dur
        said = f"'{word}' is not printed in the rulebook; its rule {STATUS_RULE} ({says})"
        if rest and not card_repo.rulebook_search_engine(rest).empty:
            find, said = (STATUS_RULE, rest), f"{said} and '{rest}' are"
        else:
            find, said, note = STATUS_RULE, f"{said} is", f" (no line has '{rest}')" if rest else ""
    elif abbr := book_abbreviation(text, card_repo.rulebook_dff):   # 'OS': as a word, not in 'most'
        find, said = Whole(text, abbr[1]), f"'{text}' ({abbr[0]}) is"
    pages = rulebook_lines(card_repo.rulebook_search_engine(find), find)
    if dur:                                          # the rule's page first
        pages.sort(key=lambda page: not any(STATUS_RULE.lower() in line.lower() for _, ls in page[1] for line in ls))
    part = ban_list_part(card_repo.banlist, text)
    if part:                                         # its name: all of it; a group's heading: that group's cards (x6)
        n = next((n for name, _, n in pages if name == BAN_LIST), 0)
        pages = [page for page in pages if page[0] != BAN_LIST] + [(BAN_LIST, part, n or 1)]
    links = [("Rulebook on the website", search_link("rules", link))]
    lead, place = _term_first(text, pages if limit < 0 else pages[:limit])
    apart = None
    if not pages:
        said, page = _card_pointer(text)                 # a card's name: its card ('Enfeebled')
        if not lead and not said:                        # 'cooldown negated': the lines with both words
            apart, pages = rulebook_words_apart(card_repo.rulebook_dff, text)
    shown = pages if limit < 0 else pages[:limit]
    if not pages:
        print(f"Search {'term' if lead else 'miss'}: /query_rulebook {text!r}")
        links += [("Card page", page)] if page else []
        fix = card_repo.book_respelled(text) if find == text else None     # 'defence': defense's lines
        if fix:
            n = sum(k for *_, k in fix[1])
            said = f" Did you mean '{fix[0]}' ({n} line{'s' * (n != 1)})?{said}"
            links = [respelled_link("rules", fix[0])] + links
        queue_message(interaction, f"{lead}No rulebook lines match '{text}'.{said}", links=place + links)
        return
    count = sum(n for *_, n in pages)
    chapters = sum(name != BAN_LIST for name, *_ in pages)
    where = [f"{chapters} rulebook chapter{'s' if chapters != 1 else ''}"] if chapters else []
    if chapters < len(pages):                        # the ban list: its own link
        where.append(f"the {BAN_LIST}")
        if not chapters:
            links = []
        if any(name == BAN_LIST for name, *_ in shown):     # last: a limit cuts it first
            links.append((BAN_LIST, f"{SITE_URL}/#/rules/banlist"))
    lines = f"{count} line{'s' if count != 1 else ''} of {' and '.join(where)}"
    head = (f"No rulebook line has '{text}' together; {lines} {'have' if count != 1 else 'has'} all its words" if apart else
            f"{lead}{said} on {lines}{note}")
    head += f" (showing {len(shown)} chapters):" if len(shown) < len(pages) else ":"
    blocks = [head] + [f"**{name}{f' · {title}' if title else ''}**"
                       + "".join(f"\n- {_bold(render_type_tokens(line, escape=True), apart or find)}" for line in lines)
                       for name, groups, _ in shown for title, lines in groups]
    messages = [blocks[0]]
    for block in blocks[1:]:                         # whole sections per message while they fit
        if len(messages[len(messages) - 1]) + len(block) + 2 <= BREAK_LEN:
            messages[len(messages) - 1] += "\n\n" + block
        else:
            messages.append(block)                   # a page longer than a message: the dispatch splits it
    for i, message in enumerate(messages):
        queue_message(interaction, message, links=place + links if i == len(messages) - 1 else None)


def _card_pointer(text: str) -> tuple:
    """(a line '**Enfeebled** is a debuff card: /query Enfeebled', its card page) when text is exactly a card's name,
    printed title, alias or old name (never an icon, MDW/The Morgue or MDW/Unfinished: NOT_CARDS); else ("", None)."""
    key, how, old = card_repo.lookup(text)
    if how not in ("exact", "renamed") or card_repo.git_files.get(key, "").startswith(NOT_CARDS):
        return "", None
    name = escape_markdown(_label(key))
    was = f" (renamed from {escape_markdown(old)})" if how == "renamed" else ""
    kind = KIND_WORDS.get(getattr(_stats_card(key), "card_type", None), "a card")
    return f"\n**{name}**{was} is {kind}: /query {name}", card_repo.site_url(key)


def x_row(text: str, book) -> Optional[tuple]:
    """
    A numbered timing tag's X row, and whether the book (its pages' text) prints the tag whole ('(2PG)' never; '2pg'
    is not (2PGT)'s) (TTS Global.lua xTag, app.js bookTag).

    Returns:
        ('(2PG)', '(XPG)', 'X = 2', False), ('(-1/3CD)', '(Y/XCD)', 'Y = -1 and X = 3', False), or None
    """
    found = TIMING_TAG.fullmatch(text)
    if not found:
        return None
    y, x, end = found.groups()
    tag = text.strip("()")
    whole = compile(r"(?<![\w/-])" + escape(tag) + r"(?![a-z])", IGNORECASE)
    printed = any(whole.search(str(page)) for page in book)
    return (f"({tag.upper()})", f"({'Y/' if y else ''}X{end.upper()})", f"Y = {y} and X = {x}" if y else f"X = {x}",
            printed)


def duration_rule(text: str, book) -> Optional[tuple]:
    """
    A status duration typed as cards print it that the book (its pages' text) never prints as a whole word ('2T1';
    '5T1' it does; the 2T in E2T is no word), read by the Status Effects rule [X]T[Y] (TTS Global.lua listPages, app.js
    bookDuration). The other typed words stay, as a phrase.

    Returns:
        ('2T1', 'X = 2 turns, Y = 1 stack', 'Stuffed'), ('2T', 'X = 2 turns', ''), or None
    """
    words = text.split()
    whole = lambda w: compile(r"(?<![a-z0-9])" + w + r"(?![a-z0-9])", IGNORECASE)
    at = [i for i, w in enumerate(words) if DURATION.fullmatch(w) and not any(whole(w).search(str(p)) for p in book)]
    if not at:
        return None
    x, y = DURATION.fullmatch(words[at[0]]).groups()
    says = f"X = {x} turn{'s' * (int(x) != 1)}" + (f", Y = {y} stack{'s' * (int(y) != 1)}" if y else "")
    return words[at[0]].upper(), says, " ".join(w for i, w in enumerate(words) if i not in at)


class Whole(str):
    """Typed text found only as any of words, whole (no letter beside; any case) (book_abbreviation)."""
    def __new__(cls, text: str, words: tuple):
        self = super().__new__(cls, text)
        self.words = words
        return self


def book_abbreviation(text: str, pages: DataFrame) -> Optional[tuple]:
    """
    text, any case, as an abbreviation the Abbreviations chapter defines ('SP = Star Points.', '(OS) = On summon.'),
    read from pages (rulebook_dff) (app.js bookAbbr).

    Returns:
        ('Defense stat', ('DEF', 'Defense')): its meaning, and the words that find it: itself, and its meaning's word it
        starts; None (no such chapter or line: as before)
    """
    titles = pages.get("title")
    book = "" if titles is None else next((str(t) for t, title in zip(pages["ability"], titles)
                                           if squash(str(title)) == "abbreviations"), "")
    for abbr, meaning in ABBREVIATION.findall(book):
        if len(abbr) > 1 and abbr.lower() == text.lower():
            low = abbr.lower()
            starts = (w for w in split(r"[^A-Za-z]+", meaning) if w.lower().startswith(low) and w.lower() != low)
            return meaning.strip(), (abbr, *starts)
    return None


def rulebook_lines(pages: DataFrame, text: str) -> list:
    """
    The lines of each page holding text (any case; a tuple: any of its texts, the first one's sections and lines first),
    cut to SNIPPET around it, under their sections (db/rulebook.json's; the ban list and an older file: all under the
    page). A section titled text, or whose title alone in it holds it: its first lines (OPENING characters), then its
    later lines holding text. The page's own title is not a line; when only it holds the text, the page's first lines.

    Returns:
        [(page name, [(section title or "", [lines])], lines holding text)], the most lines with the text at a word start
        first ("ring" before "during"), then the most lines, then by name, the ban list last; a match across a line
        break: that passage
    """
    found, pattern = [], compile(_book_pattern(text), IGNORECASE)      # either quotes find both; nme N.M.E.
    start = compile(r"(?<![a-z])(?:" + pattern.pattern + ")", IGNORECASE)   # no letter just before: "ring", not "during"
    lead = compile(_book_pattern(text[0]), IGNORECASE) if isinstance(text, tuple) else None
    none = [None] * len(pages)
    for name, ability, title, secs in zip(pages.index, pages["ability"], pages.get("title", none), pages.get("sections", none)):
        rows = [BULLET.sub("", " ".join(line.split())) for line in str(ability).split("\n")]
        hits = [i for i, line in enumerate(rows) if _book_at(pattern, line) is not None]
        if not isinstance(secs, list):               # no sections: the lines under the page
            held = [rows[i] for i in hits] or [" ".join(str(ability).split())]     # none: the text runs over a line break
            if lead:
                held.sort(key=lambda line: not lead.search(line))
            found.append((name, [("", [_cut(line, text) for line in held])], held))
            continue
        own = int(bool(rows) and rows[0] == title)   # the page's "# Title" line
        groups = _section_groups(rows, secs, [i for i in hits if i >= own], text, pattern, own, lead)
        if not groups:                               # the text runs over a line break
            groups = [("", [_cut(" ".join(str(ability).split()), text)])]
        held = [rows[i] for i in hits if i >= own] or [rows[i] for i in hits] or groups[0][1]
        found.append((name, groups, held))
    starts = lambda page: sum(_book_at(start, line) is not None for line in page[2])
    found.sort(key=lambda page: (page[0] == BAN_LIST, -starts(page), -len(page[2]), str(page[0]).lower()))   # bans last
    return [(name, groups, len(held)) for name, groups, held in found]


def rulebook_words_apart(pages: DataFrame, text: str) -> tuple:
    """
    The lines of pages holding every word of text in any order (SMALL_WORDS aside), each where a word starts, an
    abbreviation whole or as its meaning's word (book_abbreviation: SP, never 'spent'), one of 1 or 2 letters whole, a
    number whole and never the list's own (_unnumbered); section titles are no lines (app.js bookApart).

    Returns:
        (its words as one regex, for _bold; rulebook_lines' [(page name, [(section title or "", [lines])], lines)], the
        most lines first, a line whose cut would lose a word whole); (None, []) for fewer than 2 words or no line
    """
    words = [w for w in dict.fromkeys(text.lower().split()) if w not in SMALL_WORDS]
    if len(words) < 2:
        return None, []
    words = [Whole(w, abbr[1]) if (abbr := book_abbreviation(w, pages)) else Whole(w, (w,)) if search(r"^[a-z]{1,2}$", w)
             else w for w in words]
    each = [compile((r"(?<![a-z\d.])" if w[0].isdigit() else "(?<![a-z])") + f"(?:{_book_pattern(w)})"
                    + (r"(?!\.?\d)" if w[-1].isdigit() else ""), IGNORECASE) for w in words]
    either = compile(f"(?!^{LIST_NUMBER.pattern})(?:" + "|".join(word.pattern for word in each) + ")", IGNORECASE)
    found, none = [], [None] * len(pages)

    def holds(line: str) -> bool:
        line = _unnumbered(line)
        return all(_book_at(word, line) is not None for word in each)

    for name, ability, title, secs in zip(pages.index, pages["ability"], pages.get("title", none), pages.get("sections", none)):
        rows = [BULLET.sub("", " ".join(line.split())) for line in str(ability).split("\n")]
        secs = secs if isinstance(secs, list) else []
        heads = {s for s, *_ in secs} | ({0} if rows[0] == title else set())
        hits = [i for i, line in enumerate(rows) if i not in heads and holds(line)]
        if hits:
            of = {i: sec for sec in secs for i in range(sec[0], sec[1])}       # nested: the innermost
            groups = [(sec[2] if sec else "", [cut if holds(cut := _cut(rows[i], either)) else rows[i] for i in run])
                      for sec, run in groupby(hits, key=of.get)]
            found.append((name, groups, len(hits)))
    found.sort(key=lambda page: (-page[2], str(page[0]).lower()))
    return (either, found) if found else (None, [])


def _unnumbered(line: str) -> str:
    """line without its list's own numbers: the one it starts with, and those counting on from it (8. Health 9. Defense;
    app.js unnumbered)."""
    own = LIST_NUMBER.match(line)
    while own:
        line = line[:own.start()] + line[own.end():]
        own = own[1].isdigit() and search(rf"(?<=\s)({int(own[1]) + 1})[.)]\s", line)
    return line


def _section_groups(rows: list, secs: list, hits: list, text, pattern, own: int, lead=None) -> list:
    """rulebook_lines' [(section title or "", [lines])] for a page's rows: hits under their sections, in book order (lead's
    sections and lines first); a section titled text (a tuple: its last), or whose title alone in it holds it: _opening,
    its later hits, "…" where lines are left out."""
    of = {i: k for k, (s, e, *_) in enumerate(secs) for i in range(s, e)}     # nested: the innermost
    starts = {s: k for k, (s, *_) in enumerate(secs)}
    if not hits and own and pattern.search(rows[0]):  # only the page's title: its first section, or the lines before one
        first = next((i for i in range(own, len(rows)) if rows[i]), None)
        if first is None:
            return []
        if first not in starts:
            end = min([s for s in starts if s > first] + [len(rows)])
            lines, seen = _opening(rows[first:end], text, pattern)
            return [("", lines + ["…"] * _rest(rows, first + seen, end))]
        hits = [first]
    runs, opened = [], set()
    for i in hits:                                   # runs of hits in one section
        k = of.get(i)
        if not runs or runs[-1][0] != k:
            runs.append((k, []))
        runs[-1][1].append(i)
    groups, typed_key = [], _title_key(text[-1] if isinstance(text, tuple) else text)
    ordered = (lambda run: sorted(run, key=lambda i: not lead.search(rows[i]))) if lead else (lambda run: run)
    for k, run in runs:
        if k is None:
            groups.append(("", [_cut(rows[i], text) for i in ordered(run)]))
            continue
        head, end, title, _ = secs[k]
        later = [i for i in run if i != head]        # a title: the group's heading, not a line
        if k in opened or head not in run or (later and _title_key(title) != typed_key):
            groups.append((title, [_cut(rows[i], text) for i in ordered(later)]))
            continue
        opened.add(k)                                # titled text, or its title alone holds it: its first lines
        lines, seen = _opening(rows[head + 1:end], text, pattern)
        past = head + 1 + seen
        later = [i for i in later if i >= past]
        if later and _rest(rows, past, later[0]):
            lines.append("…")
        lines += [_cut(rows[i], text) for i in later]
        groups.append((title, lines + ["…"] * _rest(rows, later[-1] + 1 if later else past, end)))
    if lead:                                         # a printed timing tag: its row's sections first
        held = [any(lead.search(rows[i]) for i in run) for _, run in runs]
        groups = [g for _, g in sorted(zip(held, groups), key=lambda pair: not pair[0])]
    return groups


def _title_key(text: str) -> str:
    """A title compared as typed: letters and digits only (case, spaces, punctuation and emoji aside)."""
    return squash(text)


def _opening(rows: list, text: str, pattern) -> tuple:
    """A section's first lines, about OPENING characters of them, and how many rows they take (a longer first line: cut,
    around text if it holds it)."""
    out, size = [], 0
    for n, line in enumerate(rows):
        if not line:
            continue
        if size and size + len(line) > OPENING:
            return out, n
        if len(line) > OPENING:
            held = _book_at(pattern, line) is not None
            return out + [_cut(line, text) if held else line[:OPENING].rsplit(" ", 1)[0] + "…"], n + 1
        out.append(line)
        size += len(line)
    return out, len(rows)


def _rest(rows: list, start: int, end: int) -> bool:
    """A line left out between start and end (blank ones aside)."""
    return any(rows[start:end])


def _cut(line: str, text: str) -> str:
    """line, or SNIPPET characters of it around text's first match (_book_pattern), a [token] at an edge kept whole."""
    if len(line) <= SNIPPET:
        return line
    at = _book_at(compile(_book_pattern(text), IGNORECASE), line) or 0
    start = max(0, min(at - SNIPPET // 3, len(line) - SNIPPET))
    end = start + SNIPPET
    for token in TOKEN_PATTERN.finditer(line):            # an icon cut in two: its emoji lost
        if token.start() < start < token.end():
            start = token.start()
        if token.start() < end < token.end():
            end = token.end()
    return ("…" if start else "") + line[start:end].strip() + ("…" if end < len(line) else "")


def _book_pattern(text) -> str:
    """text as a regex (loose), its " (straight or curly) finding either printed quote; a tuple: any of its texts;
    a compiled regex (rulebook_words_apart): as it is."""
    if isinstance(text, Pattern):
        return text.pattern
    if isinstance(text, tuple):
        return "|".join(_book_pattern(t) for t in text)
    if isinstance(text, Whole):
        return r"(?<![a-z])(?:" + "|".join(escape(w) for w in text.words) + r")(?![a-z])"
    return loose(text.translate(BOOK_QUOTES), char=lambda ch: '["\u201c\u201d]' if ch == '"' else escape(ch),
                 hyphen=True)


def _book_at(pattern, line: str) -> Optional[int]:
    """Where pattern first matches line, else line with its joined icons as words (icon_words: [defensive_minion]
    defensive minion, [buffstack] buffstack or buff stack; [fire] as printed; app.js bookHit): its start in line (in an
    icon's words: the icon's)."""
    found, icons = pattern.search(line), list(ICON.finditer(line))
    for spell in (str, lambda name: ICON_SPELLED.get(name.lower(), name)) if icons and not found else ():
        words = [w if (w := spell(m[1]).replace("_", " ")) != m[1] else m[0] for m in icons]   # [fire]: as printed
        reading, last = "", 0
        for m, w in zip(icons, words):
            reading, last = reading + line[last:m.start()] + w, m.end()
        found = pattern.search(reading + line[last:])
        if found:
            shift = 0                                # the reading's length past line's so far
            for m, w in zip(icons, words):
                if found.start() < m.start() + shift + len(w):
                    return min(found.start() - shift, m.start())
                shift += len(w) - len(m[0])
            return found.start() - shift
    return found.start() if found else None


def _bold(line: str, text: str) -> str:
    """The searched text in bold where it stands as written (escaped markdown or an emoji can hide it), never inside
    an emoji's <:name:id> (minion in <:defensive_minion:id>)."""
    found = compile(_book_pattern(text), IGNORECASE)
    parts = EMOJI.split(line)
    return "".join(p if i % 2 else found.sub(lambda m: f"**{m.group(0)}**", p) for i, p in enumerate(parts))


# ========================
# Initialization
# ========================
card_repo = CardRepository()
def init_query() -> None:
    """The card list at startup (init_psd, after the card data): GitHub's tree, with the saved tree's ETag (304: kept)."""
    before = card_repo._tree
    status = card_repo.populate_files()
    if status != 200:
        print(f"Warning: Failed to populate files from repository (status {status})")
        if card_repo._tree is not None:             # the saved tree: rebuilt with the loaded data's titles
            card_repo._build(card_repo._tree)
    else:
        fetched = card_repo._tree is not before
        print(f"Card list: {len(card_repo.git_files)} entries, tree {'fetched' if fetched else 'unchanged'}")


# ========================
# Module Exports
# ========================
__all__ = [
    'QueryError',
    'archived_text',
    'card_repo',
    'history_match',
    'init_query',
    'query_ability',
    'query_ability_num_occur',
    'query_name',
    'query_rulebook',
]
