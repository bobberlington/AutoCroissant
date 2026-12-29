"""
The terms index (TTSCardMaker site/Terms.json: site/assets/terms.js, termspage.js, build_site read_terms, tts_terms) and the
Immune to filter (site/assets/immune.js). Loads the site from $AC_SITE_SRC (a TTSCardMaker checkout) or the clone.
"""
import importlib.util
import json
import re
from subprocess import run as run_process

import pytest

from conftest import SITE_SRC

SITE = SITE_SRC / "site"
CHAPTERS = [{"id": "damage-types", "num": "21", "title": "Damage Types", "source":
             "# Damage Types\n\n## PIERCING\nIgnores **DEF**. (See: [DEF](#/rules/stats))\n\n## LIFE STEAL {.x}\nHeals.\n---\nAn example.\n## MOM'S RULE\nHers.\n::: row\n## IN A ROW\n::: small\nIts own.\n:::\n:::\nNot its own.\n"}]
TERMS = {"Piercing": {"see": "damage-types/piercing"}, "Life steal": {"see": "damage-types/life-steal", "also": ["lifesteal"]},
         "PF": {"text": "Primary field."}, "Multi-hit": {"text": "Hits [fire] often."}, "Mom": {"see": "damage-types/moms-rule", "also": ["Mom\u2019s"]}, "Row": {"see": "damage-types/in-a-row"}}
TEXTS = ["Piercing, PIERCING and piercings; not piercinged", "life  steal, Life-steal, lifesteals. life\nsteal", "PF pf PFs 2PF, PF's", "multi hit multi-hits",
         "[piercing] (2CD) piercing; Piercing Arrow then piercing", "", "“PF” é PF", "MULTİ-HİT, p\u0131erc\u0131ng"]   # dotted and dotless i: no term, no crash


@pytest.fixture(scope="module")
def bs():
    spec = importlib.util.spec_from_file_location("site_build_terms", SITE / "build" / "build_site.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def node(tmp_path, body, *modules):
    imports = "\n".join(f"const {m} = await import({json.dumps((SITE / 'assets' / f'{m}.js').as_uri())});" for m in modules)
    script = tmp_path / "probe.mjs"
    script.write_text(f"{imports}\nprocess.stdout.write(JSON.stringify(await (async () => {{ {body} }})()));\n", encoding="utf-8")
    done = run_process(["node", str(script)], capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def read(bs, tmp_path, monkeypatch, terms):
    (tmp_path / "site").mkdir(exist_ok=True)
    (tmp_path / "site" / "Terms.json").write_text(terms if isinstance(terms, str) else json.dumps({"terms": terms}), encoding="utf-8")
    monkeypatch.setattr(bs, "REPO", str(tmp_path))
    return bs.read_terms(CHAPTERS)


def test_terms_read_their_text_or_section(bs, tmp_path, monkeypatch):
    """A term shows its text, else its rulebook section's words up to a rule; a lost section keeps the term without words; a bad
    entry or file is left out, never a failed build."""
    got = read(bs, tmp_path, monkeypatch, {**TERMS, "Gone": {"see": "damage-types/no"}, "Empty": {}, "Long": {"text": "x" * 601}, "Odd": [1],
                                           "Also": {"text": "x", "also": [""]}})
    assert {n: t["x"] for n, t in got.items()} == {"Gone": "", "Life steal": "Heals.", "Mom": "Hers.", "Multi-hit": "Hits [fire] often.",
                                                   "PF": "Primary field.", "Piercing": "Ignores DEF.", "Row": "Its own."}
    assert read(bs, tmp_path, monkeypatch, "{") == {}


def test_site_and_tts_find_the_same_words(bs, tmp_path, monkeypatch):
    """terms.js and build_site find the same terms in a text; the site's hover and TTS's pieces leave a card's name, an
    icon and a timing tag alone, and TTS's take each term once. TTS's rulebook search takes the spellings the site's does."""
    terms = read(bs, tmp_path, monkeypatch, TERMS)
    cards = [{"id": "a", "name": "Piercing Arrow", "key": "Piercing_Arrow", "type": "item"}]
    js = node(tmp_path, f"""const t = {json.dumps(terms)}, at = (s, i) => [...s.slice(0, i)].length, ix = terms.termIndex(t);
return [{json.dumps(TEXTS)}.map(s => terms.termSpans(s, ix).map(([a, b, n]) => [at(s, a), at(s, b), n])),
  text.makeRenderer({{ cards: {json.dumps(cards)}, icons: {{}}, terms: t }}).render({json.dumps(TEXTS[4])}),
  [...ix.of.keys()].map(k => [k.replace("\u2019", "'"), terms.termNamed(k, t)])];""", "terms", "text")
    index = bs.term_index(terms)
    assert js[0] == [[list(s) for s in bs.term_spans(t, index)] for t in TEXTS]
    assert [len(x) for x in js[0]] == [3, 3, 2, 2, 4, 0, 2, 0]
    assert js[1].count('class="term" data-tip="Piercing: Ignores DEF."') == 3   # the unknown [piercing] prints as text
    links = bs.name_links(cards, {}, {})
    assert bs.tts_terms("[fire] PF, Piercing Arrow; piercing PF", index, {"fire": {}}, links) == [["PF", "PF"], ["piercing", "Piercing"]]
    typed = re.compile("offensive piercing")               # a type's word keeps its own hover: the term waits for its next place
    assert bs.tts_terms("offensive piercing, piercing", index, {}, links, typed) == [["piercing", "Piercing", 2]]
    out = bs.tts_details([{"name": "A", "png": "A.png", "type": "item", "ability": "multi-hit"}, {"name": "B", "png": "B.png", "type": "item", "ability": "x"}],
                         [], {"fire": {}}, {}, None, terms)
    assert out["terms"] == {**{n: t["x"] for n, t in terms.items()}, "Multi-hit": "Hits fire often."} and out["cards"]["A.png"]["w"] == [["multi-hit", "Multi-hit"]] and "w" not in out["cards"]["B.png"]
    assert out["spellings"] == dict(js[2]) and out["sections"] == {"Life steal": ["damage-types", "life steal"], "Mom": ["damage-types", "moms rule"],
                                                                   "Piercing": ["damage-types", "piercing"], "Row": ["damage-types", "in a row"]}


def test_a_typed_term_is_the_same_on_the_site_and_in_the_bot(tmp_path):
    """The website's Rulebook search (terms.js termNamed) and the bot (term_words) read a typed text as the same term: any
    case, spaces and hyphens alike, an s after it, either apostrophe; never a part of one or a term without words."""
    from commands.query_card import _term_key, term_words
    terms = {"Life steal": {"x": "a", "also": ["lifesteal"]}, "Multi-hit": {"x": "b"}, "PF": {"x": "c", "also": ["Primary field", "Life-steal"]},
             "Mom\u2019s rule": {"x": "d"}, "Gone": {"x": ""}, "Loss": {"x": "e"}}
    want = {"LIFE  STEAL": "Life steal", "life-steals": "Life steal", "lifesteal": "Life steal", " multi hits": "Multi-hit", "pf": "PF", "pfs": "", "primary-field": "PF",
            "mom's rule": "Mom\u2019s rule", "MOM\u2019S RULES": "Mom\u2019s rule", "gone": "", "loss": "Loss", "losss": "", "steal": "", "life steal dmg": "", "": "", "-": "", "constructor": ""}
    assert node(tmp_path, f"return {json.dumps(list(want))}.map(q => terms.termNamed(q, {json.dumps(terms)}));", "terms") == list(want.values())
    found = term_words(terms)
    assert {q: found.get(_term_key(q), ("",))[0] for q in want} == want


def test_the_form_checks_and_the_file_keeps_its_shape(tmp_path):
    """What the form refuses; Terms.json one term a line, A-Z, an edit touching its own line only."""
    out = node(tmp_path, """const E = (name, t, was = "") => termspage.errorOf({ name, t }, { was, terms: { PF: { x: "a", also: ["primary field"] } }, statuses: ["Poison"] });
const one = termspage.termsFile(null, { b: { text: "B", x: "B", by: "me" }, A: { see: "c/d", also: ["aa"], x: "words" } });
return { errors: [E("", { text: "x" }), E("Poison", { text: "x" }), E("Primary-Field", { text: "x" }), E("New", {}), E("PF", { text: "x" }, "PF"), E("New", { see: "a/b" }), E("constructor", { text: "x" })],
  clash: (() => { const hit = []; termspage.termsFile('{"terms": {"A": {"text": "theirs"}, "B": {"text": "b"}}}', { A: { text: "mine" }, B: { text: "new" } }, { A: { text: "was" }, B: { text: "b" } }, n => hit.push(n)); return hit; })(),
  star: rulebook.inline("PF", { render: () => '<span data-tip="3★">PF ★</span>' }),
  one, two: termspage.termsFile(one, { b: null, C: { text: "C" } }), bad: await (async () => termspage.termsFile("{", {}))().then(() => "written", () => "refused") };""", "termspage", "rulebook")
    assert out["clash"] == ["A"] and out["star"] == '<span data-tip="3★">PF <span class="rb-stars">★</span></span>'
    assert [bool(e) for e in out["errors"]] == [True, True, True, True, False, False, True]
    assert json.loads(out["one"])["terms"] == {"A": {"see": "c/d", "also": ["aa"]}, "b": {"text": "B", "by": "me"}}
    assert list(json.loads(out["two"])["terms"]) == ["A", "C"] and out["one"].splitlines()[3] == out["two"].splitlines()[3] and out["bad"] == "refused"
    kept = (SITE / "Terms.json").read_text(encoding="utf-8")
    assert node(tmp_path, f"return termspage.termsFile({json.dumps(kept)}, {{}});", "termspage") == kept


def test_a_reader_gets_the_pages_styles(bs, tmp_path):
    """Not signed in, the Terms index has its styles: a class it draws has its rules in the page's part or the rulebook's sheet
    (loadTerms loads the book), never in the editor's alone."""
    html = node(tmp_path, """return termspage.pageHtml({ q: "", kind: "", readOnly: true, render: x => x, staged: new Set(), counts: new Map(), chapters: [],
  cards: [{ id: "a", name: "Frozen", type: "debuff" }], tags: { "2CD": "Cooldown" }, terms: { PF: { x: "Primary field." } } });""", "termspage")
    page, sheets = bs.split_css((SITE / "assets" / "style.css").read_text(encoding="utf-8"))
    drawn = {c for names in re.findall(r'class="([^"]+)"', html) for c in names.split()}
    styled = lambda css: drawn & set(re.findall(r"\.([a-z][\w-]*)", re.sub(r"/\*.*?\*/", "", css, flags=re.S)))
    assert styled(sheets["rulebook"]) >= {"terms", "terms-head", "term-list", "term-row", "term-notes"}
    assert styled(sheets["editing"]) <= styled(page + sheets["rulebook"])


def test_immune_by_type_by_ability_and_given(tmp_path):
    """Immune to: a creature's types by the debuff cards' own words, a named debuff, a star level (and below, or that one alone);
    not damage, some sources only, or an item's types."""
    cards = [{"name": "Poison", "type": "debuff", "stars": 1, "ability": "1 DMG, can't affect [machine]"}, {"name": "Frozen", "type": "debuff", "stars": 3, "ability": "Can't affect [ice]."},
             {"name": "Frozen In Time", "type": "debuff", "stars": 4, "ability": "Lose all actions"}, {"name": "Robot", "type": "creature", "types": ["machine"]},
             {"name": "Gear", "type": "item", "types": ["machine"]}, {"name": "Isma", "type": "creature", "ability": "This creature is immune to poison."},
             {"name": "Cap", "type": "item", "ability": "Equipped creature is immune to all damage and 3 star and below debuffs."},
             {"name": "Spawn", "type": "minion", "ability": "(3 counters) Immune to 1 star debuffs."}, {"name": "Clock", "type": "creature", "ability": "Immune to Frozen In Time"},
             {"name": "Freddy", "type": "creature", "ability": "Immune to the following from 3 star or lower items:\nDMG, debuffs"}, {"name": "Koops", "type": "creature", "ability": "Immune to CDMG."}]
    out = node(tmp_path, f"""const cards = {json.dumps(cards)}; immune.setImmunities(cards);
return Object.fromEntries(["immune:poison", "immune:Frozen", 'immune:"frozen in time"', "immune:froz", "immune:any", "!immune:any & type==creature", "immune:no such"]
  .map(q => [q, cards.filter(search.compile(q, cards)).map(c => c.name)]));""", "immune", "search")
    assert out == {"immune:poison": ["Robot", "Isma", "Cap", "Spawn"], "immune:Frozen": ["Cap"], 'immune:"frozen in time"': ["Clock"], "immune:froz": ["Cap", "Clock"],
                   "immune:any": ["Robot", "Isma", "Cap", "Spawn", "Clock"], "!immune:any & type==creature": ["Freddy", "Koops"], "immune:no such": []}
