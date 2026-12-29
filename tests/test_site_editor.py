"""
The website editor's helpers (TTSCardMaker site/assets, in node): drafts of unsaved edits (drafts.js), the type palette
(palette.js) loaded beside it, the text boxes' height (parts.js), the batch's lines (edit.js), the rulebook's drafts and
the ban list's close (rulebook-edit.js), a batch changed elsewhere (edit.js, drafts.js). Loads them from $AC_SITE_SRC (a
TTSCardMaker checkout) or the clone.
"""
import json
from subprocess import run as run_process

from conftest import SITE_SRC

ASSETS = SITE_SRC / "site" / "assets"
MODULES = ("drafts", "palette", "parts", "edit")


def node(tmp_path, body: str):
    """Run body with the modules imported (MODULES); its stdout as JSON."""
    imports = "\n".join(f"const {m} = await import({json.dumps((ASSETS / f'{m}.js').as_uri())});" for m in MODULES)
    script = tmp_path / "probe.mjs"
    script.write_text(f"{imports}\n{body}\n", encoding="utf-8")
    done = run_process(["node", str(script)], capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


# ---- drafts.js
STORE = """
const mem = new Map(), storage = { getItem: k => mem.get(k) ?? null, setItem: (k, v) => mem.set(k, String(v)), removeItem: k => mem.delete(k) };
let now = 1000; const store = drafts.draftStore(storage, drafts.DRAFT_KEY, () => now);
"""


def test_drafts_per_card_and_field_in_local_storage(tmp_path):
    """One entry per card id (the stage's key) with each field's typed text; an inline field joins the card's draft,
    the Edit dialog's changed inputs replace it; dropping a field, a card; a broken or odd entry reads as none."""
    out = node(tmp_path, STORE + """
const ids = () => ["goombella", "mini-doomer", "a", "b", "c", "d", "e"].filter(id => store.get(id));
store.put("goombella", { ability: "Burns." }); now = 2000; store.put("goombella", { hp: "7" });
const joined = store.get("goombella");
store.put("goombella", { name: "G" }, true); const whole = store.get("goombella").fields;
store.put("mini-doomer", { note: "x" }); store.drop("goombella", ["name"]); const afterDrop = ids();
store.put("a", { name: "A" }); store.put("b", { name: "B" }); store.drop("a"); store.drop("mini-doomer"); const left = ids();
store.put("b", {}, true); const emptied = ids();
mem.set(drafts.DRAFT_KEY, "{not json"); const broken = ids();
mem.set(drafts.DRAFT_KEY, JSON.stringify({ c: { at: 5, fields: { name: "ok", hp: 7, x: { y: 1 }, types: ["fire"] } }, d: { fields: [] }, e: 3 }));
const odd = store.get("c"), oddIds = ids();
process.stdout.write(JSON.stringify({ joined, whole, afterDrop, left, emptied, broken, odd, oddIds, key: drafts.DRAFT_KEY, stored: [...mem.keys()] }));
""")
    assert out["key"] == "edit-drafts"
    assert out["joined"] == {"at": 2000, "fields": {"ability": "Burns.", "hp": "7"}, "base": {}}
    assert out["whole"] == {"name": "G"}
    assert out["afterDrop"] == ["mini-doomer"] and out["left"] == ["b"] and out["emptied"] == []
    assert out["broken"] == []
    assert out["odd"] == {"at": 5, "fields": {"name": "ok", "types": ["fire"]}, "base": {}} and out["oddIds"] == ["c"]


# ---- parts.js
def test_a_text_box_is_as_tall_as_its_text(tmp_path):
    """fitBox: as tall as its wrapped text at its width, shorter when text goes, at most the cap (then it scrolls), never
    under its rows or a height its editor dragged it to; sized when shown; the page's scroll kept."""
    out = node(tmp_path, """
// 10 px a letter, 20 px a line, 2 rows, 1 px borders; the page around it can't stay scrolled past a short box
const page = { scrollTop: 0 };
const box = { value: "", offsetWidth: 100, parentElement: page, scrollTop: 0, moved: 0, dispatchEvent() { this.moved++; },
  style: { set height(h) { this.h = h; if (h === "auto") page.scrollTop = 0; }, get height() { return this.h; } },
  get offsetHeight() { return this.style.h === "auto" ? 42 : parseFloat(this.style.h); }, get clientHeight() { return this.offsetHeight - 2; },
  get scrollHeight() { return Math.max(this.clientHeight, 20 * Math.ceil(this.value.length * 10 / this.offsetWidth)); } };
const tall = (n, w = 100) => { box.value = "x".repeat(n); box.offsetWidth = w; parts.fitBox(box, 200); return box.style.height; };
const out = { opened: tall(45), grown: tall(75), narrower: tall(75, 50), shrunk: tall(5), cap: tall(500), hidden: tall(75, 0), shown: tall(75) };
page.scrollTop = 300; tall(85); out.page = page.scrollTop; out.moved = box.moved;
box.style.height = "150px"; out.dragged = [tall(85), tall(20), tall(95), tall(20)];
process.stdout.write(JSON.stringify(out));
""")
    assert out == {"opened": "102px", "grown": "162px", "narrower": "200px", "shrunk": "42px", "cap": "200px", "hidden": "200px",
                   "shown": "162px", "page": 300, "moved": 6, "dragged": ["150px", "150px", "200px", "150px"]}


# ---- edit.js
def test_an_ability_edit_is_one_line_showing_what_changed(tmp_path):
    """describeItems: a change past the clip is still in the batch bar's line, on both sides; a box counts under its
    field's line, and the revert of that line takes the box. "Text boxes" stays for a box no other line says (a title's
    line break moved) and for a PSD with several pictures."""
    out = node(tmp_path, """
const b = { name: "Fire Totem", ability: "(1GCD) Increase a friendly creature's ATK by 1.\\nOverkill damage carries over to the next friendly Totem." };
const ability = b.ability.replace("the next", "another"), box = { field: "ability", text: ability }, title = { field: "name", text: "Fire\\nTotem" };
const of = (op, o) => edit.describeItems({ unset: [], ...op }, b, o), names = (op, o) => of(op, o).map(x => x.item);
const one = { set: { ability, parts: { 7: box } } }, back = { set: {}, unset: ["part:7", "ability"], partsBase: { 7: box } };
const reverted = op => { const { set, unset } = edit.withoutItem({ unset: [], ...op }, "ability", b.name); return { set, unset }; };
process.stdout.write(JSON.stringify({ short: of(one)[0].short, plain: of({ set: { ability: "Burns." } })[0].short, sides: [of(one)[0].sides],
  end: edit.describeItems({ set: { ability: "Heal 3 HP. Inflict 2T2 Regen and 2T1 Stuffed twice." }, unset: [] }, { ability: "Heal 3 HP. Inflict 2T2 Regen and 2T1 Stuffed." })[0].short, both: [b.ability, ability],
  one: names(one), back: names(back), shared: names(one, { shared: true }), title: of({ set: { parts: { 3: title } } }).map(x => x.text),
  mixed: names({ set: { ability, parts: { 3: title, 7: box } } }), reverted: [one, back].map(reverted) }));
""")
    assert out["short"] == "Ability …carries over to the next friendly Totem. → …carries over to another friendly Totem."
    assert out["end"] == "Ability …and 2T1 Stuffed. → …and 2T1 Stuffed twice."
    assert out["plain"] == "Ability (1GCD) Increase a friendly creature's ATK by… → Burns."
    assert out["sides"] == [out["both"]]
    assert out["one"] == out["back"] == ["ability"] and out["shared"] == out["mixed"] == ["ability", "parts"]
    assert out["title"] == ["Text boxes: 1 changed"]
    assert out["reverted"] == [{"set": {}, "unset": []}] * 2


# ---- rulebook-edit.js
RULEBOOK = f"const RE = await import({json.dumps((ASSETS / 'rulebook-edit.js').as_uri())});"


def test_a_rulebook_draft_knows_the_text_it_was_started_from(tmp_path):
    """A draft older than the published chapter: said on reopening, asked before Publish undoes the change; one from
    before drafts held their base too, unless it is the chapter's text. One on today's text: neither. Published, it is
    gone, but not one typed on or renumbered while the publish ran (the chapter closed and opened again)."""
    out = node(tmp_path, RULEBOOK + r"""
const mem = new Map(); globalThis.localStorage = { getItem: k => mem.get(k) ?? null, setItem: (k, v) => mem.set(k, String(v)) };
const old = "# Stats\n- HP\n", now = "# Stats\n- HP\n- Sacrificed HP is not damage.\n- Four numbers are bars.\n", mine = "# Stats\n- HP\n- Mine.";
const at = published => { const { draft, from } = RE.draftOf("stats", published); return [draft?.source ?? null, RE.movedNote(from, published), RE.undoAsk(from, published, draft?.source ?? published)]; };
const m = { key: "stats", ch: { num: "07" }, num: "07", source: mine, base: old, from: old }, out = { none: at(old) };
out.dropped = RE.keepDraft({ ...m, source: old }); out.kept = RE.keepDraft(m);
out.today = at(old); out.moved = at(now); out.sent = at(mine + "\n");
RE.keepDraft({ ...m, base: now, from: RE.draftOf("stats", now).from }); out.typedOn = at(now);
RE.writeDraft("stats", { source: mine, num: "07" }); out.before = at(now); out.beforeSame = at(mine + "\n");
const done = (source, num) => { RE.writeDraft("stats", { source, num, base: old }); RE.draftDone("stats", mine + "\n", "07"); return at(mine + "\n"); };
out.done = [done(mine, "7"), done(mine + " More.", "7"), done(mine, "8")];
RE.writeDraft("new", { source: mine + " More.", num: "26", base: "" }); RE.draftDone("new", mine + "\n", "26", "mine");
out.fresh = Object.entries(JSON.parse([...mem.values()][0])).filter(([k]) => k !== "stats").map(([k, d]) => [k, d.source, d.base]);
process.stdout.write(JSON.stringify(out));
""")
    mine = "# Stats\n- HP\n- Mine."
    asks = "since you started this draft. Replace it with yours? 2 of its lines would go."
    moved = [mine, " The chapter changed since you started it: History shows how.", f"Someone published a change to this chapter {asks}"]
    assert out["none"] == [None, "", ""] and out["dropped"] and not out["kept"]
    assert out["today"] == out["sent"] == out["beforeSame"] == [mine, "", ""]
    assert out["moved"] == out["typedOn"] == moved                   # typing on doesn't make it today's
    assert out["before"] == [mine, " The chapter may have changed since you started it: History shows how.", f"This chapter may have changed {asks}"]
    assert out["done"] == [[None, "", ""], [mine + " More.", "", ""], [mine, "", ""]]
    assert out["fresh"] == [["mine", mine + " More.", mine + "\n"]]       # a new chapter's: under its own id


def test_closing_the_ban_list_asks_once_typed_in(tmp_path):
    """Esc and a click outside (app.js actions.close) go through the ban list editor's own question, as its close button."""
    app = (ASSETS / "app.js").read_text(encoding="utf-8")
    at = app.index('  "close": () => {')
    out = node(tmp_path, RULEBOOK + r"""
globalThis.document = { body: { style: {} } };
let on = {}, asked = 0, yes = false; globalThis.confirm = () => { asked++; return yes; };
const button = { dataset: { bans: "close" }, closest: () => button, click() { on.click({ target: button }); } };
const box = { dataset: {}, addEventListener: (t, f) => { on[t] = f; } };
const modal = { querySelector: s => (s === ".bans" ? box : s === "[data-bans=close]" ? button : s === '.bans[data-dirty="1"]' && box.dataset.dirty === "1" ? box : null) };
const $ = (s, el) => el.querySelector(s), parseHash = () => ({ name: "rules" }), closeModal = () => { modal.hidden = true; };
const actions = {
""" + app[at:app.index("\n  },\n", at) + 5] + r"""};
const go = typed => { RE.openBans({ banlist: { notes: [], groups: [] }, cards: () => [], modal, closeModal });
  if (typed) on.input({ currentTarget: box, target: { value: "x", dataset: { f: "notes" } } });
  asked = 0; actions.close(); return [asked, modal.hidden]; };
const out = [go(false), go(true)]; yes = true; out.push(go(true));
process.stdout.write(JSON.stringify(out));
""")
    assert out == [[0, True], [1, False], [1, True]]



def test_a_publish_closes_only_its_own_ban_list(tmp_path):
    """Closed during its publish and opened again: the publish that lands leaves the new editor and what is typed in it."""
    out = node(tmp_path, RULEBOOK + r"""
globalThis.document = { body: { style: {} } };
let on = {}, land; globalThis.confirm = () => true;
const box = { dataset: {}, addEventListener: (t, f) => { on[t] = f; } }, modal = { querySelector: s => (s === ".bans" ? box : null) }, said = [];
const press = bans => { const b = { dataset: { bans }, closest: () => b }; on.click({ target: b }); };
const api = { banlist: { notes: [], groups: [] }, path: "x", cards: () => [], modal, find: () => null, toast: t => said.push(t), published: () => said.push("published"),
  closeModal: () => { modal.hidden = true; }, editor: { commit: () => new Promise(r => { land = r; }) } };
const open = () => { modal.hidden = false; RE.openBans(api); on.input({ currentTarget: box, target: { value: "x", dataset: { f: "notes" } } }); };
const settle = () => new Promise(r => setTimeout(r, 5)), out = [];
open(); press("publish"); await settle(); press("close"); open(); land("sha"); await settle(); out.push(modal.hidden, said.includes("published"));
press("publish"); await settle(); land("sha"); await settle(); out.push(modal.hidden);
process.stdout.write(JSON.stringify(out));
""")
    assert out == [False, True, True]


# ---- edit.js, drafts.js: the batch changed elsewhere
def test_what_is_staged_while_a_publish_runs_stays(tmp_path):
    """leftOver: an entry added or changed since the copy that was sent stays, a changed card with only its new fields;
    what was sent goes, a reverted entry stays gone. A box edited again is compared with the box just published."""
    out = node(tmp_path, """
const op = (id, set, more = {}) => ({ id, key: id, name: id, set, unset: [], ...more }), box = text => ({ field: "ability", text });
const none = { cards: {}, people: {}, admins: null, profiles: {}, decks: {}, deckNames: {}, terms: {} };
const took = { ...none, cards: { acro: op("acro", { hp: 8, ability: "A", parts: { 417: box("A") } }, { author: "Ann", partsBase: { 417: null } }), gone: op("gone", { hp: 1 }), same: op("same", { hp: 2 }) },
  admins: ["ann"], people: { git: "Ann" }, decks: { "ann/a": { private: true }, "ann/b": { private: true } }, deckNames: { "ann/a": "Hand A", "ann/b": "Hand B" }, terms: { Burn: { text: "x" }, Stun: { text: "y" } } };
const now = structuredClone(took);
now.cards.acro = op("acro", { hp: 8, def: 4, ability: "AB", parts: { 417: box("AB") } }, { author: "Ann", partsBase: { 417: null } });
delete now.cards.gone; now.cards.added = op("added", { spd: 3 }); now.decks["ann/a"] = { private: true, v: 2 }; now.terms.Stun = null;
const left = edit.leftOver(now, took);
process.stdout.write(JSON.stringify({ left, admins: edit.leftOver({ ...took, admins: ["ann", "bob"] }, took), all: edit.leftOver(took, took), none }));
""")
    left, acro = out["left"], out["left"]["cards"]["acro"]
    assert sorted(left["cards"]) == ["acro", "added"] and left["cards"]["added"]["set"] == {"spd": 3}
    assert acro["set"] == {"def": 4, "ability": "AB", "parts": {"417": {"field": "ability", "text": "AB"}}} and "author" not in acro
    assert acro["partsBase"] == {"417": {"field": "ability", "text": "A"}}
    assert left["decks"] == {"ann/a": {"private": True, "v": 2}} and left["deckNames"] == {"ann/a": "Hand A"}
    assert left["terms"] == {"Stun": None} and left["admins"] is None and left["people"] == {}
    assert out["admins"] == {**out["none"], "admins": ["ann", "bob"]} and out["all"] == out["none"]


def test_an_open_form_follows_the_batch_where_nothing_was_typed(tmp_path):
    """following: the untouched fields the batch now shows otherwise; never a typed one, nor what would hide its text (a
    box's Website only tick, the creatures table over a typed stat)."""
    out = node(tmp_path, """
const start = { hp: "5", def: "3", note: "", ability: "A", "part:1": "A", "part:2": "B", "site-ability": false, "site-hp": false, types: ["fire"], creatures: null, banned: false, "ban-reason": "" };
const fresh = { ...start, hp: "8", def: "4", ability: "C", "part:1": "C", "site-ability": true, types: ["fire", "water"], banned: true, "ban-reason": "x", gone: "1" };
const box = { "part:1": "ability", "part:2": "ability" }, rows = { ...fresh, creatures: [["8", "4", "", ""], ["1", "", "", ""]] };
process.stdout.write(JSON.stringify({ untouched: drafts.following(start, start, fresh, box), same: drafts.following(start, start, start, box),
  typed: drafts.following(start, { ...start, hp: "9", "part:2": "B!", "ban-reason": "mine" }, fresh, box), stat: Object.keys(drafts.following(start, { ...start, def: "9" }, rows, box)) }));
""")
    assert out["same"] == {}
    assert out["untouched"] == {"hp": "8", "def": "4", "ability": "C", "part:1": "C", "site-ability": True, "types": ["fire", "water"], "banned": True, "ban-reason": "x"}
    assert out["typed"] == {"def": "4", "ability": "C", "part:1": "C", "types": ["fire", "water"]}
    assert not {"hp", "def", "creatures"} & set(out["stat"])
