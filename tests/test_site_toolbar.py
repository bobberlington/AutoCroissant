"""
The Cards toolbar's Grid/Table and S/M/L toggles (TTSCardMaker site/assets/grid.js toolbarHtml, in node): each button
says whether it is on (aria-pressed, the same state as its .on colour) inside a named group. A control pressed by
keyboard keeps the focus when its page is drawn again (app.js keepFocus, renderView, on fake elements). A hand's new
name changes in place, so the button being pressed stays (renderDeck's name box). Loads the site from $AC_SITE_SRC (a
TTSCardMaker checkout) or the clone (2026-11-16).
"""
import json
import re
from subprocess import run as run_process

from conftest import SITE_SRC

GRID_JS = SITE_SRC / "site" / "assets" / "grid.js"
APP_JS = SITE_SRC / "site" / "assets" / "app.js"


def test_toggles_say_which_is_on(tmp_path):
    script = tmp_path / "probe.mjs"
    script.write_text(f"""const G = await import({json.dumps(GRID_JS.as_uri())});
process.stdout.write(JSON.stringify([["grid", "s"], ["grid", "l"], ["table", "m"]].map(([view, size]) =>
  G.toolbarHtml({{ count: 3, sort: "name", view, size }}))));""", encoding="utf-8")
    done = run_process(["node", str(script)], capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert done.returncode == 0, done.stderr
    states = []
    for html in json.loads(done.stdout):
        buttons = re.findall(r'<button type="button" class="(on|)" data-action="set-pref"[^>]*aria-pressed="(\w+)">(\w+)<', html)
        assert all((cls == "on") == (pressed == "true") for cls, pressed, _ in buttons), buttons
        groups = html.count('role="group"')
        states.append("".join(label for cls, _, label in buttons if cls) + f" {groups}")
    assert states == ["GridS 2", "GridL 2", "Table 1"]          # the table has no tile sizes


FOCUS = r"""
class El {                                               // bar: a chip of the active filters' row
  constructor(tagName, dataset, { bar = false, keys = true } = {}) { Object.assign(this, { tagName, dataset, bar, keys }); }
  matches() { return this.keys; }                        // :focus-visible
  closest() { return this.bar ? {} : null; }
  focus(o) { document.activeElement = this; scrolls ||= !o?.preventScroll; }
}
let page = [], next = [], scrolls = false, sealing = false;
const body = {}, document = { body, activeElement: body }, modal = { hidden: true }, view = { contains: e => page.includes(e) };
const $$ = s => page.filter(e => s === `[data-action="${e.dataset.action}"]`), $ = () => page.find(e => e.bar);
const S = { selected: new Set(), renderedHash: null }, qInput = {}, srStatus = null, editor = { leave() {} }, turnPlace = { soon() {} };
const draw = () => { if (!page.includes(document.activeElement)) return; document.activeElement = body; page = next; };
const [renderCards, renderRules, renderDeck, renderStatsView, renderChanges, renderCompare, renderUsers, renderUser, renderDecks, renderTerms] = Array(10).fill(draw);
const markTab = () => {}, setTitle = () => {}, tint = () => {}, viewSig = () => "", inertNow = () => {}, scrollTo = () => {};
const parseHash = h => ({ name: h.slice(2).split("?")[0] || "cards" });
// focus on `at`, the page drawn again as `to`: which of its controls has the focus (-1: none)
const redraw = (at, to, { hash = "#/cards?x", open = false } = {}) => {
  S.renderedHash = "#/cards"; page = [at]; next = to; document.activeElement = at; modal.hidden = !open;
  renderView(parseHash(hash), hash);
  return to.indexOf(document.activeElement);
};
"""


def test_a_control_keeps_the_keyboards_focus(tmp_path):
    app = APP_JS.read_text(encoding="utf-8")
    code = ""
    for name in ("keepFocus()", "renderView(r, hash)"):
        at = app.index(f"function {name} {{")
        code += app[at:app.index("\n}\n", at) + 3]
    script = tmp_path / "focus.mjs"
    script.write_text(FOCUS + code + r"""
const chip = (key, value, o) => new El("BUTTON", { action: "toggle-param", key, value }, o), gone = (key, value) => new El("BUTTON", { action: "remove-param", key, value }, { bar: true });
const name = `Mario & Luigi: "Dream", Team`, sort = new El("SELECT", { action: "select-param", key: "sort" });
const list = () => [new El("INPUT", { action: "toggle-param", key: "font", value: name }), chip("font", "Mario"), chip("kind", name), chip("font", name)];
const hp = which => new El("SELECT", { action: "range", key: "hp", which }), icon = tip => new El("BUTTON", { action: "toggle-param", key: "types", value: "burn", tip });
process.stdout.write(JSON.stringify({
  chip: redraw(chip("font", name), list()),
  select: redraw(sort, [hp("0"), new El("SELECT", { action: "select-param", key: "sort" })]),
  max: redraw(hp("1"), [hp("0"), hp("1")]),
  icon: redraw(icon("burn (31)"), [icon("burn (4)")]),
  bar: redraw(gone("kind", "item"), [chip("kind", "item"), gone("stars", "3"), gone("stars", "4")]),
  lastOfBar: redraw(gone("kind", "item"), [chip("kind", "item")]),
  removed: redraw(chip("immune", "poison"), [gone("stars", "3")]),
  mouse: redraw(chip("font", name, { keys: false }), list()),
  section: redraw(chip("font", name), list(), { hash: "#/changes" }),
  dialog: redraw(chip("font", name), list(), { open: true }),
  scrolls }));""", encoding="utf-8")
    done = run_process(["node", str(script)], capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert done.returncode == 0, done.stderr
    got = json.loads(done.stdout)
    assert {k: got.pop(k) for k in ("chip", "select", "max", "icon", "bar")} == {"chip": 3, "select": 1, "max": 1, "icon": 0, "bar": 1}
    assert got == {"lastOfBar": -1, "removed": -1, "mouse": -1, "section": -1, "dialog": -1, "scrolls": False}


def test_naming_a_hand_redraws_nothing(tmp_path):
    """The row in My decks follows the typing, leaving the box saves; only hands another tab changed meanwhile redraw."""
    app = APP_JS.read_text(encoding="utf-8")
    at = app.index('const nameInput = $("#deck-name")')
    script = tmp_path / "name.mjs"
    script.write_text("""
const on = {}, log = [], box = { value: "", addEventListener: (t, f) => { on[t] = f; }, blur: () => log.push("left") };
const label = { data: "Hand A " }, view = {}, $ = s => (s === "#deck-name" ? box : { firstChild: label });
const d = { id: "a", name: "Hand A" }, S = { decks: [{ id: "b", name: "Hand B" }, d] };
const D = { saveDecks: decks => log.push("saved " + decks.map(x => x.name).join(", ")) }, parseHash = () => ({}), renderDeck = () => log.push("redrawn");
""" + app[at:app.index("\n}\n", at)] + """
const name = text => { box.value = text; on.input?.(); const typed = label.data; on.change(); return [typed, box.value, ...log.splice(0)]; };
const out = [name(" Kirby <3 "), name("  ")];
S.decks = S.decks.map(x => ({ ...x }));                  // another tab's change: read again
process.stdout.write(JSON.stringify([...out, name("Mine").slice(2)]));""", encoding="utf-8")
    done = run_process(["node", str(script)], capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == [["Kirby <3 ", "Kirby <3", "saved Hand B, Kirby <3", "left"],
                                       ["Untitled hand ", "Untitled hand", "saved Hand B, Untitled hand", "left"],
                                       ["saved Hand B, Mine", "redrawn"]]
