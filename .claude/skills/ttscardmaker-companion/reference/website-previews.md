# ttscardmaker-companion: website-previews

Part of `ttscardmaker-companion`; index and scope: `../SKILL.md`.

### 2.7 Card previews: the website's contract (card-preview.yml, 2026-10-23)

The owner's ask (2026-10-23): press "preview" to dry-run bake a card, work on another card, come back to see it. Server
side done (AutoCroissant `commands/card_preview.py` and `commands/card_preview_branch.py`, TTSCardMaker
`.github/workflows/card-preview.yml`; design: `docs/EDIT_PIPELINE_DESIGN.md` §16 with the first-dispatch test plan); the UI
is branch work/site-round-2 (TTSCardMaker `site/NOTES.md` §22 there). The same contract, with more detail, is `site/NOTES.md` §19.

| Step | What the website does |
|---|---|
| Tell | the repo is public: a previewed edit is too (the run's inputs, the `previews` branch). Say so before an editor's first press. |
| Dispatch | `POST https://api.github.com/repos/MichaelJSr/TTSCardMaker/actions/workflows/card-preview.yml/dispatches`, body `{"ref": "main", "inputs": {"card": c.key, "edit": JSON.stringify(fields), "request": crypto.randomUUID()}}` -> 204. `fields` = the card's PSD-kind fields (name, stars, types, hp, def, atk, spd, ability; + creatures if the entry has them) as Publish would leave the entry (committed entry with the staged op applied), at most 16 KB. A new request id per press. `result.edit` echoes `fields` exactly as sent (no `_`-keys). |
| Token | a write collaborator's; classic: `repo` scope (GitHub's docs for this endpoint; `public_repo`, which sign-in accepts, to confirm live); fine-grained: TTSCardMaker with Actions: Read and write (+ Contents: Read and write for publishing edits). 403/404 = scope; 422 = inputs or the file not on main. |
| Poll | `GET https://api.github.com/repos/MichaelJSr/TTSCardMaker/contents/previews/<request>/result.json?ref=previews`, `Accept: application/vnd.github.raw+json`, `cache: "no-store"`: 404 until published; none in the first 12 s (results land 20-28 s after the press; the run's hand-over looked for from 12 s, the branch from 17), then every second until 1 minute while at most 3 wait (else every 3 s), every 3 s until 2 minutes, every 10 s until 3, then every 30 s, giving up at 16 (preview.js `pollDelay`); while one waits with its run known and its hand-over not taken, the hand-over's listing every 0.25 s until 1 minute with `If-None-Match` (a 304 isn't counted; `POLL_QUICK`, 2026-11-21); a press named to a warm lane is looked for from 2 s every 0.5 s until 15 s (jobs' timeouts 11 + 3; the run's `display_title` is `Card preview <request>`: once it is `completed` and result.json still 404s a minute later, nothing will come: link the run). Never poll raw.githubusercontent.com (`max-age=300`, 404s too). |
| Image | when `result.image` is set: `https://raw.githubusercontent.com/MichaelJSr/TTSCardMaker/previews/previews/<request>/preview.avif` (720 px AVIF as the card view's: q50 4:4:4, 8x4 tiles; `.webp` q75 before 2026-11-10; the path is new per request) or the contents URL with `Accept: application/vnd.github.raw` as a blob; beside it `before.avif` (`files.before`): the card's official PNG made the same way, which the Diff compares with. The full-size PNG is not published. |
| Show | `state`: `baked` (image, `reason` "hp 5 -> 8", `notes`), `redundant` (no image: already on the card), `refused` (`reason`; an image only when `image` is `refused`: what the render got), `error`: `transient` true = try again (link `run`); `reason` "input: ..." = a site bug; any other = the preview can't run on this card or repo as it is (show `reason` and `run`). `fields` per field, `changes`, `region` (the edited box), `took_s`, `at`. `esc()` every string. |
| Stale | current while `base.psd_blob` / `base.png_blob` are the card's blobs on main (cheap: `base.png_blob.startsWith(c.img)`; exact: `GET .../contents/<folder>?ref=main` lists both shas) and the fields the site would send now equal the edit it stored at dispatch (or `result.edit`), both as canonical JSON (keys sorted). A stale one stays shown, marked, until a new press. |
| Come back | keep `{card id: {request, edit, at}}` in localStorage; a preview stays at least 6 days unless 150 newer ones came; `index.json` on the branch lists every preview's date, `{request: {at}}` (card, path, state and blobs until 2026-11-12). |
| Latency | a cold press shows its preview in about 12-25 s; on a warm lane the next press 7-8.5 s, a later one 12-19 s (the three D22 probes, 2026-11-16..18: cold 12.2-24.7 s, warm 7.0-19.2 s). |
| Warm lane | owner D22 (2026-11-16; AutoCroissant `commands/card_preview_lane.py`): after a press that went well, the preview job's process stays up 240 s (to its 11-minute cap less 70 s) and bakes its editor's next presses in process, the same bytes, no setup. The site names it for a press (input `lane` = `<run id>-<blob sha>`, preview.js `laneOf`/`laneBlob`): the press goes as a git blob posted beside the dispatch (run titles stop at 512 characters; no ref, so no push), the run-name names only the lane and blob, and the lane's hand-over is the artifact `card-preview-<request>` in its own run. Every press is still dispatched, baked cold and published; the site shows whichever hand-over comes first. The lane finds presses by the commit status 'preview lane' the site posts beside the blob (the doorbell, 2026-11-18, no refs: AutoCroissant `card_preview_lane.CONTEXT`; listed in about a second where a new run takes 2-6 s), and reads the editor's next card as a hint (`next` statuses). Contract: `site/NOTES.md` §19. |

What it never does: write main (PSD, PNG, edits file), post to Discord, start another workflow (every push trigger is
`branches: [main]`; a GITHUB_TOKEN push starts none), or
hold a write token while it parses the PSD and the edit (only the publish job writes). Budget: 3 REST blob reads a stat
preview (manifest, PSD, PNG; + the chart for an ability, + new Types/ icons), against GITHUB_TOKEN's 1,000 an hour for the
repo, shared with card-sync (and card-edits until 2026-10-24). Size: about 60 KB a preview.

The mock-up's plates (`card_plates._without`) take the bake's `reveal_offset` too, so a title or type icon taken off leaves no box (12-29: P.A.N.D.A. Mk F, Pandora, The Beholster).

### 2.8 Token picker and variant pictures (owner request 2026-10-23 ~18:00; branch `work/token-picker`, both repos, not merged)

Owner: "typing a type in stoogedings (which starts with a [ symbol) will auto suggest types with the visual next to the
suggestion and narrow the selection as the person types", so nobody has to memorize the tokens, variants included.
Full notes: TTSCardMaker `site/NOTES.md` §19; user docs: `site/README.md` Editing.
- **Where it works:** the ability and note fields, in the Edit dialog (`#ef-ability`, `#ef-note`, cards and rulebook
  pages) and inline (`.inline-ability`, `.inline-note`), marked `data-tokens`.
- **What it suggests** (`tokens.js`, pure helpers `openToken`, `suggest`, `applyChoice`, `vocabulary`): after `[`, the
  icons by `norm` (the site's lenient key, §1.6): exact name or alias, name prefix, alias prefix, then inside a name
  or alias (2+ letters), and only when none of those match (3+ letters) a typo's (a start one edit away, two from 6
  letters: `[fier` → fire, field); types before stars, then the most used in the cards' text, then by name; an exact
  name is followed by its variants. After `name:`, `VARIANTS` (= the bot's `ICON_VARIANTS`: tint, sticker, no, glow,
  darkglow). After `(`, the font's 341 badge tags (`badge_tags`, the cards' own first, the first 70 last;
  up to 7 characters, `(-1/2GCD)`) starting with what was typed; text that starts in lower case or holds a space
  never opens it ("(see below)"); "(Only once)" opens at "(O" and closes at "(On". Accepting writes the canonical
  `[name]`, `[name:variant]` or `(TAG)` over what was typed; text after the caret stays (`[fi|and ice` → `[fire]and
  ice`) unless the caret is inside a token closed by `]`/`)` on the line, which is replaced whole, a plain icon
  keeping its `:variant` (`[fi|re:glow]` → `[fire:glow]`). Until the 2026-10-23 review the rest of the word after the
  caret was replaced too, even with no `]` (it deleted words).
- **Keys:** ↑ ↓, Enter or Tab accept, Esc closes the list only (a capture listener stops it, so inline editing's Esc
  and the dialog's come on the next press); click or tap accepts (mousedown prevented: the field and the phone
  keyboard keep the focus); `execCommand("insertText")` keeps undo and fires the `input` the live preview listens to.
  ARIA: listbox/option rows, `aria-autocomplete="list"`, `aria-expanded`, `aria-controls` (while open),
  `aria-activedescendant` on the field (no `role=combobox`: it would hide a textarea's textbox role), a live count;
  the list sits inside the field's `[role=dialog]`. IME: no refresh while composing; keyCode 229 never accepts.
- **Variant pictures** (`build_site.py`): `build_icons` calls `variant_art`, which draws each with the font build's
  `icon_art` (the per-icon part of `build_stoogedings.build()` moved into a function the font build calls too; the font
  rebuilt byte-identical). tint and sticker take the text colour in the font, so their pictures are white masks
  style.css paints with `currentColor` (`.tokm`); glow and darkglow are the font's halo PNG with the icon on it
  (`.tokv`). Each sits in a square around the icon's box reaching `iconVariants` past it (0.0729 = OUTLINE/HEIGHT,
  0.3021 = GLOW_SIZE/HEIGHT, whole pixels at 96 px), with negative margins above and below, as the font's halo spills
  past the line. Cached by blob + a hash of the build script and tint mode; cold 12 s for 91 icons, warm 0.1 s.
  Needs numpy, opencv-python-headless and fonttools (the font build's requirements; `site/build/requirements.txt`
  includes them and site.yml sparse-checks out the script on that branch, and hashes it into the image cache's key);
  without them, one warning and the plain icon for every variant, never a failed build. text.js reads a variant
  exactly (`splitToken`, also the mock-up's): one the font has no ligature for (`[fire:]`, `[fire:glows]`,
  `[fire: glow]`) is letters, as on the card (2026-10-24; the parser still reads `[fire:]` as `[fire]`).
- **Tests:** AutoCroissant `tests/test_token_picker.py` (`AC_SITE_SRC` points it at a checkout; one smoke test since
  2026-11-12: a choice replacing the partial token); `tests/test_badge_parity.py::test_site_reads_variants_as_the_plain_icon` now covers data
  without pictures. Browser check: WebKit (WKWebView, offscreen) driven by
  `~/Documents/Tools/wt/scratch/picker/browser/shoot.swift`; screenshots in `.../picker/shots/`. **The harness hides
  IndexedDB on purpose:** WebKit wraps CryptoKeys stored there (the site's sealed sign-in) with a login-keychain
  master key, and a recompiled harness binary is a new keychain identity, so each run then waits on a keychain
  prompt (this happened 2026-10-23: item "shoot WebCrypto Master Key").

