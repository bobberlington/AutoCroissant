# autocroissant-failure-archaeology: entries-5-9

Part of `autocroissant-failure-archaeology`; index and scope: `../SKILL.md`.

## Entry 5 — The Big Massive Refactor (366c8d9, 2025-10-20)

- **Symptom/motive**: the pre-refactor bot was dict-pickles + ad-hoc modules (`metadata.pkl`, `descriptions.pkl`-era remnants, `channel_text.py`).
- **What the diff shows** (`git show 366c8d9 --stat`): 4,223 insertions / 1,752 deletions across 16 files; `channel_text.py` renamed → `analytics.py`; `management.py` born; and **stats.pkl, old_stats.pkl, metadata.pkl were DELETED from the repo** (`Bin → 0`) — a deliberate schema reset. Pickles were re-seeded fresh by the next PICKLE (793abf1, 2025-10-26, a 66-byte old_stats).
- **Consequences that still bind today**:
  - `stats.pkl` values are `CardInfo`/`CardStats` **@dataclasses pickled as `commands.psd_analyzer.*`** (defined in commands/card_models.py since the 2026-10-20 split, `__module__` pinned) → since psd_analyzer's re-export went (2026-11-12), unpickling maps `commands.psd_analyzer` onto `commands.card_models` (autocroissant-analysis-toolkit Recipe 6; repo on `sys.path`, no config.py). Renaming CardInfo, CardStats or their fields breaks every existing pickle.
  - Any pickle from a checkout ≤ `366c8d9~1` is **legacy plain-dict format** and will not load through current code paths.
  - `metadata.pkl` never returned (its role folded into stats.pkl); `descriptions.pkl` was already dead (Entry 7).
- **Status**: settled architecture. Schema details are owned by impossibility-cards-reference; the pickles-in-git decision rationale by autocroissant-architecture-contract.

---

## Entry 6 — The cythonization wave (Dec 2025), its long tail, and its reversal (2026-11-11)

- **f7c915c** (2025-12-02 20:18, "cythonized the code"): `setup.py` born (181 lines) — compiles command modules with `wraparound=False`, `boundscheck=False`, `cdivision=True` (setup.py:36-48 on 2026-10-20; bounds checks and wraparound on since 2026-10-23, setup.py:25-26); `cython` added to requirements.txt; `.gitignore` +73/−14 (87 changed lines) of build-artifact patterns; and a mechanical sweep converting every `x[-1]` to `x[len(x) - 1]` across frankenstein/psd_analyzer/query_card (negative indexing is banned under `wraparound=False`). **Cost of the sweep**: the removeprefix bug (Entry 1, fixed 2026-10-19) and the `dirname` classify bug (fixed fb47b5d) — both born in this one commit.
- **45de566** (same evening, 21:25, "cythonized more files"): moved `management.py`, `music_player.py`, `diffusion.py` from the exclude list INTO `INCLUDE_FILES` — their original wary comments ("Complex async operations with discord.py", "ThreadPoolExecutor with Process/Queue-like issues", "PyTorch callbacks and dynamic function registration") survive as ironic annotations on the INCLUDE list (setup.py:31-32 on main; the diffusion line left with the AI code, Entry 10.16). Also converted music_player's remaining `[-1]`s.
- **Excluded from compilation, with reasons** (setup.py:8 and the INCLUDE_FILES comments): `main.py` (entry point), `config.py`/`global_config.py` (configuration), `commands/update_bot.py` (uses execv/execl for restart), `commands/utils.py` (core utilities, decorators, dynamic behavior), `__init__` files, setup.py itself. Net: **8 of 10 command modules compiled** as of 2026-07-11; **7 of 10** since 2026-10-20 (`commands/type_emojis.py` arrived uncompiled on 2026-10-19; `diffusion.py` left main, Entry 10.16); 11 compiled after the psd_analyzer split (Entry 10.27), 10 since repo_traverser.py went (2026-10-25).
- **dd800bc** (2026-01-30 23:15): a `bboxes[-1]` had crept back into psd_analyzer (`max_height = max(bboxes[-1][1].y // 3, card_mid_y)`); converted to `bboxes[len(bboxes) - 1]`. Nothing enforces the idiom automatically — it is maintained by hand, and this commit is proof stragglers happen. Do NOT "clean up" `x[len(x) - 1]` back to `x[-1]` in the 7 compiled modules.
- **bf9478e** (2026-01-26 17:02, "lazily import torch and diffusers"): closed the era — `import torch` at module top replaced by `get_torch()` / `torch_available()`, so the compiled+core bot runs with zero AI overhead. Doctrine and mechanics owned by autocroissant-ai-boundary (branch `archive/ai-generation`).
- **Today (2026-10-19)**: no `.so`/`.c` artifacts exist in the working tree. The stale-`.so`-shadows-your-`.py` trap and build/clean procedure are owned by autocroissant-build-and-env.
- **Cython 3.3 tail (2026-10-19)**: management.py had silently stopped compiling under Cython 3.3 — Entry 10.5.
- **Status until 2026-11-11**: settled discipline; its one long-lived casualty (Entry 1) was fixed 2026-10-19. The meta-lesson: mechanical rule-enforcement sweeps need per-line semantic review — `split(x)[-1] ≠ removeprefix(x)`.
- **REVERSED 2026-11-11 (owner, from the Fable design panel's design 3 and its two judges)**: Cython is off for
  AutoCroissant. `setup.py`, `tests/test_setup_build.py`, Cython and setuptools are gone; the jetson runs the `.py`
  files the suite tests. The measurement that decided it, on the jetson (11-10, the live checkout's `.so` against the
  same `.py`, two runs each): the 58 distinct real `/query` strings from 15 days of the journal took **22.6-23.3 ms
  compiled, 21.9-22.0 ms plain**; `ability 'draw'`, `lookup guess`, `rulebook 'swap'` and `prep_dataframes` within
  noise. Re-checked before the switch (11-11): the 70 real queries (68 distinct) replayed through the live compiled code
  in the old venv and through the plain branch in the new bot-only venv gave identical replies, warm pass 262.5 ms
  compiled against 257.3 ms plain. What it cost meanwhile: 126-166 s of gcc per deploy (208 s full), production
  running code the suite never ran (C division, enforced annotations), `/update` leaving stale `.so` (it pulled without
  a build), Entries 1 and 10.5. What it retires: the `x[len(x)-1]` idiom's reason (existing code is left as written; no
  sweep), the 10-23 bounds-check setting (9919a14), Cython 3.3's redeclare rule, the stale-.so and SEGV playbook rows
  (deploy.sh now removes leftover `.so`/`.c`/`build/`). Do not re-propose compiling the bot without a query-latency
  measurement that beats this one: the queries spend their time in pandas and string work. OJWikibot's own Cython is
  its session's (it compiled 24 modules with `boundscheck=False`, 578 s a deploy).

---

## Entry 7 — Dead ends and deleted artifacts

Recovered via `git log --diff-filter=D --name-only`. For each: what it was, why abandoned, what replaced it.

| Artifact | Born | Died | What it was / why abandoned / replacement |
|---|---|---|---|
| `venv/` (1,468 files, 380k lines) | 737f78e 2023-11-15 | **ed18602** 2023-11-15 | The whole virtualenv was committed on day one, deleted the same day (-380,450 lines, +4-line requirements.txt). Replacement: requirements files. |
| `aliases.py` | initial commits | **308e17c** 2023-11-15 | Hardcoded dict of Bloons filename aliases PLUS the original `"."`-prefix command dispatch table (`.help`, `.restart`, `.pull`...). Replaced by `aliases.pkl` (runtime-mutable via alias commands) — the oldest pickle lineage in the repo. |
| `commands/Text_Export.jsx` | 2a5a799 2023-11-17 | **7fc6f63** 2025-01-19 "In progress work on psd_analyzer" | A third-party **Photoshop ExtendScript** ("TextConvert.Export 1.1" by Bramus, customized with `write_stats_at_end`/`last_path`). The original extraction pipeline: open PSDs in Photoshop, batch-export text layers to text files, build the descriptions database from the exports. Abandoned once in-Python `psd-tools` parsing matured. Replacement: `PSDParser` in commands/psd_analyzer.py. |
| `descriptions/creatures.csv` | descriptions era | **c91d7b6** 2025-01-31 | CSV sidecar of the exported-text era. Same fate as above. |
| `descriptions.pkl` | 2a5a799 2023-11-17 | **bb58387** 2025-03-10 | The exported-text database itself. Fully superseded by `stats.pkl` as the single source. |
| `commands/convert_nf4_flux.py` | 1efe116 2024-08-20 | **f40152e** 2025-01-15 | 144 lines vendored from transformers internals (`_replace_with_bnb_linear`, `create_quantized_param`...) to hand-quantize Flux to NF4 before libraries supported it. Superseded the day diffusers/transformers shipped native `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4")` — used in `_init_flux_pipeline`, `archive/ai-generation:commands/diffusion.py:262-290` (removed from main, Entry 10.16). |
| `requirements-linux.txt`, `requirements-linux2.txt` | b22dd42 2024-07-18 | **3f9a96d** 2024-08-18 | One-month experiment: Linux/CUDA-box dep lists pinning torch wheels via a Stanford mirror (`-f https://cs.stanford.edu/~nfliu/...`). Superseded by the single `requirements2.txt` with a pip index-URL line — commented out by **ca0b821** (2025-12-02) so plain installs are platform-neutral (CUDA box uncomments it). The 2026-07-11 reorg (committed in a7a4bb3) made requirements.txt core-only and requirements2.txt the full AI set; requirements2.txt left main with the AI code (Entry 10.16). |
| `commands/tools.py` | 5c3b1ab 2024-07-14 (brought `to_thread`) | not dead | **Correction**: not deleted — **renamed** to `commands/utils.py` in f40152e (2025-01-15), `commands/{tools.py => utils.py}` with 0 content change. |
| `music/README`, `models/output/README` | — | b4af57e 2024-12-20, b22dd42 2024-07-18 | Placeholder READMEs to keep empty dirs in git; dropped once .gitignore/dir conventions settled. |
| `metadata.pkl` | fbc407b 2025-05-05 ("added the META pkl...") | **366c8d9** 2025-10-20 | Dict-pickle sidecar of the pre-refactor era; folded into CardInfo fields in stats.pkl (Entry 5). |

---

## Entry 8 — Smaller settled battles (each verified by diff)

### 8.1 Message splitting vs code fences

- **Symptom**: long messages with multiple ``` code blocks split mid-fence, breaking Discord rendering; then splitting crashed outright.
- **Root cause & fixes**: old `split_long_message` only handled a message that both started AND ended with a single fence. **e21b986** (2026-01-18) rewrote it with an `in_code` fence-tracking loop — but also removed the `max_length` default, breaking callers that passed no argument. **d699b3f** (2026-01-26) restored `max_length: int = BREAK_LEN`.
- **Status**: fixed; current `split_long_message` at utils.py:248, BREAK_LEN=1950 (utils.py:19). (e21b986 also introduced `ABILITY_EXCLUSIONS`, psd_parser.py:1271 on 2026-10-25; since that day only card_standards' R3 waiver: cards need no ability; deleted 2026-11-09.)

### 8.2 Deploy items / card.types clobber + force_update born

- **Symptom**: item cards (the "deploy items") showed wrong types.
- **Root cause**: after per-layer processing correctly appended above-midline icons to `card.types` (psd_parser.py:742-747 on 2026-10-25), a later block **overwrote** it with the below-midline bbox list: `card.types = [name for name, _ in type_bboxes if name]` — i.e. types became the inline-ability icons.
- **Fix**: **f94d95f** (2026-01-18) deleted the overwrite. Same commit: added `MISSPELT_CARD_TYPES = ['undread', 'tornado']` validator (now `+ 'error'`, psd_parser.py:26 on 2026-10-25 — today's single problem card "20 Creature Types" trips `tornado`), and threaded the `force_update` parameter end-to-end (slash param born here; its interaction with archiving is Entry 3).
- **Status**: fixed in f94d95f.

### 8.3 Don't overwrite stats with empty stats

- **Symptom risk**: a failed or empty traversal (API error → zero files seen) left `dirty_files` empty, then the unconditional `prune_clean_cards(); save()` at the end of `update_stats` would archive EVERY card and save a gutted database.
- **Fix**: **fb47b5d** (2026-01-15 17:23) gated it: `if (num_updated > 0): prune_clean_cards(); save()`. (Same commit fixed the `dirname` classify bug — Entry 1's sister.)
- **Status**: fixed in fb47b5d, gate corrected 20 minutes later (8.4).

### 8.4 Save pickles only when something changed — the "am forehead" commit

- **Symptom**: even with 8.3's gate, pickles were re-saved (and clean-pruned) on every run with zero changes.
- **Root cause**: `num_updated` is the **progress counter** — it increments for every traversed file (`num_updated % UPDATE_RATE` drives progress messages) — so `num_updated > 0` was true on any non-empty traversal.
- **Fix**: **4e03190** (2026-01-15 17:43), commit message literally **"am forehead"**: the returned/gating counter switched to `num_new` (increments for new cards and content-updated cards, not moves, not unchanged). **2ff52b2** (18:55 same day) is only the annotation cleanup (`-> tuple[list[str], int]`, parenthesized returns).
- **Status**: fixed in 4e03190. This is the canonical example of why you read diffs, not messages: the commit that made the pickle-save gate real is titled "am forehead", and the commit lore had mis-attributed the fix (see Entry 9).

### 8.5 Alias case-insensitivity

- **Symptom**: aliases stored with original casing; lowercase lookups missed them.
- **Fix**: **626e7e4** (2025-12-18): alias keys AND targets lowercased both at insert (`alias_key = f"{alias.lower()}.png"`) and on load from aliases.pkl (dict rebuilt lowercased), plus case-insensitive `endswith` target matching (query_card.py).
- **Status**: fixed in 626e7e4.

### 8.6 Reminders reschedule if past due

- **Symptom**: recurring reminders whose fire time passed while the bot was offline never fired again (or fired stale).
- **Fix**: **105198f** (2025-12-02 — note: NOT Nov 3; see Entry 9): on init, any reminder with a `frequency` whose `when <= now` rolls forward `while when <= now: when += frequency`, then saves. One-shot past-due reminders are not rescheduled. Same commit introduced the shared `TIMEZONE` constant in global_config.py.
- **Status**: fixed in 105198f; the `while` loop was replaced on 2026-10-19 by a one-step jump to the next future slot (Entry 10.6). Reminder ops owned by autocroissant-run-and-operate.

### 8.7 Seed as string (Discord 15-digit int limit)

- **Symptom class**: Discord integer options cap around 15 digits; RNG seeds are 64-bit.
- **Settled convention**: `/ai`'s `seed` param is `Optional[str]`, converted with `int(seed)` + error reply. The in-code comment at `archive/ai-generation:main.py:524` (`/ai` left main, Entry 10.16): "ints are limited to 15 digits or less by discord, so I need to take it as a str and then convert it to an int". Do not "fix" the param type back to int.

---

## Entry 9 — Lore corrections (claims you may hear that the diffs refute)

Earlier internal notes/briefs contain these errors. The diffs win. Do not propagate:

| Wrong claim | Diff-verified truth |
|---|---|
| "Save pickles only when changed = 2ff52b2 + 637698b" | = **fb47b5d** (gate, wrong counter) + **4e03190 "am forehead"** (correct counter `num_new`); 2ff52b2 is annotation cleanup only. **637698b is a PICKLE data commit** (2025-11-25, bot identity, old_stats 3,196→12,039 — balloon #2 in Entry 3) |
| "0490195 landed Jan 30" | 2026-01-**24** 17:01 — 32 minutes before fed8a83, which is why the MISMATCH check judged a freshly-changed injector (Entry 4) |
| "e21b986 and d699b3f landed Jan 24" | e21b986 = 2026-01-**18** 19:10; d699b3f = 2026-01-**26** 16:19 |
| "bf9478e (lazy torch) landed Jan 18" | 2026-01-**26** 17:02 |
| "105198f (reminders) landed 2025-11-03" | 2025-**12-02** 16:56 — same day as ca0b821 (16:58) and cythonization f7c915c (20:18) |
| "tools.py was deleted" | **renamed** to commands/utils.py in f40152e, content unchanged |
| "b22dd42/3f9a96d = 2024-08-11" | b22dd42 = 2024-**07-18**; 3f9a96d = 2024-**08-18** |
| "the whitespace saga = 7 commits" | 7 parser commits **+ 1 mid-saga PICKLE (d31b948)** = 8 commits on 2026-02-08 (Entry 2 table) |

---

