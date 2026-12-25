# Session 2026-12-25: 30 review findings

A read-only review from the mac-admin session (`/Volumes/Work/mac-admin/reviews-2026-12-24/AutoCroissant.md`, 30 items; the
owner asked for them to be fixed, and for the timeline tools to be archived and everything pushed). Each item was
reproduced or traced before its fix. None was wrong.

| Items | What changed |
|---|---|
| 1, 11, 12 | Bake: a stacked Ability box grows back when its text gets shorter (verdict field `ability_fits`), an Ability's copies shrink with it, a long box title keeps its last lines |
| 2 | Bake: another stars edit on a card with a texture copied per star starts from the maker's stars |
| 3 | Bake: a stars move takes the card's paths in `TTS/decks.json` along |
| 13, 14, 15 | Bake: an old effect layer problem refuses only an Ability edit; a deleted title box changes the joined watermark; a printed box beside numbered pictures settles the other boxes |
| 16, 17, 18, 20 | Guards: two quick pushes tell each issue once (`_still_open`); silent fixes reach pushed `NameN.png`s and picture 2 alone; a PSD renamed alone gets its numbered PNGs |
| 19 | Card checks: a second picture's own edit never flags the first card |
| 4, 5, 21 | Card search, bot and website: a timing's words find its tag (`TIMINGS`), `auto equip` finds auto-equip, OS/OD/BOT/SP... alone is a word in an ability (`SHORT`) but any part of a name |
| 6, 24 | `/update_stats cards:` takes names as `/query` does and starts nothing for an unknown one; a Card checks commit reloads nothing |
| 7, 8, 9, 26, 30 | Music: /pause resumes, /stop ends a loop, folders and replays start on an idle bot, `/play` takes `/list`'s names |
| 10 | `/update`: a failed pull leaves the bot answering |
| 22 | `/query as_of`: that day's picture under the file's old name |
| 23 | Reminders and late replies reach archived threads |
| 25 | Forum votes: a toned thumb counts with the plain one |
| 29 | The timeline tools and their 15 test files are on `archive/card-timelines` (owner 12-25) |

Found on the way and fixed:

- **The live bot's card list had not refreshed since 11-26.** A PNG in no folder (`pacman.png`) made `_add_file_to_registry`
  raise, so newer and moved cards did not resolve.
- Several songs queued at once: each start took a song and only one played.

## Shipped

AC 4660bb34, TC 792aaf85, jetson 4660bb34 (02:17: 42 commands, 780 cards; the card list went from 2,009 saved entries to
2,035); then items 27 and 28 as AC 8b1d2427 (card tooling: no deploy; 1170 passed). Suite: 1168 passed (1352 less the timeline tests), in 8 file groups at `-n 2`. Reviews before the push: two on API
credits (one blocker, in the guards, fixed), then the credits ran out and an Opus agent read the bake (its blocker was
disproved on the live data: `db/verdicts.json` holds 10 cards' sizes; two small fixes made).

## Items 27 and 28 (owner 12-25: "ship item 27, see if we can improve upon it at all. you can also do item 28")

- **27**, rebuilt rather than the held patch: `gate_step` draws the box each stars or types edit can change right after it
  and refuses a pixel outside that edit's region, `gate_dirty` checks the rest against that. No whole-card render is left
  (`gate_outside`, `gate_untouched` deleted), no refusal is loosened, and a lone stars or types edit's merge cuts from the
  gate's render too. 83 edits on 26 cards (7 with Photoshop's stored preview): the same PSD bytes, PNG bytes and refusals;
  CPU 1.88 -> 1.28 s (Yin Yarn stars and HP), 1.11 -> 0.53 s (Bulborb Larva stars and types), 25% less over 41 baked
  edits, 38% over 24 on the preview cards. An Opus review (the credits were out) found what the sample had not: a text cut
  by one box and not the other (`_whole_text`), a star sharing a text's layer id (`shared_ids`), the lost `drawable` check.
- **28**: what the linked redraw refuses stays in the PSD's `db/links.json` record (`refused`): a hand note, not due again
  until the PSD, the file, a PNG or the drawing tools (`requirements-cards.txt`'s pin) change. Nothing is kept of a file
  that could not be fetched, nor when icon glyphs were drawn in the same rewrite. No workflow change.

## Seen, not changed

- `/play` takes any path on the host, not only `music/`.
- A main PNG needs only the 25% floor before a silent fix is drawn into it.
- A baked verdict goes with the card's last edit field, and its remembered scales with it.
- `mockup.js` never grows a stacked box back, so its preview of one is smaller than the bake.

## Lessons

- `prev_music` held cleared songs on purpose since 2024 (/replay_all brings them back): the review's fix would have dropped that.
- Measure a search change on the live cards: whole-word SP would have hidden 28 cards by name, whole-word DMG 32 with CDMG.
- The jetson's git is 2.25.1: `ls-tree --format` needs 2.36.
