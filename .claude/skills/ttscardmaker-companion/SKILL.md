---
name: ttscardmaker-companion
description: "The TTSCardMaker side (~/Desktop/TTSCardMaker) that AutoCroissant depends on. Use for: the stoogedings icon font ([fire] tokens, [x:tint] / [x:glow], timing-tag badges and the cooldown ring, build_stoogedings.py, adding an icon), font and template rollouts (card_sweep), the card website (site/, build_site.py, site.yml, editor, deck builder, previews), the TTS save, missing fonts, Photoshop JSX, effect layers, migrating PSDs to tokens."
---

# TTSCardMaker companion: icon font, card website, fonts, Photoshop automation

AutoCroissant (the Discord bot) reads card PSDs from **TTSCardMaker** (`MichaelJSr/TTSCardMaker`, cloned at
`~/Desktop/TTSCardMaker`; a blobless partial clone with full history since its fresh clone on 2026-11-10; it was
shallow before; every git call there with `GIT_NO_LAZY_FETCH=1`). On 2026-10-19 three things
were added on the TTSCardMaker side that the bot now depends on or feeds: the **stoogedings** icon font, a static **card-browser website**, and a
**missing-fonts audit**. Photoshop scripting recipes were worked out along the way. This skill is their operational
home. Committed and pushed to TTSCardMaker `main`: 54278c1 (stoogedings font + `stoogedings-src/`, Effect Layers
scripts, missing card fonts), c3e9f66 (effect layers), 3ef3776 (`site/`, `.github/workflows/site.yml`,
`MDW/Card Authors.txt`), 81ca0ea..027fd0d (site features), 9fbe683..81dfc2a (site README; TTS save, `TTS/decks.json`
and tts-save.yml; printed card names; the Table tab 0d49893 was reverted by 75692fb), 15a16be (subseries), 13ac680
(website files `MDW/` -> `site/`, Action env overrides; head on 2026-10-20). The site is live (§2).

The parser side of tokens (how `psd_parser.py` reads a layer set in the font, plus the four new problems) is owned
by **impossibility-cards-reference §4.1**. This skill only summarizes it.

## Where to read

This file is the index. Read only the file you need from `reference/`, or grep them all: `grep -rn "<word>" .claude/skills/ttscardmaker-companion/reference/`.

| File | Size | Holds | Read it for |
|---|---|---|---|
| `inventory.md` | 17 KB | §0 | where a TTSCardMaker file, script, workflow or module lives |
| `badges.md` | 19 KB | §1.2 | timing-tag badges, the cooldown ring, badge grammar and sizes |
| `icon-font.md` | 17 KB | §1, 1.1, 1.3, 1.4, 1.5, 1.6, 1.7 | [token] spelling, the manifest, rebuilding the font, renaming or adding an icon |
| `font-variants-rollouts.md` | 20 KB | §1.8, 1.9, 1.10, 1.11, 1.12 | :glow / one-colour variants, a font or template rollout (card_sweep), status effect cards |
| `website-features.md` | 22 KB | §2.4 | which file to change for a website feature (one long table: grep it) |
| `tts-save.md` | 10 KB | §2.6 | the TTS save step and its history |
| `website-previews.md` | 11 KB | §2.7, 2.8 | card previews, the token picker, variant pictures |
| `website-build.md` | 26 KB | §2, 2.1, 2.2, 2.3, 2.5 | build_site.py, site.yml, local preview, what a site change means for the bot |
| `fonts-audit.md` | 11 KB | §3 | a missing font, font_check, the push guard on fonts |
| `photoshop.md` | 9 KB | §4 | driving Photoshop from scripts (JSX, alerts, smart objects) |
| `psd-tokens-effects.md` | 14 KB | §5, 6 | moving PSD icon layers to tokens; word effects and effect layers |
| `provenance.md` | 17 KB | Provenance and maintenance | re-verifying a fact after editing this skill |

## When NOT to use this skill

| Task | Use instead |
|---|---|
| How the parser reads font tokens, canonical forms, the four ICON problems, gap injection | impossibility-cards-reference (§4.1, §4) |
| Values and defaults of `ICON_FONT_PREFIX`, `ICON_MANIFEST_PATH`, `ICON_VARIANTS`, and the type_emojis constants | autocroissant-config-and-flags |
| Running `/update_stats`, `/sync_emojis`, reminders | autocroissant-run-and-operate |
| Gating a card data commit (also a website publish) | autocroissant-change-control |
| Proving a parser change is neutral (old-vs-new parser over all PSDs, sandboxed sweep) | autocroissant-validation-and-qa |
| Discord-side symptoms (emojis not rendering, command missing) | autocroissant-debugging-playbook |

