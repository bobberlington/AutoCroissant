# impossibility-simulator-rules: provenance

Part of `impossibility-simulator-rules`; index and scope: `../SKILL.md`.

## Provenance and maintenance

Source: `site/rulebook/` in `~/Desktop/TTSCardMaker`, plus the card data on its `data` branch. To re-verify a rule, read its chapter and compare; to re-verify a
count, run the row below on the current card data (`git -C ~/Desktop/TTSCardMaker fetch -q origin +data:refs/remotes/origin/data; git -C ~/Desktop/TTSCardMaker show origin/data:db/stats.json > /tmp/s.json`, or the site's built `cards.json`).

| Fact | Re-verify with |
|---|---|
| 24 chapters | `ls ~/Desktop/TTSCardMaker/site/rulebook/*.md \| wc -l` |
| Old tags only in ch 23 | `grep -nE '\b(E[0-9X]+G?T\|FG?TE[0-9X]+G?T\|[0-9X]+PG?T)\b' ~/Desktop/TTSCardMaker/site/rulebook/*.md` |
| The old words are gone | `grep -rni "field item\|lane turn" ~/Desktop/TTSCardMaker/site/rulebook/*.md ~/Desktop/TTSCardMaker/site/Constructed\ Ban\ List.txt` (prints nothing) |
| The bot's copy of the chapters | `git -C ~/Desktop/TTSCardMaker show origin/data:db/rulebook.json \| python3 -I -c "import json,sys;print(len(json.load(sys.stdin)['chapters']))"` (24) |
| Tag counts (§3, 2026-10-22) | `python3 -I .claude/skills/impossibility-simulator-rules/scripts/tags.py /tmp/s.json` (matches (1/2CD) and (-1/1GCD); prints a total line) |
| Card evidence (§3 "What the cards show") | `python3 -I .claude/skills/impossibility-simulator-rules/scripts/lines.py /tmp/s.json`: lines per family with (OYT)/(AAT), the tag before each (nU), line starts, cooldown tags after other text, (a/bCD) cards |
| Status effect texts, mentions | `python3 -I .claude/skills/impossibility-simulator-rules/scripts/mentions.py /tmp/s.json`; or `/query_ability type==debuff` |
| Card counts by kind/stars/type (cards.json: 773 rows, 298 creature rows, 46/103/93/56; 2026-10-22) | `python3 -I .claude/skills/impossibility-simulator-rules/scripts/counts.py /tmp/s.json`, `.../scripts/agg.py /tmp/s.json`; `scripts/rows.py` reads both shapes for all four |
| stats.pkl counts used above (297 = 45/103/93/56, 75 untyped, per-type distinct creatures, 182 item PSDs) | `python3 -I -c "import json,collections as c;s=json.load(open('/tmp/s.json'))['cards'];cr=[v for v in s.values() if v['card_type']=='creature'];print(len(cr),sorted(c.Counter(v['stars'] for v in cr).items()),sum(1 for v in cr if not v['types']),c.Counter(t for v in cr for t in set(v['types'])),len({v['path'] for v in s.values() if v['card_type']=='item'}))"` (`set()` per creature, not icon occurrences) |
| Cards that say "lane" | `python3 -I -c "import json;[print(k,'\|',v['ability']) for k,v in json.load(open('/tmp/s.json'))['cards'].items() if 'lane' in (v.get('ability') or '').lower()]"` |
| Ban list (53) | `grep -c ' - ' ~/Desktop/TTSCardMaker/site/Constructed\ Ban\ List.txt` |
| Website hand rule | `grep -n "HAND\|FIELD_MAX_STARS" ~/Desktop/TTSCardMaker/site/assets/deck.js` |
| Tag tooltips | ch 23; `grep -n "tag_meanings" ~/Desktop/TTSCardMaker/site/build/build_site.py` |
| Slash commands | `grep -n 'name="query_rulebook"\|name="export_rulebook"' main.py`; `grep -n rulebook_dff commands/query_card.py` |
| Rounding table (07: 20 rows, 6 change columns) | `python3 -I -c "import re,os,math;R=[[float(x) for x in re.findall(r'\d+(?:\.\d+)?',l)] for l in open(os.path.expanduser('~/Desktop/TTSCardMaker/site/rulebook/07-stats.md')) if re.match(r'\| \d',l)];print(len(R),sum(math.floor(2*r[0]*(1+k)+0.5)/2!=v for r in R for k,v in zip((-.25,-.5,-.75,.25,.5,.75),r[1:])),'mismatches')"` (prints `20 0 mismatches`) |
| Old rules | `ls ~/Desktop/TTSCardMaker/MDW/Old\ Rules/Rulebook/*.psd \| wc -l` (48; `MDW/Old Rules/README.md`) |
| TTS save facts (data-facts §7) | copy `TTS/audit.py` from TTSCardMaker `843a4a99` (removed 2026-10-25: `git show 843a4a99:TTS/audit.py`) to a scratch folder, set `OUT` to that folder, `REPO` to the clone and `RULES` to `OUT/decks.json`, run it with `python3 -I` (it writes only to `OUT`); `TTS/AUDIT.md` (the 2026-10-20 run) is at `843a4a99` too |

When a chapter changes: update this skill (the section stating the rule, its citation, Known gaps). When cards change: after the Card sync data commit, rerun
tags.py, lines.py and mentions.py on its db/stats.json (or on the site's cards.json); refresh §3 and data-facts §4. If the ban list moves: update §2.

2026-10-22: counts re-measured after the cooldown update (TTSCardMaker `73904dbd`). 2026-10-25: scripts read db/stats.json. 2026-11-01: restated from the chapters; the
verbatim Photoshop extract and its build scripts removed (a copy would drift; they remain in git history). 2026-11-05: §3's ring paragraph (ch 23 "Reading the ring" at TTSCardMaker 0ade8c3d).

2026-11-21 (wrap-1121): two Known gaps entries the owner ruled non-issues (2026-11-10: never recorded or raised) deleted,
with Time Riddle's pointer to them;
/query_rulebook is a loose word search by section (here and in data-facts §8); data-facts: the Morgue's 13 PNGs and the
website's 75 lost cards. Checked at AC ea0db694, TC 0cb95c33.

2026-11-23 (wrap-1122): "Smoldering" as chapter 19 spells it since TC 2be56ea7 (owner 2026-11-22; here, the glossary
and data-facts §3); "4. The bot" and data-facts §8: what /query_rulebook finds since 2026-11-22, /query's ban list, `!`
on any term; the lines TC 876f5b70 and daca7927 respelled (owner 2026-11-23: occurs, affects, signify, Abilities,
certain, abbreviations) quoted as they read now (here §1, §3, §7; the glossary §1, §2; data-facts §2). Checked at AC
541feb9c, TC 93e5892f.
