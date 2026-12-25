# autocroissant-run-and-operate: forum-votes

Part of `autocroissant-run-and-operate`; index and scope: `../SKILL.md`.

## 13. The proposal forum (/forum_votes, 2026-11-09)

commands/forum_votes.py, owner's spec 2026-11-09. In the watched forum (default 1569539619471499324):

| When | What the bot does |
|---|---|
| a post is made (`on_thread_create`), or found open at a start / when turned on / another forum set (active posts without Closed, and archived ones not locked and without Closed) | the tag Open if missing; 👍 👎 :abstain: on the first message |
| 6 days after the post was made | "<@&role> please vote on this change. Voting closes in 24 hours." (the hours left; "now" when overdue; that role only may ping); tag Closing Soon |
| 7 days | "Voting is closed. Most votes: 👍 (5)." (any emoji, the bot's own vote and :abstain: not counted; ties all named; "No votes."); a winner that is not 👎 (and does not tie with 👎) gets one message in the results channel (default 1087579710428565526): "Most votes: 👍 (5). <post link>" and the proposal's first message quoted below it (cut to 2,000 characters; no forward since owner 11-09: the link shows the title); Open and Closing Soon off, Closed on; locked and archived |

Steps already due run at once, in order (an old post found open is pinged, then closed). A deleted post leaves
`forum_votes.json` at once (`on_raw_thread_delete`), else at the next start or within the hour (the open posts the
gateway does not list are read: only Discord's Unknown Channel drops one; any other error keeps it, logged once). A
post given Closed or locked and archived by a person is dropped; a post a person only locks waits (no step runs) until it is unlocked,
then its overdue steps run. Each part is recorded in `forum_votes.json` when done, so a restart repeats nothing. The
tags and the lock need **Manage Threads** in the forum (the bot's role; tags on a person's post, lock, archive): without
it, or when Discord refuses one, that part WAITS (since 11-16: logged once, `Forum votes: post N: lock waits (...)`, kept
in the post's `waiting` list, tried again every pass, never recorded as done; `/forum_votes` shows "⚠ N posts wait"); the
note and winner message still go, and the post closes at the first pass after the permission is granted (Open and
Closing Soon, moot by day 7, are skipped). Any other part Discord refuses for good (a 4xx such as the 20-reactions
limit) is logged once (`... reactions failed: ...`) and skipped, so the later steps still run; a server error, rate
limit or network failure is retried next pass (5 minutes). A failed winner message is logged and the close goes on; the
winner message is sent once (after a restart mid-close the bot finds them in the results channel's
last 50 messages). A failed listing of the forum's archived posts at a start is asked again every pass until it works.

- `/forum_votes` (admin): no options show the state; `enabled`, `forum`, `role`, `results` (IDs or mentions) change it.
- One bot identity per server: a second identity running the votes (the Mac's Waxwell) skips a ping, note or
  winner message any bot already sent, but adds its own 👍 👎 :abstain:, which the other identity counts as votes (only
  the counting bot's own reaction is taken off). Turn it off there before its first start: `forum_votes.json` holding
  `{"schema": "autocroissant.forum-votes", "settings": {"enabled": false}, "posts": {}}`.

