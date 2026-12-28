"""
The proposal forum's votes (owner 2026-11-09). In the watched forum every post gets the tag Open and the
reactions 👍 👎 when it is made (or found open); 6 days later the bot asks the role to vote and adds Closing Soon; at 7
days it posts the outcome (the reaction with the most votes, a person's :abstain: aside), sends a won post's outcome,
link and proposal text (its first message, quoted) to the results channel (never when 👎 is among the top, or nobody
voted), swaps the tags for Closed, then locks and archives the post.

An early end (owner 2026-12-28): on the first pass after each midnight Pacific, a post made before it closes the same
way, without the day-6 step, if over half of the developers (the role's members, less the bots known to hold it) have
one reaction: 👎 too, never :abstain:. Only voters holding the role count here; the reaction with the most of them
decides, and 👎 tied with another leaves the post open. A post at day 7 closes by day 7's count.

An async worker like type_emojis: Discord is awaited on the event loop, the JSON written in a thread. main runs
run_pass every PASS_MINUTES, post_created on on_thread_create and post_deleted on on_raw_thread_delete; /forum_votes
shows or sets the settings; /reminders lists the open posts' next steps (upcoming, read-only). FORUM_JSON
(gitignored, per machine) holds the settings and, per post, the parts done and the last day checked for an early end,
so a restart never repeats one, and a night offline or a check that failed in a way that may pass is made up on a later
pass; the ping and the note also look for a bot's message in the post first, the winner message in the results channel
(a lost file, a restart mid-close). A tag change, lock or archive needs Manage Threads in the forum: without it (or when
Discord refuses one) that part waits, logged once, and is tried again every pass (never recorded as done); a tag that
is moot by the close (Open, Closing Soon) is skipped. A post a person locks waits until unlocked. A deleted post is
dropped at once (the delete event), else by the check of the open posts at the start and every RECHECK (only Discord's
Unknown Channel).
"""
from asyncio import Lock, sleep, to_thread
from datetime import datetime, timedelta, timezone
from json import dumps, loads
from os import fsync, remove, replace
from os.path import exists
from re import compile as re_compile
from traceback import format_exc
from typing import Optional

from aiohttp import ClientError
from discord import (AllowedMentions, ChannelType, Forbidden, HTTPException, Interaction, NotFound, Object,
                     ReactionType)
from discord.utils import snowflake_time

from global_config import FORUM_ID, FORUM_JSON, FORUM_RESULTS_ID, FORUM_ROLE_ID, FORUM_VOTES_ON, TIMEZONE
from commands.utils import queue_command, queue_message

# ========================
# Configuration
# ========================
PASS_MINUTES = 5                            # main's loop: how often due steps run
PING_AFTER = timedelta(days=6)              # the role is asked to vote
CLOSE_AFTER = timedelta(days=7)             # voting closes
OPEN, SOON, CLOSED = "Open", "Closing Soon", "Closed"   # forum tags, matched by name in any case
UP, DOWN = "👍", "👎"                        # the bot's reactions
ABSTAIN = "abstain"                         # a custom emoji people may add, by name: never a vote
MAX_TAGS = 5                                # Discord's limit of tags on a post
HISTORY = 50                                # recent messages searched for a bot's ping, note or winner message
LIMIT = 1900                                # characters: under Discord's 2,000 per message (emoji may count double)
STARTER_WAIT = 2                            # s: a new post's first message can lag its thread
UNKNOWN_CHANNEL = 10003                     # Discord's error code: the post was deleted
ARCHIVED = 50083                            # Discord's error code: the post is archived (the next pass opens it)
RECHECK = timedelta(hours=1)                # open posts checked for deletion (and at the start): missed delete events
PING_WORDS = "please vote on this change"
NOTE_WORDS = "Voting is closed."
SCHEMA = "autocroissant.forum-votes"
SKIN_TONES = dict.fromkeys([0xFE0F, *range(0x1F3FB, 0x1F400)])   # 👎🏽 counts as 👎
MENTION = re_compile(r"<?[#@&!]*(\d{15,22})>?")                 # an ID, <#channel> or <@&role>
NO_MENTIONS = AllowedMentions.none()
DEFAULTS = {"enabled": FORUM_VOTES_ON, "forum": FORUM_ID, "role": FORUM_ROLE_ID, "results": FORUM_RESULTS_ID}
STEPS = {"open": ("open tag", "reactions"),                     # a step's parts, in order (recorded when done)
         "ping": ("ping", "closing tag"),
         "close": ("count", "note", "winner", "closed tags", "lock")}

# ========================
# Global State
# ========================
_settings: dict = {}            # what /forum_votes set (else DEFAULTS)
_posts: dict = {}               # thread id (str) -> {"forum", "created", "title", "done": [parts], "outcome", "end",
#                                 "day": last day checked for an early end, "early": True once it ends early}
_loaded = False
_load_error = None              # FORUM_JSON can't be read: votes off this session, the file left untouched
_lock = Lock()                  # one pass at a time (the loop, a new post, a settings change)
_load_lock = Lock()
_save_lock = Lock()             # saves land in order
_scanned = None                 # the forum whose open posts were included since the start (or the last change)
_checked = None                 # when the open posts were last checked for deletion (None: not since the start)
_gone: set = set()              # posts dropped as deleted (str ids): never included again
_known: dict = {}               # post id (str) -> its thread as last seen (for the listings only)
_logged: set = set()            # what was logged once


class Gone(Exception):
    """The post was deleted."""


class Retry(Exception):
    """A part failed in a way that may pass: the step goes on next pass."""


class Waits(Exception):
    """A tag or lock edit the bot may not make yet (no Manage Threads in the forum)."""


class Post:
    """A post being worked on: its thread and forum and its record (the parts done)."""

    def __init__(self, client, forum, thread, entry: dict):
        self.client, self.forum, self.thread, self.entry = client, forum, thread, entry
        self.done: list = entry.setdefault("done", [])


class Developers:
    """The role's members as one pass sees them (no members intent: each voter asked about once)."""

    def __init__(self, guild, role_id: int):
        self.guild, self.role_id = guild, role_id
        self.total: Optional[int] = None
        self.known: dict = {}                   # user id -> holds the role

    async def count(self) -> int:
        """How many hold the role, less the bots known to (this one is always cached)."""
        if self.total is None:
            counts = await self.guild.role_member_counts()
            role = self.guild.get_role(self.role_id)
            bots = sum(1 for member in role.members if member.bot) if role is not None else 0
            self.total = max(next((n for r, n in counts.items() if r.id == self.role_id), 0) - bots, 0)
        return self.total

    async def include(self, user) -> bool:
        """A person holding the role (one who left the server doesn't)."""
        if user.bot:
            return False
        if user.id not in self.known:
            try:
                roles = (await self.guild.fetch_member(user.id)).roles
            except NotFound:
                roles = []
            self.known[user.id] = any(role.id == self.role_id for role in roles)
        return self.known[user.id]


# ========================
# Helper Functions
# ========================
def _now() -> datetime:
    return datetime.now(timezone.utc)


def _log_once(key, text: str) -> None:
    """Print a problem once per key (a post and a part, a forum and a tag): no flood every pass."""
    if key not in _logged:
        _logged.add(key)
        print(f"Forum votes: {text}")


def setting(name: str):
    """A setting: what /forum_votes saved, else global_config's default."""
    value = _settings.get(name, DEFAULTS[name])
    return bool(value) if name == "enabled" else int(value)


def _created(thread) -> datetime:
    return getattr(thread, "created_at", None) or snowflake_time(thread.id)


def _record(thread, forum) -> dict:
    return {"forum": str(forum.id), "created": _created(thread).isoformat(), "title": getattr(thread, "name", None),
            "day": _day(_created(thread)), "done": [], "outcome": None, "end": None}


def _tag_ids(thread) -> list:
    """The post's tag ids (raw: a REST-only client has no parent forum to resolve tags with)."""
    raw = getattr(thread, "_applied_tags", None)
    return [int(i) for i in raw] if raw is not None else [tag.id for tag in thread.applied_tags]


def _tag(forum, name: str):
    """The forum's tag of that name (any case); a missing one is logged once, never made."""
    tag = next((t for t in forum.available_tags if t.name.casefold() == name.casefold()), None)
    if tag is None:
        _log_once((forum.id, name), f"the forum {forum.id} has no tag \"{name}\": skipped")
    return tag


def _has(forum, thread, name: str) -> bool:
    ids = set(_tag_ids(thread))
    return any(t.id in ids and t.name.casefold() == name.casefold() for t in forum.available_tags)


def _passing(e: Exception) -> bool:
    """A failure that may pass (a 5xx, 401, 408, 429, an archived post, the network); any other is for good."""
    if isinstance(e, HTTPException):
        return e.status >= 500 or e.status in (401, 408, 429) or e.code == ARCHIVED
    return isinstance(e, (OSError, ClientError))


def _can_manage(forum) -> bool:
    """Manage Threads in the forum (tags on a person's post, lock, archive); unknown (no member cached): tried."""
    me = getattr(getattr(forum, "guild", None), "me", None)
    return me is None or not hasattr(forum, "permissions_for") or forum.permissions_for(me).manage_threads


def _late(entry: dict) -> bool:
    """Day 7 reached, or ending early: Closed replaces Open and Closing Soon."""
    return bool(entry.get("early")) or _now() >= datetime.fromisoformat(entry["created"]) + CLOSE_AFTER


def _day(when: datetime) -> str:
    """The Pacific date (they sort as text)."""
    return when.astimezone(TIMEZONE).date().isoformat()


def _unchecked(entry: dict) -> bool:
    """Made before the last midnight Pacific and not checked for an early end since (day 7 is the usual close)."""
    return not _late(entry) and (entry.get("day") or _day(datetime.fromisoformat(entry["created"]))) < _day(_now())


def _unknown(e: Exception) -> bool:
    """Discord's Unknown Channel: the post was deleted (the only error that drops one)."""
    return isinstance(e, NotFound) and e.code == UNKNOWN_CHANNEL


def _custom_name(emoji) -> str:
    """A custom emoji's name, lowercased ("" for a plain one)."""
    return (getattr(emoji, "name", "") or "").casefold() if getattr(emoji, "id", None) else ""


def _is_down(emoji: str) -> bool:
    return emoji.translate(SKIN_TONES) == DOWN


def _kinds(reactions) -> list:
    """The reactions by emoji: a list each, its skin tones together (named as first used); :abstain: never counts."""
    kinds = {}
    for r in reactions:
        if _custom_name(r.emoji) != ABSTAIN:
            kinds.setdefault(str(r.emoji).translate(SKIN_TONES), []).append(r)
    return list(kinds.values())


def _votes(kind: list) -> int:
    """A reaction's count minus the bot's own."""
    return sum(r.count - (1 if r.me else 0) for r in kind)


def _top(votes: list) -> tuple:
    """(the reactions with the most votes, their votes) from (reaction, votes) pairs."""
    best = max((n for _, n in votes), default=0)
    return ([emoji for emoji, n in votes if n == best] if best > 0 else []), best


def tally(reactions) -> tuple:
    """Day 7: (the top reactions as text, their votes), whoever voted."""
    return _top([(str(kind[0].emoji), _votes(kind)) for kind in _kinds(reactions)])


async def majority(reactions, developers: Developers) -> tuple:
    """
    An early end: (the top reactions over half of the developers have, their developers' votes); none when 👎 ties with
    another. A reaction's users are read only when its count could pass half; one person counts once per reaction.
    """
    total, votes = await developers.count(), []
    for kind in _kinds(reactions):
        if 2 * _votes(kind) <= total:
            continue
        users = {}
        for r in kind:
            for sort in [ReactionType.normal] + ([ReactionType.burst] if r.burst_count else []):   # super reactions
                users.update({user.id: user async for user in r.users(type=sort)})
        found = 0
        for user in users.values():
            found += await developers.include(user)
        if 2 * found > total:
            votes.append((str(kind[0].emoji), found))
    top, best = _top(votes)
    return ([], 0) if len(top) > 1 and any(_is_down(emoji) for emoji in top) else (top, best)


def outcome(top: list, votes: int, developers: int = 0) -> dict:
    """The close's words (developers: how many there are, for an early end), and whether the post goes to the results
    channel (a winner, 👎 not among the top)."""
    if not top:
        return {"text": "No votes.", "announce": False}
    tied = len(top) > 1
    named = f"{', '.join(top[:len(top) - 1])} and {top[len(top) - 1]}" if tied else top[0]
    if developers:
        text = f"Ended early: over half of the developers voted {named} " \
               f"({votes} of {developers}{' each' if tied else ''})."
    else:
        text = f"Most votes: {named}, tied ({votes} each)." if tied else f"Most votes: {named} ({votes})."
    return {"text": text, "announce": not any(_is_down(emoji) for emoji in top)}


def _outcome(post: Post) -> dict:
    found = post.entry.get("outcome") or {"text": "The votes could not be read.", "announce": False}
    return {"text": found["text"], "announce": found.get("announce", False)}


def _due(entry: dict, now: datetime) -> list:
    """The steps due for a post by its age, in order (ending early: the close, no ping)."""
    if entry.get("early"):
        return ["open", "close"]
    created = datetime.fromisoformat(entry["created"])
    return ["open"] + (["ping"] if now >= created + PING_AFTER else []) \
        + (["close"] if now >= created + CLOSE_AFTER else [])


def _finished(entry: dict, step: str) -> bool:
    """The step's last part done and none of its parts waiting for Manage Threads."""
    parts = STEPS[step]
    return parts[len(parts) - 1] in entry["done"] and not set(parts) & set(entry.get("waiting", ()))


def _id(text: str) -> Optional[int]:
    found = MENTION.fullmatch(text.strip())
    return int(found.group(1)) if found else None


async def _channel(client, channel_id: int):
    return client.get_channel(channel_id) or await client.fetch_channel(channel_id)


async def _forum(client):
    """The watched forum; None (logged once) when the bot can't see it or it is not a forum."""
    forum_id = setting("forum")
    try:
        forum = await _channel(client, forum_id)
    except HTTPException as e:
        _log_once(("forum", forum_id), f"the forum {forum_id} can't be read: {e}")
        return None
    if getattr(forum, "type", None) != ChannelType.forum:
        _log_once(("forum", forum_id), f"{forum_id} is not a forum: nothing done")
        return None
    return forum


# ========================
# Storage
# ========================
def _check(data) -> tuple:
    """(settings, posts) from FORUM_JSON's data; ValueError when it is not this module's file."""
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise ValueError("not a forum votes file")
    settings, posts = data.get("settings"), data.get("posts")
    if not isinstance(settings, dict) or not isinstance(posts, dict):
        raise ValueError("no settings or posts")
    for name, value in settings.items():
        if name not in DEFAULTS or (isinstance(value, bool) != (name == "enabled")) \
                or (name != "enabled" and not str(value).isdigit()):
            raise ValueError(f"bad setting {name}")
    for key, entry in posts.items():
        if not key.isdigit() or not isinstance(entry, dict) or not isinstance(entry.get("done"), list) \
                or not isinstance(entry.get("waiting", []), list):
            raise ValueError(f"bad post {key}")
        datetime.fromisoformat(entry["created"])
        datetime.fromisoformat(entry.get("day") or entry["created"])
    return settings, posts


def _read() -> None:
    """Load FORUM_JSON once; an unreadable one turns the votes off this session and is left untouched."""
    global _loaded, _load_error, _settings, _posts
    if _loaded:
        return
    _loaded = True
    if not exists(FORUM_JSON):
        return
    try:
        with open(FORUM_JSON, encoding="utf-8") as f:
            _settings, _posts = _check(loads(f.read()))
        for entry in _posts.values():               # from before the early ends: first checked at the next midnight
            entry.setdefault("day", _day(_now()))
    except Exception as e:
        _load_error = f"{FORUM_JSON} can't be read ({type(e).__name__}: {e}); fix it or move it aside and restart"
        print(f"Forum votes: OFF: {_load_error}")


async def _ready() -> bool:
    """Loaded (in a thread, once); False when the file can't be read."""
    async with _load_lock:
        if not _loaded:
            await to_thread(_read)
    return _load_error is None


def _write(data: bytes) -> None:
    temp = f"{FORUM_JSON}.tmp"
    try:
        with open(temp, "wb") as f:
            f.write(data)
            f.flush()
            fsync(f.fileno())
        replace(temp, FORUM_JSON)
    finally:
        if exists(temp):
            remove(temp)


async def _save() -> None:
    """FORUM_JSON, written in a thread, in order; a failure is logged once (the schedule runs on from memory)."""
    if _load_error:
        return
    async with _save_lock:
        data = dumps({"schema": SCHEMA, "settings": _settings, "posts": _posts}, indent=1, sort_keys=True,
                     ensure_ascii=False) + "\n"
        try:
            await to_thread(_write, data.encode("utf-8"))
        except OSError as e:
            _log_once(("save", str(e)), f"{FORUM_JSON} not saved: {e}")


async def _drop(keys) -> None:
    """Deleted posts out of the record: each logged once, one save."""
    _gone.update(keys)
    dropped = [key for key in keys if _posts.pop(key, None) is not None]
    for key in keys:
        _known.pop(key, None)
    for key in dropped:
        print(f"Forum votes: post {key} was deleted: dropped")
    if dropped:
        await _save()


# ========================
# Steps
# ========================
async def _wait(post: Post, name: str, why: str) -> None:
    """A part that needs Manage Threads: not done, tried again next pass (logged once)."""
    _log_once((post.thread.id, name, "wait"), f"post {post.thread.id}: {name} waits ({why})")
    waiting = post.entry.setdefault("waiting", [])
    if name not in waiting:
        waiting.append(name)
        await _save()


async def _part(post: Post, name: str, action, final: bool = False, manage: bool = False) -> None:
    """
    Run one part of a step unless done. A failure that may pass: logged once and Retry (the next pass goes on), unless
    final (the winner message: never repeated). A manage part (tags, lock) without Manage Threads, or refused by
    Discord: waits (not done; the later parts go on). Any other (missing, a 4xx such as the reaction limit): logged
    once and recorded as done, so the later parts go on.
    """
    if name in post.done:
        return
    try:
        await action()
    except Exception as e:
        if _unknown(e) and not final:
            raise Gone() from e
        if isinstance(e, Waits) or (manage and isinstance(e, Forbidden)):
            await _wait(post, name, f"{type(e).__name__}: {e}")
            return
        _log_once((post.thread.id, name), f"post {post.thread.id}: {name} failed: {type(e).__name__}: {e}")
        if not final and _passing(e):
            raise Retry() from e
    if name in post.entry.get("waiting", ()):
        post.entry["waiting"].remove(name)
        if not post.entry["waiting"]:
            del post.entry["waiting"]
    post.done.append(name)
    await _save()


async def _moot() -> None:
    """A tag Closed replaces (day 7 reached): nothing to do."""


async def _retag(post: Post, add: str = "", drop: tuple = ()) -> None:
    """Drop, then add, tags by name; with MAX_TAGS already on, the add is logged and skipped. One edit at most."""
    forum, thread = post.forum, post.thread
    ids = _tag_ids(thread)
    dropped = {t.id for t in forum.available_tags if t.name.casefold() in {n.casefold() for n in drop}}
    new = [i for i in ids if i not in dropped]
    tag = _tag(forum, add) if add else None
    if tag is not None and tag.id not in new:
        if len(new) < MAX_TAGS:
            new.append(tag.id)
        else:
            _log_once((thread.id, add), f"post {thread.id}: no room for the tag \"{add}\" ({MAX_TAGS} tags): skipped")
    if new == ids:
        return
    if not _can_manage(forum):
        raise Waits("the bot needs Manage Threads in the forum")
    unarchive = {"archived": False} if thread.archived else {}   # an archived post can't be edited
    post.thread = await thread.edit(applied_tags=[forum.get_tag(i) or Object(id=i) for i in new], **unarchive) or thread


async def _react(post: Post) -> None:
    """👍 👎 on the post's first message (one the bot already added is a no-op)."""
    emojis = [UP, DOWN]
    message = post.thread.get_partial_message(post.thread.id)   # a forum post's first message has the post's id
    if post.thread.archived:                    # no reactions in an archived post: opened only if some are missing
        mine = {str(r.emoji) for r in (await post.thread.fetch_message(post.thread.id)).reactions if r.me}
        emojis = [e for e in emojis if e not in mine]
        if not emojis:
            return
        post.thread = await post.thread.edit(archived=False) or post.thread
    try:
        await message.add_reaction(emojis[0])
    except NotFound as e:
        if e.code == UNKNOWN_CHANNEL:
            raise
        await sleep(STARTER_WAIT)
        await message.add_reaction(emojis[0])
    for emoji in emojis[1:]:
        await message.add_reaction(emoji)


async def _sent(post: Post, channel, match, unread=Forbidden) -> bool:
    """
    A bot (this one, or another identity running the votes) already sent a message there that matches: never twice.
    unread: the errors reading the history that leave it to the record.
    """
    me = post.client.user.id
    try:
        async for message in channel.history(limit=HISTORY):
            if (message.author.id == me or getattr(message.author, "bot", False)) and match(message):
                return True
    except unread:
        pass
    return False


async def _said(post: Post, words: str) -> bool:
    return await _sent(post, post.thread, lambda message: words in (message.content or ""))


def _check_mention(post: Post, role_id: int) -> None:
    """Discord drops a ping it may not make without an error: log it once."""
    guild = post.thread.guild
    role = guild.get_role(role_id) if hasattr(guild, "get_role") else None
    me = getattr(guild, "me", None)
    if role is not None and me is not None and not role.mentionable \
            and not post.forum.permissions_for(me).mention_everyone:
        _log_once((post.thread.id, "mention"), f"post {post.thread.id}: the role {role_id} can't be pinged "
                                               "(not mentionable, no Mention All Roles)")


async def _ping(post: Post, role_id: int, close_at: datetime) -> None:
    if await _said(post, PING_WORDS):
        return
    _check_mention(post, role_id)
    hours = round((close_at - _now()).total_seconds() / 3600)
    when = f"in {hours} hour{'' if hours == 1 else 's'}" if hours >= 1 else "now"   # plain words: they stay true
    await post.thread.send(
        f"<@&{role_id}> {PING_WORDS}. Voting closes {when}.",
        allowed_mentions=AllowedMentions(everyone=False, users=False, roles=[Object(id=role_id)]))


async def _count(post: Post) -> None:
    """The outcome, kept in the record so a resumed close says the same (unread for good: "could not be read")."""
    reactions = (await post.thread.fetch_message(post.thread.id)).reactions
    post.entry["outcome"] = outcome(*tally(reactions))


async def _ends_early(post: Post, developers: Developers) -> bool:
    """
    The day's check: over half of the developers voted for one reaction. If so the outcome is kept and the close is due
    (also after a restart). The day is recorded unless the check failed in a way that may pass (again next pass).
    """
    today, found = _day(_now()), None
    try:
        reactions = (await post.thread.fetch_message(post.thread.id)).reactions
        top, votes = await majority(reactions, developers)
        if top:
            found = outcome(top, votes, await developers.count())
    except Exception as e:
        if _unknown(e):
            raise
        _log_once((post.thread.id, "early"), f"post {post.thread.id}: the developers' votes can't be read (again "
                                             f"{'next pass' if _passing(e) else 'tomorrow'}): {type(e).__name__}: {e}")
        if _passing(e):
            return False
    post.entry["day"] = today
    if found:
        post.entry.update(early=True, outcome=found)
        post.done.append("count")
    await _save()
    return bool(found)


async def _note(post: Post) -> None:
    if await _said(post, NOTE_WORDS):
        return
    await post.thread.send(f"{NOTE_WORDS} {_outcome(post)['text']}", allowed_mentions=NO_MENTIONS)


def winner_text(outcome_text: str, link: str, proposal: str) -> str:
    """The results channel's message: the outcome and the post's link (Discord shows its title), then the proposal's
    text quoted, cut under Discord's 2,000 characters."""
    head = f"{outcome_text} {link}"
    lines = proposal.strip().splitlines()
    if not lines:
        return head
    quoted = "\n".join("> " + line for line in lines)
    room = LIMIT - len(head) - 1
    if len(quoted) > room:
        quoted = quoted[:room - 1].rstrip() + "…"
    return f"{head}\n{quoted}"


async def _announce(post: Post, results_id: int) -> None:
    channel = await _channel(post.client, results_id)
    if await _sent(post, channel, lambda message: post.thread.jump_url in (message.content or "").split(),
                   HTTPException):            # unread: sent (a double is rarer than a lost winner message)
        return
    try:
        proposal = (await post.thread.fetch_message(post.thread.id)).content or ""
    except NotFound:                            # the first message deleted: the outcome and link alone
        proposal = ""
    await channel.send(winner_text(_outcome(post)["text"], post.thread.jump_url, proposal), allowed_mentions=NO_MENTIONS)


async def _shut(post: Post) -> None:
    thread = post.thread
    if thread.locked and thread.archived and "closed tags" in post.done:   # else Closed reopens it: archived again
        return
    if not _can_manage(post.forum):
        raise Waits("the bot needs Manage Threads in the forum")
    if thread.archived:                         # an archived post can't be edited: lock it open, then archive
        thread = await thread.edit(archived=False, locked=True) or thread
    post.thread = await thread.edit(locked=True, archived=True) or thread


async def open_post(post: Post) -> None:
    """A new post, or one found open: the tag Open, then the two reactions."""
    late = _late(post.entry)
    await _part(post, "open tag", _moot if late else lambda: _retag(post, add=OPEN), manage=not late)
    await _part(post, "reactions", lambda: _react(post))


async def ping_post(post: Post, role_id: int, close_at: datetime) -> None:
    """Day 6: ask the role to vote, add Closing Soon."""
    await _part(post, "ping", lambda: _ping(post, role_id, close_at))
    late = _late(post.entry)
    await _part(post, "closing tag", _moot if late else lambda: _retag(post, add=SOON), manage=not late)


async def close_post(post: Post, results_id: int) -> None:
    """
    Day 7, or an early end (counted already): count, note, a won post's winner message (outcome, link, proposal text),
    swap the tags for Closed, lock and archive.
    """
    await _part(post, "count", lambda: _count(post))
    await _part(post, "note", lambda: _note(post))
    if _outcome(post)["announce"]:
        await _part(post, "winner", lambda: _announce(post, results_id), final=True)
    await _part(post, "closed tags", lambda: _retag(post, add=CLOSED, drop=(OPEN, SOON)), manage=True)
    await _part(post, "lock", lambda: _shut(post), manage=True)


# ========================
# Scheduler
# ========================
def _include(forum, thread) -> bool:
    """Record a post not seen yet if it is open (no Closed; archived and locked is closed). True if recorded."""
    key = str(thread.id)
    if key in _posts or key in _gone or getattr(thread, "parent_id", None) != forum.id \
            or (thread.locked and thread.archived) or _has(forum, thread, CLOSED):
        return False
    _posts[key] = _record(thread, forum)
    return True


def _held(forum, thread, entry: dict) -> str:
    """Before the bot's note: "wait" (locked by a person, still open) or why a person closed it ("": go on)."""
    if "note" in entry["done"]:                 # the bot's own close under way
        return ""
    closed = _has(forum, thread, CLOSED)
    if thread.locked and (thread.archived or closed):
        return "closed and locked by hand"
    if closed:
        return "closed by hand"
    return "wait" if thread.locked else ""


async def _advance(client, forum, developers: Developers, key: str, entry: dict, thread=None) -> None:
    """Run a post's due steps in order (open, the day's check for an early end, the day-6 ping, the close); the thread
    is read only when one is."""
    due = [step for step in _due(entry, _now()) if not _finished(entry, step)]
    unchecked = _unchecked(entry)
    if not due and not unchecked:
        return
    try:
        if thread is None:
            thread = await _channel(client, int(key))
        _known[key] = thread
        held = _held(forum, thread, entry)
        if held == "wait":
            _log_once((thread.id, "held"), f"post {thread.id} is locked: its steps wait until it is unlocked")
            return
        if held and not due:                    # no check of a post closed by hand; the next step drops it
            entry["day"] = _day(_now())
            await _save()
            return
        if held:
            entry["end"] = held
            print(f"Forum votes: post {thread.id} {held}: dropped")
            await _save()
            return
        post = Post(client, forum, thread, entry)
        await open_post(post)
        if unchecked and await _ends_early(post, developers):
            due = ["close"]
        if "ping" in due:
            await ping_post(post, setting("role"), datetime.fromisoformat(entry["created"]) + CLOSE_AFTER)
        if "close" in due:
            await close_post(post, setting("results"))
            if _finished(entry, "close"):
                entry["end"] = "closed"
                await _save()
    except Gone:
        await _drop([key])
    except Retry:
        pass
    except HTTPException as e:
        if _unknown(e):
            await _drop([key])
        else:
            _log_once((int(key), "read"), f"post {key} can't be read: {e}")


async def _open_posts(forum) -> tuple:
    """
    (the forum's posts not locked, all read): the active ones (the gateway's) and the archived ones (asked of Discord;
    a failure is logged once and the listing asked again next pass).
    """
    found, whole = list(forum.threads), True
    try:
        found += [t async for t in forum.archived_threads(limit=None) if not t.locked]
    except (HTTPException, OSError, ClientError) as e:
        _log_once(("archived", forum.id), f"the forum {forum.id}'s archived posts can't be read (again next pass): {e}")
        whole = False
    return list({t.id: t for t in found}.values()), whole


async def _recheck(client, forum, seen) -> None:
    """
    Drop the open posts deleted while the bot was away (or a delete event missed): a post the gateway lists (seen) is
    there; any other is read, and only Unknown Channel drops it (any other error keeps it, logged once).
    """
    global _checked
    _checked = _now()
    there = {str(t.id) for t in seen}
    gone = []
    for key, entry in list(_posts.items()):
        if entry["forum"] != str(forum.id) or entry.get("end") or key in there:
            continue
        try:
            _known[key] = await _channel(client, int(key))
        except Exception as e:
            if _unknown(e):
                gone.append(key)
            else:
                _log_once((int(key), "check"), f"post {key} can't be checked (kept): {type(e).__name__}: {e}")
    await _drop(gone)


async def _pass(client) -> None:
    global _scanned
    if not await _ready() or not setting("enabled"):
        return
    forum = await _forum(client)
    if forum is None:
        return
    if _scanned != forum.id:                    # the start, turned on, or another forum: every open post
        found, whole = await _open_posts(forum)
        _scanned = forum.id if whole else None
    else:
        found = list(forum.threads)             # a post made while the bot was away
    threads = {str(t.id): t for t in sorted(found, key=_created) if _include(forum, t)}
    if threads:
        await _save()
    _known.update({str(t.id): t for t in found if str(t.id) in _posts})
    if _checked is None or _now() - _checked >= RECHECK:
        await _recheck(client, forum, found)
    developers = Developers(forum.guild, setting("role"))
    for key, entry in sorted(_posts.items(), key=lambda item: item[1]["created"]):
        if entry["forum"] == str(forum.id) and not entry.get("end"):
            await _advance(client, forum, developers, key, entry, threads.get(key))


# ========================
# Public API Functions
# ========================
async def run_pass(client) -> None:
    """main's loop (every PASS_MINUTES): include posts not seen yet, run every due step. Never raises."""
    async with _lock:
        try:
            await _pass(client)
        except Exception as e:
            _log_once(("pass", repr(e)), f"a pass failed:\n{format_exc()}")


async def post_created(client, thread) -> None:
    """on_thread_create: a new post in the watched forum is opened at once."""
    try:
        if getattr(thread, "parent_id", None) is None or not await _ready() or not setting("enabled") \
                or thread.parent_id != setting("forum"):
            return
        async with _lock:
            forum = await _forum(client)
            if forum is None or not _include(forum, thread):
                return
            await _save()
            await _advance(client, forum, Developers(forum.guild, setting("role")), str(thread.id),
                           _posts[str(thread.id)], thread)
    except Exception as e:
        _log_once(("new post", repr(e)), f"a new post failed:\n{format_exc()}")


async def post_deleted(thread_id: int) -> None:
    """on_raw_thread_delete: a deleted post leaves the record at once (a closed one too)."""
    key = str(thread_id)
    try:
        if not await _ready() or key not in _posts:
            return
        async with _lock:
            await _drop([key])
    except Exception as e:
        _log_once(("deleted post", repr(e)), f"a deleted post failed:\n{format_exc()}")


def _listed(client) -> list:
    """
    (key, record, thread or None, locked by a person) of the open posts the listings show: not ended, nor voted out
    (ending early, or the note sent: only a waiting tag or lock left), nor (as last seen) closed by hand (the steps
    learn a hand close only when one falls due). Display only.
    """
    forum_id = setting("forum")
    forum = client.get_channel(forum_id) if client is not None else None
    found = []
    for key, entry in _posts.items():
        if entry["forum"] != str(forum_id) or entry.get("end") or entry.get("early") or "note" in entry["done"]:
            continue
        thread = (client.get_channel(int(key)) if client is not None else None) or _known.get(key)
        held = _held(forum, thread, entry) if thread is not None and forum is not None else ""
        if held not in ("", "wait"):
            continue
        found.append((key, entry, thread, held == "wait"))
    return found


def upcoming(client=None, guild_id: Optional[int] = None) -> list:
    """
    The open posts' next steps for /reminders (read-only), soonest first: {"post", "title", "guild", "ping" (None once
    pinged), "close", "when", "locked"} (UTC; an early end may come sooner); none while the votes are off or unread, or
    for another server. Call it on the event loop: it reads the loop's records, never the file. Titles: Discord's, else
    the record's (else None).
    """
    if not _loaded or _load_error or not setting("enabled"):
        return []
    forum = client.get_channel(setting("forum")) if client is not None else None
    guild = getattr(getattr(forum, "guild", None), "id", None)
    if guild_id is not None and guild != guild_id:
        return []
    found = []
    for key, entry, thread, locked in _listed(client):
        created = datetime.fromisoformat(entry["created"])
        ping = None if "ping" in entry["done"] else created + PING_AFTER
        found.append({"post": int(key), "title": getattr(thread, "name", None) or entry.get("title"), "guild": guild,
                      "ping": ping, "close": created + CLOSE_AFTER, "when": ping or created + CLOSE_AFTER,
                      "locked": locked})
    return sorted(found, key=lambda step: step["when"])


def status_text(client=None) -> str:
    """The settings and the open posts (/forum_votes)."""
    forum = setting("forum")
    open_posts = [entry for _, entry, _, _ in _listed(client)]
    lines = [f"Proposal votes: **{'on' if setting('enabled') else 'off'}**",
             f"Forum: <#{forum}>",
             f"Developers' role (asked to vote on day 6; over half of it ends a vote early): <@&{setting('role')}>",
             f"Results channel: <#{setting('results')}>",
             f"Open posts: {len(open_posts)}"]
    steps = [datetime.fromisoformat(e["created"]) + (CLOSE_AFTER if "ping" in e["done"] else PING_AFTER)
             for e in open_posts]
    if steps:
        lines.append(f"Next step: <t:{int(min(steps).timestamp())}:R>")
    waiting = [e for e in _posts.values() if e["forum"] == str(forum) and not e.get("end") and e.get("waiting")]
    if waiting:
        lines.append(f"⚠ {len(waiting)} {'post waits' if len(waiting) == 1 else 'posts wait'} for the bot's Manage "
                     "Threads permission in the forum (tags, lock)")
    return "\n".join(lines)


async def forum_votes(interaction: Interaction, client, enabled: Optional[bool] = None, forum: str = "",
                      role: str = "", results: str = "") -> None:
    """
    /forum_votes (admin: main checks): no options show the settings; options change them. Turning the votes on, or
    another forum, includes its open posts at once.

    Args:
        enabled: on or off (None: unchanged)
        forum, role, results: an ID or a mention ("": unchanged)
    """
    global _scanned, _checked
    if not await _ready():
        queue_message(interaction, f"✗ Forum votes are off: {_load_error}.")
        return
    changes, problems = {}, []
    if forum:
        channel = client.get_channel(_id(forum) or 0)
        if getattr(channel, "type", None) != ChannelType.forum:
            problems.append(f"✗ `{forum}` is not a forum the bot can see.")
        else:
            changes["forum"] = str(channel.id)
    if results:
        channel = client.get_channel(_id(results) or 0)
        if channel is None or getattr(channel, "type", None) == ChannelType.forum or not hasattr(channel, "send"):
            problems.append(f"✗ `{results}` is not a channel the bot can post in.")
        else:
            changes["results"] = str(channel.id)
    if role:
        role_id = _id(role)
        if role_id is None or not any(guild.get_role(role_id) for guild in client.guilds):
            problems.append(f"✗ `{role}` is not a role in the bot's servers.")
        else:
            changes["role"] = str(role_id)
    if problems:
        queue_message(interaction, "\n".join(problems), allowed_mentions=NO_MENTIONS)
        return
    if enabled is not None:
        changes["enabled"] = bool(enabled)
    if changes:
        moved = int(changes.get("forum", setting("forum"))) != setting("forum")
        rescan = moved or (changes.get("enabled") and not setting("enabled"))
        _settings.update(changes)
        await _save()
        if rescan and setting("enabled"):
            _scanned = _checked = None
            queue_command(run_pass, client)
    queue_message(interaction, status_text(client), allowed_mentions=NO_MENTIONS)


# ========================
# Module Exports
# ========================
__all__ = [
    'close_post',
    'forum_votes',
    'majority',
    'open_post',
    'outcome',
    'ping_post',
    'post_created',
    'post_deleted',
    'run_pass',
    'status_text',
    'tally',
    'upcoming',
]
