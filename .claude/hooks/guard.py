#!/usr/bin/env python3
"""PreToolUse on Bash: refuses the commands that broke this machine, a repo or a rule before, and names the right one.

Judges the shell words of each command, never the raw text: a quoted pattern, a path, a comment or a heredoc that
mentions one is data. What it can't read is allowed, its own errors too: a false alarm costs more than a miss."""
import json
import os
import re
import shlex
import sys

HEREDOC = re.compile(r"(?<!<)<<(-?)[ \t]*(['\"]?)([A-Za-z_]\w*)\2")
ASSIGN = re.compile(r"([A-Za-z_]\w*)=")
VARIABLE = re.compile(r"\$(?:\{(\w+)\}|(\w+))")
BODY = re.compile("\0(\\d+)\0")
ATTRIBUTION = re.compile(r"co-authored-by|(?<!\.)claude(?!\.md|-)", re.I)     # not the files CLAUDE.md and .claude/
KEYWORDS = {"if", "then", "elif", "else", "do", "while", "until", "!", "{"}
WRAPPERS = {"sudo": "ugCpRT", "env": "uSC", "nohup": "", "time": "", "command": "", "builtin": "", "exec": "a", "nice": "n",
            "xargs": "EIJLnPRSs", "taskpolicy": "cdgjlmpPSt", "timeout": "ks", "gtimeout": "ks", "caffeinate": "tw"}
SHELLS = {"bash", "sh", "zsh"}
MAINS = {"main", "master"}
TC_CLONE = os.path.realpath(os.path.expanduser("~/Desktop/TTSCardMaker"))
SECRET_REPOS = ("autocroissant", "ojwikibot")
SECRET = "Never print config.py values or site/logins/: for the names alone, grep -o '^[A-Za-z_]* =' config.py."
PRINTERS = {"cat", "head", "tail", "less", "more", "bat", "nl", "strings", "xxd", "od"}
PATTERN_FIRST = {"grep", "egrep", "rg", "sed", "jq"}            # their first operand is a pattern, not a file
CLONE_VALUED = {"-b", "--branch", "-o", "--origin", "-c", "--config", "-j", "--jobs", "--depth", "--reference", "--filter",
                "--reference-if-able", "--separate-git-dir", "-u", "--upload-pack", "--template"}


# ========================
# Shell words
# ========================
def tokens(text: str) -> tuple:
    """(shell tokens, heredoc bodies): each heredoc becomes a word \\0n\\0 naming its body."""
    lines, bodies, kept, i = text.replace("\\\n", " ").split("\n"), [], [], 0
    while i < len(lines):
        line, i = lines[i], i + 1
        if line.lstrip().startswith("#"):
            continue
        for op in HEREDOC.finditer(line):
            end = next((j for j in range(i, len(lines)) if (lines[j].lstrip("\t") if op[1] else lines[j]) == op[3]), None)
            if end is not None:
                line = line.replace(op[0], f" \0{len(bodies)}\0 ", 1)
                bodies.append("\n".join(lines[i:end]))
                i = end + 1
        kept.append(line)
    text = "\n".join(kept)
    try:
        return split(text), bodies
    except ValueError:                                           # an apostrophe in a comment after a command
        return split(re.sub(r"(?m)\s#\s.*$", "", text)), bodies


def split(text: str) -> list:
    lexer = shlex.shlex(text, posix=True, punctuation_chars=";&|()<>\n")
    lexer.whitespace, lexer.whitespace_split, lexer.commenters = " \t\r", True, ""
    return list(lexer)


def expand(word: str, env: dict) -> str:
    return VARIABLE.sub(lambda m: env.get(m[1] or m[2], os.environ.get(m[1] or m[2], m[0])), word)


def join(here, path: str):
    """A path from a directory; None when either is unknown (a variable nothing set, `cd -`)."""
    path = os.path.expanduser(path)
    if "$" in path or "`" in path or (here is None and not os.path.isabs(path)):
        return None
    return os.path.normpath(os.path.join(here or "/", path))


def commands(text: str, here, env: dict):
    """(words, the directory it runs in, variables in force, heredoc bodies) of each command, `cd` and assignments followed."""
    found, bodies = tokens(text)
    words, outer, skip, comment = [], [], False, False
    for token in found + ["\n"]:
        if not token or set(token) - set(";&|()<>\n"):
            comment |= token == "#"
            if not skip and not comment:
                words.append(token)
            skip = False
            continue
        comment &= "\n" not in token
        if comment:
            continue
        if set(token) & set("<>") and "(" not in token and ")" not in token:            # a redirect
            if words and words[-1].isdigit():
                words.pop()                                      # 2>&1's 2
            skip = ">" in token                                  # what is written isn't an operand
            continue
        words = [expand(w, env) for w in words]
        plain = words[1:] if words[:1] in (["export"], ["declare"], ["local"], ["readonly"]) else words
        if words and all(ASSIGN.match(w) for w in plain):
            env = {**env, **dict(w.split("=", 1) for w in plain)}
        elif words[:1] == ["cd"]:
            to = next((w for w in words[1:] if w == "-" or w[:1] != "-"), "~")
            here = None if to == "-" else join(here, to)
        elif words:
            yield words, here, env, bodies
        words, skip = [], False
        for char in token:
            if char == "(":
                outer.append((here, env))
            elif char == ")" and outer:
                here, env = outer.pop()                          # a subshell's cd ends with it


def peel(words: list) -> tuple:
    """(the command's own words, its VAR=value prefixes, "taskpolicy -b" seen), past keywords, sudo, nice, env, xargs..."""
    prefix, background, i = {}, False, 0
    while i < len(words):
        name = os.path.basename(words[i])
        if ASSIGN.match(words[i]):
            prefix.update([words[i].split("=", 1)])
        elif name in WRAPPERS:
            if name == "command" and words[i + 1:i + 2] in (["-v"], ["-V"]):
                return [], prefix, background                    # `command -v pkill` only asks
            while i + 1 < len(words) and words[i + 1][:1] == "-":
                i += 1
                background |= name == "taskpolicy" and words[i] == "-b"
                i += len(words[i]) == 2 and words[i][1] in WRAPPERS[name]
            i += name in ("timeout", "gtimeout")                 # its duration
        elif words[i] not in KEYWORDS:
            break
        i += 1
    return words[i:], prefix, background


# ========================
# Git
# ========================
def read(path: str) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as file:
            return file.read()
    except OSError:
        return ""


def repo(path) -> tuple:
    """(config text, current branch) of the repo a directory is in, ("", "") when it is in none."""
    path = path and os.path.realpath(path)
    while path and path != "/":
        dot = os.path.join(path, ".git")
        folder = next((f for f in (dot, path) if os.path.isdir(os.path.join(f, "objects"))), "")       # path: a bare repo
        if os.path.isfile(dot):                                  # a worktree
            folder = os.path.join(path, read(dot).partition("gitdir:")[2].strip())
        if folder:
            common = os.path.join(folder, read(os.path.join(folder, "commondir")).strip())
            return read(os.path.join(common, "config")), read(os.path.join(folder, "HEAD")).strip().removeprefix("ref: refs/heads/")
        path = os.path.dirname(path)
    return "", ""


def git_command(words: list, here) -> tuple:
    """(subcommand, its arguments, the directory) past git's own options."""
    i = 1
    while i < len(words) and words[i][:1] == "-":
        flag, _, value = words[i].partition("=")
        if flag in ("-C", "-c", "--git-dir", "--work-tree", "--namespace") and not value:
            i += 1
            value = words[i] if i < len(words) else ""
        if flag in ("-C", "--git-dir"):
            here = join(here, value)
        i += 1
    return (words[i] if i < len(words) else ""), words[i + 1:], here


def push_reason(args: list, here):
    config, branch = repo(here)
    force = any(re.match(r"--force|--mirror|-[a-z]*f", a) for a in args if not a.startswith("-o"))
    if any(a in ("-n", "--dry-run", "-d", "--delete") for a in args):
        return
    plain = [a for before, a in zip(["", *args], args) if a[:1] != "-" and before not in ("-o", "--push-option")]
    remote, specs = (plain[0] if plain else "origin"), plain[1:] or [branch]
    section = re.search(r'\[remote "%s"\]([^\[]*)' % re.escape(remote), config)
    url = re.search(r"\burl\s*=\s*(\S+)", section[1]) if section else None
    url = (url[1] if url else remote).lower()
    for spec in specs:
        source, _, target = spec.lstrip("+").partition(":")
        target = (target or source).removeprefix("refs/heads/")
        target = branch if target in ("HEAD", "@") else target
        if (force or spec[:1] == "+") and target in MAINS:
            return "Never force-push a main: fetch, rebase onto origin/main and push fast-forward (AutoCroissant: python3 scripts/ship.py)."
        if source and target and target not in (*MAINS, "data") and "github.com" in url and "ttscardmaker" in url:   # data: a hand build
            return ("Every push to TTSCardMaker posts in Discord, so only main is pushed there: keep the branch local, or test an "
                    "Action with a dry dispatch on main.")


def message_text(args: list, bodies: list) -> str:
    """What a git commit's -m, --message, --trailer and heredocs say."""
    said = []
    for i, arg in enumerate(args):
        if found := re.match(r"(?:-[a-ln-z]*m|--message=|--trailer=)(.*)", arg, re.S):
            said.append(found[1] or "".join(args[i + 1:i + 2]))
        elif arg in ("--message", "--trailer"):
            said += args[i + 1:i + 2]
        elif BODY.fullmatch(arg):                                # -F - <<EOF
            said.append(arg)
    return BODY.sub(lambda m: bodies[int(m[1])], "\n".join(said))


def git_reason(words: list, here, env: dict, bodies: list):
    sub, args, here = git_command(words, here)
    if sub == "stash" and args[:1] not in (["list"], ["show"]):
        return "git stash is shared by every worktree of a repo: commit to your own branch, or save a patch with git diff > file."
    if sub == "push" and (why := push_reason(args, here)):
        return why
    if sub == "clone" and any(a.startswith("--filter") for a in args):
        source = next((a for before, a in zip(["", *args], args) if a[:1] != "-" and before not in CLONE_VALUED), "")
        path = join(here, source.removeprefix("file://"))
        if path and os.path.exists(path) and "ttscardmaker" in (os.path.realpath(path) + repo(path)[0]).lower():
            return ("A partial clone of the local TTSCardMaker ran the Mac out of memory (2026-10-25): clone from GitHub, git clone "
                    "--filter=blob:none --no-checkout git@github.com:MichaelJSr/TTSCardMaker.git.")
    if sub in ("commit", "commit-tree", "merge") and ATTRIBUTION.search(message_text(args, bodies)):
        return "No Claude or Co-Authored-By text in a commit message: write one short subject line without it."
    if here and (os.path.realpath(here) + "/").startswith(TC_CLONE + "/") and env.get("GIT_NO_LAZY_FETCH") != "1" \
            and sub not in ("fetch", "pull", "merge", "archive"):   # these fetch what they lack in one go
        return "The Desktop TTSCardMaker clone is blobless: put GIT_NO_LAZY_FETCH=1 before every git command there."
    if sub in ("show", "diff", "blame") and not {"--stat", "--name-only", "--name-status", "--quiet"} & set(args) and any(
            "site/logins" in a and a[:2] != ":!" and "exclude" not in a for a in args):
        return "Never print site/logins/: add --stat or --name-only, or leave it out with ':!site/logins'."


# ========================
# The rules
# ========================
def prints_secret(words: list, here) -> bool:
    """A command that prints a config.py of the two bots, or a file under site/logins/."""
    tool, flags = os.path.basename(words[0]), [w for w in words[1:] if w[:1] == "-"]
    files = [w for w in words[1:] if w[:1] != "-" and not w.isdigit()]
    if tool in PATTERN_FIRST:
        if (tool == "sed" and files[:1] and files[0][:1] == "s") or (
                "g" in tool and any(re.match(r"-[a-zA-Z]*[clLoq]", f) for f in flags)):
            return False                                         # names, counts or a substitution that cuts the values
        files = files[not any(f[:2] == "-e" for f in flags):]
    elif tool not in PRINTERS:
        return False
    for path in filter(None, (join(here, f) for f in files)):
        if "/site/logins" in path:
            return True
        if os.path.basename(path) == "config.py":
            folder = os.path.dirname(path)
            if any(name in (folder + repo(folder)[0]).lower() for name in SECRET_REPOS):
                return True
    return False


def reason(words: list, here, env: dict, bodies: list):
    """Why one command is refused, or None."""
    words, prefix, background = peel(words)
    env = {**env, **prefix}
    if background:
        return "Use taskpolicy -c utility nice -n 15: -b pins work to the few efficiency cores (a suite took 2 h with false reds)."
    if not words:
        return
    tool, args = os.path.basename(words[0]), words[1:]
    if tool in ("pkill", "killall"):
        return f"{tool} also stops other sessions' processes: find the pid with pgrep -fl, check it, then kill that exact pid."
    if tool == "git":
        return git_reason(words, here, env, bodies)
    if tool == "uv" and args[:2] in (["cache", "prune"], ["cache", "clean"]):
        return "The uv cache is shared with other projects' tools: free disk by deleting your own scratch files, never the cache."
    if tool.startswith(("python", "pytest", "uv")) and (at := next((i for i, w in enumerate(words) if w.endswith("pytest")), None)) is not None:
        rest = " ".join(words[at + 1:])
        if any(int(n) > 6 for n in re.findall(r"(?:^| )(?:-n|--numprocesses)[ =]?(\d+)(?= |$)", rest)):
            return "At most 6 pytest workers on this Mac: -n 6, or python3 scripts/gate.py, which picks the count from the load."
    if tool in SHELLS or tool == "eval":
        inner = " ".join(args) if tool == "eval" else next(
            (args[i + 1] for i, a in enumerate(args[:-1]) if re.fullmatch(r"-[a-z]*c", a)), "")
        return check(inner, here, env) or next(filter(None, (check(b, here, env) for b in stdin(args, bodies))), None)
    if tool == "ssh":
        i = 0
        while i < len(args) and args[i][:1] == "-":
            i += 2 if len(args[i]) == 2 and args[i][1] in "BbcDEeFIiJLlmOopQRSWw" else 1
        if i < len(args) and args[i].split("@")[-1].startswith("jetson"):
            remote = [" ".join(w for w in args[i + 1:] if not BODY.fullmatch(w))]
            if not remote[0] or re.search(r"\b(ba|z)?sh\b", remote[0]):
                remote += stdin(args, bodies)
            for inner, there, _, _ in (c for text in remote for c in commands(text, os.path.expanduser("~"), {})):
                inner = peel(inner)[0] or [""]
                if os.path.basename(inner[0]) in ("reboot", "shutdown", "poweroff", "halt") or (
                        inner[0] == "systemctl" and {"reboot", "poweroff", "halt"} & set(inner)):
                    return "A reboot hangs the jetson: ssh jetson sudo sync, then ~/.local/bin/jetson-powercycle cycle."
                if prints_secret(inner, there):
                    return SECRET
    if prints_secret(words, here):
        return SECRET


def stdin(args: list, bodies: list) -> list:
    return [bodies[int(m[1])] for m in map(BODY.fullmatch, args) if m]


def check(text: str, here, env: dict):
    """Why a command line is refused, or None."""
    return next(filter(None, (reason(*command) for command in commands(text, here, env))), None)


def main() -> int:
    try:
        call = json.load(sys.stdin)
        lazy = os.environ.get("GIT_NO_LAZY_FETCH", "")
        why = check(call["tool_input"]["command"], call.get("cwd") or os.getcwd(), {"GIT_NO_LAZY_FETCH": lazy})
    except Exception:                                            # never in the way of a command it can't read
        return 0
    if why:
        print(why, file=sys.stderr)
    return 2 if why else 0


if __name__ == "__main__":
    sys.exit(main())
