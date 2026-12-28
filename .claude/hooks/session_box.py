#!/usr/bin/env python3
"""SessionStart: the state a session would otherwise trust from memory, read now. At most 12 short lines, no network;
a line that can't be read in time is left out."""
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE / "scripts"))
from gate import CLONE, workers  # noqa: E402
from ship import LOCK  # noqa: E402

ENV = {**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_OPTIONAL_LOCKS": "0"}
DEADLINE = time.monotonic() + 1.5
PLAN = "docs/NEXT_SESSION_PLAN.md"


def start(repo, *args):
    return subprocess.Popen(["git", "-C", str(repo), *args], env=ENV, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL)


def result(process) -> list:
    try:
        return process.communicate(timeout=max(0.05, DEADLINE - time.monotonic()))[0].splitlines()
    except subprocess.TimeoutExpired:
        process.kill()
        return []


def head_line(name: str, status: list) -> str:
    """"AutoCroissant: main 30b9adbd, 2 behind origin/main, 3 files dirty"."""
    said = dict(line[2:].split(" ", 1) for line in status if line[:1] == "#")
    ahead, behind = (int(x[1:]) for x in said.get("branch.ab", "+0 -0").split())
    dirty = sum(line[:1] != "#" for line in status)
    return ", ".join([f"{name}: {said['branch.head']} {said['branch.oid'][:8]}", *(
        f"{count} {what}" for count, what in ((ahead, "commits not pushed"), (behind, "behind origin/main"),
                                              (dirty, "files dirty")) if count)])


def leftovers(refs: list, trees: list) -> str:
    """The work/* branches with their commits not on main, and the linked worktrees."""
    where = {}
    for block in "\n".join(trees).split("\n\n")[1:]:
        path, *rest = block.splitlines()
        branch = next((x.removeprefix("branch refs/heads/") for x in rest if x[:7] == "branch "), "detached")
        where.setdefault(branch, []).append(Path(path).name)
    items = [f"{ref}{f' (+{ahead})' if ahead != '0' else ''}{' in ' + where.pop(ref)[0] if ref in where else ''}"
             for ref, ahead, _ in map(str.split, refs)] + [f"{name} ({branch})" for branch in where for name in where[branch]]
    return f"in flight or left over: {short(items)}" if items else ""


def short(items: list) -> str:
    return ", ".join(items[:6]) + (f" and {len(items) - 6} more" if len(items) > 6 else "")


def box() -> list:
    main = Path(result(start(HERE, "rev-parse", "--path-format=absolute", "--git-common-dir"))[0]).parent
    state = "status", "--porcelain=v2", "--branch"
    asked = [start(main, *state), start(Path(CLONE).expanduser(), *state), start(main, "worktree", "list", "--porcelain"),
             start(main, "for-each-ref", "--format=%(refname:short) %(ahead-behind:origin/main)", "refs/heads/work")]
    ours, cards, trees, refs = map(result, asked)
    lines = [head_line("AutoCroissant", ours) if ours else "", leftovers(refs, trees),
             head_line("TTSCardMaker", cards) if cards else ""]
    scratch = LOCK.parent
    if clones := sorted(p.name for p in scratch.parents[1].glob("tc-*")):
        lines.append(f"TTSCardMaker work clones: {short(clones)}")
    if held := [f"{lock.stem} since {time.strftime('%m-%d %H:%M', time.localtime(lock.stat().st_mtime))}"
                for lock in sorted(scratch.glob("*.lock"))]:
        lines.append(f"locks held: {', '.join(held)}")
    count, why = workers()
    lines.append(f"{why}: gate.py would take {count} workers")
    mode = re.search(r"(?mi)^mode: *(unattended.*)", (main / PLAN).read_text(encoding="utf-8")[:2000])
    lines.append(f"Open work: {PLAN}" + (f" (mode: {mode[1]})" if mode else ""))
    return [line for line in lines if line][:12]


if __name__ == "__main__":
    try:
        print("\n".join(box()))
    except Exception:                                            # never in a session's way
        pass
