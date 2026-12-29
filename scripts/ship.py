#!/usr/bin/env python3
"""Push this worktree's commits to origin main, once scripts/gate.py is green on exactly this tree.

    python3 scripts/ship.py

Exit 0 pushed (or nothing to push), 1 refused, 3 origin/main had moved: rebased onto it, run the gate again. Never deploys."""
import os
import re
import signal
import sys
from pathlib import Path

import gate
from gate import git

LOCK = Path("~/Documents/Tools/wt/scratch/s1107/ac-push.lock").expanduser()   # one push at a time, every session
ATTRIBUTION = re.compile(r"co-authored-by|(?<!\.)claude(?!\.md|-)", re.I)   # as .claude/hooks/guard.py


def refuse_unready(root: Path) -> dict:
    """The green receipt of HEAD's tree; ends the script on uncommitted files, an attributed commit or no green receipt."""
    if dirty := git("status", "--porcelain", cwd=root):
        sys.exit(f"ship: uncommitted files, commit or remove them first:\n{dirty}")
    for commit in git("rev-list", "origin/main..HEAD", cwd=root).split():
        if found := ATTRIBUTION.search(git("log", "-1", "--format=%B", commit, cwd=root)):
            sys.exit(f"ship: {commit[:8]}'s message says {found[0]!r}: reword it (git commit --amend, or a rebase)")
    done = gate.receipt(root, git("rev-parse", "HEAD^{tree}", cwd=root))
    if not done.get("ok"):
        sys.exit("ship: the gate is red on this tree" if done else "ship: no gate receipt for this tree"
                 + ": python3 scripts/gate.py")
    if gate.card_repo_id(Path(done["cards_path"])) != done["cards"]:
        sys.exit(f"ship: {done['cards_path']} changed since the gate ran on it: run scripts/gate.py again")
    return done


def push(root: Path) -> int:
    git("fetch", "-q", "origin", "main", cwd=root)
    main, head = git("rev-parse", "origin/main", "HEAD", cwd=root).split()
    if main == head:
        print("ship: nothing to push")
        return 0
    if git("merge-base", main, head, cwd=root) != main:
        try:
            git("rebase", "-q", main, cwd=root)
        except SystemExit:
            git("rebase", "--abort", cwd=root, check=False)
            raise
        print(f"ship: origin/main had moved to {main[:8]}; rebased onto it, not pushed. Run scripts/gate.py again")
        return 3
    git("push", "-q", "origin", f"{head}:refs/heads/main", cwd=root)
    print(f"ship: pushed {main[:8]}..{head[:8]} to origin main")
    first = git("worktree", "list", "--porcelain", cwd=root).split("\n\n")[0].splitlines()      # the main checkout
    checkout = first[0].removeprefix("worktree ")
    if "branch refs/heads/main" not in first or git("status", "--porcelain", cwd=checkout):
        print(f"ship: {checkout} is not a clean main, left as it is")
    else:
        git("merge", "-q", "--ff-only", head, cwd=checkout, check=False)
        now = git("rev-parse", "HEAD", cwd=checkout)
        print(f"ship: {checkout} is at {now[:8]}" + ("" if now == head else ", not moved: it has commits of its own"))
    return 0


def main() -> int:
    root = Path(git("rev-parse", "--show-toplevel", cwd=os.getcwd()))
    done = refuse_unready(root)
    try:
        LOCK.mkdir()
    except FileExistsError:
        sys.exit(f"ship: another push holds {LOCK}: try again when it is gone")
    try:
        code = push(root)
    finally:
        LOCK.rmdir()
    if not code:
        print(gate.owes(done))
    return code


if __name__ == "__main__":
    if len(sys.argv) > 1:                                     # `--help` pushed once (2026-12-28)
        sys.exit(__doc__)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))   # so the lock is released
    sys.exit(main())
