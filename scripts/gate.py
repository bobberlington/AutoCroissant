#!/usr/bin/env python3
"""The push gate: the whole offline suite on this worktree, the tests nearest the change first, then what the push owes.

    python3 scripts/gate.py [TTSCardMaker tree]      the tree the site and workflow tests read (default: the clone)

Exit 0 green, 1 red. The receipt, gate/<tree id>.json in the git common dir, answers a second run on the same tree;
scripts/ship.py pushes only a tree with a green one."""
import ast
import fcntl
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from functools import cache
from pathlib import Path

PYTHON = "~/.venvs/ac-py314-fork/bin/python"
CLONE = "~/Desktop/TTSCardMaker"
ESBUILD = "~/Documents/Tools/wt/scratch/esbuild/node_modules/.bin/esbuild"
POLITE = ("taskpolicy", "-c", "utility", "nice", "-n", "15")     # never taskpolicy -b: it took a suite from minutes to 2 h
GAME = "RotMGExalt.real"
COPY = ("global_config.py", "tests/conftest.py", "commands/card_guards.py")   # a plain copy of this repo has all three
PARSER = ("commands/psd_parser.py", "commands/psd_analyzer.py")


NAMED_TESTS = re.compile(r"(?<!--ignore[ =])(?<!--deselect[ =])\btests/test_\w+\.py")   # a pytest command that names its test files

def git(*args, cwd, check=True, **env) -> str:
    """git's output, trailing newlines cut; a failure ends the script with git's own words."""
    done = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, env={**os.environ, **env})
    if check and done.returncode:
        sys.exit(f"git {args[0]}: {done.stderr.strip()}")
    return done.stdout.rstrip("\n")


# ========================
# The import walk
# ========================
def module_file(root: Path, name: str):
    path = root / (name.replace(".", "/") + ".py")
    return path if path.is_file() else None


def parse_imports(root: Path, name: str, text: str) -> list:
    """[(module, line)] of every import in a module's text, at any depth (lazy ones too), and import_module("...") and
    __import__("...") calls."""
    found = []
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            found += [(a.name, node.lineno) for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = ".".join(name.split(".")[:-node.level] + [node.module or ""]).strip(".") if node.level else node.module
            found.append((base, node.lineno))
            found += [(f"{base}.{a.name}", node.lineno) for a in node.names if module_file(root, f"{base}.{a.name}")]
        elif (isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant)
              and getattr(node.func, "id", getattr(node.func, "attr", "")) in ("import_module", "__import__")):
            found.append((node.args[0].value, node.lineno))
    return found


@cache
def imports(root: Path, path: Path) -> list:
    return parse_imports(root, ".".join(path.relative_to(root).with_suffix("").parts), path.read_text(encoding="utf-8"))


def bot_closure(root: Path) -> tuple:
    """({repo module the bot loads: the import chain that reaches it}, {other top-level import: [chain]}) from main.py."""
    chains, tops, todo = {"main": "main"}, {}, ["main"]
    while todo:
        name = todo.pop()
        for target, line in imports(root, module_file(root, name)):
            if module_file(root, target):
                if target not in chains:
                    chains[target] = f"{chains[name]} -> {target} ({name}:{line})"
                    todo.append(target)
            else:
                tops.setdefault(target.split(".")[0], []).append(f"{chains[name]} ({name}:{line})")
    return chains, tops


@cache
def strings(path: Path) -> str:
    """Every string constant in a Python file."""
    return "\n".join(n.value for n in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
                     if isinstance(n, ast.Constant) and isinstance(n.value, str))


def named(rel: str):
    """A pattern for a repo file's path, bare name or dotted module in a string."""
    forms = {rel, *(x for x in (rel.split("/")[-1], rel.removesuffix(".py").replace("/", ".")) if "." in x)}
    return re.compile(r"(?<![\w/.])(?:%s)(?!\w)" % "|".join(map(re.escape, forms)))


def nearest_tests(root: Path, changed: list) -> list:
    """The test files nearest the change: a changed one itself, else per changed file the ones that name it or reach it
    over the fewest imports (all that reach it is most of the suite: 41 of 87 files for psd_parser.py)."""
    files = [p for p in (root / "main.py", root / "global_config.py", *sorted((root / "commands").glob("*.py")),
                         *sorted((root / "scripts").glob("*.py")), *sorted((root / "tests").glob("*.py"))) if p.is_file()]
    tests = {p for p in files if p.parent.name == "tests" and p.name.startswith("test_")}
    if {"tests/conftest.py", "pytest.ini"} & set(changed):
        return sorted(tests)
    importers = {}
    for path in files:
        for name, _ in imports(root, path) if path.name != "conftest.py" else ():
            target = next(filter(None, (module_file(root / d, name) for d in ("", "tests", "scripts"))), None)
            importers.setdefault(target, set()).add(path)
    first = set()
    for rel in changed:
        path = root / rel
        if path in tests or path.suffix == ".md":
            first |= {path} & tests
            continue
        near = {p for p in files if p != path and (p in tests or path.suffix != ".py") and named(rel).search(strings(p))}
        near, seen = near | importers.get(path, set()), set()
        while near and not near & tests:
            seen |= near
            near = {p for q in near for p in importers.get(q, ())} - seen
        first |= near & tests
    return sorted(first)


# ========================
# The trees
# ========================
def changed_files(root: Path, base: str) -> list:
    """Paths that differ from the base commit, uncommitted and new files included."""
    return sorted({*git("diff", "--name-only", "--no-renames", base, cwd=root).splitlines(),
                   *git("ls-files", "-o", "--exclude-standard", cwd=root).splitlines()})


def tree_id(root: Path) -> str:
    """The working tree as a git tree id (HEAD's own when nothing is uncommitted)."""
    with tempfile.TemporaryDirectory() as temp:
        index = shutil.copy(root / git("rev-parse", "--git-path", "index", cwd=root), temp)
        git("add", "-A", cwd=root, GIT_INDEX_FILE=index)
        return git("write-tree", cwd=root, GIT_INDEX_FILE=index)


def card_repo_id(tree: Path) -> str:
    """The TTSCardMaker checkout's tree id, "+edits" when it has uncommitted ones."""
    lazy = {"GIT_NO_LAZY_FETCH": "1", "GIT_OPTIONAL_LOCKS": "0"}
    return git("rev-parse", "HEAD^{tree}", cwd=tree, **lazy) + "+edits" * bool(git("status", "--porcelain", cwd=tree, **lazy))


def receipts(root: Path) -> Path:
    folder = Path(git("rev-parse", "--path-format=absolute", "--git-common-dir", cwd=root)) / "gate"
    folder.mkdir(exist_ok=True)
    return folder


def receipt(root: Path, tree: str) -> dict:
    path = receipts(root) / f"{tree}.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def say(text: str):
    print(text, flush=True)


# ========================
# What the push owes
# ========================
def sparse_lists(root: Path) -> dict:
    """{module: its SPARSE_FILES}, what each TTSCardMaker workflow checks out of this repo."""
    return {path.relative_to(root).as_posix(): ast.literal_eval(node.value)
            for path in sorted((root / "commands").glob("*.py")) for node in ast.parse(path.read_text(encoding="utf-8")).body
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "SPARSE_FILES"}


def owed(root: Path, base: str, changed: list) -> list:
    """One line per step the push still needs, each read from the code or the repo's own lists."""
    before = lambda rel: git("show", f"{base}:{rel}", cwd=root, check=False)
    lines, lists = [], sparse_lists(root)
    if code := [f for f in changed if not f.endswith(".md") and not f.startswith(("docs/", "backup/"))]:
        lines.append(f"code review before the push (.claude/credits-roles/push-review.md): {', '.join(code)}")
    bot = {name.replace(".", "/") + ".py" for name in bot_closure(root)[0]}
    loaded = [f for f in changed if f in bot or f == "requirements-bot.txt" or (
        f.startswith("commands/") and not f.endswith(".py") and any(named(f).search(strings(root / m)) for m in bot))]
    if loaded:
        lines.append(f"jetson deploy after the push (the jetson-deploy skill), the bot loads: {', '.join(loaded)}")
    version = lambda text: re.findall(r"(?m)^PARSER_VERSION *= *(\d+)", text)
    if (parser := [f for f in PARSER if f in changed]) and version(before(PARSER[0])) == version(
            (root / PARSER[0]).read_text(encoding="utf-8")):
        lines.append(f"PARSER_VERSION not bumped ({', '.join(parser)} changed): bump it if any card parses differently")
    for rel in (f for f in changed if f.endswith(".py") and (root / f).is_file()):
        name = rel.removesuffix(".py").replace("/", ".")
        new = {t for t, _ in imports(root, root / rel) if module_file(root, t)} - {
            t for t, _ in parse_imports(root, name, before(rel))}
        for owner, listed in lists.items():
            missing = {t.replace(".", "/") + ".py" for t in new} - set(listed)
            if rel in listed and missing:
                lines.append(f"{owner}'s SPARSE_FILES (and its TTSCardMaker workflow) lacks {', '.join(sorted(missing))}, "
                             f"newly imported by {rel}")
    if built := [f for f in changed if f in lists.get("commands/card_data.py", ())]:
        lines.append(f"one Card sync dispatch after the push, it runs: {', '.join(built)}")
    return lines


def owes(done: dict) -> str:
    return "\n".join(f"owes: {line}" for line in done["owed"]) or "owes nothing"


# ========================
# The run
# ========================
def workers() -> tuple:
    """(pytest workers, why) from the 1-minute load, the cores and the owner's game."""
    load, cores = os.getloadavg()[0], os.cpu_count()
    game = not subprocess.run(["pgrep", "-x", GAME], capture_output=True).returncode
    count = 6 if load < 16 else 2 if game or load >= cores else 4
    return count, f"load {load:.0f} on {cores} cores, the game {'runs' if game else 'is off'}"


def other_suites(common: str) -> set:
    """Folders where another whole AutoCroissant suite runs: a worktree or a plain copy (never prints a command line). A run that
    names its test files is no suite: many agents' small ones kept a ship waiting for good (2026-12-28)."""
    def ours(pid):
        out = subprocess.run(["lsof", "-a", "-p", pid, "-d", "cwd", "-Fn"], capture_output=True, text=True).stdout
        cwd = next((x[1:] for x in out.splitlines() if x[0] == "n"), "")
        try:
            if cwd and (git("rev-parse", "--path-format=absolute", "--git-common-dir", cwd=cwd, check=False) == common
                        or all(Path(cwd, f).is_file() for f in COPY)):
                return cwd
        except OSError:                                       # its folder is gone: another project's temp dir (2026-12-29)
            pass

    found = set()
    for line in subprocess.run(["ps", "-Ao", "pid=,ppid=,ucomm=,args="], capture_output=True, text=True).stdout.splitlines():
        pid, parent, name, *args = line.split(None, 3)
        if "python" in name.lower() and args and "pytest" in args[0] and not NAMED_TESTS.search(args[0]):
            found.add(ours(pid) or ours(parent))              # an -n 0 run's own cwd is a temp dir
    return found - {None}


def run_tests(root: Path, targets: list, count: int, env: dict, work: Path) -> list:
    """[(test, seconds, "" or "skipped" or its first error line)] of one pytest run, from its exit code and junit file."""
    report, log = work / "junit.xml", work / "log.txt"
    report.unlink(missing_ok=True)
    with open(log, "w") as out:
        code = subprocess.run([*POLITE, os.path.expanduser(PYTHON), "-m", "pytest", "-q", "-n", str(count), "-p",
                               "no:cacheprovider", f"--junitxml={report}", *targets],
                              cwd=root, env=env, stdout=out, stderr=subprocess.STDOUT).returncode
    results = []
    for case in ET.parse(report).iter("testcase") if report.is_file() else ():
        bad = next((x for x in case if x.tag in ("failure", "error")), None)
        why = "skipped" if case.find("skipped") is not None else ""
        if bad is not None:
            why = next((x[1:].strip() for x in (bad.text or "").splitlines() if x.startswith("E ")),
                       (bad.get("message") or "failed").splitlines()[0])
        folder, module, *inner = (case.get("classname") or case.get("name")).split(".")
        inner += [case.get("name")] if case.get("classname") else []                  # none: the file didn't load
        results.append(("::".join([f"{folder}/{module}.py", *inner]), float(case.get("time") or 0), why))
    if code and not any(why not in ("", "skipped") for *_, why in results):
        print("".join(open(log).readlines()[-15:]))
        results.append(("pytest", 0, f"exit {code} with no failed test (its last lines are above)"))
    return results


def run_suite(root: Path, tree: str, cards: Path, cards_id: str, first: list) -> dict:
    """The whole suite once no other runs here, `first` first and the rest only when that is green; the receipt."""
    env = {**os.environ, "AUTOCROISSANT_LOCAL_DIR": os.path.expanduser(CLONE), "ESBUILD": os.path.expanduser(ESBUILD),
           "AC_SITE_SRC": str(cards)}
    env.pop("GIT_NO_LAZY_FETCH", None)                        # fixture clones fetch their blobs
    runs = [("nearest the change", first), ("the rest", ["tests", *(f"--ignore={f}" for f in first)])]
    if not first or len(first) == len(list((root / "tests").glob("test_*.py"))):
        runs = [("the suite", ["tests"])]
    with open(receipts(root) / "suite.lock", "w") as lock, tempfile.TemporaryDirectory(prefix="ac-gate-") as work:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # one gate at a time; freed when this process ends
        except BlockingIOError:
            say("waiting: another gate runs")
            fcntl.flock(lock, fcntl.LOCK_EX)
        while busy := other_suites(str(receipts(root).parent)):
            say(f"waiting: a pytest runs in {', '.join(sorted(busy))}")
            time.sleep(20)
        count, why = workers()
        say(f"{count} workers, {' '.join(POLITE)}: {why}")
        started, results, reds = time.time(), [], []
        for label, targets in runs:
            if reds:
                say(f"{label}: not run")
                break
            begun, part = time.time(), run_tests(root, targets, count, env, Path(work))
            results += part
            reds = [r for r in results if r[2] not in ("", "skipped")]
            say(f"{label}: {len(part)} tests, {len(reds)} red, {time.time() - begun:.0f} s"
                + (f" ({', '.join(Path(f).stem for f in first)})" if targets is first else ""))
    for test, _, why in reds:
        say(f"RED {test}\n    {why}")
    say("slowest: " + ", ".join(f"{t.removeprefix('tests/')} {s:.0f} s" for t, s, _ in sorted(results, key=lambda r: -r[1])[:10]))
    return {"tree": tree, "cards": cards_id, "cards_path": str(cards), "ok": not reds, "passed": sum(not r[2] for r in results),
            "skipped": sum(r[2] == "skipped" for r in results), "reds": [r[0] for r in reds], "workers": count,
            "seconds": round(time.time() - started), "at": time.strftime("%Y-%m-%d %H:%M")}


def main(argv: list) -> int:
    root = Path(git("rev-parse", "--show-toplevel", cwd=os.getcwd()))
    cards = Path(argv[0] if argv else CLONE).expanduser().resolve()
    if len(argv) > 1 or not cards.is_dir() or not all((root / f).is_file() for f in COPY):
        sys.exit("usage, from an AutoCroissant worktree: python3 scripts/gate.py [TTSCardMaker tree]")
    base = git("merge-base", "HEAD", "origin/main", cwd=root)
    if git("rev-parse", "origin/main", cwd=root) != base:
        say("origin/main has moved: rebase first, or ship.py will and ask for this gate again")
    changed, tree, cards_id = changed_files(root, base), tree_id(root), card_repo_id(cards)
    say(f"{len(changed)} changed files against origin/main {base[:8]}")
    done = receipt(root, tree)
    if done.get("ok") and done["cards"] == cards_id and not cards_id.endswith("+edits"):
        say(f"this tree already passed whole at {done['at']}")
    else:
        done = run_suite(root, tree, cards, cards_id, [str(p.relative_to(root)) for p in nearest_tests(root, changed)])
        if tree_id(root) != tree:
            say("the files changed while the suite ran: no receipt, run the gate again")
            return 1
    done["owed"] = owed(root, base, changed)
    (receipts(root) / f"{tree}.json").write_text(json.dumps(done, indent=1))
    if done["ok"]:
        say(f"GREEN {tree[:10]}: {done['passed']} passed, {done['skipped']} skipped, {done['seconds']} s")
        say(owes(done))
    return not done["ok"]


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))   # pytest dies with this script, its workers after their current test
    sys.exit(main(sys.argv[1:]))
