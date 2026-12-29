"""The process scripts: .claude/hooks/guard.py's refusals and what it must let through, gate.py's nearest tests first,
ship.py's refusals and its push (a throwaway bare repo in tmp_path, never the real origin)."""
import importlib.util
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from conftest import REPO

sys.path.insert(0, str(REPO / "scripts"))
import gate  # noqa: E402
import ship  # noqa: E402

spec = importlib.util.spec_from_file_location("guard", REPO / ".claude" / "hooks" / "guard.py")
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)

TC = "~/Desktop/TTSCardMaker"
COMMIT = "git commit -m \"$(cat <<'EOF'\nIt's a fix\n\n{}\nEOF\n)\""


@pytest.fixture
def repos(tmp_path):
    """Folders that look like checkouts to the guard: cards (TTSCardMaker on work/x), bot (AutoCroissant on main)."""
    for name, url, branch in (("cards", "git@github.com:MichaelJSr/TTSCardMaker.git", "work/x"),
                              ("bot", "git@github.com:MichaelJSr/AutoCroissant.git", "main")):
        (tmp_path / name / ".git" / "objects").mkdir(parents=True)
        (tmp_path / name / ".git" / "config").write_text(f'[remote "origin"]\n\turl = {url}\n')
        (tmp_path / name / ".git" / "HEAD").write_text(f"ref: refs/heads/{branch}\n")
    return tmp_path


@pytest.mark.parametrize("command, says", [
    ("pkill -f main.py", "pgrep -fl"),
    ("ls; sudo killall Python", "pgrep -fl"),
    ("for x in a b; do pkill $x; done", "pgrep -fl"),
    ("pgrep foo | xargs -n 1 pkill", "pgrep -fl"),
    ("bash -c 'sleep 1 && pkill foo'", "pgrep -fl"),
    ("bash <<EOF\npkill foo\nEOF", "pgrep -fl"),
    ("ls  # don't mind me\npkill foo", "pgrep -fl"),
    ("nice -n 15 taskpolicy -b python3 x.py", "-c utility"),
    ("cd bot && git stash -q", "patch"),
    ("git -C bot stash pop", "patch"),
    ("git push --force origin main", "fast-forward"),
    ("cd bot && git push -f", "fast-forward"),
    ("git push origin +HEAD:main", "fast-forward"),
    ("git push --force-with-lease=main origin work/x:refs/heads/main 2>&1 | tail -1", "fast-forward"),
    ("git -C cards push origin work/x", "Discord"),
    ("cd cards && git push -u origin HEAD", "Discord"),
    ("git push git@github.com:MichaelJSr/TTSCardMaker.git HEAD:refs/heads/try", "Discord"),
    ("git clone -q --filter=blob:none cards copy", "out of memory"),
    ("git clone --filter blob:none file://$PWD/cards copy", "out of memory"),
    (f"git -C {TC} log -1", "GIT_NO_LAZY_FETCH=1"),
    (f"cd {TC}/site && ls && git status", "GIT_NO_LAZY_FETCH=1"),
    (f"T={TC}; X=$(git -C $T rev-parse HEAD)", "GIT_NO_LAZY_FETCH=1"),
    ("python -m pytest -q -n 12 tests", "gate.py"),
    ("nice -n 15 pytest -n8", "gate.py"),
    ("git commit -m 'Fix' -m 'Co-Authored-By: x <x@y>'", "commit message"),
    (COMMIT.format("Generated with Claude Code"), "commit message"),
    ("git commit -qF - <<EOF\nFix\n\nco-authored-by: x\nEOF", "commit message"),
    ("ssh -q jetson sudo reboot", "jetson-powercycle"),
    ("ssh jetson 'cd /tmp; sudo shutdown -r now'", "jetson-powercycle"),
    ("ssh jetson 'bash -s' <<EOF\nsudo systemctl reboot\nEOF", "jetson-powercycle"),
    ("uv cache prune", "scratch"),
    ("cat bot/config.py", "config.py"),
    ("cd bot && grep -n TOKEN config.py", "config.py"),
    ("ssh jetson 'cat ~/Documents/OJWikibot/config.py'", "config.py"),
    ("head -c 300 cards/site/logins/a.json", "config.py"),
    ("git -C cards show HEAD:site/logins/a.json", "site/logins"),
])
def test_guard_refuses(repos, monkeypatch, command, says):
    monkeypatch.setenv("PWD", str(repos))
    assert says in (guard.check(command, str(repos), {}) or "allowed")


@pytest.mark.parametrize("command", [
    "grep -rn pkill .claude docs | head",
    "grep -n 'git stash; pkill' notes.md && echo 'killall x'",
    "command -v pkill; man killall; pgrep -fl python; kill 123",
    "ls  # then pkill foo; git stash",
    "cat > notes.md <<'EOF'\npkill foo\ngit stash\ngit push -f origin main\nEOF",
    "python3 - <<'EOF'\nprint('it is; pkill x')\nEOF",
    "taskpolicy -c utility nice -n 15 grep -b x file",
    "git log --grep stash; git stash list",
    "git push origin HEAD:main 2>&1 | tail -1",
    "cd bot && git push --force origin work/x",
    "git -C cards push origin HEAD:main",
    "git -C cards push origin --delete work/x",
    "git -C bot push origin work/x",
    "(cd cards && ls); git push origin work/x",
    f"git -C {TC} pull --ff-only", f"cd {TC} && git archive origin/data db | tar -x -C out",
    "git push git@github.com:MichaelJSr/TTSCardMaker.git HEAD:refs/heads/data",
    "git clone --filter=blob:none --no-checkout git@github.com:MichaelJSr/TTSCardMaker.git TTSCardMaker",
    f"GIT_NO_LAZY_FETCH=1 git -C {TC} log -1",
    f"export GIT_NO_LAZY_FETCH=1; cd {TC} && git status | grep x",
    f"(cd {TC} && ls); git status",
    f"grep -rn foo {TC}/site; ls {TC}; git status",
    "cd $UNKNOWN && git status",
    "python -m pytest -n 6 tests -k 'n and 12'; pytest -n auto; head -n 20 x",
    "git commit -m 'Docs: CLAUDE.md shorter, .claude/hooks added' -- .claude/settings.json",
    COMMIT.format("Plain words"),
    "ssh jetson 'journalctl -b | grep -c reboot; last reboot'",
    "ssh jetson sudo sync; ~/.local/bin/jetson-powercycle cycle",
    "uv cache dir",
    "grep -o '^[A-Z_]* =' bot/config.py; ls bot/config.py",
    "grep -rn config.py docs; grep -A 3 site/logins/ README.md; cat commands/config.py.md",
    "git diff @{u}...HEAD -- . ':!site/logins'; git -C cards show --stat HEAD -- site/logins",
])
def test_guard_allows(repos, command):
    assert guard.check(command, str(repos), {}) is None


def test_the_hook_blocks_as_the_harness_runs_it(tmp_path):
    def run(command):
        call = json.dumps({"tool_name": "Bash", "cwd": str(tmp_path), "tool_input": {"command": command}})
        return subprocess.run([sys.executable, "-S", guard.__file__], input=call, capture_output=True, text=True)
    refused = run("pkill x")
    assert refused.returncode == 2 and refused.stderr.startswith("pkill also stops") and not refused.stdout
    assert run("pkill 'unbalanced").returncode == run(None).returncode == 0          # unreadable: let through


def test_the_gate_runs_the_nearest_tests_first(tmp_path):
    """A test importing the changed module, one naming it, one a changed module's importer reaches; not the far ones."""
    for rel, text in {
        "main.py": "from commands.bot import x", "global_config.py": "", "commands/bot.py": "from commands.low import y",
        "commands/low.py": "", "commands/lazy.py": "def f():\n    import commands.data_reader",
        "commands/data_reader.py": "FILE = 'table.json'", "commands/table.json": "{}",
        "tests/conftest.py": "import commands.low, commands.lazy", "tests/helpers.py": "import commands.low",
        "tests/test_low.py": "from commands import low", "tests/test_bot.py": "import main",
        "tests/test_named.py": "RUN = ('python', 'commands/low.py')", "tests/test_lazy.py": "import commands.lazy",
        "tests/test_other.py": "NOTE = 'commands/yellow.py, commands.low_tide'"}.items():
        (tmp_path / rel).parent.mkdir(exist_ok=True)
        (tmp_path / rel).write_text(text)
    near = lambda *changed: [p.stem for p in gate.nearest_tests(tmp_path, list(changed))]
    assert near("commands/low.py") == ["test_low", "test_named"]
    assert near("commands/bot.py") == ["test_bot"]                                  # through main.py
    assert near("commands/table.json") == ["test_lazy"]                             # through its reader and a lazy import
    assert near("tests/test_other.py", "docs/x.md") == ["test_other"]
    assert len(near("tests/conftest.py")) == 5


def test_ship_with_an_argument_only_prints_its_help(tmp_path):
    """`ship.py --help` pushed (2026-12-28): any argument now stops it before it looks at a repo."""
    done = subprocess.run([sys.executable, REPO / "scripts/ship.py", "--help"], cwd=tmp_path, capture_output=True, text=True)
    assert done.returncode == 1 and done.stderr.startswith("Push this worktree's commits") and not done.stdout


@pytest.mark.parametrize("command, named", [
    ("-m pytest -q -n 2 tests/test_psd_edit.py", True), ("-m pytest -n 3 -q tests", False),
    ("-m pytest tests --ignore=tests/test_x.py", False), ("-m pytest tests --ignore tests/test_x.py", False),
    ("-m pytest tests --deselect tests/test_x.py::test_a", False)])
def test_the_gate_waits_for_whole_suites_only(command, named):
    assert bool(gate.NAMED_TESTS.search(command)) is named


def test_a_run_whose_folder_is_gone_is_no_suite(monkeypatch, tmp_path):
    """Another project's pytest had deleted its temp dir: the gate died before its first test (2026-12-29)."""
    said = {"ps": "71 70 python3.14 python -m pytest -q tests", "lsof": f"p71\nfcwd\nn{tmp_path / 'gone'}"}
    real = subprocess.run
    monkeypatch.setattr(gate.subprocess, "run", lambda cmd, *a, **k: SimpleNamespace(stdout=said[cmd[0]], returncode=0)
                        if cmd[0] in said else real(cmd, *a, **k))
    assert gate.other_suites("/nowhere/.git") == set()


def test_ship_pushes_only_a_clean_green_tree(tmp_path, monkeypatch, capsys):
    git = lambda *args, cwd=tmp_path / "work": gate.git("-c", "user.name=A", "-c", "user.email=a@x", *args, cwd=cwd)
    gate.git("init", "-q", "--bare", "-b", "main", "origin.git", cwd=tmp_path)
    gate.git("clone", "-q", "origin.git", "main", cwd=tmp_path)
    git("commit", "-q", "--allow-empty", "-m", "Start", cwd=tmp_path / "main")
    git("push", "-q", "origin", "HEAD:main", cwd=tmp_path / "main")
    git("worktree", "add", "-q", "-b", "work/x", "../work", cwd=tmp_path / "main")
    monkeypatch.chdir(tmp_path / "work")
    monkeypatch.setattr(ship, "LOCK", tmp_path / "ac-push.lock")
    tip = lambda: git("rev-parse", "main", cwd=tmp_path / "origin.git")

    def commit(name, message="Change"):
        (tmp_path / "work" / name).write_text(name)
        git("add", "-A")
        git("commit", "-q", "-m", message)

    def green(ok=True, cards=""):
        tree = git("rev-parse", "HEAD^{tree}")
        (gate.receipts(tmp_path / "work") / f"{tree}.json").write_text(json.dumps(
            {"ok": ok, "owed": ["a deploy"], "cards_path": str(tmp_path / "main"), "cards": cards or gate.card_repo_id(tmp_path / "main")}))

    def refused(why):
        with pytest.raises(SystemExit, match=why):
            ship.main()
        assert tip() == start and (tmp_path / "ac-push.lock").exists() == (why == "another push")

    start = tip()
    (tmp_path / "work" / "new").write_text("x")
    refused("uncommitted")
    commit("new", "CLAUDE.md shorter\n\nWritten by claude")
    green()
    refused("says 'claude'")
    git("commit", "-q", "--amend", "-m", "Change")
    commit("two")
    refused("no gate receipt")
    green(ok=False)
    refused("red")
    green(cards="an older tree")
    refused("changed since the gate")
    green()
    (tmp_path / "ac-push.lock").mkdir()
    refused("another push")
    (tmp_path / "ac-push.lock").rmdir()

    git("commit", "-q", "--allow-empty", "-m", "Theirs", cwd=tmp_path / "main")
    git("push", "-q", "origin", "HEAD:main", cwd=tmp_path / "main")
    moved = tip()
    monkeypatch.setenv("GIT_COMMITTER_NAME", "A")
    monkeypatch.setenv("GIT_COMMITTER_EMAIL", "a@x")
    assert ship.main() == 3 and tip() == moved and not ship.LOCK.exists()           # rebased, not pushed
    green()
    assert ship.main() == 0 and tip() == git("rev-parse", "HEAD") == git("rev-parse", "HEAD", cwd=tmp_path / "main")
    assert capsys.readouterr().out.endswith("owes: a deploy\n") and not ship.LOCK.exists()

    git("commit", "-q", "--allow-empty", "-m", "Not pushed", cwd=tmp_path / "main")   # the main checkout can't follow: said, still 0
    commit("three")
    green()
    assert ship.main() == 0 and tip() == git("rev-parse", "HEAD") and "commits of its own" in capsys.readouterr().out
