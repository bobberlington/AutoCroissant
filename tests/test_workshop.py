"""TTSCardMaker's Workshop workflow (.github/workflows/workshop.yml): the wait before the Steam upload, run as its step's
shell. Loads it from $AC_SITE_SRC (a TTSCardMaker checkout) or the clone."""
import json
import subprocess
from os import environ

import yaml

from conftest import SITE_SRC

FAKE_GH = """#!/bin/sh
echo "$2" >> "$STATE/reads"
n=$(($(wc -l < "$STATE/reads")))
answer="$STATE/$n.json"; [ -e "$answer" ] || answer="$STATE/rest.json"
[ -e "$answer" ] || { echo '{"status":"502"}'; exit 1; }
jq -r "$4" "$answer"
"""
FAKE_SLEEP = '#!/bin/sh\necho "$1" >> "$STATE/sleeps"\n'


def test_the_upload_waits_for_a_quiet_main(tmp_path):
    """A minute, then a look every 15 s until neither Card sync nor Card guards has an unfinished run; 600 s in all when
    one never ends or GitHub does not answer."""
    job = yaml.safe_load((SITE_SRC / ".github" / "workflows" / "workshop.yml").read_text(encoding="utf-8"))["jobs"]["wait"]
    assert job["permissions"]["actions"] == "read"
    step, = job["steps"]
    for name, body in (("gh", FAKE_GH), ("sleep", FAKE_SLEEP)):
        (tmp_path / name).write_text(body)
        (tmp_path / name).chmod(0o755)

    def wait(name, statuses, rest=None):
        state = tmp_path / name
        state.mkdir()
        answers = {**{str(i): s for i, s in enumerate(statuses, 1)}, **({"rest": rest} if rest else {})}
        for key, status in answers.items():
            runs = [{"status": "completed"}, {"status": status}]
            (state / f"{key}.json").write_text(json.dumps({"workflow_runs": runs}))
        env = {**environ, "PATH": f"{tmp_path}:{environ['PATH']}", "STATE": str(state), "GITHUB_REPOSITORY": "o/r"}
        done = subprocess.run(["bash", "--noprofile", "--norc", "-e", "-c", step["run"]], env=env,
                              capture_output=True, text=True, timeout=60)
        assert done.returncode == 0, (done.stdout, done.stderr)
        return [int(s) for s in (state / "sleeps").read_text().split()], (state / "reads").read_text().splitlines()

    slept, reads = wait("push", ["in_progress", "completed", "completed", "queued"], rest="completed")
    assert slept == [60, 15, 15]                              # Card sync busy, then Card guards, then neither
    assert [r.split("/")[5] for r in reads] == ["card-sync.yml", "card-guards.yml"] * 3
    assert sum(wait("stuck", [], rest="in_progress")[0]) == 600
    assert sum(wait("down", [])[0]) == 600
