"""The security workflow's summary job reports every other job's real result,
and the Docker image build runs on the pull requests that change it."""

import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml

WORKFLOW = Path(__file__).resolve().parent.parent / ".github" / "workflows" / "security.yml"
SUMMARY_JOB = "security-summary"


def _jobs():
    return yaml.safe_load(WORKFLOW.read_text())["jobs"]


def test_summary_needs_every_other_job():
    jobs = _jobs()
    assert set(jobs[SUMMARY_JOB]["needs"]) == set(jobs) - {SUMMARY_JOB}


def _summary_step():
    (step,) = _jobs()[SUMMARY_JOB]["steps"]
    return step


def _run_summary(tmp_path, results):
    """Run the summary step as GitHub would, given each job's result."""
    summary = tmp_path / "summary.md"
    needs = {job: {"result": result, "outputs": {}} for job, result in results.items()}
    env = {**os.environ, "NEEDS": json.dumps(needs), "GITHUB_STEP_SUMMARY": str(summary)}
    subprocess.run(["bash", "-e", "-c", _summary_step()["run"]], env=env, check=True)
    return summary.read_text().splitlines()


@pytest.mark.parametrize(
    "result, line",
    [
        ("success", "- ✅ python-security: success"),
        ("failure", "- ❌ python-security: failure"),
        ("skipped", "- ⏭️ python-security: skipped"),
        ("cancelled", "- ⚠️ python-security: cancelled"),
    ],
)
def test_summary_marks_each_result(tmp_path, result, line):
    assert line in _run_summary(tmp_path, {"python-security": result})


def test_summary_lists_every_job_it_receives(tmp_path):
    lines = _run_summary(
        tmp_path,
        {"python-security": "success", "docker-security": "skipped", "dependency-review": "failure"},
    )
    assert "- ✅ python-security: success" in lines
    assert "- ⏭️ docker-security: skipped" in lines
    assert "- ❌ dependency-review: failure" in lines


def test_summary_step_reads_results_from_needs():
    assert _summary_step()["env"]["NEEDS"] == "${{ toJSON(needs) }}"


# The Docker image build runs on a pull request only when the pull request
# changes one of its inputs (issue #215).

INPUTS_JOB = "docker-inputs"
DOCKER_JOB = "docker-security"


def _inputs_step():
    (step,) = [s for s in _jobs()[INPUTS_JOB]["steps"] if s.get("id") == "diff"]
    return step


def _git(repo, *args):
    result = subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True)
    return result.stdout.strip()


def _pr_changes(tmp_path, changed_file):
    """Run the inputs step on a PR whose only change is `changed_file`."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "ci@example.com")
    _git(repo, "config", "user.name", "ci")
    (repo / "README.md").write_text("base\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "base")
    base = _git(repo, "rev-parse", "HEAD")
    target = repo / changed_file
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("changed\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "change")
    head = _git(repo, "rev-parse", "HEAD")

    output = tmp_path / "output"
    env = {**os.environ, "BASE": base, "HEAD": head, "GITHUB_OUTPUT": str(output)}
    subprocess.run(["bash", "-e", "-c", _inputs_step()["run"]], env=env, cwd=repo, check=True)
    return output.read_text().splitlines()


@pytest.mark.parametrize(
    "changed_file",
    ["Dockerfile", ".dockerignore", "requirements.txt", "pyproject.toml", ".github/workflows/security.yml"],
)
def test_inputs_step_reports_an_image_input_change(tmp_path, changed_file):
    assert _pr_changes(tmp_path, changed_file) == ["changed=true"]


@pytest.mark.parametrize("changed_file", ["README.md", "core/llm.py", "requirements-dev.txt"])
def test_inputs_step_ignores_other_changes(tmp_path, changed_file):
    assert _pr_changes(tmp_path, changed_file) == ["changed=false"]


def test_inputs_step_fails_when_the_diff_fails(tmp_path):
    env = {**os.environ, "BASE": "0" * 40, "HEAD": "0" * 40, "GITHUB_OUTPUT": str(tmp_path / "output")}
    _git(tmp_path, "init", "-q")
    result = subprocess.run(["bash", "-e", "-c", _inputs_step()["run"]], env=env, cwd=tmp_path)
    assert result.returncode != 0


def test_docker_build_waits_for_the_inputs_check():
    assert _jobs()[DOCKER_JOB]["needs"] == INPUTS_JOB


def test_docker_build_runs_on_a_pr_that_changes_an_image_input():
    condition = _jobs()[DOCKER_JOB]["if"]
    assert f"needs.{INPUTS_JOB}.outputs.changed == 'true'" in condition
    # A skipped docker-inputs (push, dispatch) must not skip the build with it.
    assert condition.startswith("!cancelled()")
