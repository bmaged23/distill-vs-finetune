"""The release runs only for version tags and only after CI."""

from pathlib import Path

import yaml

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"


def load(name):
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def test_release_waits_for_ci_and_only_it_can_write():
    release, ci = load("release.yml"), load("ci.yml")
    triggers = release[True]  # YAML reads the key "on" as true
    assert list(triggers) == ["push"] and list(triggers["push"]) == ["tags"]
    assert "workflow_call" in ci[True]
    assert release["permissions"] == ci["permissions"] == {"contents": "read"}
    assert release["jobs"]["release"]["needs"] == "ci"
    assert release["jobs"]["release"]["permissions"] == {"contents": "write"}
