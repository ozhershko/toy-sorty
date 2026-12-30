"""The repository is public. Check every file that `git add -A` would publish."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ALLOWED = {".py", ".md", ".yaml", ".yml", ".toml", ".txt", ".json", ".h", ".ino", ".cpp"}
ALLOWED_NAMES = {".gitignore", ".gitattributes", ".gitkeep", "LICENSE", "pre-commit"}
MAX_BYTES = 200_000
PRIVATE = {
    "user folder": re.compile(
        r"(?i)(?:[a-z]:|/mnt/[a-z])[\\/]+users[\\/]+(?!<|public|%|\$)\w+|/home/(?!user\b|runner\b)\w+/"
    ),
    "email": re.compile(
        r"[\w.+-]+@(?!example\.|users\.noreply\.)[\w-]+\.(?:com|net|org|ac\.il|edu)\b"
    ),
    "private key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "token": re.compile(r"\b(?:gh[pousr]_|github_pat_|sk-|AKIA|AIza|xox[abp]-)[\w-]{16,}"),
}


def published() -> list[Path]:
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    command = ["git", "ls-files", "-co", "--exclude-standard", "-z"]
    result = subprocess.run(command, cwd=ROOT, capture_output=True)
    if result.returncode:
        pytest.skip("not a git checkout")
    names = sorted(set(result.stdout.decode("utf8").split("\0")) - {""})
    return [ROOT / n for n in names if (ROOT / n).is_file()]


def test_no_private_files():
    bad = [
        str(p.relative_to(ROOT))
        for p in published()
        if (p.suffix.lower() not in ALLOWED and p.name not in ALLOWED_NAMES)
        or p.stat().st_size > MAX_BYTES
    ]
    assert not bad, f"unexpected file type or size, add it to .gitignore or to ALLOWED: {bad}"


def test_no_private_text():
    found = []
    for p in published():
        text = p.read_text(encoding="utf8")
        found += [
            f"{p.relative_to(ROOT)}: {why}" for why, rule in PRIVATE.items() if rule.search(text)
        ]
    assert not found, found


@pytest.mark.parametrize(
    "name",
    ["scan.heic", "notes.gdoc", "a/b.csv", "key.pem", "credentials.json", "secrets.yaml"]
    + ["run.mcap", "cloud.ply", "fit-v1.json", "Toy-Sorty-Claude-Handoff.md", "data/x.txt"],
)
def test_ignore_rules(name):
    published()
    command = ["git", "check-ignore", "-q", "--no-index", name]
    assert subprocess.run(command, cwd=ROOT).returncode == 0


def test_rules_recognize_private_text():
    samples = {
        "user folder": "C:\\Users\\" + "someone\\x",
        "email": "someone" + "@gmail.com",
        "private key": "-----BEGIN RSA " + "PRIVATE KEY-----",
        "token": "ghp_" + "a" * 36,
    }
    for why, text in samples.items():
        assert PRIVATE[why].search(text)
