"""No secret may enter the repository, now or in any future commit.

A key that reaches a public repository is scraped within minutes, and rotating it afterwards does not
undo the exposure. These tests are cheap and they run with every suite, so the check happens before a
push rather than after an incident.
"""
from __future__ import annotations

import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[1]

# The shapes of the keys this platform actually uses. Each is anchored on its own vendor prefix, so a
# random base64 blob in a notebook does not trip the test and a real key cannot slip past it.
PATTERNS = {
    "Google / Gemini": re.compile(r"AIza[0-9A-Za-z_\-]{30,}"),
    "Anthropic": re.compile(r"sk-ant-[0-9A-Za-z_\-]{20,}"),
    "OpenAI": re.compile(r"sk-(?:proj-)?[0-9A-Za-z]{32,}"),
    "OpenRouter": re.compile(r"sk-or-v1-[0-9a-f]{32,}"),
    "Groq": re.compile(r"gsk_[0-9A-Za-z]{30,}"),
    "GitHub token": re.compile(r"gh[pousr]_[0-9A-Za-z]{30,}"),
    "AWS access key": re.compile(r"AKIA[0-9A-Z]{16}"),
    "Slack token": re.compile(r"xox[baprs]-[0-9A-Za-z\-]{10,}"),
    "private key block": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |PGP )?PRIVATE KEY-----"),
}
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "node_modules", ".venv", "catboost_info"}
SKIP_SUFFIX = {".pyc", ".png", ".jpg", ".jpeg", ".gif", ".pdf", ".xlsx", ".docx", ".pptx", ".zip",
               ".parquet", ".so", ".dylib", ".woff", ".woff2", ".ttf"}


def _files():
    for f in ROOT.rglob("*"):
        if not f.is_file() or f.suffix.lower() in SKIP_SUFFIX:
            continue
        if any(part in SKIP_DIRS for part in f.relative_to(ROOT).parts):
            continue
        yield f


def test_no_key_shaped_string_anywhere_in_the_working_tree():
    hits = []
    for f in _files():
        try:
            text = f.read_text(errors="ignore")
        except OSError:
            continue
        for name, pat in PATTERNS.items():
            for m in pat.finditer(text):
                line = text[:m.start()].count("\n") + 1
                hits.append(f"{f.relative_to(ROOT)}:{line} looks like a {name} key")
    assert not hits, "a secret appears in the working tree:\n  " + "\n  ".join(hits)


def test_no_key_was_ever_committed_in_the_whole_history():
    """Rotating a key does not remove it from git history, so history is checked too."""
    try:
        blobs = subprocess.run(["git", "rev-list", "--objects", "--all"], cwd=ROOT,
                               capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.TimeoutExpired):
        import pytest
        pytest.skip("git is not available here")
    if blobs.returncode != 0:
        import pytest
        pytest.skip("not a git checkout")
    joined = "|".join(p.pattern for p in PATTERNS.values())
    found = subprocess.run(["git", "grep", "-I", "-n", "-E", joined] +
                           ["--"] + [":!tests/test_secret_hygiene.py"],
                           cwd=ROOT, capture_output=True, text=True, timeout=600,
                           input="")
    # exit 1 means "no match", which is what we want; 0 means something matched
    assert found.returncode != 0, ("a secret is committed in the current tree:\n"
                                   + found.stdout[:2000])
    rev = subprocess.run(["git", "log", "--all", "--format=%H"], cwd=ROOT,
                         capture_output=True, text=True, timeout=300)
    bad = []
    for commit in rev.stdout.split():
        r = subprocess.run(["git", "grep", "-I", "-l", "-E", joined, commit,
                            "--", ":!tests/test_secret_hygiene.py"],
                           cwd=ROOT, capture_output=True, text=True, timeout=300)
        if r.returncode == 0 and r.stdout.strip():
            bad.append(f"{commit[:9]}: {r.stdout.strip().splitlines()[0]}")
    assert not bad, ("a secret exists in git history — rotating the key is not enough, the history "
                     "must be rewritten:\n  " + "\n  ".join(bad[:10]))


def test_the_secrets_file_is_ignored_and_untracked():
    ignore = (ROOT / ".gitignore").read_text()
    assert ".streamlit/secrets.toml" in ignore
    assert ".env" in ignore
    tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True,
                             timeout=120).stdout.split("\n")
    assert ".streamlit/secrets.toml" not in tracked
    assert not any(t.endswith(".env") for t in tracked if t)


def test_the_example_secrets_file_carries_placeholders_only():
    """It documents the names; it must never document a value."""
    ex = ROOT / ".streamlit" / "secrets.toml.example"
    assert ex.exists(), "the example file is what keeps a real secrets.toml out of the repo"
    text = ex.read_text()
    for name, pat in PATTERNS.items():
        assert not pat.search(text), f"the example file contains something shaped like a {name} key"
    # every assignment in it must be commented out, so copying the file wholesale cannot configure
    # a live secret by accident
    for i, line in enumerate(text.splitlines(), 1):
        st = line.strip()
        if st and not st.startswith("#"):
            assert "=" not in st, f"line {i} of the example file is a live assignment: {st}"
