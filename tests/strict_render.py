"""A page render assertion that cannot be fooled by core.utils.guard.

`guard()` catches any exception a wing raises, prints the traceback and shows a warning, so the
page renders empty but `AppTest.exception` stays empty too. Every test that asserted only on
`at.exception` therefore passed two pages that were broken in production — a duplicate Streamlit
key on the efficiency page and a keyword collision on the dynamic page, both found only once the
guard's warning was treated as a failure. Use `run_page` for any page test from here on.
"""
from __future__ import annotations

import contextlib
import io
from pathlib import Path

APP = str(Path(__file__).resolve().parents[1] / "app.py")
_SWALLOWED = ("could not run", "تعذّر تشغيل")


def run_page(lang: str = "en", timeout: int = 900, **state):
    """Run the app with `state` in session, and return (AppTest, list of failure reasons)."""
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(APP, default_timeout=timeout)
    at.session_state["aetheris_language"] = lang
    for k, v in state.items():
        at.session_state[k] = v
    buf = io.StringIO()
    with contextlib.redirect_stderr(buf):
        at.run()
    why = []
    if at.exception:
        why.append(f"exception: {at.exception[0].value}")
    for w in at.warning:
        if any(s in w.value for s in _SWALLOWED):
            why.append(f"swallowed by guard(): {w.value[:300]}")
    if "Traceback" in buf.getvalue():
        last = [ln for ln in buf.getvalue().splitlines() if ln.strip()][-1]
        why.append(f"traceback on stderr: {last[:300]}")
    return at, why


def assert_renders(lang: str = "en", label: str = "", **state):
    at, why = run_page(lang, **state)
    assert not why, f"{label or state}: " + " | ".join(why)
    return at
