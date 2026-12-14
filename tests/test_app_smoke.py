"""Smoke tests for the Streamlit demo (app.py). They run the script headless, without a browser."""
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

APP = Path(__file__).resolve().parent.parent / "app.py"
CONSENT_KEY = "consent-upload"


def _run(env_hosted: str | None):
    old = os.environ.get("AUTONOMY_EVAL_HOSTED")
    try:
        if env_hosted is None:
            os.environ.pop("AUTONOMY_EVAL_HOSTED", None)
        else:
            os.environ["AUTONOMY_EVAL_HOSTED"] = env_hosted
        at = AppTest.from_file(str(APP), default_timeout=120)
        at.run()
        return at
    finally:
        if old is None:
            os.environ.pop("AUTONOMY_EVAL_HOSTED", None)
        else:
            os.environ["AUTONOMY_EVAL_HOSTED"] = old


def test_app_runs_with_five_tabs():
    at = _run(None)
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.tabs) == 5


def test_local_copy_offers_the_upload_consent_box():
    at = _run(None)
    assert not at.exception, [e.value for e in at.exception]
    assert CONSENT_KEY in [c.key for c in at.checkbox]


def test_hosted_copy_turns_uploads_off():
    at = _run("1")
    assert not at.exception, [e.value for e in at.exception]
    info_text = " ".join(i.value for i in at.info)
    assert "Uploads are turned off" in info_text
    assert CONSENT_KEY not in [c.key for c in at.checkbox]


def test_summary_markdown_passes_sim_to_scan(monkeypatch):
    import app as app_mod

    seen_sim = []

    def fake_scan(group, sim=False):
        seen_sim.append(sim)
        return []

    monkeypatch.setattr(app_mod, "scan", fake_scan)
    runs = [
        app_mod.FlightSummary(
            source=f"r{i}.bin",
            vehicle="ArduCopter",
            mav_type=2,
            firmware="4.5",
            metrics={"armed_time_s": 100.0},
            events={},
        )
        for i in range(7)
    ]
    app_mod.summary_markdown(runs, [], [], sim=True)
    app_mod.summary_markdown(runs, [], [], sim=False)
    assert seen_sim == [True, False]


def test_changing_upload_sim_discards_the_prepared_summary():
    at = _run(None)
    for sim in (True, False):
        at.session_state["summary_sim"] = at.checkbox(key="upload-sim").value
        at.session_state["summary_text"] = "previously prepared summary"
        at.run()
        assert at.session_state["summary_text"] == "previously prepared summary"

        at.checkbox(key="upload-sim").set_value(sim).run()
        assert not at.exception, [e.value for e in at.exception]
        assert "summary_text" not in at.session_state


def test_margin_uploads_keep_fault_levels_separate(monkeypatch):
    import streamlit as st

    from autonomy_eval import sysid_check

    def upload(name, contents):
        return SimpleNamespace(name=name, file_id=contents.hex(), getvalue=lambda: contents)

    files = {
        "mg-base": [upload(f"base-{i}.bin", bytes([i])) for i in range(3)],
        "mg-level": [upload("flight.bin", b"first level")],
        "mg-level-2": [upload("flight.bin", b"second level")],
    }
    seen = {}

    def measure(filename):
        path = Path(filename)
        seen.setdefault(path.parent.name, []).append(path.read_bytes())
        return {"margin_unmeasurable": 0.0, "margin_pm_deg": 12.0, "margin_gm_db": 3.0}

    monkeypatch.delenv("AUTONOMY_EVAL_HOSTED", raising=False)
    monkeypatch.setattr(st, "file_uploader", lambda *args, key, **kwargs: files.get(key, []))
    monkeypatch.setattr(sysid_check, "measure", measure)

    at = AppTest.from_file(str(APP), default_timeout=120).run()
    at.session_state["mg-level-count"] = 2
    at.checkbox(key="consent-margin").check().run()
    at.button(key="mg-run").click().run()

    assert not at.exception, [e.value for e in at.exception]
    assert seen == {"base": [bytes([i]) for i in range(3)],
                    "Level 1": [b"first level"], "Level 2": [b"second level"]}
    assert list(at.tabs[3].dataframe[0].value["level"]) == ["Level 1", "Level 2"]

    at.button(key="mg-remove-level").click().run()
    assert "mg-result" not in at.session_state

    at.button(key="mg-add-level").click().run()
    at.button(key="mg-run").click().run()
    assert list(at.tabs[3].dataframe[0].value["level"]) == ["Level 1", "Level 2"]
