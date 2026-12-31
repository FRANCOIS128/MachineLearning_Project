"""Rendering checks with aggregate-only fixtures, independent of the local release."""

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

pytest.importorskip("psycopg", reason="Dashboard requires the v2 dependencies")

from app import dashboard


def overview_page():
    from app.dashboard import overview

    overview(None)


def test_share_estimate_switch_and_zero_denominator(monkeypatch):
    # Pre-calculated SQL rollups. Only one observed mode in the zero-weight slice.
    rows = []
    for region, day in [(None, None), ("A & B", "Weekday")]:
        rows.extend([
            (region, day, None, None, "Car", 2, 4, 50, 90, 40),
            (region, day, None, None, "Other", 2, 4, 50, 10, -40),
            (region, day, None, "Work", "Car", 1, 1, 100, None, None),
        ])
    frame = pd.DataFrame(rows, columns=(
        "home_region day_type time_period trip_purpose travel_mode trip_count total_trips "
        "sample_share_pct weighted_share_pct delta_pp"
    ).split())
    monkeypatch.setattr(dashboard, "query", lambda *args: frame)
    page = AppTest.from_function(overview_page).run()
    assert not page.exception
    assert "A &amp; B" in page.get("html")[0].proto.body
    table = page.get("html")[1].proto.body
    assert "90.00%" in table
    assert "Walking · 0.00% · 0 sample trips" in table
    assert table.index("Car ·") < table.index("Walking ·") < table.index("Other ·")

    page.selectbox[1].select("Work").run()
    assert "No group weight" in page.get("html")[0].proto.body
    assert page.get("html")[1].proto.body.count("<td>—</td>") == len(dashboard.MODES)
    page.button_group(key="estimate").select("Sample").run()
    assert "100.00% <small>—</small>" in page.get("html")[1].proto.body
    assert not page.exception


def evaluation_page():
    from types import SimpleNamespace

    from app.dashboard import evaluation

    evaluation(SimpleNamespace(build_id="new-build"))


def test_untrained_build_shows_recovery_command(monkeypatch):
    from src.vista import ml

    monkeypatch.setattr(ml, "load_bundle", lambda build_id: None)
    page = AppTest.from_function(evaluation_page).run()
    assert not page.exception and "make train" in page.info[0].value
    assert not page.button
