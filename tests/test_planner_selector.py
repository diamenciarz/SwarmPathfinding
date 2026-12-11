"""Hiding planners from the side panel's Planner selector (lab menu switches)."""

import json
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame  # noqa: E402

from swarmpathfinding.core.registry import list_planners  # noqa: E402
from swarmpathfinding.viz.live import LiveApp  # noqa: E402
from swarmpathfinding.viz.prefs import LabPrefs, prefs_path  # noqa: E402
from swarmpathfinding.viz.settings import LabSettings  # noqa: E402


def _click(app, pos):
    app.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=pos, button=1))
    app.handle(pygame.event.Event(pygame.MOUSEBUTTONUP, pos=pos, button=1))


def _app(**kw):
    app = LiveApp(LabSettings(**kw))
    app.draw()
    return app


def test_prefs_roundtrip_and_broken_file(tmp_path):
    path = tmp_path / "sub" / "lab.json"
    prefs = LabPrefs.load(path)
    assert prefs.hidden == set()
    prefs.set_shown("rrt", False)
    assert LabPrefs.load(path).hidden == {"rrt"}
    path.write_text("{not json", encoding="utf-8")
    assert LabPrefs.load(path).hidden == set()


def test_selector_options_keep_current():
    prefs = LabPrefs(hidden={"b", "c"})
    assert prefs.selector_options(["a", "b", "c"]) == ["a"]
    assert prefs.selector_options(["a", "b", "c"], current="c") == ["a", "c"]
    assert LabPrefs(hidden={"a"}).selector_options(["a"]) == ["a"]  # never empty


def test_selector_cycles_only_shown_planners():
    app = _app(n_agents=2, planner="weighted_a_star")
    app.menu.scenario.set_selector(["weighted_a_star", "gap_graph"])
    cycle = app.panel.get("planner")
    assert cycle.options == ["gap_graph", "weighted_a_star"]
    seen = []
    for _ in range(4):
        cycle.cycle(1)
        app._on_panel_change("planner", True)
        seen.append(cycle.value)
    assert set(seen) == {"gap_graph", "weighted_a_star"}
    saved = json.loads(prefs_path().read_text(encoding="utf-8"))
    assert "a_star" in saved["hidden_planners"] and "gap_graph" not in saved["hidden_planners"]


def test_hidden_current_planner_stays_until_left():
    app = _app(n_agents=2, planner="a_star")
    app.menu.scenario.set_selector(["weighted_a_star"])
    cycle = app.panel.get("planner")
    assert cycle.value == "a_star" and cycle.options == ["a_star", "weighted_a_star"]
    app.apply_config({"planner": "weighted_a_star"})
    assert cycle.options == ["weighted_a_star"] and app.sim.config.planner == "weighted_a_star"
    # picking a hidden planner in the menu still works
    app.apply_config({"planner": "a_star"})
    assert cycle.value == "a_star" and app.sim.config.planner == "a_star"


def test_menu_switch_click_toggles_and_persists():
    app = _app(n_agents=2)
    app.menu.open(0)
    app.draw()
    rect, name = app.menu.scenario._switches[0]
    _click(app, rect.center)
    assert name not in app.panel.get("planner").options or name == app.panel.get("planner").value
    assert name in LabPrefs.load().hidden
    app.draw()
    _click(app, app.menu.scenario._show_all_rect.center)
    assert LabPrefs.load().hidden == set()
    assert app.panel.get("planner").options == list_planners()


def test_saved_choice_applies_on_start():
    LabPrefs.load().show_only(["weighted_a_star", "gap_graph"], list_planners())
    app = _app(n_agents=2)
    assert app.panel.get("planner").options == ["gap_graph", "weighted_a_star"]
