"""Lab preferences that survive restarts (currently: planners hidden from the
side panel's Planner selector).

Stored as JSON in the user's config folder:
  Windows  %APPDATA%\\SwarmPathfinding\\lab.json
  others   $XDG_CONFIG_HOME/swarmpathfinding/lab.json (~/.config/...)
SWARMPATHFINDING_PREFS overrides the path (tests use it). A missing or broken
file just means defaults; a failed save is ignored, the choice then lasts
until the lab closes.
"""

from __future__ import annotations

import json
import os
from pathlib import Path


def prefs_path() -> Path:
    override = os.environ.get("SWARMPATHFINDING_PREFS")
    if override:
        return Path(override)
    if os.name == "nt" and os.environ.get("APPDATA"):
        return Path(os.environ["APPDATA"]) / "SwarmPathfinding" / "lab.json"
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "swarmpathfinding" / "lab.json"


class LabPrefs:
    """Which planners the Planner selector skips. Hidden (not shown) is what is
    stored, so planners added later appear in the selector by default."""

    def __init__(self, path: Path | None = None, hidden: set[str] | None = None) -> None:
        self.path = path
        self.hidden: set[str] = set(hidden or ())

    @classmethod
    def load(cls, path: Path | None = None) -> LabPrefs:
        path = path or prefs_path()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            hidden = {str(p) for p in data.get("hidden_planners", [])}
        except (OSError, ValueError, AttributeError, TypeError):
            hidden = set()
        return cls(path, hidden)

    def save(self) -> None:
        if self.path is None:
            return
        try:
            data = {}
            if self.path.exists():
                try:
                    data = json.loads(self.path.read_text(encoding="utf-8"))
                    if not isinstance(data, dict):
                        data = {}
                except ValueError:
                    data = {}
            data["hidden_planners"] = sorted(self.hidden)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except OSError:
            pass

    # ------------------------------------------------------------ selector

    def shown(self, name: str) -> bool:
        return name not in self.hidden

    def set_shown(self, name: str, shown: bool) -> None:
        if shown:
            self.hidden.discard(name)
        else:
            self.hidden.add(name)
        self.save()

    def toggle(self, name: str) -> None:
        self.set_shown(name, not self.shown(name))

    def show_only(self, names: list[str], all_names: list[str]) -> None:
        keep = set(names)
        self.hidden = {n for n in all_names if n not in keep}
        self.save()

    def selector_options(self, all_names: list[str], current: str | None = None) -> list[str]:
        """Planners the selector cycles through, in registry order. The current
        planner always stays in, so the selector can show what is running."""
        opts = [n for n in all_names if self.shown(n) or n == current]
        return opts or list(all_names)
