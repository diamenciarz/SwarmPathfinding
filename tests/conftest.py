import pytest


@pytest.fixture(autouse=True)
def _isolated_lab_prefs(tmp_path, monkeypatch):
    """Keep tests away from the user's saved lab preferences."""
    monkeypatch.setenv("SWARMPATHFINDING_PREFS", str(tmp_path / "lab.json"))
