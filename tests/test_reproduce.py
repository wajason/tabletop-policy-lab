"""The entry point of the repository: the check agrees with the stored results, and the other commands name existing files."""
import importlib.util
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("reproduce", ROOT / "reproduce.py")
reproduce = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reproduce)


def test_check_recomputes_the_stored_results(capsys):
    assert reproduce.check() == 0
    assert "DIFFERENT" not in capsys.readouterr().out


def test_a_changed_result_is_noticed(capsys, monkeypatch):
    rows = reproduce.numbers()
    monkeypatch.setattr(reproduce, "numbers", lambda: [(rows[0][0], rows[0][1], "249/256"), *rows[1:]])
    assert reproduce.check() == 1
    assert "DIFFERENT" in capsys.readouterr().out


def test_dry_runs_only_call_files_that_exist(capsys, monkeypatch):
    for what in ("eval", "compare", "train"):
        monkeypatch.setattr(sys, "argv", ["reproduce.py", what, "--dry-run"])
        assert reproduce.main() == 0
        text = capsys.readouterr().out
        called = [w for line in re.findall(r">>> (.*)", text) for w in line.split() if w.endswith((".sh", ".py"))]
        assert called and all((ROOT / c).exists() for c in called)
