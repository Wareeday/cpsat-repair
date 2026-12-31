import json
import sys

import pytest

from cpsr import run


@pytest.fixture
def invoke(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(run.Experiment, "run", lambda self, instances: calls.append(self.backend.id))

    def main(*options):
        monkeypatch.setattr(sys, "argv", ["cpsr.run", "--backend", "mock", "--out", str(tmp_path),
                                         "--families", "tsp", "--max-size", "1", *options])
        run.main()
        return len(calls)

    return main


@pytest.mark.parametrize("families", ["tsp,tps", "tps", "tsp,", ""])
def test_refuse_invalid_family_before_saving_config(invoke, tmp_path, capsys, families):
    with pytest.raises(SystemExit) as exc:
        invoke("--families", families)
    assert exc.value.code == 2
    message = capsys.readouterr().err
    assert "--families" in message
    assert ("tps" if "tps" in families else "empty") in message
    assert "tsp" in message and "knapsack_conflicts" in message
    assert not (tmp_path / "config.json").exists()


@pytest.mark.parametrize("value", ['{"tag":', "[]", "null", '"text"', ""])
def test_refuse_invalid_extra_body_before_saving_config(invoke, tmp_path, capsys, value):
    with pytest.raises(SystemExit) as exc:
        invoke("--extra-body", value)
    assert exc.value.code == 2
    message = capsys.readouterr().err
    assert "--extra-body" in message and "JSON object" in message
    assert "Traceback" not in message
    assert not (tmp_path / "config.json").exists()


def test_extra_body_keeps_nested_fields(invoke, tmp_path):
    assert invoke("--extra-body", '{"options":{"stream":false}}') == 1
    assert json.loads((tmp_path / "config.json").read_text())["extra_body"] == {"options": {"stream": False}}


def test_family_whitespace_and_duplicates_keep_the_same_selection(invoke, tmp_path):
    assert invoke("--families", "tsp,knapsack_conflicts") == 1
    assert invoke("--families", " tsp , knapsack_conflicts, tsp ") == 2


def test_refuse_changed_settings_before_reusing_results(invoke, tmp_path):
    assert invoke() == 1
    config = tmp_path / "config.json"
    original = config.read_bytes()
    runs = tmp_path / "runs.jsonl"
    row = '{"id":"tsp-1-0","sample":0,"condition":"python","status":"ok"}\n'
    runs.write_text(row)

    with pytest.raises(SystemExit) as exc:
        invoke("--temperature", "0.1", "--timeout", "8", "--repair-rounds", "1",
               "--mock-mode", "bad", "--extra-body", '{"tag":"private-value"}')
    message = str(exc.value)
    for field in ("temperature", "timeout", "repair_rounds", "backend", "extra_body", "--out"):
        assert field in message
    assert "private-value" not in message
    assert config.read_bytes() == original
    assert runs.read_text() == row
    assert invoke() == 2


@pytest.mark.parametrize(("options", "field"), [
    (["--families", "knapsack_conflicts"], "instance_ids"),
    (["--no-seed"], "no_seed"),
])
def test_refuse_changed_inputs_with_same_count(invoke, options, field):
    invoke()
    with pytest.raises(SystemExit, match=field):
        invoke(*options)


def test_legacy_config_keeps_original_provenance(invoke, tmp_path):
    invoke()
    path = tmp_path / "config.json"
    saved = json.loads(path.read_text())
    saved.pop("no_seed", None)
    saved.pop("instance_ids", None)
    saved["python"] = "previous version"
    path.write_text(json.dumps(saved))
    assert invoke() == 2
    assert json.loads(path.read_text()) == saved


@pytest.mark.parametrize("filename", ["config.json", "runs.jsonl", "llm_cache.jsonl"])
def test_refuse_unverifiable_results(invoke, tmp_path, filename):
    path = tmp_path / filename
    path.write_text("{")
    with pytest.raises(SystemExit, match="config.json"):
        invoke()
    assert path.read_text() == "{"
    assert not (tmp_path / "programs").exists()
