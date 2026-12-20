import sys

import pytest

from cpsr import generate


@pytest.mark.parametrize(("flag", "value"), [
    ("--per-size", "0"), ("--per-size", "-1"),
    ("--time-limit", "0"), ("--time-limit", "-0.5"), ("--time-limit", "nan"),
])
def test_invalid_generation_settings_preserve_output(tmp_path, monkeypatch, capsys, flag, value):
    output = tmp_path / "instances.jsonl"
    original = b'{"id":"keep-me"}\n'
    output.write_bytes(original)
    monkeypatch.setattr(sys, "argv", ["generate", flag, value, "--out", str(output)])

    with pytest.raises(SystemExit) as error:
        generate.main()

    assert error.value.code == 2
    assert f"error: {flag} " in capsys.readouterr().err
    assert output.read_bytes() == original


def test_invalid_settings_do_not_create_output_directory(tmp_path, monkeypatch):
    output = tmp_path / "new" / "instances.jsonl"
    monkeypatch.setattr(sys, "argv", ["generate", "--per-size", "0", "--out", str(output)])
    with pytest.raises(SystemExit):
        generate.main()
    assert not output.parent.exists()
