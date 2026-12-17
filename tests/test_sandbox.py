from pathlib import Path

from skeptic.config import get_settings
from skeptic.sandbox import build_docker_command, run_code


def test_docker_command_locks_down_the_container(tmp_path):
    command = build_docker_command(tmp_path, get_settings())
    assert command[command.index("--network") + 1] == "none"
    assert "--read-only" in command
    assert "--pids-limit" in command
    assert "512m" in command
    assert command[-2:] == ["python", "/work/step.py"]


def test_network_import_is_blocked():
    result = run_code("import socket\nsocket.create_connection(('example.com', 80), timeout=3)\nprint('connected')\n")
    assert "connected" not in result.stdout
    assert result.error is not None
    assert "blocked import" in result.error


def test_file_read_outside_workdir_is_blocked():
    result = run_code("print(open('/etc/passwd').read())\n")
    assert "root:" not in result.stdout
    assert result.error is not None
    assert "blocked path" in result.error


def test_infinite_loop_is_killed():
    result = run_code("while True:\n    pass\n", timeout=2)
    assert result.timed_out is True
    assert result.error == "timeout"


def test_happy_path_and_artifact(tmp_path, monkeypatch):
    monkeypatch.setenv("SKEPTIC_ARTIFACT_DIR", str(tmp_path / "out"))
    result = run_code(
        "open('/work/notes.txt', 'w').write('hi')\nprint('ok')\n",
        files={"data.csv": b"date,region\n2024-01-01,North\n"},
    )
    assert result.error is None
    assert "ok" in result.stdout
    assert result.artifacts
    assert Path(result.artifacts[0]).read_text(encoding="utf-8") == "hi"


def test_pandas_can_read_the_mounted_csv():
    result = run_code(
        "import pandas as pd\ndf = pd.read_csv('/work/data.csv')\nprint(df['region'].iloc[0])\n",
        files={"data.csv": b"region\nWest\n"},
    )
    assert result.error is None, result.stderr
    assert "West" in result.stdout
