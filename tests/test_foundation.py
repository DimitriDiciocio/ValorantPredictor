from vpredict.cli import check_environment, main
from vpredict.config import load_settings


def test_data_dir_can_be_overridden(monkeypatch, tmp_path):
    monkeypatch.setenv("VPREDICT_DATA_DIR", str(tmp_path))
    settings = load_settings()
    assert settings.data_dir == tmp_path.resolve()
    assert settings.database_path.name == "vpredict.db"


def test_doctor_creates_data_dir(monkeypatch, tmp_path):
    target = tmp_path / "nova"
    monkeypatch.setenv("VPREDICT_DATA_DIR", str(target))
    results = {name: ok for name, ok, _ in check_environment(load_settings())}
    assert results["Pasta de dados"]
    assert target.is_dir()


def test_doctor_reports_unusable_data_dir(monkeypatch, tmp_path):
    blocker = tmp_path / "arquivo"
    blocker.write_text("x")
    monkeypatch.setenv("VPREDICT_DATA_DIR", str(blocker))
    results = {name: ok for name, ok, _ in check_environment(load_settings())}
    assert not results["Pasta de dados"]


def test_no_command_shows_help(capsys):
    assert main([]) == 0
    assert "doctor" in capsys.readouterr().out
