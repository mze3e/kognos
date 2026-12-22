import pytest
from kognos.cli import main


def test_doctor_and_index(setup, tmp_path, capsys):
    vault, _, _ = setup
    assert main(['doctor', '--vault', str(vault)]) == 0
    assert main(['index', '--vault', str(vault), '--db', str(tmp_path / 'index.db')]) == 0
    assert 'Indexed notes: 3' in capsys.readouterr().out


def test_info_and_version(capsys):
    assert main(['info']) == 0
    assert '0.1.0' in capsys.readouterr().out
    with pytest.raises(SystemExit) as exc:
        main(['--version'])
    assert exc.value.code == 0
    assert '0.1.0' in capsys.readouterr().out
