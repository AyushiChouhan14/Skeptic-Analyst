from skeptic.cli import main


def test_cli_scripted_executor(sales_csv, monkeypatch, capsys):
    monkeypatch.setenv("SKEPTIC_SCRIPTED", "1")
    code = main([str(sales_csv), "Why did sales change?", "--mode", "executor"])
    captured = capsys.readouterr()
    assert code == 0
    assert "Confidence" in captured.out
    assert "findings" in captured.out


def test_cli_refuses_to_run_without_a_key(sales_csv, capsys):
    code = main([str(sales_csv), "Why did sales change?"])
    captured = capsys.readouterr()
    assert code == 2
    assert "GROQ_API_KEY" in captured.err
