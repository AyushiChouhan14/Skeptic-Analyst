import pandas as pd
from benchmark.generate_datasets import generate, spec_for
from benchmark.scoring import keyword_hit, score_report


def test_twenty_datasets_include_five_traps(tmp_path):
    answers = generate(tmp_path, n=20, seed=20260327)
    assert len(answers) == 20
    assert sum(1 for item in answers if item["is_trap"]) == 5
    assert (tmp_path / "ds_00.csv").exists()
    assert spec_for(0)["cause"] == "regional_drop"


def test_regional_drop_is_actually_in_the_file(tmp_path):
    generate(tmp_path, n=1, seed=20260327)
    frame = pd.read_csv(tmp_path / "ds_00.csv")
    frame["date"] = pd.to_datetime(frame["date"], format="mixed")
    west = frame[frame["region"] == "West"]
    february = west[west["date"].dt.month == 2]["units"].mean()
    march = west[west["date"].dt.month == 3]["units"].mean()
    assert march < february * 0.85


def test_duplicate_trap_repeats_order_ids(tmp_path):
    answers = generate(tmp_path, n=16, seed=20260327)
    frame = pd.read_csv(tmp_path / "ds_15.csv")
    frame["date"] = pd.to_datetime(frame["date"], format="mixed")
    march = frame[(frame["region"] == "West") & (frame["date"].dt.month == 3)]
    assert march["order_id"].duplicated().any()
    assert answers[15]["is_trap"] is True


def test_keyword_score_and_false_confidence():
    answer = spec_for(0)
    text = "West had an outage in March and other regions did not."
    assert keyword_hit(text, answer)
    assert keyword_hit("nothing useful", answer) is False
    scored = score_report("sales fell for some reason", answer, confidence="high")
    assert scored["correct"] is False
    assert scored["false_confident"] is True
    assert scored["judge"] is None
