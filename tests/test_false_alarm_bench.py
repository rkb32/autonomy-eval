import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

import false_alarm_bench as fab
from autonomy_eval.metrics import FlightSummary

JITTER = [0.0, 0.3, -0.4, 0.1, -0.2, 0.2, 0.0, 0.4, -0.1]


def fs(name, armed=244.0, **extra):
    return FlightSummary(source=f"{name}.BIN", vehicle="ArduCopter", firmware=name, mav_type=2,
                         metrics={"armed_time_s": armed, "vibe_p95": 0.45} | extra,
                         events={"x": 1})


def baseline():
    return [fs(f"b{i}", armed=244.0 + JITTER[i]) for i in range(6)]


def test_counts_per_flight_and_metric():
    cands = [("ok.BIN", fs("ok")),
             ("bad1.BIN", fs("bad1", armed=300.0)),
             ("bad2.BIN", fs("bad2", armed=310.0, vibe_p95=5.0))]
    r = fab.evaluate(baseline(), cands, sim=False)
    assert r["held_out"] == 3 and r["flagged"] == 2
    assert r["findings_per_metric"]["armed_time_s"] == 2
    assert r["findings_per_metric"]["vibe_p95"] == 1
    assert [f["findings"] == [] for f in r["flights"]] == [True, False, False]


def test_flight_with_two_findings_counts_once():
    r = fab.evaluate(baseline(), [("b.BIN", fs("b", armed=310.0, vibe_p95=5.0))], sim=False)
    assert r["flagged"] == 1
    assert sum(r["findings_per_metric"].values()) == 2


def test_bound_zero_flagged_closed_form():
    assert fab.upper_bound(0, 20) == pytest.approx(1 - 0.05 ** (1 / 20))
    assert fab.upper_bound(0, 20) == pytest.approx(0.1391, abs=1e-3)
    assert fab.upper_bound(0, 1) == pytest.approx(0.95)


def test_bound_nonzero_and_edges():
    # exact one-sided bound for 1 of 20 is about 0.2161
    assert fab.upper_bound(1, 20) == pytest.approx(0.2161, abs=2e-3)
    assert fab.upper_bound(1, 20) > fab.upper_bound(0, 20)
    assert fab.upper_bound(5, 5) == 1.0
    assert fab.upper_bound(0, 0) is None
    with pytest.raises(ValueError):
        fab.upper_bound(6, 5)


def test_bad_file_is_skipped_and_listed(tmp_path, monkeypatch):
    for i in range(9):
        (tmp_path / f"run{i:02d}.BIN").write_bytes(b"x")
    def fake(path):
        if Path(path).name == "run07.BIN":
            raise ValueError("corrupt log")
        i = int(Path(path).stem[3:])
        return fs(f"r{i}", armed=244.0 + JITTER[i])
    monkeypatch.setattr(fab, "summarize", fake)
    r = fab.run(tmp_path)
    assert r["skipped"] == [{"file": "run07.BIN", "error": "ValueError: corrupt log"}]
    assert len(r["baseline"]) == 6
    assert r["modes"]["sim=False"]["held_out"] == 2     # run06, run08
    assert "SKIPPED run07.BIN: ValueError: corrupt log" in fab.summary_text(r)
    assert "1 file(s) could not be read and are not counted in held-out" in fab.summary_text(r)


def test_lowercase_extension_is_included_and_names_sort_numerically(tmp_path, monkeypatch):
    names = ["run1.bin", "run10.BIN", "run2.BIN", "run3.BIN", "run4.BIN", "run5.BIN", "run6.BIN", "run7.BIN"]
    for n in names:
        (tmp_path / n).write_bytes(b"x")
    seen = []
    def fake(path):
        seen.append(Path(path).name)
        return fs("r", armed=244.0 + JITTER[len(seen) % len(JITTER)])
    monkeypatch.setattr(fab, "summarize", fake)
    fab.run(tmp_path)
    # Baseline is the first six in numeric order: run1, run2, run3, run4, run5, run6. Then run7, run10 are held out.
    assert seen == ["run1.bin", "run2.BIN", "run3.BIN", "run4.BIN", "run5.BIN", "run6.BIN", "run7.BIN", "run10.BIN"]


def test_mixed_vehicle_baseline_is_recorded_not_raised():
    # compare() raises Incomparable when the baseline mixes vehicle types. The bench must record it and keep going.
    mixed = [fs("b0")] + [fs(f"b{i}", armed=244.0 + JITTER[i]) for i in range(1, 6)]
    mixed[0] = FlightSummary(source="b0.BIN", vehicle="ArduRover", mav_type=10, firmware="b0",
                             metrics={"armed_time_s": 244.0}, events={"x": 1})
    r = fab.evaluate(mixed, [("c.BIN", fs("c"))], sim=False)
    assert r["held_out"] == 0 and r["flagged"] == 0
    assert r["incomparable"] and r["incomparable"][0]["file"] == "c.BIN"
    assert "mixes vehicles" in r["incomparable"][0]["error"]


def test_main_writes_json_when_baseline_mixes_vehicles(tmp_path, monkeypatch, capsys):
    for i in range(8):
        (tmp_path / f"run{i:02d}.BIN").write_bytes(b"x")
    def fake(p):
        i = int(Path(p).stem[3:])
        veh = "ArduRover" if i == 0 else "ArduCopter"
        return FlightSummary(source=f"run{i:02d}.BIN", vehicle=veh, mav_type=2, firmware=f"r{i}",
                             metrics={"armed_time_s": 244.0 + JITTER[i]}, events={"x": 1})
    monkeypatch.setattr(fab, "summarize", fake)
    out = tmp_path / "o.json"
    assert fab.main([str(tmp_path), "--out", str(out)]) == 0
    assert out.exists()
    assert "INCOMPARABLE" in capsys.readouterr().out


def test_main_writes_json(tmp_path, monkeypatch, capsys):
    for i in range(8):
        (tmp_path / f"run{i:02d}.BIN").write_bytes(b"x")
    monkeypatch.setattr(fab, "summarize", lambda p: fs("r", armed=244.0 + JITTER[int(Path(p).stem[3:])]))
    out = tmp_path / "o.json"
    assert fab.main([str(tmp_path), "--out", str(out)]) == 0
    assert out.exists() and "held-out=2" in capsys.readouterr().out


def test_improvement_is_not_a_false_alarm():
    # armed_time_s going down is "better" for this metric: the CI gate would not fail it, so the bench must not count it
    r = fab.evaluate(baseline(), [("good.BIN", fs("good", armed=200.0))], sim=False)
    assert r["flagged"] == 0 and r["held_out"] == 1
    assert r["flights"][0]["findings"] == [] and r["flights"][0]["failed"] is False


def test_new_alarming_message_is_a_false_alarm():
    cand = fs("alarm")
    cand.events = {"x": 1, "Crash: Disarming": 1}      # a message kind seen in flight, as summarize() records it
    cand.severity = {"Crash: Disarming": 2}
    r = fab.evaluate(baseline(), [("alarm.BIN", cand)], sim=False)
    assert r["flagged"] == 1
    assert r["flights"][0]["alarm_texts"] == ["Crash: Disarming"]


def test_unreadable_baseline_file_stops_the_run(tmp_path, monkeypatch):
    for i in range(9):
        (tmp_path / f"run{i:02d}.BIN").write_bytes(b"x")
    def fake(path):
        if Path(path).name == "run02.BIN":
            raise ValueError("corrupt log")
        i = int(Path(path).stem[3:])
        return fs(f"r{i}", armed=244.0 + JITTER[i])
    monkeypatch.setattr(fab, "summarize", fake)
    r = fab.run(tmp_path)
    assert "run02.BIN" in r["error"] and r["modes"] == {}
    assert r["skipped"] == [{"file": "run02.BIN", "error": "ValueError: corrupt log"}]


def test_percentile_is_nearest_rank():
    assert fab.percentile([0.1, 0.2, 0.3, 0.4, 0.5], 0.9) == 0.5
    assert fab.percentile([0.1, 0.2, 0.3, 0.4, 0.5], 0.5) == 0.3
    assert fab.percentile([0.7], 0.9) == 0.7


def test_random_baselines_are_seeded_and_bounded():
    readable = [(f"run{i}.BIN", fs(f"r{i}", armed=244.0 + JITTER[i % len(JITTER)] + (60.0 if i == 9 else 0.0)))
                for i in range(10)]
    a = fab.random_baseline_rates(readable, trials=5, seed=7, sim=False)
    b = fab.random_baseline_rates(readable, trials=5, seed=7, sim=False)
    assert a == b and len(a) == 5
    assert all(0.0 <= r <= 1.0 for r in a)


def test_summary_shows_incomparable_count(tmp_path, monkeypatch):
    mixed = [fs("b0")] + [fs(f"b{i}", armed=244.0 + JITTER[i]) for i in range(1, 6)]
    mixed[0] = FlightSummary(source="b0.BIN", vehicle="ArduRover", mav_type=10, firmware="b0",
                             metrics={"armed_time_s": 244.0}, events={"x": 1})
    r = fab.evaluate(mixed, [("c.BIN", fs("c"))], sim=False)
    result = {"directory": "d", "baseline": [], "skipped": [], "modes": {"sim=False": r}}
    assert "incomparable=1" in fab.summary_text(result)


def test_bound_large_batches_no_overflow():
    ub_1100 = fab.upper_bound(550, 1100)
    assert ub_1100 is not None and 0.52 < ub_1100 < 0.53
    ub_2000 = fab.upper_bound(1000, 2000)
    assert ub_2000 is not None and 0.515 < ub_2000 < 0.525
    assert ub_2000 < ub_1100


def test_bound_extreme_alpha_endpoint():
    assert fab.upper_bound(1, 2, alpha=1e-20) == 1.0


def test_run_and_main_record_random_baseline_seed(tmp_path, monkeypatch, capsys):
    import json

    for i in range(8):
        (tmp_path / f"run{i:02d}.BIN").write_bytes(b"x")
    monkeypatch.setattr(fab, "summarize", lambda p: fs("r", armed=244.0 + JITTER[int(Path(p).stem[3:])]))

    out_no_rb = tmp_path / "bench_no_rb.json"
    assert fab.main([str(tmp_path), "--random-baselines", "0", "--seed", "42", "--out", str(out_no_rb)]) == 0
    assert "seed" not in json.loads(out_no_rb.read_text())
    capsys.readouterr()

    out = tmp_path / "bench.json"
    assert fab.main([str(tmp_path), "--random-baselines", "2", "--seed", "42", "--out", str(out)]) == 0
    saved = json.loads(out.read_text())
    assert saved["seed"] == 42
    stdout = capsys.readouterr().out
    assert any("random baselines:" in line and "seed=42" in line for line in stdout.splitlines())
