"""The 20 fixed tasks of the effort test (TODO P1-17): 10 Exercism exercises, 7 planted bugs, 3 small features."""
GATE, GRAPH = "tools/speed_gate.py", "tools/graph_report.py"
KIT = "windows/lil-gb10/"

EXERCISES = ("book-store", "bowling", "connect", "dominoes", "forth", "poker", "pov", "sgf-parsing", "two-bucket", "zipper")
NOTES = {"book-store": " The total is a whole number of cents."}  # its text leaves the unit out and its tests want cents

# name: (file, right code, planted code, what the user reports, the test file that judges it)
BUGS = {
    "gate-interval": (GATE, "(n - 1) * session) / df / n)", "(n - 1) * session) / df)",
        ("The speed gate (tools/speed_gate.py) says INCONCLUSIVE far too often. With two A/B pairs the half width it prints is "
        "about 1.4 times what I get by hand for the mean of the two pairs, from the pooled variance with noise_df + n - 1 "
        "degrees of freedom. The point estimate is right."), "test_speed_gate.py"),
    "gate-acceptance": (GATE, 'return 1 + sum(s["accepted"] for s in samples) / sum(s["drafts"] for s in samples)',
        'return 1 + statistics.fmean(s["accepted"] / s["drafts"] for s in samples)',
        ("The acceptance score of the speed gate (tools/speed_gate.py) does not match the server's own number. Short cells pull "
        "it as much as long ones, but acceptance length must be weighted by the draft rounds each cell ran."),
        "test_speed_gate.py"),
    "graph-power": (GRAPH, "pow2 = 1 << max(prepared - 1, 0).bit_length()", "pow2 = 1 << prepared.bit_length()",
        ("The graph report (tools/graph_report.py) passed a core with max_active 16 that carries a graph of batch 32. The server "
        "refuses to load that core: no graph may have a batch above max_active rounded up to a power of two."),
        "test_graph_report.py"),
    "graph-depth": (GRAPH, 'g["draft_tokens"] <= drafts', 'g["draft_tokens"] < drafts',
        ("The graph report (tools/graph_report.py) fails our production draft limit of 7 although the core holds graphs of "
        "exactly that depth and the server starts with it."), "test_graph_report.py"),
    "watch-follower": (KIT + "memwatch.py", "if seq <= self.last_seq:", "if seq < self.last_seq:",
        ("The worker's memory watchdog died and the head did not notice for minutes. The head follows the worker's log over ssh, "
        "and each time the ssh link reconnects it reads the last line again. It must report lost telemetry in that case."),
        "test_lil_window.py"),
    "watch-rate": (KIT + "memwatch.py", "self.prev, self.hits = None, 0\n            return False",
        "self.prev, self.hits = (t, avail), 0\n            return False",
        ("The fall-rate rule of the memory watchdog fired right after the server became healthy. Memory falls fast while the "
        "model loads, and that is normal: nothing measured before the rule is armed may count."), "test_recovery.py"),
    "report-rotated": (KIT + "memwatch_report.py", 'for name in (f"memory-{rank}.jsonl.1", f"memory-{rank}.jsonl"):',
        'for name in (f"memory-{rank}.jsonl", f"memory-{rank}.jsonl.1"):',
        ("The memory report prints a huge pswpout_delta for windows whose log was rotated, and its first and last times are "
        "swapped. Windows with a single log file are fine."), "test_wave_d.py"),
}

FEATURES = {
    "report-since": ("""Add two options to windows/lil-gb10/memwatch_report.py: --since TIME and --until TIME.
Both take an ISO 8601 time; a trailing Z and an offset such as +02:00 must both work, and a time without a zone is UTC.
A record counts when since <= its "time" < until. Records without a readable "time" are left out as soon as either option is
given, and are then counted in a new field "undated" (0 when neither option is given). Lines that are not JSON objects still count
as "unreadable". The swap-out delta and every other field cover only the records that count. A window whose records are all
outside the range prints no row. A bad time on the command line must exit with status 2. Without the options the output must
not change, except that --json rows gain "undated". report(folders) must keep working with one argument, and must also take
the keyword arguments since and until (datetime objects with a zone, or None).""", '''
import importlib.util, json, sys
from datetime import datetime, timezone
from pathlib import Path
import pytest
P = Path(__file__).resolve().parents[1] / "windows/lil-gb10/memwatch_report.py"
s = importlib.util.spec_from_file_location("mr", P); mr = importlib.util.module_from_spec(s); s.loader.exec_module(mr)

def window(tmp_path):
    f = tmp_path / "w"; f.mkdir()
    rows = [{"time": f"2026-12-30T10:0{i}:00+00:00", "avail_gib": 20 - i, "pswpout": 100 * i} for i in range(6)]
    (f / "memory-0.jsonl").write_text("\\n".join(map(json.dumps, rows)) + "\\nnot json\\n" + json.dumps({"avail_gib": 1}) + "\\n")
    return f

def run(capsys, *a):
    assert mr.main([*map(str, a), "--json"]) == 0
    return json.loads(capsys.readouterr().out)

def test_no_options_is_unchanged(tmp_path, capsys):
    r = run(capsys, window(tmp_path))[0]
    assert (r["lines"], r["undated"], r["unreadable"], r["lowest_gib"], r["pswpout_delta"]) == (7, 0, 1, 1, 500)
    assert mr.report([tmp_path / "w"])[0]["lines"] == 7

@pytest.mark.parametrize("since,until,n,delta,low", [
    ("2026-12-30T10:02:00Z", "2026-12-30T10:04:00Z", 2, 100, 17),
    ("2026-12-30T12:02:00+02:00", "2026-12-30T10:04:00", 2, 100, 17),
    ("2026-12-30T10:05:00", None, 1, 0, 15), (None, "2026-12-30T10:01:00Z", 1, 0, 20)])
def test_range(tmp_path, capsys, since, until, n, delta, low):
    a = (["--since", since] if since else []) + (["--until", until] if until else [])
    r = run(capsys, window(tmp_path), *a)[0]
    assert (r["lines"], r["pswpout_delta"], r["lowest_gib"], r["undated"], r["unreadable"]) == (n, delta, low, 1, 1)

def test_keywords(tmp_path):
    f = window(tmp_path)
    assert mr.report([f], since=datetime(2026, 12, 30, 10, 4, tzinfo=timezone.utc), until=None)[0]["lines"] == 2

def test_bad_time(tmp_path):
    try: code = mr.main([str(window(tmp_path)), "--since", "yesterday"])
    except SystemExit as e: code = e.code
    assert code == 2

def test_all_outside(tmp_path, capsys):
    f = tmp_path / "v"; f.mkdir()
    (f / "memory-1.jsonl").write_text(json.dumps({"time": "2026-12-30T10:00:00+00:00", "avail_gib": 9}) + "\\n")
    assert run(capsys, f, "--since", "2027-01-01") == []
'''),
    "metric-quantile": ("""Add a function histogram_quantile(text, name, q, before=None) to windows/lil-gb10/spec_metrics.py.
text is a Prometheus text scrape and name is a histogram's base name (samples name_bucket{le="..."}). Sum the buckets of all
label sets that share the same le. When before (an earlier scrape) is given, use the change since then. Return the q-quantile the
way PromQL's histogram_quantile does for classic histograms: linear interpolation inside the bucket, a lower bound of 0 for the
first bucket when its upper bound is positive (when it is not positive, return that upper bound), and the highest finite upper
bound when the quantile falls in the +Inf bucket. Return None when the histogram is absent or holds no observations. Raise
ValueError when q is outside 0..1, when there is no +Inf bucket, when a counter went down between the scrapes, or when the cumulative
counts are not in order. le values may be written in any float form (1, 1.0, 1e0 are the same bucket), and labels may come in any order
and may hold commas, braces and escaped quotes.""", '''
import math, sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "windows/lil-gb10"))
from spec_metrics import histogram_quantile as hq

def text(counts, labels="", name="t"):
    return "\\n".join(f'{name}_bucket{{{labels}le="{k}"}} {v}' for k, v in counts.items()) + f"\\n{name}_sum 1\\n{name}_count 9\\n"

A = text({"1": 2, "2": 6, "4": 8, "+Inf": 10})
def test_inside(): assert hq(A, "t", 0.5) == pytest.approx(1.75)
def test_first(): assert hq(A, "t", 0.1) == pytest.approx(0.5)
def test_inf(): assert hq(A, "t", 0.95) == 4
def test_edges(): assert hq(A, "t", 0) == pytest.approx(0) and hq(A, "t", 1) == 4
def test_negative_first(): assert hq(text({"-1": 4, "1": 8, "+Inf": 8}), "t", 0.25) == -1
def test_absent(): assert hq(A, "u", 0.5) is None and hq("", "t", 0.5) is None
def test_empty(): assert hq(text({"1": 0, "+Inf": 0}), "t", 0.5) is None
def test_labels_and_forms():
    b = text({"1.0": 2, "2e0": 6, "4": 8, "+Inf": 10}, labels='a="x,}\\\\\\"{",') + text({"1": 0, "2": 0, "4": 0, "+Inf": 0}, labels='a="y",')
    assert hq(b, "t", 0.5) == pytest.approx(1.75)
def test_label_after_le():
    b = 't_bucket{le="1",z="q"} 2\\nt_bucket{le="1",z="r"} 2\\nt_bucket{le="+Inf",z="q"} 2\\nt_bucket{le="+Inf",z="r"} 2\\n'
    assert hq(b, "t", 0.5) == pytest.approx(0.5)
def test_before():
    b = text({"1": 2, "2": 16, "4": 18, "+Inf": 20})
    assert hq(b, "t", 0.5, before=A) == pytest.approx(1.5)
    assert hq(A, "t", 0.5, before=A) is None
@pytest.mark.parametrize("q", [-0.1, 1.1, math.nan])
def test_bad_q(q):
    with pytest.raises(ValueError): hq(A, "t", q)
def test_bad_histograms():
    with pytest.raises(ValueError): hq(text({"1": 2, "2": 6}), "t", 0.5)
    with pytest.raises(ValueError): hq(text({"1": 6, "2": 2, "+Inf": 7}), "t", 0.5)
    with pytest.raises(ValueError): hq(text({"1": 1, "2": 6, "4": 8, "+Inf": 10}), "t", 0.5, before=A)
'''),
    "log-gaps": ("""Write tools/log_gaps.py, a command that finds silent periods in a JSON-lines log.
Usage: log_gaps.py FILE... [--gap SECONDS] [--json]. Each line is an object with a "time" field, an ISO 8601 time with a zone or a
trailing Z. Files are parts of one log in any order: merge all their records by time. Lines that are not JSON, not objects, or have no
readable time are skipped and counted. A gap is a pair of neighbouring records more than SECONDS apart (default 30, may be
fractional, must be positive). Plain output: one line per gap, longest first and for equal lengths the earlier first, as
"<start> <end> <seconds>", with both times in UTC as YYYY-MM-DDTHH:MM:SSZ (cut off, not rounded) and the seconds with one
decimal, and then a last line "<n> gaps, <m> lines skipped". With --json print one object with the keys "gaps" (a list
of objects with start, end and seconds as a number, same order, same time format) and "skipped". Exit status: 0 without gaps, 1 with gaps, 2
for a bad option or a file that cannot be read. Files ending in .gz are gzip-compressed. Standard library only.""", '''
import gzip, json, subprocess, sys
from pathlib import Path
T = Path(__file__).resolve().parents[1] / "tools/log_gaps.py"
def run(*a):
    p = subprocess.run([sys.executable, str(T), *map(str, a)], capture_output=True, text=True, timeout=30)
    return p.returncode, p.stdout.strip().splitlines()
def log(path, *times, extra=""):
    data = "".join(json.dumps({"time": t}) + "\\n" for t in times) + extra
    path.write_bytes(gzip.compress(data.encode()) if path.suffix == ".gz" else data.encode()); return path
def test_none(tmp_path):
    assert run(log(tmp_path / "a", "2026-01-01T00:00:00Z", "2026-01-01T00:00:30Z")) == (0, ["0 gaps, 0 lines skipped"])
def test_order_zone_and_skips(tmp_path):
    a = log(tmp_path / "a.jsonl", "2026-01-01T00:05:00.900Z", "2026-01-01T02:10:00+02:00", extra="nope\\n[1]\\n{}\\n" + json.dumps({"time": 5}) + "\\n")
    b = log(tmp_path / "b.jsonl.gz", "2026-01-01T00:00:00Z", "2026-01-01T00:04:00Z", "2026-01-01T00:08:00.900Z")
    code, out = run(a, b)
    assert code == 1
    assert out == ["2026-01-01T00:00:00Z 2026-01-01T00:04:00Z 240.0", "2026-01-01T00:05:00Z 2026-01-01T00:08:00Z 180.0",
                   "2026-01-01T00:08:00Z 2026-01-01T00:10:00Z 119.1", "2026-01-01T00:04:00Z 2026-01-01T00:05:00Z 60.9",
                   "4 gaps, 4 lines skipped"]
def test_ties_and_fraction(tmp_path):
    a = log(tmp_path / "a", "2026-01-01T00:00:02Z", "2026-01-01T00:00:01Z", "2026-01-01T00:00:00Z")
    assert run(a, "--gap", "0.5")[1][0].startswith("2026-01-01T00:00:00Z")
    assert run(a, "--gap", "1")[0] == 0
def test_json(tmp_path):
    a = log(tmp_path / "a", "2026-01-01T00:00:00Z", "2026-01-01T00:01:00Z", extra="x\\n")
    code, out = run(a, "--json")
    assert code == 1 and json.loads("\\n".join(out)) == {"gaps": [{"start": "2026-01-01T00:00:00Z", "end": "2026-01-01T00:01:00Z", "seconds": 60.0}], "skipped": 1}
def test_errors(tmp_path):
    a = log(tmp_path / "a", "2026-01-01T00:00:00Z")
    assert run(tmp_path / "missing")[0] == 2 and run(a, "--gap", "0")[0] == 2 and run(a, "--gap", "x")[0] == 2
def test_empty(tmp_path):
    assert run(log(tmp_path / "a")) == (0, ["0 gaps, 0 lines skipped"])
'''),
}
