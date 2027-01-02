"""tools/effort_test.py: the keep rule, and what one streamed answer is counted as."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("effort_test", ROOT / "tools/effort_test.py")
tool = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tool)


def rows(arm, factor, failures=0, tasks=20):
    zero = dict.fromkeys(("bad_calls", "failed_calls", "empty", "tool_calls"), 0)
    return [{"run": f"{t}-{arm}-{r}", "task": str(t), "arm": arm, "repeat": r, "passed": 2 * t + r >= failures, "why": "", "timeout": False,
             "wall_s": (100 + 10 * t + r) * factor * (1.05 if t % 2 else 0.95), "completion_tokens": 10, "requests": 3, **zero}
            for t in range(tasks) for r in range(2)]


@pytest.mark.parametrize(("factor", "failures", "keep"), [(0.7, 2, "yes"), (0.7, 3, "no"), (0.9, 0, "no"), (1.2, 0, "no")])
def test_a_setting_is_kept_only_when_it_is_much_faster_and_fails_no_more(factor, failures, keep):
    line = next(x for x in tool.report(rows("high", 1) + rows("low", factor, failures), "high").splitlines() if x.startswith("| low"))
    assert line.split("|")[-2].strip() == keep


def test_a_gain_inside_the_noise_is_not_kept():
    noisy = [{**r, "wall_s": r["wall_s"] * (0.3 if int(r["task"]) < 11 else 3)} for r in rows("low", 1)]
    change, upper, more = tool.compare(rows("high", 1) + noisy, "low", "high")
    assert change < -15 and upper > 0 and more == 0


def test_an_unfinished_test_gives_no_verdict():
    with pytest.raises(SystemExit, match="equally often"):
        tool.report(rows("high", 1) + rows("low", 0.5)[:-1], "high")


def test_an_answer_is_counted_with_its_broken_tool_calls():
    def line(delta, **more):
        return b"data: " + json.dumps({"choices": [{"delta": delta}], **more}).encode() + b"\n"
    call = {"index": 0, "function": {"name": "read", "arguments": '{"path": '}}
    row = tool.digest([line({"reasoning_content": "hm"}), line({"tool_calls": [call]}), line({}, usage={"completion_tokens": 7}), b"data: [DONE]\n", b'data: {"cut'])
    assert (row["tool_calls"], row["bad_calls"], row["empty"], row["completion_tokens"]) == (1, 1, False, 7)
    assert tool.digest([line({"reasoning_content": "hm"})])["empty"]
