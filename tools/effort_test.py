"""Does a lower reasoning effort make our coding agent faster without failing more tasks? (TODO P1-17)

  uv run --with pytest tools/effort_test.py run --out DIR --kit-commit SHA --exercises DIR [--arms high low 30] [--repeats 2]
  uv run tools/effort_test.py report DIR/runs.jsonl

It runs the 20 tasks of effort_tasks.py with the DeepSeek Harness command line, each in a fresh folder with a fresh harness home,
and judges the result with tests the agent never sees. A local pass-through stands between the agent and the server: it writes the
arm's effort into every request (the harness can only send words, the server takes 30 only as a number) and records what each request cost.
The order of all runs is shuffled once from a fixed seed and --parallel runs are always open, so every arm meets the same load.
"""
from __future__ import annotations

import argparse
import http.client
import json
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from effort_tasks import BUGS, EXERCISES, FEATURES, NOTES

HARNESS = "/Applications/DeepSeek Harness.app/Contents/Resources/runtime/cli/bin/dsh"
RULES = ("\n\nWork only inside the current folder. Do not use the web. Python is `python3` and pytest is installed. Nobody can answer "
         "questions, so decide yourself. Your work is judged by tests you do not have; write your own checks if you need them.")
PATCH = """
- id: llm-pi-ai
  config:
    providers:
      effort-test:
        api: openai-completions
        baseURL: http://127.0.0.1:{port}/{run}/v1
        headers: {{Authorization: Bearer local}}
        reasoning: high
        models:
          - id: {model}
            contextWindow: 983040
            maxTokens: 65536
            input: [text]
            compat: {{thinkingFormat: openai, supportsReasoningEffort: true}}
            reasoningEfforts: {{off: none, low: low, high: high, max: max}}
- id: agent-default-model
  name: "@deepseek-ai/dsh-agent-default-model"
  config: {{provider: effort-test, model: {model}}}
- id: session-title-llm
  disabled: true
- id: session-log-deepseek
  disabled: true
- id: tool-web
  disabled: true
"""


class PassThrough(BaseHTTPRequestHandler):
    """/<run>/v1/... -> the server's /v1/..., with the run's effort; one record per chat request."""

    upstream, efforts, records, lock = "", {}, {}, threading.Lock()
    timeout = 60  # for reading a request; an agent that was killed must not keep a thread

    def log_message(self, *args):
        pass

    def do_GET(self):
        self.forward(None)

    def do_POST(self):
        self.forward(self.rfile.read(int(self.headers["Content-Length"])))

    def forward(self, data):
        run, _, path = self.path.lstrip("/").partition("/")
        row, chat = {"start": time.time()}, data is not None and path.endswith("chat/completions")
        if chat:
            body = json.loads(data)
            row["asked"] = body.get("reasoning_effort")
            body["reasoning_effort"] = self.efforts[run]
            if body.get("stream"):
                body["stream_options"] = {"include_usage": True}
            data = json.dumps(body).encode()
        request = urllib.request.Request(f"{self.upstream}/{path}", data, {"Content-Type": "application/json"})
        began, seen = time.monotonic(), []
        try:
            with urllib.request.urlopen(request, timeout=1800) as response:
                self.send_response(response.status)
                self.send_header("Content-Type", response.headers.get("Content-Type", "application/json"))
                self.end_headers()
                for line in response:
                    if chat and "first_s" not in row and line.startswith(b"data: {"):
                        row["first_s"] = time.monotonic() - began
                    seen.append(line)
                    self.wfile.write(line)
                    self.wfile.flush()
        except urllib.error.HTTPError as error:
            text = error.read()
            row["error"] = f"{error.code} {text[:300].decode(errors='replace')}"
            try:
                self.send_response(error.code)
                self.end_headers()
                self.wfile.write(text)
            except OSError:
                pass
        except (OSError, http.client.HTTPException) as error:  # the agent or the server hung up
            row["error"] = type(error).__name__
        if chat:
            row["wall_s"] = time.monotonic() - began
            row.update(digest(seen))
            with self.lock:
                self.records.setdefault(run, []).append(row)


def digest(lines: list[bytes]) -> dict:
    """What one streamed answer held: tokens, the tool calls and whether their arguments are JSON, or nothing at all."""
    calls, text, reasoning, usage, finish = {}, 0, 0, {}, None
    for line in lines:
        if not line.startswith(b"data: {"):
            continue
        try:
            event = json.loads(line[6:])
        except ValueError:  # cut off in the middle
            continue
        usage = event.get("usage") or usage
        for choice in event.get("choices", []):
            delta = choice.get("delta") or {}
            text += len(delta.get("content") or "")
            reasoning += len(delta.get("reasoning_content") or delta.get("reasoning") or "")
            finish = choice.get("finish_reason") or finish
            for call in delta.get("tool_calls") or []:
                slot = calls.setdefault(call["index"], {"name": "", "arguments": ""})
                function = call.get("function") or {}
                slot["name"] += function.get("name") or ""
                slot["arguments"] += function.get("arguments") or ""
    bad = 0
    for call in calls.values():
        try:
            bad += not call["name"] or not isinstance(json.loads(call["arguments"] or "null"), dict)
        except ValueError:
            bad += 1
    details = usage.get("completion_tokens_details") or {}
    return {"prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "reasoning_tokens": details.get("reasoning_tokens"), "reasoning_chars": reasoning, "text_chars": text,
            "tool_calls": len(calls), "bad_calls": bad, "empty": not calls and not text, "finish": finish}


def task_names() -> list[str]:
    return [*EXERCISES, *BUGS, *FEATURES]


def prepare(task: str, where: Path, kit: Path, commit: str, exercises: Path) -> str:
    """Fill the task's folder without its tests and return the prompt."""
    where.mkdir(parents=True)
    if task in EXERCISES:
        source = exercises / task
        names = json.loads((source / ".meta/config.json").read_text())["files"]["solution"]
        for name in names:
            shutil.copy(source / name, where / name)
        docs = [source / ".docs" / n for n in ("introduction.md", "instructions.md", "instructions.append.md")]
        prompt = "\n\n".join(d.read_text() for d in docs if d.exists())
        prompt = f"Implement this exercise in {', '.join(names)}. Keep the names in the stub.{NOTES.get(task, '')}\n\n{prompt}"
    else:
        archive = subprocess.run(["git", "-C", str(kit), "archive", commit], check=True, capture_output=True).stdout
        subprocess.run(["tar", "x", "-C", str(where)], input=archive, check=True)
        shutil.rmtree(where / "tests")
        for name in ("effort_test.py", "effort_tasks.py"):  # a later kit commit holds the answers
            (where / "tools" / name).unlink(missing_ok=True)
        if task in BUGS:
            file, right, wrong, report, _ = BUGS[task]
            source = (where / file).read_text()
            if source.count(right) != 1:
                raise SystemExit(f"{task}: the kit commit does not hold the planted line once")
            (where / file).write_text(source.replace(right, wrong))
            prompt = f"A bug report for this repository:\n\n{report}\n\nFind the cause and fix it with the smallest change."
        else:
            prompt = FEATURES[task][0]
    git = ["git", "-C", str(where), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "start"]):
        subprocess.run([*git, *args], check=True)
    return prompt + RULES


def judge(task: str, where: Path, kit: Path, commit: str, exercises: Path) -> tuple[bool, str]:
    """Run the hidden tests on a copy of the result, without the internet and with no writes outside that copy. Links and pytest
    settings in the agent's folder are left out, so they cannot decide the verdict."""
    copy = where.with_name("judge").resolve()

    def left_out(folder, names):
        made = {"conftest.py", "pytest.ini", ".pytest.ini", "tox.ini", "setup.cfg", "pyproject.toml"}
        return {n for n in names if n in {".git", "tests", ".tmp"} | made or (Path(folder) / n).is_symlink()}
    shutil.copytree(where, copy, ignore=left_out)
    if task in EXERCISES:
        tests = [p.name for p in (exercises / task).glob("*_test.py")]
        for name in tests:
            shutil.copy(exercises / task / name, copy / name)
    elif task in BUGS:
        archive = subprocess.run(["git", "-C", str(kit), "archive", commit, "tests", "pyproject.toml"], check=True, capture_output=True).stdout
        subprocess.run(["tar", "x", "-C", str(copy)], input=archive, check=True)
        tests = [f"tests/{BUGS[task][4]}"]
    else:
        (copy / "tests").mkdir()
        (copy / "tests/test_hidden.py").write_text(FEATURES[task][1])
        tests = ["tests/test_hidden.py"]
    # On macOS mktemp and diff ignore TMPDIR: they write to the user's temp folder (65537 is its number in confstr) and to /tmp
    mktemp = re.escape(str(Path(os.confstr(65537)).resolve() / "tmp."))
    profile = (f'(version 1)(allow default)(deny network-outbound (remote ip "*:*"))(allow network-outbound (remote ip "localhost:*"))'
               f'(deny file-write*)(allow file-write* (subpath "{copy}") (subpath "/dev") (regex #"^{mktemp}" #"^/private/tmp/diff[.]"))')
    (copy / ".tmp").mkdir()
    env = {"PATH": os.environ["PATH"], "HOME": str(copy), "TMPDIR": str(copy / ".tmp"), "LANG": "en_US.UTF-8", "PYTHONDONTWRITEBYTECODE": "1"}
    process = subprocess.Popen(["sandbox-exec", "-p", profile, sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *tests],
                               cwd=copy, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    try:
        output, _ = process.communicate(timeout=300)
    except subprocess.TimeoutExpired:
        return False, "the hidden tests ran into their time limit"
    finally:
        kill_group(process)
        process.wait()
    return process.returncode == 0, (output.strip().splitlines() or ["no output"])[-1]


def check_judge(task: str, base: Path, kit: Path, commit: str, exercises: Path) -> str:
    """A judge that fails right code or passes wrong code measures nothing. Return what is wrong with it for this task."""
    verdicts = []
    for right in (False, True):
        where = base / task / ("right" if right else "wrong") / "work"
        prepare(task, where, kit, commit, exercises)
        if right and task in BUGS:
            file, good, planted, *_ = BUGS[task]
            (where / file).write_text((where / file).read_text().replace(planted, good))
        elif right:
            solution = json.loads((exercises / task / ".meta/config.json").read_text())["files"]["solution"][0]
            shutil.copy(exercises / task / ".meta/example.py", where / solution)
        verdicts.append(judge(task, where, kit, commit, exercises))
    return "" if [v[0] for v in verdicts] == [False, True] and " failed" in verdicts[0][1] else f"{task}: start {verdicts[0]}, right code {verdicts[1]}"


def kill_group(process: subprocess.Popen) -> None:
    """The process and whatever it left running."""
    try:
        os.killpg(process.pid, 9)
    except (ProcessLookupError, PermissionError):  # all gone
        pass


def one(args, port: int, number: int, task: str, arm: str, repeat: int) -> dict:
    run = f"{number:03d}-{task}-{arm}-{repeat}"
    base = args.out / "runs" / run
    where, home = base / "work", base / "home"
    prompt = prepare(task, where, args.kit, args.kit_commit, args.exercises)
    home.mkdir()
    (base / "patch.yml").write_text(PATCH.format(port=port, run=run, model=args.model))
    PassThrough.efforts[run] = int(arm) if arm.isdigit() else arm
    env = {"PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}", "HOME": str(home), "DSH_HOME": str(home / ".dsh"),
           "LANG": "en_US.UTF-8", "TERM": "dumb"}
    began, timeout = time.monotonic(), False
    with (base / "events.jsonl").open("w") as out, (base / "stderr.log").open("w") as err:
        process = subprocess.Popen([args.harness, "--profile", "headless", "--patch", str(base / "patch.yml"), "--json",
                                    "--permission-mode", "workspace-write", "--approval-policy", "never", prompt],
                                   cwd=where, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=err, start_new_session=True)
        try:
            process.wait(timeout=args.limit_s)
        except subprocess.TimeoutExpired:
            timeout = True
        kill_group(process)
        code = process.wait()
    wall = time.monotonic() - began
    passed, why = judge(task, where, args.kit, args.kit_commit, args.exercises)
    with PassThrough.lock:
        requests = list(PassThrough.records.get(run, ()))
    (base / "requests.json").write_text(json.dumps(requests, indent=1))

    failed_calls = 0
    for line in (base / "events.jsonl").read_text(errors="replace").splitlines():
        try:
            event = json.loads(line)
        except ValueError:  # not an event, or cut off when the time ran out
            continue
        failed_calls += isinstance(event, dict) and event.get("type") == "tool_result" and event.get("status") != "completed"

    def total(key):
        return sum(r.get(key) or 0 for r in requests)
    return {"run": run, "task": task, "arm": arm, "repeat": repeat, "passed": passed and not timeout, "why": why, "timeout": timeout,
            "exit": code, "wall_s": max(round(wall, 1), 0.1), "requests": len(requests), "model_s": round(total("wall_s"), 1),
            **{k: total(k) for k in ("prompt_tokens", "cached_tokens", "completion_tokens", "reasoning_tokens", "tool_calls", "bad_calls", "empty")},
            "failed_calls": failed_calls, "errors": [r["error"] for r in requests if "error" in r]}


def compare(rows: list[dict], arm: str, control: str) -> tuple[float, float, int]:
    """Wall time against the control: the median over tasks (each task: geometric mean over its repeats), its one-sided 95% upper
    bound from resampling the tasks, and how many more runs failed."""
    def task_means(name):
        logs = {}
        for r in rows:
            if r["arm"] == name:
                logs.setdefault(r["task"], []).append(math.log(r["wall_s"]))
        return {task: (len(values), statistics.fmean(values)) for task, values in sorted(logs.items())}
    mine, base = task_means(arm), task_means(control)
    if not mine or {t: n for t, (n, _) in mine.items()} != {t: n for t, (n, _) in base.items()}:
        raise SystemExit(f"{arm} and {control} did not run the same tasks equally often: no comparison")
    ratios, rng = [mine[t][1] - base[t][1] for t in mine], random.Random(1)
    draws = sorted(statistics.median(rng.choices(ratios, k=len(ratios))) for _ in range(10000))
    failed = {name: sum(r["arm"] == name and not r["passed"] for r in rows) for name in (arm, control)}
    percent = (lambda x: 100 * (math.exp(x) - 1))
    return percent(statistics.median(ratios)), percent(draws[9500]), failed[arm] - failed[control]


def report(rows: list[dict], control: str) -> str:
    """The rule (written down before the first run): keep a setting when its wall time is at least 15% lower than the control's, the
    upper bound is below zero, and it fails at most 1 more run in 20."""
    lines = ["| Effort | Runs | Passed | Time limit | Median wall | Against " + control + " | Upper bound | Output tokens | Requests | Bad calls "
             "| Failed calls | Empty answers | Keep? |", "|" + "---|" * 13]
    for arm in sorted({r["arm"] for r in rows}, key=lambda a: (a != control, a)):
        mine = [r for r in rows if r["arm"] == arm]
        mid = {key: statistics.median(r[key] for r in mine) for key in ("wall_s", "completion_tokens", "requests")}
        add = {key: sum(r[key] for r in mine) for key in ("passed", "timeout", "bad_calls", "failed_calls", "empty", "tool_calls")}
        change, upper, more = compare(rows, arm, control)
        keep = "-" if arm == control else "yes" if change <= -15 and upper < 0 and more <= len(mine) / 20 else "no"
        lines.append(f"| {arm} | {len(mine)} | {add['passed']} | {add['timeout']} | {mid['wall_s']:.0f} s | {change:+.0f}% | {upper:+.0f}% "
                     f"| {mid['completion_tokens']:.0f} | {mid['requests']:.0f} | {add['bad_calls']} of {add['tool_calls']} | {add['failed_calls']} "
                     f"| {add['empty']} | {keep} |")
    failed = [f"- {r['run']}: {'time limit' if r['timeout'] else r['why']}" for r in rows if not r["passed"]]
    return "\n".join(lines + (["", "Failed runs:", *failed] if failed else []))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--kit", type=Path, default=Path(__file__).resolve().parents[1])
    r.add_argument("--kit-commit", required=True)
    r.add_argument("--exercises", type=Path, required=True, help="python/exercises/practice of Aider-AI/polyglot-benchmark")
    r.add_argument("--base", default="http://127.0.0.1:18899")
    r.add_argument("--model", default="deepseek-v4.1-lil-2.65")
    r.add_argument("--harness", default=HARNESS)
    r.add_argument("--arms", nargs="+", default=["high", "low", "30"], help="the first one is the control")
    r.add_argument("--tasks", nargs="+", default=task_names(), choices=task_names())
    r.add_argument("--repeats", type=int, default=2)
    r.add_argument("--parallel", type=int, default=4)
    r.add_argument("--limit-s", type=float, default=1200)
    r.add_argument("--seed", type=int, default=20270102)
    p = sub.add_parser("report")
    p.add_argument("rows", type=Path)
    p.add_argument("--control", default="high")
    args = parser.parse_args()
    if args.command == "report":
        print(report([json.loads(line) for line in args.rows.read_text().splitlines()], args.control))
        return 0
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "runs.jsonl").exists():
        raise SystemExit(f"{args.out} already holds a test")
    # the features have no model answer to check with; the temporary folder is gone before an agent could read the answers in it
    with tempfile.TemporaryDirectory() as base, ThreadPoolExecutor(args.parallel) as pool:
        wrong = list(filter(None, pool.map(lambda t: check_judge(t, Path(base).resolve(), args.kit, args.kit_commit, args.exercises),
                                           [t for t in args.tasks if t not in FEATURES])))
    if wrong:
        raise SystemExit("the judge is wrong, nothing was run:\n" + "\n".join(wrong))
    PassThrough.upstream = args.base
    proxy = ThreadingHTTPServer(("127.0.0.1", 0), PassThrough)
    proxy.daemon_threads = True  # a request that never ends must not hold the exit
    threading.Thread(target=proxy.serve_forever, daemon=True).start()
    plan = [(task, arm, rep) for task in args.tasks for arm in args.arms for rep in range(args.repeats)]
    random.Random(args.seed).shuffle(plan)
    rows, lock = [], threading.Lock()
    with (args.out / "runs.jsonl").open("x") as output, ThreadPoolExecutor(args.parallel) as pool:
        def work(item):
            row = one(args, proxy.server_port, *item)
            with lock:
                rows.append(row)
                output.write(json.dumps(row) + "\n")
                output.flush()
                print(len(rows), "of", len(plan), json.dumps({k: row[k] for k in ("run", "passed", "wall_s", "requests", "completion_tokens", "errors")}), flush=True)
        list(pool.map(work, [(n, *item) for n, item in enumerate(plan)]))
    print(report(rows, args.arms[0]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
