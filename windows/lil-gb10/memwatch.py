"""Per-node memory watchdog for one candidate rank. Stdlib only; one instance per node.

Samples this node's MemAvailable every second and writes one JSON line per sample. On a breach
it SIGKILLs its own node's rank unit at once (no lock, no ssh), records the breach and exits; the
rank unit is bound to this watchdog, so the rank also stops if the watchdog dies for any reason.

Breach: one sample under --kill-gib, --samples consecutive samples under --abort-gib, swap growth
over 4 GiB, or any watchdog error. With --worker (head only) it also follows the worker
watchdog's log over ssh: a worker breach, or no new worker sample for --lost-s seconds, is a
breach here too, and the head queues `window.sh abort` in its own transient unit.
"""
import argparse
import json
import subprocess
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

GIB = 1 << 30
FIELDS = ("MemTotal", "MemFree", "MemAvailable", "SwapTotal", "SwapFree")


def parse(text):
    values = {}
    for line in text.splitlines():
        name, _, rest = line.partition(":")
        if name in FIELDS:
            number, unit = rest.split()
            if unit != "kB":
                raise ValueError(f"unexpected unit for {name}")
            values[name] = int(number) * 1024
    missing = [name for name in FIELDS if name not in values]
    if missing:
        raise ValueError("missing " + ",".join(missing))
    return values


class Gate:
    """Local breach logic for one node; pure, so it can be tested."""

    def __init__(self, kill_gib, abort_gib, samples, swap_growth_gib=4):
        self.kill = kill_gib * GIB
        self.abort = abort_gib * GIB
        self.samples = samples
        self.swap_growth = swap_growth_gib * GIB
        self.low = 0
        self.swap_base = None
        self.lowest = None

    def observe(self, values):
        avail = values["MemAvailable"]
        self.lowest = avail if self.lowest is None else min(self.lowest, avail)
        if avail < self.kill:
            return "memavailable-below-kill"
        self.low = self.low + 1 if avail < self.abort else 0
        if self.low >= self.samples:
            return "memavailable-low"
        used_swap = values["SwapTotal"] - values["SwapFree"]
        if self.swap_base is None:
            self.swap_base = used_swap
        if used_swap - self.swap_base > self.swap_growth:
            return "swap-growth"
        return None


class WorkerFollower:
    """Follows the worker watchdog's JSONL over ssh; only a new sequence number counts as fresh."""

    def __init__(self, worker, path, clock=time.monotonic):
        self.worker, self.path, self.clock = worker, path, clock
        self.started = clock()
        self.last_seq = -1
        self.last_at = None
        self.breach = None
        self.avail = None
        self.lock = threading.Lock()

    def feed(self, line):
        try:
            record = json.loads(line)
            seq = int(record["seq"])
        except (ValueError, KeyError, TypeError):
            return
        with self.lock:
            if seq <= self.last_seq:
                return
            self.last_seq, self.last_at = seq, self.clock()
            self.avail = record.get("avail_gib")
            if record.get("breach"):
                self.breach = record["breach"]

    def verdict(self, lost_s):
        """Returns (fresh, breach reason or None)."""
        with self.lock:
            now = self.clock()
            if self.breach:
                return False, "worker-" + self.breach
            reference = self.last_at if self.last_at is not None else self.started
            if now - reference > lost_s:
                return False, "worker-telemetry-lost"
            return self.last_at is not None and now - self.last_at <= 3, None

    def run(self):
        while True:
            try:
                proc = subprocess.Popen(
                    ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "-o", "ServerAliveInterval=2",
                     "-o", "ServerAliveCountMax=2", self.worker, f"tail -n 1 -F {self.path}"],
                    stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
                for line in proc.stdout:
                    self.feed(line)
                proc.wait()
            except OSError:
                pass
            time.sleep(1)


def kill_rank(unit):
    """SIGKILL the rank; False when systemd did not confirm (the watchdog then exits, and BindsTo stops it)."""
    try:
        return subprocess.run(["systemctl", "--user", "kill", "--signal=KILL", unit],
                              timeout=10, check=False).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def queue_abort(window, reason, label, attempts=3, timeout=30):
    for attempt in range(attempts):
        unit = f"dsv41-lil-abort-{int(time.time())}-{attempt}"
        try:
            result = subprocess.run(["systemd-run", "--user", "--collect", "--unit", unit, "/bin/bash", window,
                                     "abort", f"memwatch-{reason}", label], timeout=timeout, check=False)
            if result.returncode == 0:
                return True
        except (OSError, subprocess.SubprocessError):
            pass
        time.sleep(1)
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank-unit", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--kill-gib", type=float, required=True)
    parser.add_argument("--abort-gib", type=float, required=True)
    parser.add_argument("--samples", type=int, required=True)
    parser.add_argument("--worker", help="head only: worker ssh target")
    parser.add_argument("--worker-log", help="head only: the worker watchdog's JSONL path")
    parser.add_argument("--lost-s", type=float, default=15)
    parser.add_argument("--window", help="head only: window.sh to call with abort")
    parser.add_argument("--label", help="head only: the window label the abort is bound to")
    args = parser.parse_args()
    head = args.worker is not None
    if head and not (args.worker_log and args.window and args.label):
        parser.error("--worker needs --worker-log, --window and --label")
    gate = Gate(args.kill_gib, args.abort_gib, args.samples)
    follower = None
    if head:
        follower = WorkerFollower(args.worker, args.worker_log)
        threading.Thread(target=follower.run, daemon=True).start()
    seq = 0
    output = None
    while True:
        reason, record = None, {"seq": seq, "time": datetime.now(UTC).isoformat()}
        try:
            values = parse(Path("/proc/meminfo").read_text())
            record["avail_gib"] = round(values["MemAvailable"] / GIB, 3)
            reason = gate.observe(values)
            record["lowest_gib"] = round(gate.lowest / GIB, 3)
            if follower is not None:
                fresh, worker_reason = follower.verdict(args.lost_s)
                record["worker_fresh"] = fresh
                record["worker_avail_gib"] = follower.avail
                reason = reason or worker_reason
        except Exception as error:  # noqa: BLE001 - any watchdog fault must fail closed
            reason = f"watchdog-error-{type(error).__name__}"
        record["breach"] = reason
        killed = kill_rank(args.rank_unit) if reason else None  # act first; receipts can block
        if reason:
            record["killed"] = killed
        try:
            output = output or args.out.open("a")
            output.write(json.dumps(record) + "\n")
            output.flush()
        except OSError:
            pass  # receipts are best effort; protection is not
        if reason:
            # A failed kill must not keep this watchdog alive: its exit stops the rank via BindsTo.
            queued = (queue_abort(args.window, reason, args.label, *((3, 30) if killed else (1, 5)))
                      if head else None)
            try:
                print(f"memory watchdog breach: {reason}; kill confirmed={killed}; abort queued={queued}", flush=True)
            except OSError:
                pass
            return 2
        seq += 1
        time.sleep(1)


if __name__ == "__main__":
    raise SystemExit(main())
