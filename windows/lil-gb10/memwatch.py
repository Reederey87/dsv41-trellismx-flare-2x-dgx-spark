"""Per-node memory watchdog for one candidate rank. Stdlib only; one instance per node.

Samples this node's available memory every --interval seconds (0.5 by default) and writes one JSON
line per second, plus every sample that trips or warns. On a breach it SIGKILLs its own node's rank
unit at once (no lock, no ssh), records the breach and exits; the rank unit is bound to this
watchdog, so the rank also stops if the watchdog dies for any reason.

Available memory is MemAvailable less any driver memory booked as reclaimable kernel memory
(KReclaimable above SReclaimable); on these nodes the two are equal, so it is MemAvailable.

Breach: one sample under --kill-gib, --samples consecutive samples under --abort-gib, swap growth
over 4 GiB, or any watchdog error. The fall-rate rule (projected to cross --rate-floor-gib within
--rate-horizon-s on two consecutive samples) counts only once --arm-file exists (the controller
creates it after /health), so the startup ramp cannot trip it; with --rate-mode shadow it only logs
"would_fire". Memory pressure (PSI) is recorded and warns; it never kills. With --worker (head only) it also follows the worker
watchdog's log over ssh: a worker breach, or no new worker sample for --lost-s seconds, is a
breach here too, and the head queues `window.sh abort` in its own transient unit. The worker's
"would_fire" lines reach the head's log as "worker_would_fire" (TODO P1-13b).

Receipts (TODO P0-7, P1-13b): each written line also carries the raw MemAvailable and the node's
cumulative swap-out count (pswpout, /proc/vmstat). With --max-bytes the watchdog rotates its own
log: the full file becomes <out>.1 (replacing the previous one) and a new <out> starts, so a log
never exceeds about twice --max-bytes. The writer rotates itself, so no reader has to reopen
anything: `tail -F` (the follower) and the supervisor's freshness check both follow the name.
"""
import argparse
import json
import os
import subprocess
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

GIB = 1 << 30
FIELDS = ("MemTotal", "MemFree", "MemAvailable", "SwapTotal", "SwapFree")
OPTIONAL = ("KReclaimable", "SReclaimable")
PSI_FULL_WARN = 10.0  # % of the last 10 s with every task stalled on memory (warn only)


def parse(text):
    values = {}
    for line in text.splitlines():
        name, _, rest = line.partition(":")
        if name in FIELDS or name in OPTIONAL:
            number, unit = rest.split()
            if unit != "kB":
                raise ValueError(f"unexpected unit for {name}")
            values[name] = int(number) * 1024
    missing = [name for name in FIELDS if name not in values]
    if missing:
        raise ValueError("missing " + ",".join(missing))
    return values


def available(values):
    """MemAvailable, less driver memory the kernel books as reclaimable (KReclaimable above SReclaimable)."""
    hidden = values.get("KReclaimable", 0) - values.get("SReclaimable", 0)
    return values["MemAvailable"] - max(0, hidden)


def pswpout(text):
    """/proc/vmstat -> the cumulative number of pages swapped out (None when the line is missing)."""
    for line in text.splitlines():
        name, _, value = line.partition(" ")
        if name == "pswpout":
            return int(value)
    return None


class RotatingLog:
    """Append-only JSONL receipt that rotates itself past max_bytes (0 = never); best effort like before."""

    def __init__(self, path, max_bytes=0):
        self.path, self.max_bytes = path, max_bytes
        self.handle = None
        self.size = 0

    def write(self, line):
        if self.handle is None:
            self.handle = self.path.open("a")
            self.size = self.handle.tell()
        if self.max_bytes and self.size > 0 and self.size + len(line) > self.max_bytes:
            self.rotate()
        self.handle.write(line)
        self.handle.flush()
        self.size += len(line)


    def rotate(self):
        """The path never goes missing: the old file is linked as .1, then a fresh file replaces the name in one
        rename. Readers that follow the name (tail -F) move on; if the fresh file cannot be made, the old one
        keeps growing and rotation is tried again at the next line."""
        fresh = self.path.with_name(self.path.name + ".new")
        old = self.path.with_name(self.path.name + ".1")
        try:
            fresh.unlink(missing_ok=True)
            handle = fresh.open("a")
        except OSError:
            return
        try:
            old.unlink(missing_ok=True)
            os.link(self.path, old)
            os.replace(fresh, self.path)
        except OSError:
            handle.close()
            fresh.unlink(missing_ok=True)
            try:  # a .1 that is only a second name of the current file would be read twice by the report
                if old.exists() and os.path.samefile(old, self.path):
                    old.unlink()
            except OSError:
                pass
            return
        self.handle.close()
        self.handle, self.size = handle, 0


def psi(text):
    """/proc/pressure/memory -> {"some": avg10, "full": avg10}."""
    out = {}
    for line in text.splitlines():
        kind, *fields = line.split()
        for field in fields:
            key, _, value = field.partition("=")
            if key == "avg10":
                out[kind] = float(value)
    return out


class RateRule:
    """Fast-fall rule: armed only after /health; trips on two consecutive projected crossings."""

    def __init__(self, floor_gib, horizon_s, samples=2):
        self.floor = floor_gib * GIB
        self.horizon = horizon_s
        self.samples = samples
        self.prev = None
        self.hits = 0

    def observe(self, t, avail, armed):
        """t in seconds (monotonic), avail in bytes -> True when the rule trips on this sample."""
        if not armed:  # no baseline from before arming: the first armed sample only sets it
            self.prev, self.hits = None, 0
            return False
        prev, self.prev = self.prev, (t, avail)
        if prev is None or t <= prev[0]:
            self.hits = 0
            return False
        slope = (avail - prev[1]) / (t - prev[0])  # bytes per second, negative when falling
        projected = avail + min(slope, 0) * self.horizon
        self.hits = self.hits + 1 if slope < 0 and projected < self.floor else 0
        return self.hits >= self.samples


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
        avail = available(values)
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
        self.would_fire = 0  # worker "would_fire" lines not yet reported by the head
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
            if record.get("would_fire"):
                self.would_fire += 1
            if record.get("breach"):
                self.breach = record["breach"]

    def take_would_fire(self):
        """Worker would_fire lines seen since the last call (the head writes them into its own log)."""
        with self.lock:
            count, self.would_fire = self.would_fire, 0
            return count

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
    parser.add_argument("--interval", type=float, default=0.5)
    parser.add_argument("--arm-file", type=Path, help="the fall-rate rule counts only once this file exists")
    parser.add_argument("--rate-floor-gib", type=float, default=5)
    parser.add_argument("--rate-horizon-s", type=float, default=2)
    parser.add_argument("--rate-mode", choices=("off", "shadow", "enforce"), default="shadow")
    parser.add_argument("--max-bytes", type=int, default=0, help="rotate the log past this size (0 = never)")
    args = parser.parse_args()
    if not 0.1 <= args.interval <= 1:
        parser.error("--interval must be between 0.1 and 1 s")
    head = args.worker is not None
    if head and not (args.worker_log and args.window and args.label):
        parser.error("--worker needs --worker-log, --window and --label")
    gate = Gate(args.kill_gib, args.abort_gib, args.samples)
    rate = RateRule(args.rate_floor_gib, args.rate_horizon_s)
    per_line = max(1, round(1 / args.interval))  # one routine line per second
    follower = None
    if head:
        follower = WorkerFollower(args.worker, args.worker_log)
        threading.Thread(target=follower.run, daemon=True).start()
    seq = 0
    output = RotatingLog(args.out, args.max_bytes)
    while True:
        reason, record = None, {"seq": seq, "time": datetime.now(UTC).isoformat()}
        try:
            values = parse(Path("/proc/meminfo").read_text())
            record["avail_gib"] = round(available(values) / GIB, 3)
            record["memavailable_gib"] = round(values["MemAvailable"] / GIB, 3)
            reason = gate.observe(values)
            record["lowest_gib"] = round(gate.lowest / GIB, 3)
            if args.rate_mode != "off":
                armed = args.arm_file is not None and args.arm_file.exists()
                if rate.observe(time.monotonic(), available(values), armed):
                    if args.rate_mode == "enforce":
                        reason = reason or "memavailable-falling-fast"
                    else:
                        record["would_fire"] = "memavailable-falling-fast"
            if follower is not None:
                fresh, worker_reason = follower.verdict(args.lost_s)
                record["worker_fresh"] = fresh
                record["worker_avail_gib"] = follower.avail
                worker_would_fire = follower.take_would_fire()
                if worker_would_fire:
                    record["worker_would_fire"] = worker_would_fire
                reason = reason or worker_reason
        except Exception as error:  # noqa: BLE001 - any watchdog fault must fail closed
            reason = f"watchdog-error-{type(error).__name__}"
        try:  # pressure is advisory: a missing or odd PSI file never trips the watchdog
            pressure = psi(Path("/proc/pressure/memory").read_text())
            record["psi_some10"], record["psi_full10"] = pressure.get("some"), pressure.get("full")
            if (pressure.get("full") or 0) >= PSI_FULL_WARN:
                record["warn"] = "memory-pressure"
        except (OSError, ValueError):
            pass
        try:  # swap-out is advisory evidence for the report, never a trip on its own
            record["pswpout"] = pswpout(Path("/proc/vmstat").read_text())
        except (OSError, ValueError):
            pass
        record["breach"] = reason
        killed = kill_rank(args.rank_unit) if reason else None  # act first; receipts can block
        if reason:
            record["killed"] = killed
        if seq % per_line == 0 or reason or "would_fire" in record or "worker_would_fire" in record or "warn" in record:
            try:
                output.write(json.dumps(record) + "\n")
            except OSError:
                output.handle = None  # reopened at the next line; receipts are best effort, protection is not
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
        time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
