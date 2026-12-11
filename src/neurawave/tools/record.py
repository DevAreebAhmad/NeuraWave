"""Guided recording of labelled sessions (M4 FE-5; interfaces.md 3).

    nw-record --port /dev/ttyACM0 --room A --baseline             # 60 s empty room, start of each day
    nw-record --port /dev/ttyACM0 --room A --subject S-01         # protocols/occupancy_v1.json
    nw-record --port /dev/ttyACM0 --room A --subject none         # nobody present (S00)
    nw-record --sim --room Z --baseline --out data/dev-sessions   # no hardware, development only

The tool checks the link for 5 s (>= 90 packets/s, <= 5% loss), then walks
the operator through the protocol's steps. Keys: Space starts and stops a
step (timed steps stop by themselves), r redoes the current or last
repetition, s skips the step, q finishes and saves. Ctrl+C also saves.

Writes data/sessions/<session_id>/raw.nwraw (the serial stream exactly as
received) and session.json. Segment times are converted from the moments the
keys were pressed (host clock) to seconds since the first CSI frame on the
receiver clock.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from ..frame import CsiFrame, LinkStats
from ..labels import RECORDING_LABELS
from ..sessions import FORMAT, load_session
from ..sources import SerialSource, Simulator
from ..subcarriers import LLTF_IQ_LEN

PROTOCOL_DIR = Path(__file__).resolve().parents[3] / "protocols"
CHECK_SECONDS = 5.0
MIN_RATE_HZ = 90.0
MAX_LOSS = 0.05
OFFSET_WINDOW_S = 2.0   # clock offset from the frames of the last 2 s


@dataclass(frozen=True)
class Step:
    label: str
    instruction: str
    seconds: float | None = None   # timed step: stops by itself
    repeats: int | None = None     # repeated step: Space to start and stop each one
    delay: float = 0.0             # seconds between Space and the start, e.g. to leave the room


def load_protocol(name_or_path: str) -> tuple[str, list[Step]]:
    """Read protocols/<name>.json (or a path): {"name", "steps": [{label, seconds|repeats, instruction}]}."""
    path = Path(name_or_path)
    if not path.suffix:
        path = PROTOCOL_DIR / f"{name_or_path}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    steps = []
    for i, s in enumerate(data["steps"]):
        if s["label"] not in RECORDING_LABELS:
            raise ValueError(f"{path}: step {i}: unknown recording label {s['label']!r}")
        if ("seconds" in s) == ("repeats" in s):
            raise ValueError(f"{path}: step {i}: give exactly one of seconds or repeats")
        steps.append(Step(s["label"], s["instruction"], s.get("seconds"), s.get("repeats"),
                          float(s.get("delay", 0.0))))
    return data["name"], steps


def session_id_for(root: Path, room: str, date: str, subject: str | None, baseline: bool) -> str:
    """<room>-<YYYYMMDD>-baseline, or the next free <room>-<YYYYMMDD>-<Snn>-<NN>."""
    day = date.replace("-", "")
    if baseline:
        return f"{room}-{day}-baseline"
    subj = "S00" if subject is None else subject.replace("-", "")
    n = 1
    while (root / f"{room}-{day}-{subj}-{n:02d}").exists():
        n += 1
    return f"{room}-{day}-{subj}-{n:02d}"


class Recorder:
    """Frames in, segments on the receiver clock out. No terminal I/O, so it is testable.

    on_frame() runs on the reader thread; everything else on the UI thread.
    """

    def __init__(self) -> None:
        self.link = LinkStats()
        self.frames = 0
        self._lock = threading.Lock()
        self._t0_us: int | None = None
        self._last_raw: int | None = None
        self._wraps = 0
        self._last_t = 0.0
        self._offsets: deque[tuple[float, float]] = deque()   # (host_time, receiver_s - host_time)
        self._arrivals: deque[tuple[float, int]] = deque()     # (host_time, lost so far)
        self.last_frame: CsiFrame | None = None
        self.segments: list[dict] = []
        self.open: tuple[str, float] | None = None

    # ---- reader thread ----

    def on_frame(self, frame: CsiFrame) -> None:
        with self._lock:
            self.link.update(frame.seq)
            self._arrivals.append((frame.host_time, self.link.lost))
            self.last_frame = frame
            if len(frame.iq) < LLTF_IQ_LEN:
                return   # sessions.read_amplitude skips these too, so they do not set the time origin
            raw = frame.timestamp_us
            if self._last_raw is not None and raw < self._last_raw:
                self._wraps += 1
            self._last_raw = raw
            us = raw + (self._wraps << 32)
            if self._t0_us is None:
                self._t0_us = us
            self._last_t = (us - self._t0_us) / 1e6
            self._offsets.append((frame.host_time, us / 1e6 - frame.host_time))
            while self._offsets and self._offsets[0][0] < frame.host_time - OFFSET_WINDOW_S:
                self._offsets.popleft()
            self.frames += 1

    # ---- UI thread ----

    def link_stats(self, now: float, window: float = CHECK_SECONDS) -> tuple[float, float]:
        """(packets per second, loss ratio) over the last `window` seconds."""
        with self._lock:
            recent = [(t, lost) for t, lost in self._arrivals if t >= now - window]
            while self._arrivals and self._arrivals[0][0] < now - 60:
                self._arrivals.popleft()
        if len(recent) < 2:
            return 0.0, 0.0
        received = len(recent)
        lost = recent[-1][1] - recent[0][1]
        return received / window, lost / (received + lost)

    def receiver_time(self, host_time: float) -> float | None:
        """Seconds since the first CSI frame on the receiver clock, for a host-clock moment.

        Frames reach the host a little late and by varying amounts; the largest
        (receiver - host) offset belongs to the least-delayed frame, so it is the
        best estimate of the true offset.
        """
        with self._lock:
            if self._t0_us is None or not self._offsets:
                return None
            offset = max(o for _, o in self._offsets)
            return max(0.0, host_time + offset - self._t0_us / 1e6)

    @property
    def duration_s(self) -> float:
        with self._lock:
            return self._last_t

    def start(self, label: str, host_time: float) -> None:
        t = self.receiver_time(host_time)
        if t is None:
            raise RuntimeError("no CSI frames yet")
        if self.segments and t < self.segments[-1]["end_s"]:
            t = self.segments[-1]["end_s"]
        self.open = (label, t)

    def stop(self, host_time: float) -> dict | None:
        if self.open is None:
            return None
        label, start = self.open
        self.open = None
        end = self.receiver_time(host_time)
        if end is None or end <= start:
            return None
        seg = {"label": label, "start_s": round(start, 3), "end_s": round(end, 3)}
        self.segments.append(seg)
        return seg

    def discard_last(self, label: str) -> bool:
        """Redo: drop the open segment, or else the last finished one with this label."""
        if self.open is not None:
            self.open = None
            return True
        if self.segments and self.segments[-1]["label"] == label:
            self.segments.pop()
            return True
        return False


class _Sink:
    """Raw-byte file the reader thread writes to; closing it makes later writes no-ops.

    The serial reader can block for a while without yielding, so the UI thread
    closes the file instead of waiting for the reader to notice.
    """

    def __init__(self, path: Path) -> None:
        self._f = path.open("wb")
        self._lock = threading.Lock()

    def write(self, data: bytes) -> None:
        with self._lock:
            if self._f is not None:
                self._f.write(data)

    def close(self) -> None:
        with self._lock:
            if self._f is not None:
                self._f.close()
                self._f = None


class _Keys:
    """Single key presses without Enter (POSIX terminals and Windows consoles)."""

    def __enter__(self) -> _Keys:
        self._old = None
        if sys.platform != "win32" and sys.stdin.isatty():
            import termios
            import tty
            self._old = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin.fileno())
        return self

    def __exit__(self, *exc) -> None:
        if self._old is not None:
            import termios
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self._old)

    def get(self, timeout: float) -> str | None:
        if sys.platform == "win32":
            import msvcrt
            end = time.monotonic() + timeout
            while time.monotonic() < end:
                if msvcrt.kbhit():
                    return msvcrt.getwch()
                time.sleep(0.02)
            return None
        import select
        ready, _, _ = select.select([sys.stdin], [], [], timeout)
        return sys.stdin.read(1) if ready else None


def _say(text: str) -> None:
    print(f"\r\033[K{text}", flush=True)


def _status(text: str) -> None:
    print(f"\r\033[K{text}", end="", flush=True)


def _beep() -> None:
    print("\a", end="", flush=True)


def _check_link(rec: Recorder, keys: _Keys, wait_s: float = 45.0) -> bool:
    """Wait for frames, then require CHECK_SECONDS of good link. q gives up."""
    _say("Waiting for CSI (the board restarts when the port opens; joining Wi-Fi takes a few seconds)...")
    deadline = time.time() + wait_s
    good_since = None
    while time.time() < deadline:
        if keys.get(0.25) == "q":
            return False
        rate, loss = rec.link_stats(time.time())
        ok = rate >= MIN_RATE_HZ and loss <= MAX_LOSS
        good_since = (good_since or time.time()) if ok else None
        _status(f"link check: {rate:5.1f} packets/s  loss {loss:5.1%}  "
                f"{'OK' if ok else 'need >= 90/s and <= 5% loss'}")
        if good_since and time.time() - good_since >= CHECK_SECONDS:
            _say(f"Link OK: {rate:.1f} packets/s, loss {loss:.1%}.")
            return True
    _say("Link check failed: not enough packets or too much loss. Check the boards and try again.")
    return False


def _run_steps(rec: Recorder, steps: list[Step], keys: _Keys) -> None:
    """Walk the operator through the steps. Returns when done or q is pressed."""
    for i, step in enumerate(steps, 1):
        total = step.repeats or 1
        done = 0
        go_at = None   # host time a delayed start begins
        _say("")
        _say(f"Step {i}/{len(steps)}  [{step.label}]  {step.instruction}")
        _say("  Space = start" + (f", recording stops after {step.seconds:g} s" if step.seconds else
                                   " / stop each one") + ";  r = redo;  s = skip step;  q = finish and save")
        while done < total:
            what = f"{step.label} {done + 1}/{total}" if step.repeats else step.label
            if rec.open is None and go_at is not None:
                left = go_at - time.time()
                _status(f"  starting {what} in {max(0.0, left):4.1f} s ...")
                key = keys.get(0.1)
                if key in ("r", "s", "q"):
                    go_at = None
                    _say("  cancelled")
                    if key == "q":
                        return
                elif left <= 0:
                    go_at = None
                    rec.start(step.label, time.time())
                    _beep()
                    started = time.monotonic()
                continue
            if rec.open is None:
                _status(f"  ready: {what}   (Space to start)")
                key = keys.get(0.2)
                if key == " " and step.delay:
                    go_at = time.time() + step.delay
                elif key == " ":
                    rec.start(step.label, time.time())
                    _beep()
                    started = time.monotonic()
                elif key == "r":
                    if rec.discard_last(step.label):
                        done = max(0, done - 1)
                        _say(f"  discarded the last {step.label}; redo it")
                elif key == "s":
                    _say(f"  skipped {step.label}")
                    break
                elif key == "q":
                    return
                continue
            elapsed = time.monotonic() - started
            if step.seconds:
                _status(f"  RECORDING {what}: {max(0.0, step.seconds - elapsed):5.1f} s left")
            else:
                _status(f"  RECORDING {what}: {elapsed:5.1f} s   (Space to stop)")
            key = keys.get(0.1)
            if key == "r":
                rec.discard_last(step.label)
                _say(f"  discarded; redo {what}")
            elif key == "q":
                rec.open = None   # an unfinished step is not a labelled segment
                return
            elif (step.seconds and elapsed >= step.seconds) or (key == " " and not step.seconds):
                seg = rec.stop(time.time())
                _beep()
                if seg:
                    done += 1
                    _say(f"  saved {seg['label']} {seg['start_s']:.2f}-{seg['end_s']:.2f} s")
    _say("")
    _say("Protocol finished.")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="nw-record", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--port", help="receiver serial port, e.g. /dev/ttyACM0 or COM3")
    src.add_argument("--sim", action="store_true", help="simulated CSI, for trying the tool only")
    p.add_argument("--baud", type=int, default=921600)
    p.add_argument("--room", required=True, help="room id, e.g. A")
    who = p.add_mutually_exclusive_group(required=True)
    who.add_argument("--baseline", action="store_true", help="the day's empty-room baseline")
    who.add_argument("--subject", help="anonymous code S-01, S-02, ... or 'none' for nobody present")
    p.add_argument("--protocol", help="protocol name in protocols/ or a path "
                   "(default occupancy_v1, or baseline_v1 with --baseline)")
    p.add_argument("--link-mode", choices=("pair", "router"), default="pair")
    p.add_argument("--node-id", type=int, default=1)
    p.add_argument("--chip", default="esp32s3")
    p.add_argument("--height", type=float, help="board height in metres")
    p.add_argument("--distance", type=float, help="transmitter-receiver distance in metres")
    p.add_argument("--notes", default="")
    p.add_argument("--out", default="data/sessions", help="sessions folder (default data/sessions)")
    args = p.parse_args(argv)

    subject = None if args.baseline or args.subject.lower() == "none" else args.subject
    if subject is not None and not (len(subject) == 4 and subject[:2] == "S-" and subject[2:].isdigit()):
        p.error("--subject must be an anonymous code like S-01 (never a name), or 'none'")
    if args.sim:
        args.link_mode = "router"   # simulated data must never count as pair-mode data
    protocol_name, steps = load_protocol(args.protocol or ("baseline_v1" if args.baseline else "occupancy_v1"))

    root = Path(args.out)
    now = datetime.now().astimezone()
    date = now.strftime("%Y-%m-%d")
    sid = session_id_for(root, args.room, date, subject, args.baseline)
    baseline_id = f"{args.room}-{date.replace('-', '')}-baseline"
    if args.baseline and (root / sid).exists():
        p.error(f"today's baseline {root / sid} already exists; delete it first to record it again")
    if not args.baseline and not (root / baseline_id / "session.json").exists():
        p.error(f"record today's baseline first: nw-record --room {args.room} --baseline ...")

    folder = root / sid
    folder.mkdir(parents=True)
    sink = _Sink(folder / "raw.nwraw")
    rec = Recorder()
    source = Simulator(seed=int(time.time())) if args.sim else SerialSource(args.port, args.baud)
    stop = threading.Event()
    reader_error: list[BaseException] = []

    def read() -> None:
        try:
            for frame in source.frames(raw_sink=sink):
                rec.on_frame(frame)
                if stop.is_set():
                    break
        except Exception as exc:   # serial port gone: report it on the UI thread
            reader_error.append(exc)

    threading.Thread(target=read, name="nw-record-reader", daemon=True).start()
    print(f"Session {sid}  ({protocol_name}, link mode {args.link_mode})")
    try:
        with _Keys() as keys:
            if _check_link(rec, keys):
                _run_steps(rec, steps, keys)
    except KeyboardInterrupt:
        rec.open = None
        _say("Interrupted; saving what was recorded.")
    finally:
        stop.set()
        time.sleep(0.2)
        sink.close()

    if reader_error:
        _say(f"Receiver error: {reader_error[0]}")
    if not rec.segments:
        shutil.rmtree(folder)
        _say("Nothing was recorded; no session saved.")
        return 1

    manifest = {
        "format": FORMAT,
        "session_id": sid,
        "room": args.room,
        "subject": subject,
        "date": date,
        "link_mode": args.link_mode,
        "is_baseline": args.baseline,
        "baseline_session": None if args.baseline else baseline_id,
        "receiver": {"node_id": args.node_id, "chip": "simulator" if args.sim else args.chip,
                     "channel": rec.last_frame.channel if rec.last_frame else None,
                     "firmware": "simulator" if args.sim else f"csi_rx_{args.link_mode}"},
        "placement": {"height_m": args.height, "distance_m": args.distance, "notes": ""},
        "protocol": protocol_name,
        "started_at": now.isoformat(timespec="seconds"),
        "duration_s": round(rec.duration_s, 2),
        "frames": rec.frames,
        "lost": rec.link.lost,
        "segments": rec.segments,
        "notes": ("SIMULATED, development only. " if args.sim else "") + args.notes,
    }
    (folder / "session.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    load_session(folder)   # same validation training uses; fails loudly if the manifest is wrong
    _say(f"Saved {folder}: {len(rec.segments)} segments, {rec.frames} frames, "
         f"{rec.link.lost} lost ({rec.link.loss_ratio:.1%}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
