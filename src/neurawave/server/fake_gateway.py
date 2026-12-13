"""nw-fake-gateway: publishes contract-correct gateway messages for development.

    nw-fake-gateway --rooms A,B --mqtt localhost:1883
    nw-fake-gateway --rooms A --occupied-s 1300      # see Prolonged (20 min limit)

Each room loops vacant (--vacant-s) -> occupied (--occupied-s) -> vacant, and
after every --offline-every visits goes offline for 15 s, alternating between
a dead gateway (no health at all) and an unplugged receiver
(receiver_online: false). Room B runs 10 s out of phase with room A.

Development only: these messages are not results and never go in a report.
Every message is built with neurawave.messages, exactly like nw-gateway.
"""
from __future__ import annotations

import argparse
import random
import time
from dataclasses import dataclass, field

import paho.mqtt.client as mqtt

from .. import messages

HEALTH_EVERY_S = 2.0
STATE_EVERY_S = 5.0
OFFLINE_S = 15.0
MODEL_ID = "fake-occupancy-00000000-00"


@dataclass
class RoomSim:
    """One room's scripted timeline. step(now) returns the messages due at now."""

    room: str
    start: float
    gateway_id: str = "gw-fake"
    vacant_s: float = 20.0
    occupied_s: float = 40.0
    offline_every: int = 3
    seed: int = 0

    phase: str = field(init=False, default="vacant")      # vacant | occupied | offline
    offline_mode: str = field(init=False, default="silent")  # silent | unplugged
    visits: int = field(init=False, default=0)
    occupancy: str = field(init=False, default="vacant")

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)
        self._phase_end = self.start + self.vacant_s
        self._since = self.start
        self._last_state = -1e18
        self._last_health = -1e18
        self._offline_started = 0.0
        self._offline_count = 0

    def step(self, now: float) -> list[tuple[str, dict]]:
        out: list[tuple[str, dict]] = []
        while now >= self._phase_end:
            out += self._advance(self._phase_end)
        if self.phase != "offline":
            if now - self._last_state >= STATE_EVERY_S:
                out.append(self._state(now))
            if now - self._last_health >= HEALTH_EVERY_S:
                out.append(self._health(now, online=True))
        elif self.offline_mode == "unplugged" and now - self._last_health >= HEALTH_EVERY_S:
            out.append(self._health(now, online=False))
        return out

    def _advance(self, t: float) -> list[tuple[str, dict]]:
        out: list[tuple[str, dict]] = []
        if self.phase == "vacant":
            self.phase, self._phase_end = "occupied", t + self.occupied_s
            out += self._flip("occupied", t)
        elif self.phase == "occupied":
            start = self._since
            out += self._flip("vacant", t)
            out.append(("event", messages.event(self.room, "visit_ended",
                                                {"start": start, "end": t, "duration_s": round(t - start, 3)}, ts=t)))
            self.visits += 1
            if self.offline_every and self.visits % self.offline_every == 0:
                self.phase, self._phase_end = "offline", t + OFFLINE_S
                self.offline_mode = ("silent", "unplugged")[self._offline_count % 2]
                self._offline_count += 1
                self._offline_started = t
            else:
                self.phase, self._phase_end = "vacant", t + self.vacant_s
        else:  # back online: report state at once
            self.phase, self._phase_end = "vacant", t + self.vacant_s
            out += [self._health(t, online=True), self._state(t)]
        return out

    def _flip(self, to: str, t: float) -> list[tuple[str, dict]]:
        frm, self.occupancy, self._since = self.occupancy, to, t
        return [("event", messages.event(self.room, "occupancy_changed", {"from": frm, "to": to}, ts=t)),
                self._state(t)]

    def _state(self, t: float) -> tuple[str, dict]:
        self._last_state = t
        # An occupancy-only model reports empty / walk_stand (interfaces.md 5.1).
        activity = "walk_stand" if self.occupancy == "occupied" else "empty"
        return ("state", messages.state(
            self.room, occupancy=self.occupancy, activity=activity,
            confidence=self._rng.uniform(0.82, 0.97), since=self._since,
            model_id=MODEL_ID, gateway_id=self.gateway_id, ts=t))

    def _health(self, t: float, online: bool) -> tuple[str, dict]:
        self._last_health = t
        if online:
            return ("health", messages.health(
                self.room, gateway_id=self.gateway_id, receiver_online=True,
                packet_rate=round(self._rng.uniform(98.5, 100.0), 1),
                loss_ratio=round(self._rng.uniform(0.0, 0.01), 4),
                rssi=self._rng.randint(-58, -50), channel=6, crc_errors=0,
                last_frame_ts=round(t - 0.01, 3), ts=t))
        return ("health", messages.health(
            self.room, gateway_id=self.gateway_id, receiver_online=False, packet_rate=0.0,
            loss_ratio=1.0, rssi=None, channel=None, crc_errors=0,
            last_frame_ts=self._offline_started, ts=t))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="nw-fake-gateway", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rooms", default="A,B", help="comma-separated room ids")
    p.add_argument("--site", default="lab")
    p.add_argument("--mqtt", default="localhost:1883", help="broker host:port")
    p.add_argument("--gateway-id", default="gw-fake")
    p.add_argument("--vacant-s", type=float, default=20.0)
    p.add_argument("--occupied-s", type=float, default=40.0)
    p.add_argument("--offline-every", type=int, default=3, help="visits between offline spells; 0 = never")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--duration", type=float, default=0.0, help="stop after this many seconds; 0 = run forever")
    p.add_argument("--quiet", action="store_true", help="do not print each message")
    args = p.parse_args(argv)

    host, _, port = args.mqtt.rpartition(":")
    if not host:
        host, port = args.mqtt, "1883"
    rooms = [r.strip() for r in args.rooms.split(",") if r.strip()]
    for r in rooms:
        messages.topic(args.site, r, "state")  # rejects bad room ids before connecting

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"nw-fake-gateway-{args.gateway_id}")
    client.on_connect = lambda *_a: print(f"connected to {args.mqtt}")
    client.on_disconnect = lambda *_a: print("broker disconnected; retrying")
    client.reconnect_delay_set(min_delay=1, max_delay=10)
    client.connect_async(host, int(port), keepalive=30)
    client.loop_start()

    t0 = time.time()
    sims = [RoomSim(r, start=t0 - 10.0 * i, gateway_id=args.gateway_id, vacant_s=args.vacant_s,
                    occupied_s=args.occupied_s, offline_every=args.offline_every, seed=args.seed + i)
            for i, r in enumerate(rooms)]
    print(f"fake gateway for rooms {', '.join(rooms)} on site {args.site}; Ctrl+C to stop")
    try:
        while not args.duration or time.time() - t0 < args.duration:
            now = time.time()
            for sim in sims:
                for kind, msg in sim.step(now):
                    qos, retain = messages.PUBLISH_OPTIONS[kind]
                    client.publish(messages.topic(args.site, sim.room, kind), messages.encode(msg),
                                   qos=qos, retain=retain)
                    if not args.quiet:
                        print(_describe(kind, msg))
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        client.loop_stop()
        client.disconnect()
    return 0


def _describe(kind: str, msg: dict) -> str:
    stamp = time.strftime("%H:%M:%S", time.localtime(msg["ts"]))
    if kind == "state":
        return f"{stamp} {msg['room']} state  {msg['occupancy']}"
    if kind == "event":
        return f"{stamp} {msg['room']} event  {msg['type']} {msg['data']}"
    return f"{stamp} {msg['room']} health {'online' if msg['receiver_online'] else 'RECEIVER OFFLINE'}"


if __name__ == "__main__":
    raise SystemExit(main())
