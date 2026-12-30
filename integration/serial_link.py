"""TS2 USB transport. One outstanding request, no automatic motion retry or re-arm."""

import re
from threading import Event, RLock, Thread
from time import monotonic
from typing import Protocol

from integration.contracts import Fault


class Stream(Protocol):
    def write(self, b: bytes) -> int: ...
    def read_until(self, expected: bytes, size: int) -> bytes: ...
    def close(self) -> None: ...


DRIVE = {"FWD", "BACK", "LEFT", "RIGHT"}
SERVO = {"S0", "S1", "S2", "S3", "S4"}  # Stage one servo setpoint in tenths of a degree.
CONTROL = {"HELLO", "STOP", "ARM", "PING", "STATUS"}
MOTION = DRIVE | {"MOVE"}
RANGES = {op: (1, 120) for op in DRIVE} | {op: (0, 1800) for op in SERVO} | {"MOVE": (10, 200)}


class Duplicate(Fault):
    """The controller has already consumed this ID. It reports the last one that it accepted."""

    def __init__(self, last: int):
        super().__init__(f"duplicate ID, controller is at {last}")
        self.last = last


def encode(seq: int, op: str, value: int = 0) -> bytes:
    low, high = RANGES.get(op, (0, 0))
    if (
        type(seq) is not int
        or not 0 < seq <= 2147483647
        or type(value) is not int
        or not (op in RANGES or op in CONTROL)
        or not low <= value <= high
    ):
        raise ValueError("invalid TS2 request")
    return f"TS2 {seq} {op} {value}\n".encode("ascii")


def parse(line: bytes) -> tuple[int, str, str]:
    """Return ID, kind and detail. ID 0 marks an event that answers no request."""
    match = re.fullmatch(rb"TS2 (0|[1-9][0-9]{0,9}) (ACK|DONE|ERR) ([A-Z0-9,_-]{1,32})\n", line)
    if not match:
        raise Fault("invalid reply")
    return int(match[1]), match[2].decode(), match[3].decode()


def settle(stream: Stream, quiet: float = 3.0, limit: float = 10.0) -> list[str]:
    """Discard boot text. Opening the port usually resets the ESP32.

    The vendor arm library blocks for 2.5 s at startup, so one quiet second proves nothing.
    """
    start = last = monotonic()
    lines = []
    while monotonic() - last < quiet:
        if monotonic() - start > limit:
            raise Fault("port never became quiet, other firmware may be running")
        data = stream.read_until(b"\n", 256)
        if data:
            last = monotonic()
            lines.append(data.decode("ascii", "replace").strip())
    return lines


class SerialLink:
    """Serialize requests and keep the controller lease alive for a caller that makes progress.

    The heartbeat only runs until the deadline set by keepalive(). A hung caller stops extending
    it, the pings stop and the controller watchdog latches.
    """

    def __init__(
        self, stream: Stream, last_id: int = 0, timeout: float = 0.24, heartbeat: float = 0.1
    ):
        self.stream, self.seq, self.timeout, self.heartbeat = stream, last_id, timeout, heartbeat
        self.telemetry: tuple[bool, bool, int] | None = None
        self.locked = True
        self.events: list[str] = []
        self.failure: Exception | None = None
        self.beat = self.alive_until = float("-inf")
        self.lock = RLock()
        self.closed = Event()
        self.worker: Thread | None = None

    @classmethod
    def open(cls, port: str, settings: dict, last_id: int = 0) -> "SerialLink":
        import serial

        stream = serial.Serial(port, settings["baud"], timeout=0.025, write_timeout=0.05)
        try:
            settle(stream)
            link = cls(stream, last_id, settings["timeout_s"], settings["heartbeat_s"])
        except BaseException:
            stream.close()
            raise
        link.start()
        return link

    def start(self) -> None:
        """Run the heartbeat in the background. The lock keeps requests from interleaving."""
        self.worker = Thread(target=self._run, name="ts2-heartbeat", daemon=True)
        self.worker.start()

    def _run(self) -> None:
        while not self.closed.wait(self.heartbeat / 4):
            self.pulse_lease()

    def pulse_lease(self) -> None:
        """Send one PING if the enabled controller needs it and the caller is still alive."""
        with self.lock:
            now = monotonic()
            if self.locked or now >= self.alive_until or now - self.beat < self.heartbeat:
                return
            try:
                self.command("PING")
            except (Fault, OSError, ValueError) as exc:
                self.failure = exc

    def keepalive(self, seconds: float) -> None:
        """Authorize pings for a bounded time and report a heartbeat that already failed."""
        with self.lock:
            if self.failure is not None:
                raise Fault(f"heartbeat failed: {self.failure}")
            self.alive_until = monotonic() + seconds

    def send(self, op: str, value: int = 0) -> None:
        data = encode(self.seq + 1, op, value)
        self.seq += 1
        if self.stream.write(data) != len(data):
            raise OSError("partial serial write")

    def _exchange(self, op: str, value: int) -> None:
        """Complete one request.

        STOP and HELLO are always safe to repeat, so they skip late replies, latch events and
        boot text until their own reply arrives. Every other request rejects unexpected input.
        """
        drain = op in {"STOP", "HELLO"}
        end = monotonic() + self.timeout
        self.send(op, value)
        expected = "ACK"
        pending = b""
        while True:
            pending += self.stream.read_until(b"\n", 64 - len(pending))
            if monotonic() >= end:
                raise Fault("serial timeout")
            if not pending.endswith(b"\n"):
                if len(pending) >= 64:
                    if not drain:
                        raise Fault("serial overflow")
                    pending = b""
                continue
            line, pending = pending, b""
            try:
                seq, kind, detail = parse(line)
            except Fault:
                if drain:
                    continue
                raise
            if seq != self.seq:
                if seq == 0:
                    self.events.append(detail)
                if drain and seq < self.seq:
                    continue
                raise Fault(f"controller event {detail}" if seq == 0 else "unrelated reply")
            if kind == "ERR" and (last := re.fullmatch(r"DUP,([0-9]{1,10})", detail)):
                raise Duplicate(int(last[1]))
            if kind != expected:
                raise Fault(f"unexpected {kind} {detail}")
            if op == "STATUS" and kind == "DONE":
                if not re.fullmatch(r"[01],[01],(-1|[0-9]{1,6})", detail):
                    raise Fault("telemetry")
                a, b, mm = map(int, detail.split(","))
                self.telemetry = (bool(a), bool(b), mm)
            elif detail != "OK":
                raise Fault(f"unconfirmed {detail}")
            if kind == "DONE":
                return
            expected = "DONE"

    def _safe_exchange(self, op: str) -> None:
        """Send STOP or HELLO, once more after a corrupted line or a stale host ID."""
        try:
            self._exchange(op, 0)
        except Fault as exc:
            if isinstance(exc, Duplicate):
                # The host restarted without a board reset. Continue above the reported ID.
                self.seq = max(self.seq, exc.last)
            self._exchange(op, 0)

    def command(self, op: str, value: int = 0) -> str:
        with self.lock:
            if self.locked and op in MOTION | SERVO:
                raise Fault("motion locked")
            try:
                if op in MOTION and monotonic() - self.beat > self.heartbeat / 2:
                    # A pulse holds the port, so begin it with most of the lease left.
                    self._exchange("PING", 0)
                    self.beat = monotonic()
                if op in {"HELLO", "STOP"}:
                    self.locked = True
                    self._safe_exchange(op)
                    self.failure = None
                else:
                    self._exchange(op, value)
                if op == "ARM":
                    self.locked = False
                if op in {"ARM", "PING"}:
                    self.beat = monotonic()
                return "DONE"
            except (OSError, Fault, ValueError):
                self.locked = True
                self.telemetry = None
                if op != "STOP":
                    try:
                        # Read the reply too. Leaving it queued would fail every later request.
                        self._safe_exchange("STOP")
                    except (OSError, Fault, ValueError):
                        pass
                raise

    def stop(self) -> None:
        with self.lock:
            self.locked = True
            self.alive_until = float("-inf")
            try:
                self.command("STOP")
            except (Fault, ValueError) as e:
                raise OSError("STOP unconfirmed") from e

    def close(self) -> None:
        self.closed.set()
        try:
            self.stop()
        finally:
            self.stream.close()


class SimLink:
    """Local counterpart for command ordering, bounded pulses and communication loss.

    It models the heartbeat of SerialLink on the synthetic clock. The lease stays fresh only while
    the caller's keepalive deadline has not passed.
    """

    def __init__(self, now, perform, watchdog_ms: int = 300, heartbeat: bool = True):
        self.now, self.perform, self.limit = now, perform, watchdog_ms / 1000
        self.heartbeat = heartbeat
        self.ready = self.armed = False
        self.seq = 0
        self.beat = now()
        self.alive_until = float("-inf")

    def stop(self) -> None:
        self.armed = self.ready = False
        self.alive_until = float("-inf")

    def tick(self) -> None:
        if self.heartbeat:
            self.beat = max(self.beat, min(self.now(), self.alive_until))
        if self.armed and self.now() - self.beat >= self.limit:
            self.stop()
            raise Fault("watchdog")

    def keepalive(self, seconds: float) -> None:
        self.tick()
        self.alive_until = self.now() + seconds

    def command(self, op: str, value: int = 0) -> str:
        try:
            self.tick()
            encode(self.seq + 1, op, value)
            self.seq += 1
            if op == "HELLO":
                self.stop()
                self.ready = True
            elif op == "ARM" and self.ready and not self.armed:
                self.armed = True
                self.beat = self.now()
            elif op == "STOP":
                self.stop()
            elif op == "PING" and self.armed:
                self.beat = self.now()
            elif op in DRIVE and self.armed:
                self.perform(op, value)
                self.tick()
            elif op != "STATUS":
                raise Fault("protocol locked")
            return "DONE"
        except (Fault, ValueError, OSError):
            self.stop()
            raise
