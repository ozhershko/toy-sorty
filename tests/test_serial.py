from time import monotonic, sleep

import pytest

from integration import serial_link
from integration.config import load
from integration.contracts import Fault
from integration.serial_link import SerialLink, SimLink, encode, settle


class Wire:
    def __init__(self, *lines):
        self.lines = list(lines)
        self.sent = []

    def write(self, data):
        self.sent.append(data)
        return len(data)

    def read_until(self, *args):
        if not self.lines:
            raise OSError("disconnect")
        return self.lines.pop(0)


class Controller:
    """Behaves like controller.h with a commissioned board. `refuse` lists operations to reject."""

    def __init__(self, last=0, refuse=(), late=()):
        self.last, self.refuse = last, refuse
        self.out = list(late)
        self.ops = []
        self.armed = False

    def write(self, data):
        _, seq, op, _ = data.decode().split()
        seq = int(seq)
        self.ops.append(op)
        if seq <= self.last:
            self.out.append(f"TS2 {seq} ERR DUP,{self.last}\n".encode())
        elif op in self.refuse:
            self.last = seq
            self.out.append(f"TS2 {seq} ERR LOCKED\n".encode())
        else:
            self.last = seq
            self.out += [f"TS2 {seq} ACK OK\n".encode(), f"TS2 {seq} DONE OK\n".encode()]
        return len(data)

    def read_until(self, *args):
        return self.out.pop(0) if self.out else b""

    def close(self):
        pass


def test_split_and_status():
    s = SerialLink(Wire(b"TS2 1 A", b"CK OK\n", b"TS2 1 DONE 0,0,-1\n"))
    assert s.command("STATUS") == "DONE" and s.telemetry == (False, False, -1)


@pytest.mark.parametrize(
    "reply",
    [
        b"TS2 1 ACK OK\n",
        b"TS2 1 DONE OK\n",
        b"bad\n",
        b"TS2 3 ACK OK\n",
        b"x" * 65,
        b"TS2 1 ERR LOCKED\n",
        b"TS2 0 ERR WATCHDOG\n",
        b"TS1 1 ACK OK\n",
    ],
)
def test_reject(reply):
    w = Wire(reply)
    s = SerialLink(w)
    with pytest.raises((Fault, OSError)):
        s.command("ARM")
    assert s.locked and w.sent[-1] == b"TS2 2 STOP 0\n"


def test_link_recovers_after_a_refusal():
    """The reply to the automatic STOP must not poison the next requests."""
    c = Controller(refuse=("ARM",))
    s = SerialLink(c)
    with pytest.raises(Fault, match="LOCKED"):
        s.command("ARM")
    assert not c.out
    s.stop()
    assert s.command("HELLO") == "DONE" and s.locked


def test_stop_and_hello_skip_old_input():
    late = [b"ets Jul 29 2019 12:21:46\r\n", b"TS2 0 ERR WATCHDOG\n", b"TS2 3 DONE OK\n", b"y" * 64]
    c = Controller(last=4, late=late)
    s = SerialLink(c, last_id=4)
    s.stop()
    assert s.events == ["WATCHDOG"]
    c.out = [b"TS2 0 ERR WATCHDOG\n"]
    with pytest.raises(Fault, match="event WATCHDOG"):
        s.command("STATUS")


def test_host_restart_continues_above_the_reported_id():
    c = Controller(last=41)
    s = SerialLink(c)
    assert s.command("HELLO") == "DONE" and s.seq == 42
    s = SerialLink(Controller(last=41))
    with pytest.raises(Fault, match="duplicate"):  # Never resend anything but STOP and HELLO.
        s.command("ARM")


def test_unconfirmed_stop_is_an_error():
    s = SerialLink(Controller(refuse=("STOP",)))
    with pytest.raises(OSError, match="STOP unconfirmed"):
        s.stop()


def test_motion_needs_arm_on_the_host():
    c = Controller()
    s = SerialLink(c)
    for op, value in (("FWD", 50), ("MOVE", 50), ("S0", 900)):
        with pytest.raises(Fault, match="motion locked"):
            s.command(op, value)
    assert c.ops == []


def test_reply_deadline(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(serial_link, "monotonic", lambda: now[0])
    c = Controller()
    s = SerialLink(c)

    def slow(*args):
        now[0] += 0.3
        return Controller.read_until(c)

    c.read_until = slow
    with pytest.raises(Fault, match="timeout"):
        s.command("STATUS")


def test_heartbeat_follows_the_caller(monkeypatch):
    now = [10.0]
    monkeypatch.setattr(serial_link, "monotonic", lambda: now[0])
    c = Controller()
    s = SerialLink(c)
    s.keepalive(1.0)
    s.pulse_lease()
    assert c.ops == []  # Disarmed, so there is no lease.
    s.command("HELLO")
    s.command("ARM")
    s.pulse_lease()
    assert c.ops[-1] == "ARM"  # Too early.
    now[0] += 0.11
    s.pulse_lease()
    assert c.ops[-1] == "PING"
    now[0] += 0.06
    s.command("FWD", 100)
    assert c.ops[-2:] == ["PING", "FWD"]  # A pulse starts with a fresh lease.
    now[0] = 11.5
    count = len(c.ops)
    s.pulse_lease()
    assert len(c.ops) == count  # The caller is late, so let the watchdog act.
    s.keepalive(1.0)
    c.refuse = ("PING",)
    s.pulse_lease()
    assert s.locked
    with pytest.raises(Fault, match="heartbeat failed"):
        s.keepalive(1.0)
    s.stop()
    s.keepalive(1.0)


def test_heartbeat_thread():
    c = Controller()
    s = SerialLink(c, heartbeat=0.02)
    s.start()
    s.command("HELLO")
    s.command("ARM")
    s.keepalive(0.15)
    end = monotonic() + 0.4
    while monotonic() < end:
        sleep(0.01)
    pings = c.ops.count("PING")
    assert 2 <= pings <= 9
    s.close()
    s.worker.join(1)
    assert c.ops[-1] == "STOP" and not s.worker.is_alive()


def test_settle_waits_for_quiet(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(serial_link, "monotonic", lambda: now[0])
    c = Controller(late=[b"boot\r\n"])

    def read(*args):
        now[0] += 0.5
        return Controller.read_until(c)

    c.read_until = read
    assert settle(c) == ["boot"] and now[0] >= 3


def test_encode_ranges():
    for op, value in [
        ("FWD", 0),
        ("FWD", True),
        ("FWD", 121),
        ("FWD", -20),
        ("S5", 0),
        ("S0", 1801),
    ]:
        with pytest.raises(ValueError):
            encode(1, op, value)
    for op, value in [("MOVE", 9), ("MOVE", 201), ("ARM", 1), ("RESET", 0)]:
        with pytest.raises(ValueError):
            encode(1, op, value)
    assert encode(7, "S4", 0) == b"TS2 7 S4 0\n"


def test_sim_watchdog():
    now = [0.0]
    s = SimLink(lambda: now[0], lambda op, ms: None)
    s.command("HELLO")
    s.command("ARM")
    s.keepalive(1.0)
    now[0] = 1.2
    s.tick()
    now[0] = 1.31
    with pytest.raises(Fault, match="watchdog"):
        s.tick()
    with pytest.raises(Fault):
        s.command("ARM")
    assert not s.armed


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("serial", "heartbeat_s", 0.2),
        ("serial", "timeout_s", 0.4),
        ("serial", "baud", 9600),
        ("limits", "age", 2.0),
        ("limits", "hold_s", 0),
        ("tape", "clearance", 0.2),
        ("tape", "floor", 0.1),
        ("navigation", "fine_ms", 60),
        ("navigation", "far", 0.161),
        ("footprints", "default", 0),
    ],
)
def test_config_rejects_inconsistent_settings(section, key, value):
    from integration.config import check

    c = load()
    check(c)
    c[section][key] = value
    with pytest.raises(ValueError):
        check(c)
