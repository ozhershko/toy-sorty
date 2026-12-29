"""Build the firmware sources for the host. The Python link then talks to the real controller."""

import os
import select
import shutil
import subprocess
from pathlib import Path
from time import monotonic, sleep

import pytest

from integration import bench
from integration.contracts import Fault
from integration.serial_link import SerialLink

COMPILER = shutil.which("g++") or shutil.which("clang++")
pytestmark = pytest.mark.skipif(
    COMPILER is None or os.name == "nt", reason="needs a POSIX C++ host"
)
FLAGS = ["-std=c++17", "-Wall", "-Wextra", "-Werror", "-pedantic", "-Itests/bench"]


def build(name: str, folder: Path) -> str:
    output = folder / name
    subprocess.run([COMPILER, *FLAGS, f"tests/{name}.cpp", "-o", output], check=True)
    return str(output)


@pytest.mark.parametrize("name", ["controller_test", "sketch_test"])
def test_host_program(name, tmp_path):
    subprocess.run([build(name, tmp_path)], check=True)


@pytest.fixture(scope="module")
def host(tmp_path_factory):
    return build("controller_host", tmp_path_factory.mktemp("host"))


class Board:
    """Serial stream over the pipes of the host controller."""

    def __init__(self, program: str, mode: str):
        self.p = subprocess.Popen([program, mode], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.pending = b""

    def write(self, data: bytes) -> int:
        self.p.stdin.write(data)
        self.p.stdin.flush()
        return len(data)

    def read_until(self, expected: bytes, size: int) -> bytes:
        end = monotonic() + 0.025
        while expected not in self.pending and len(self.pending) < size:
            left = max(0.0, end - monotonic())
            if not select.select([self.p.stdout], [], [], left)[0]:
                break
            self.pending += os.read(self.p.stdout.fileno(), 1)
        cut = self.pending.find(expected)
        n = min(size, cut + 1 if cut >= 0 else len(self.pending))
        data, self.pending = self.pending[:n], self.pending[n:]
        return data

    def close(self) -> None:
        self.p.kill()
        self.p.wait()


@pytest.fixture
def board(host):
    boards = []

    def make(mode: str) -> Board:
        boards.append(Board(host, mode))
        return boards[-1]

    yield make
    for b in boards:
        b.close()


def test_bench_against_the_locked_build(board):
    assert bench.check(board("locked"), count=5)["result"] == "bench link ok"


def test_link_drive_arm_and_recovery(board):
    s = SerialLink(board("open"))
    with pytest.raises(Fault, match="LOCKED"):
        s.command("ARM")  # No HELLO yet.
    s.stop()
    s.command("HELLO")
    s.command("ARM")
    s.command("FWD", 80)
    for i in range(5):
        s.command(f"S{i}", 950)
    s.command("MOVE", 60)
    with pytest.raises(Fault, match="STAGE"):
        s.command("MOVE", 60)
    s.stop()


def test_watchdog_latches_and_a_restart_recovers(board):
    b = board("open")
    s = SerialLink(b)
    s.command("HELLO")
    s.command("ARM")
    sleep(0.4)  # Nobody keeps the lease alive.
    with pytest.raises(Fault, match="WATCHDOG"):
        s.command("FWD", 50)
    s.stop()
    s.command("HELLO")
    # A new host process does not know the last ID.
    s = SerialLink(b)
    s.command("HELLO")
    s.command("ARM")


def test_heartbeat_keeps_the_real_lease(board):
    s = SerialLink(board("open"))
    s.start()
    s.command("HELLO")
    s.command("ARM")
    s.keepalive(1.0)
    sleep(0.8)
    s.command("LEFT", 120)
    sleep(0.7)  # The caller hangs beyond its deadline.
    with pytest.raises(Fault):
        s.command("LEFT", 50)
    s.close()
