import pytest

from integration import bench
from integration.contracts import Fault


class Board:
    """Replies like the locked sketch, or like another build through `done`."""

    def __init__(self, done="BENCH", boot=()):
        self.done, self.out, self.sent, self.last = done, list(boot), [], 0

    def read_until(self, *args):
        return self.out.pop(0) if self.out else b""

    def close(self):
        pass

    def write(self, data):
        self.sent.append(data)
        fields = data.decode().split()
        if fields[0] != "TS2":
            self.out.append(b"TS2 0 ERR FORMAT\n")
            return len(data)
        seq, op = int(fields[1]), fields[2]
        if seq <= self.last or op == "ARM":
            why = f"DUP,{self.last}" if seq <= self.last else "LOCKED"
            self.out.append(f"TS2 {seq} ERR {why}\n".encode())
        else:
            detail = "0,0,-1" if op == "STATUS" else self.done
            self.out += [f"TS2 {seq} ACK OK\n".encode(), f"TS2 {seq} DONE {detail}\n".encode()]
        self.last = max(self.last, seq)
        return len(data)


def test_bench_link():
    board = Board(boot=[b"ets Jul 29 2019 12:21:46\r\n", b"rst:0x1\r\n"])
    assert bench.settle(board, quiet=0.01) == ["ets Jul 29 2019 12:21:46", "rst:0x1"]
    result = bench.check(board, count=3)
    assert result["result"] == "bench link ok" and result["last_id"] == 6
    sent = b"".join(board.sent)
    assert not any(op in sent for op in (b"FWD", b"BACK", b"LEFT", b"RIGHT"))
    assert board.sent[-1] == b"TS2 6 STOP 0\n"
    with pytest.raises(Fault, match="DUP"):
        bench.check(board)
    assert bench.check(board, last_id=6, count=1)["last_id"] == 10


def test_other_firmware_gets_one_line_only():
    for board in (Board(done="OK"), Board(boot=[b"Please enter the angles\n"])):
        with pytest.raises(Fault):
            bench.check(board)
        assert board.sent == [b"TS2 1 HELLO 0\n"]


def test_silent_or_noisy_port(monkeypatch):
    monkeypatch.setattr(bench, "LIMIT_S", 0.01)
    board = Board()
    board.write = len
    with pytest.raises(Fault, match="timeout"):
        bench.check(board)
    board.read_until = lambda *args: b"12\n"
    with pytest.raises(Fault, match="quiet"):
        bench.settle(board, limit=0.01)


def test_failure_reports_the_last_id():
    board = Board()
    original = board.write

    def refuse_status(data):
        if b" 3 STATUS" in data:
            board.out.append(b"TS2 3 ERR LOCKED\n")
            return len(data)
        return original(data)

    board.write = refuse_status
    with pytest.raises(bench.BenchFault) as caught:
        bench.check(board, count=5)
    assert caught.value.last_id == 3


def test_missing_port_is_a_message(monkeypatch, capsys):
    argv = ["bench", "--port", "/no/such/port", "--last-id", "9", "--actuators-disconnected"]
    monkeypatch.setattr("sys.argv", argv)
    with pytest.raises(SystemExit) as caught:
        bench.main()
    out = capsys.readouterr().out
    assert caught.value.code == 2 and '"failed"' in out and '"last_id": 9' in out


def test_requires_isolation_flag(monkeypatch):
    monkeypatch.setattr("sys.argv", ["bench", "--port", "unused"])
    with pytest.raises(SystemExit):
        bench.main()
