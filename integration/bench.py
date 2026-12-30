"""Serial check for the locked bench firmware. Never sends a drive command."""

import argparse
import json
from statistics import median
from time import monotonic

from integration.contracts import Fault
from integration.serial_link import Stream, encode, settle

LIMIT_S = 0.24  # Host transaction timeout in docs/COMMUNICATION_PROTOCOL.md.


def exchange(stream: Stream, request: bytes, replies: list[bytes]) -> float:
    """Send one line, require these exact reply lines and return the elapsed seconds."""
    start = monotonic()
    if stream.write(request) != len(request):
        raise OSError("partial serial write")
    for expected in replies:
        line = b""
        while not line.endswith(b"\n"):
            if len(line) >= 64 or monotonic() - start > LIMIT_S:
                raise Fault(f"timeout or overflow, expected {expected!r}, received {line!r}")
            line += stream.read_until(b"\n", 64 - len(line))
        if line != expected:
            raise Fault(f"expected {expected!r}, received {line!r}")
    return monotonic() - start


class BenchFault(Fault):
    """Carries the last ID used, because a board that was not reset still remembers it."""

    def __init__(self, message: str, last_id: int):
        super().__init__(message)
        self.last_id = last_id


def check(stream: Stream, last_id: int = 0, count: int = 50) -> dict:
    if count < 1:
        raise ValueError("count")
    seq = last_id + 1

    def done(op: str, detail: str) -> float:
        replies = [f"TS2 {seq} ACK OK\n".encode(), f"TS2 {seq} DONE {detail}\n".encode()]
        return exchange(stream, encode(seq, op), replies)

    try:
        # Identify the bench build before sending anything else.
        done("HELLO", "BENCH")
        times = []
        for _ in range(count):
            seq += 1
            times.append(done("STATUS", "0,0,-1"))
        seq += 1
        exchange(stream, encode(seq, "ARM"), [f"TS2 {seq} ERR LOCKED\n".encode()])
        exchange(stream, encode(seq, "STATUS"), [f"TS2 {seq} ERR DUP,{seq}\n".encode()])
        exchange(stream, b"not a command\n", [b"TS2 0 ERR FORMAT\n"])
        seq += 1
        done("STOP", "BENCH")
    except (Fault, OSError) as exc:
        raise BenchFault(str(exc), seq) from exc
    return {
        "result": "bench link ok",
        "last_id": seq,
        "round_trips": count,
        "median_ms": round(median(times) * 1000, 2),
        "max_ms": round(max(times) * 1000, 2),
    }


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port", required=True)
    cli.add_argument("--last-id", type=int, default=0)
    cli.add_argument("--count", type=int, default=50)
    cli.add_argument(
        "--actuators-disconnected",
        action="store_true",
        required=True,
        help="confirm that motors and servos are physically disconnected",
    )
    args = cli.parse_args()
    if args.last_id < 0 or args.count < 1:
        cli.error("use a nonnegative last ID and a positive count")

    import serial

    last_id = args.last_id
    try:
        with serial.Serial(args.port, 115200, timeout=0.025, write_timeout=0.05) as stream:
            print(json.dumps({"discarded_boot_text": settle(stream)}))
            print(json.dumps(check(stream, last_id, args.count)))
    except (Fault, OSError) as exc:  # SerialException is an OSError.
        last_id = getattr(exc, "last_id", last_id)
        print(json.dumps({"result": "failed", "reason": str(exc), "last_id": last_id}))
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
