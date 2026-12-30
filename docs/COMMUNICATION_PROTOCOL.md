# TS2 over USB serial

TS2 replaces TS1. It adds arm frames and reports the last accepted ID with a duplicate error. A board with TS1 firmware rejects every TS2 line with FORMAT, so flash the matching build first.

Files are firmware/toy_sorty/controller.h, deadman.h, toy_sorty.ino, kit.h and integration/serial_link.py. Use 115200 8N1, printable ASCII, single spaces, LF only, at most 63 bytes before LF. Four fields per request and response.

```text
TS2 1 HELLO 0
TS2 1 ACK OK
TS2 1 DONE BENCH
TS2 2 ARM 0
TS2 2 ERR LOCKED
TS2 3 STATUS 0
TS2 3 ACK OK
TS2 3 DONE 0,0,-1
```

A request carries version, strictly increasing decimal ID 1..2147483647, operation and unsigned value. No leading zeros. After a host restart without a board reset, the first HELLO or STOP receives ERR DUP,n, where n is the last accepted ID. SerialLink continues at n+1 and repeats only that HELLO or STOP. At ID 2147483647 perform an attended reset with power to actuators isolated. No wrap, authentication, checksum or cross-boot replay protection. Use a dedicated physical serial link and discard stale queued bytes before a supervised new session. Never multiplex vendor prints.

| Operation | Value | Controller action |
|---|---|---|
| STOP | 0 | Immediately request drive stop and latch. Also aborts any active pulse |
| HELLO | 0 | Stop, disarm and establish a new handshake |
| ARM | 0 | Explicit enable after HELLO only if local safety is valid. This is a drive enable |
| PING | 0 | Refresh the enabled controller's 300 ms lease |
| STATUS | 0 | Report armed,busy,range_mm. -1 means unavailable. Does not refresh lease |
| FWD, BACK | 1..120 | Forward or reverse in base X for a bounded number of milliseconds |
| LEFT, RIGHT | 1..120 | Positive or negative base yaw pulse in milliseconds |
| S0..S4 | 0..1800 | Stage one servo setpoint in tenths of a degree: base, shoulder, elbow, wrist, claw. Moves nothing |
| MOVE | 10..200 | Apply all five staged setpoints together and hold for this many milliseconds |

MOVE needs ARM, a separate arm interlock, all five setpoints and a known reference position for every servo. It rejects a change above 2 tenths of a degree per millisecond. The errors are LOCKED, STAGE, REF and RATE. Every error, STOP and HELLO clears the staged setpoints. STOP freezes the servos at their setpoint and never opens the claw. manipulation/servo.py converts a checked plan into these frames and refuses to run without a measured servo map. Both sketch builds report no interlock and no reference, so every MOVE fails.

ACK indicates parser acceptance. DONE OK ends a command or signals that the pulse timer caused a stop request. No wheel displacement, pose, grip or placement measurement is implied. The bench build returns DONE BENCH on non-status completions so SerialLink cannot report a simulated stop as hardware success. It never touches motor pins. The optional TOY_SORTY_KIT adapter calls drive.Init and Move(Stop,0) at boot and on stop. Both builds hard-lock ARM. Servo frames are refused as well.

ERR with FORMAT, DUP,n, RANGE, OP, LOCKED, STAGE, REF, RATE, DRIVER, SENSOR, TIMER or WATCHDOG stops and latches. An unparseable ID or unsolicited idle watchdog event uses ID 0. Overflow or nonprintable input discards through LF. Interrupted pulses receive no later success. Only a new HELLO then explicit ARM may re-enable after a fault. Never resend motion on timeout. Only STOP and HELLO may be repeated, once and with a new ID. A new HELLO also stops on reconnect. Cable loss without a new packet relies on pulse end and watchdog.

SerialLink accepts one transaction at a time with 240 ms overall timeout and bounded reads/writes. It locks on invalid sequencing or I/O failure, sends STOP and reads its reply, so the next request starts clean. STOP and HELLO skip boot text, late replies and ID 0 events. Any other request treats them as a fault. SerialLink.open waits for three quiet seconds, because the vendor arm library blocks for 2.5 s at startup. An unconfirmed stop requires operator intervention. A background thread sends PING every 100 ms while the controller is armed. It shares one lock with all other requests, so a STOP can wait for the running transaction, at most 240 ms. A pulse starts with a fresh PING.

The heartbeat must not hide a hung mission. Mission calls keepalive(step_s) on every step and extends it for an arm path. After that deadline the pings end and the watchdog latches the controller. A failed PING is reported at the next keepalive. The integrator must still bound serial backpressure and measure timing under load. SimLink models the same deadline on the synthetic clock. C++ tests exercise byte framing.

The loop polls before every received byte and limits each batch. Timer expiry in the loop is cooperative. Serial writes, driver calls, ESP32 scheduling and blocked vendor functions can delay it. For that case deadman.h arms a one-shot esp_timer 20 ms beyond each pulse. It stops the drive from another task, and the pulse then ends with ERR TIMER. The loop watchdog resets a board that stays blocked for seconds. The drive stop used by the timer must be short and safe to call from another task. Verify this when the QD001 library is available. PtpCmd can occupy about 1.5 s in delays alone. A separate independently verified stop path and physical cutoff are required before any actuation.

## Verification from checkout root

Use a Linux shell or WSL in the same checkout after creating .venv.

```sh
python -m pytest -q tests/test_firmware.py  # builds and runs everything below
g++ -std=c++17 -Wall -Wextra -Werror -pedantic tests/controller_test.cpp -o .venv/controller-test
.venv/controller-test
g++ -std=c++17 -Wall -Wextra -Werror -pedantic -Itests/bench tests/sketch_test.cpp -o .venv/sketch-test
.venv/sketch-test
```

For a separate **human-operated** Arduino build install the matching board package and Arduino CLI in a team-approved toolchain. Select the exact board from the PCB and kit documentation. The environment variables below must be set by the operator. The first build is bench-only. Compile the optional kit variant separately after privately installing the reviewed libraries. Do not upload it until startup, power and stop are independently validated.

```powershell
arduino-cli board listall esp32
arduino-cli compile --fqbn $env:TOY_FQBN --output-dir firmware/build/bench firmware/toy_sorty
arduino-cli compile --fqbn $env:TOY_FQBN --libraries $env:TOY_LIBS --build-property "compiler.cpp.extra_flags=-DTOY_SORTY_KIT" --output-dir firmware/build/kit firmware/toy_sorty
```

Only for a later supervised serial bench with all motors and servos disconnected, verify board and port, then manually run

```powershell
arduino-cli upload --fqbn $env:TOY_FQBN --port $env:TOY_PORT --input-dir firmware/build/bench firmware/toy_sorty
```

Then check the link with the bench tool. SerialLink deliberately refuses DONE BENCH, so it cannot be used for this step.

```powershell
python -m integration.bench --port $env:TOY_PORT --actuators-disconnected
```

The tool discards boot text, sends HELLO first and stops unless the bench build identifies itself. It then checks STATUS, a refused ARM, a duplicate ID, a malformed line and STOP, and reports round-trip times. It never sends a drive command. Any other firmware may interpret serial text as motion, so motors and servos must be disconnected. If the board does not reset when the port opens, pass the last used ID with --last-id. The tool prints this ID after a failure too. A pass covers the serial link only.

Verify the transcript above and keep physical motion disabled. See [hardware evidence and checklist](HARDWARE_CHECKLIST.md).
