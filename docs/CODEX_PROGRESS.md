# Toy Sorty progress

Branch `codex/toy-sorty-mvp` in the verified ozhershko/toy-sorty checkout. Status **complete**. Software only. All synthetic dimensions and test observations are illustrative. No robot access or publishing.

## Completed

- Verified checkout and original project rules
- Read kit references and skill sources, created six skills and Python environment
- Defined typed contracts, simulation and locked hardware profiles, feedback pulses and bounded mission transitions
- Integrated synthetic RGB-D world, bounded FSM, load planning, arm observations, geometry and tape feedback
- Portable TS1 parser, latch, telemetry, watchdog, bench sketch and Python transports
- Implemented local detector, grouped dataset validation, class metrics, export staging, replay and calibration CLI
- Added hardware-free regression suite and fixed whole-frame depth loss plus occupied-zone avoidance
- Documented software architecture, skill workflow, kit and calibration evidence, restricted TS1 bench (now TS2), local training and external owners
- Completed all requested guides and ran the expanded test suite
- Software MVP complete and verified offline, physical commissioning remains locked
- Review fixes of 2026-12-29: TS2 link recovery and stop timer, floor-plane identity and zones, measured visibility, blind final approach, INCOMPLETE state, grasp geometry, privacy checks. 194 tests passed on Linux. Not repeated on Windows or on hardware

## Evidence

- git rev-parse, remote get-url origin, branch --show-current and status confirmed clean dedicated branch (per-command safe.directory)
- Python 3.12 venv, pip wheel install succeeded. quick_validate.py passed for all six skills, manually read.
- Read-only inventory of 8 PDFs, 6 sketches, 6 SB3 and 2 ZIPs. WSL g++ 15.2 available.
- python -m pytest -q initial collection failed as expected before integration.simulate existed
- python -m pytest -q passed 2/2 after reproducing steering overshoot and shortening simulated fine pulse. Mixed trace placed a,d,b,c,e, skipped f over 168 frames. --fault sag stopped before placement.
- WSL g++ -std=c++17 -Wall -Wextra -Werror -pedantic tests/controller_test.cpp -o .venv/controller-test and .venv/controller-test passed (C++11 rejected a default lambda argument in host test). Python pytest passed 10 tests with SimLink.
- Ad hoc simulate(load(),fault) matrix stopped on sag, drop, placement, obstacle, grasp, lost zone. Retry and transient resumed. Two-class and no-reject runs matched policy. At this stage whole-frame depth loss could complete. Fixed in the next regression pass.
- Initial expanded suite 50 passed, 2 failed (occupied zone and pending guide links). After fix, three targeted mixed/occupied tests passed and python -m ruff check . passed.
- Compiled tests/sketch_test.cpp against bench shim in WSL, observed DONE BENCH and two ERR LOCKED responses. Sample-by-sample sag injection stopped at 2.05177 synthetic seconds.
- python -m pytest -q 54 passed. python -m ruff check . and format check on 20 source/test files passed. pip check passed. CLI trace 168 frames, 5/5 synthetic placements, 40.87063 simulation seconds. Retry 5/6 picks, sag and lost_zone each stopped without placement.
- Final python -m pytest -q passed 55 tests including checked RGB-D replay with synthetic detections. python -m ruff check . and format check on 21 Python files passed. Local Markdown links checked. git diff --check passed and git status review showed no staged changes or vendor assets.

## Next actions

- Hardware team to obtain QD001 dependencies and follow docs/HARDWARE_CHECKLIST.md before a restrained bench build
- Vision team to supply private data, validate a fixed profile and train and evaluate per docs/MODEL_TRAINING_GUIDE.md
- Follow docs/REMAINING_TASKS.md for measured limits and supervised adapter validation. Git metadata is read-only here, local commits require the owner.

## Blockers and limitations

- No private dataset, trained weights, recordings or verified physical measurements in checkout
- QD001 drive and ultrasonic libraries absent, Arduino CLI not on PATH. Hardware remains disabled.
