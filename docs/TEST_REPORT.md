# Software verification

Run on 2026-12-29 on Linux with Python 3.12, g++ and the versions in constraints.txt. The suite has not been repeated on the Windows checkout since these changes. For commands see [development](DEVELOPMENT_WORKFLOW.md) and [firmware](COMMUNICATION_PROTOCOL.md).

## Results

- python -m pytest -q passed 194 tests, including the C++ controller, sketch and serial integration tests, compiled with warnings as errors. python -m ruff check . and python -m ruff format --check . passed.
- toy_sorty.ino in its default configuration compiled for ESP32 against Arduino core 2.0.17. It was not linked or flashed. The kit configuration was not compiled, because the QD001 libraries are missing.

## Synthetic event evidence

Run python -m integration.simulate --trace and repeat with --fault followed by the case name. Duration uses the synthetic clock.

| Case | Observations | Result |
|---|---|---|
| Default | 271 frames, 75.29 s | COMPLETE. Five verified pickups in five attempts and five verified placements |
| retry | 275 frames, 79.81 s | COMPLETE. One missed grasp, then five verified pickups in six attempts |
| unreachable | 125 frames, 28.13 s | INCOMPLETE. No pickup, reasons reported |
| sag | 15 frames, 5.77 s | STOP during the first lift. Payload reported as held |
| lost_zone | 50 frames, 9.57 s | STOP with one verified pickup and no placement. Payload reported as held |

The default case also completed with five placements for 12 noise seeds, drive gains of 0.7 to 1.3, turn gains of 0.8 to 1.3, depth noise up to 5 mm, inference time up to 0.75 s and camera tilts of 45 to 60 degrees. With a minimum depth range of 0.46 or 0.47 m one toy could not be measured and the mission ended INCOMPLETE.

Zone detection depends on the camera pitch. In rendered views it found every visible zone at 60 degrees or steeper, 23 of 27 at 50, 18 of 26 at 40, 14 of 25 at 30 and 9 of 25 at 20 degrees. The missed zones were far away and only a few pixels high.

These numbers come from an idealized scene. They cannot estimate field reliability or perception accuracy.

## Not performed

No flash, physical link, camera acquisition, training, inference with a real model, model export, Pi benchmark or physical trial was performed. See [remaining tasks](REMAINING_TASKS.md).
