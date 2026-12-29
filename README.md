# Toy Sorty — Autonomous Toy Sorting Robot

Toy Sorty is a university capstone project exploring a mobile robot that can identify, collect, and sort toys in a child’s play area. The goal is to reduce the physical effort required of adults while keeping uncertain detections out of the automatically sorted groups.

**Project Home:** [Toy Sorty — Project Home in Notion](https://app.notion.com/p/419dd5f0c83d81c59c41f715ae176f6f?pvs=204)

**Software MVP, simulation only.** The repository includes a deterministic RGB-D sorting simulator, optional local YOLO and camera adapters, calibration and motion planning tools, and a locked ESP32 serial bench sketch. There is no validated physical autonomous mode. All values in configs/simulation.yaml are illustrative. The historical V1 detector results have a separate scope.

## Quick start

From the checkout root in PowerShell with native Python 3.12 run

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --only-binary=:all: -r requirements.txt -c constraints.txt
& $py -m pytest -q
& $py -m integration.simulate
& $py -m integration.simulate --fault sag --trace
```

The last command deliberately stops with exit code 2. Exit code 3 means that the search ended with unsorted toys. On Linux use python3.12 and .venv/bin/python. No robot, weights, ROS installation or network access is needed for simulation after dependency setup.

The default scene has three known classes, an unsure zone, partial occlusion, a low-confidence toy, an unknown label and a detection below the confidence floor. The controller re-observes between short pulses, checks the entire arm path, verifies pickup and placement, then scans again. Completion can include objects that the policy leaves alone. See [integration and two-class setup](docs/INTEGRATION_GUIDE.md) and [measured software results](docs/TEST_REPORT.md).

## Project map

| Area | Implementation and evidence |
|---|---|
| High-level control | integration/ contracts, state machine, serial, simulation and [architecture](docs/ARCHITECTURE.md) |
| Perception | vision/ with [model workflow](docs/MODEL_TRAINING_GUIDE.md), [calibration](docs/CALIBRATION_GUIDE.md) and [historic results](vision/README_RESULTS.md) |
| Mobility and arm | navigation/ visual steering and tape, manipulation/ load checks and fault recovery |
| ESP32 | firmware/toy_sorty/ and [protocol, build and supervised upload](docs/COMMUNICATION_PROTOCOL.md) |
| Testing and commissioning | tests/, [kit checklist](docs/HARDWARE_CHECKLIST.md), [external work](docs/REMAINING_TASKS.md), [roadmap](docs/ROADMAP.md) |
| Development | [workflow](docs/DEVELOPMENT_WORKFLOW.md), [skills](docs/SKILLS_GUIDE.md), [progress](docs/CODEX_PROGRESS.md) |

This repository is public. Keep recordings, datasets, model files, credentials, reports, calibration captures and vendor materials private. Use local/ for private setup. Never overwrite historical runs.

## Team contribution workflow

The project team is Oz Hershkovitz and Merav Leibovitze. Each student should use their own GitHub account and commit their own work with a meaningful message, as required by the course guidelines.

1. Get repository access from the owner before pushing to this public repository.
2. Create a focused branch for your change.
3. Commit with a message that describes the change (for example, `Add camera calibration notes`).
4. Push the branch and open a pull request for review.

Set your local Git author name and email to match your own GitHub account. Do not share account credentials. The owner must grant repository access to each teammate before direct collaboration can begin.

## Evaluation plan

The report proposes measuring per-class precision and recall on held-out images under varied lighting and occlusion; end-to-end sorting accuracy and task time in mixed-toy scenes; and grasp, transport, and placement reliability across repeated trials. Proposed targets include 90–95% precision among automatically sorted toys, a 15–20% maximum rejection rate, and complete cycles in controlled trials. These are targets from the report, not achieved results.

## Project management

Use the [Notion Project Home](https://app.notion.com/p/419dd5f0c83d81c59c41f715ae176f6f?pvs=204) for the project timeline, task board, requirements tracker, and progress log. The repository is for version-controlled project files and code.
