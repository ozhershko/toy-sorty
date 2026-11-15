# Toy Sorty — Autonomous Toy Sorting Robot

Toy Sorty is a university capstone project exploring a mobile robot that can identify, collect, and sort toys in a child’s play area. The goal is to reduce the physical effort required of adults while keeping uncertain detections out of the automatically sorted groups.

**Project Home:** [Toy Sorty — Project Home in Notion](https://app.notion.com/p/419dd5f0c83d81c59c41f715ae176f6f?pvs=204)

> **Project status:** This repository is an initial project scaffold. The hardware, sensing, and software choices below describe the proposal in the Milestone 1 report. No autonomous sorting implementation, trained model, dataset, or runnable application is included yet.

## Objectives and scope

The proposed system will recognize toy types, locate them in the play area, move to them, and place or group them by type. A low-confidence or unknown object should go to an “unsure” destination rather than be guessed.

The proposed MVP is smaller: sort two toy types plus “unsure” into three groups. It may push or otherwise move toys rather than grasp them, and it has no time limit. The longer-term goal is to handle three toy types, grasp and place them into separate bins, and operate within a reasonable time.

## Proposed system architecture

The Milestone 1 proposal describes a camera feeding images to a Raspberry Pi. A proposed YOLO object-detection model and robot control logic would run on the Pi. The Pi would send movement and manipulation commands to the ESP32 on the mobile robot and gripper. The camera would then observe the updated scene for the next decision.

```mermaid
flowchart LR
    Camera --> Pi["Raspberry Pi: YOLO + control logic"]
    Pi --> ESP32["ESP32: mobile base + gripper"]
    ESP32 --> Scene["Toy play area"]
    Scene --> Camera
```

The report mentions a depth camera as a possibility; the camera type and the method for converting detections into robot navigation targets remain to be finalized.

## Proposed hardware and software

| Area | Proposal in the report | Status |
| --- | --- | --- |
| Mobile platform and arm | Acebott QD001 with QD007 gripper/arm extension; ESP32 controller | Proposed |
| Sensors | Ultrasonic, IR, and trace sensors supplied with the platform | Proposed |
| Camera | Camera for toy images; a depth camera is under consideration | Not finalized |
| Onboard computer | Raspberry Pi for the vision model and robot control logic | Proposed |
| Toy perception | YOLO-based object detection and toy classification | Proposed; no model or dataset committed |
| Firmware | ESP32 control, expected to use Arduino-compatible tooling | Proposed; no project firmware committed |
| High-level software | Vision and robot control software on the Raspberry Pi | Proposed; interfaces and dependencies not finalized |

## Repository structure

| Directory | Intended contents |
| --- | --- |
| `docs/` | Project decisions, interface notes, and technical documentation |
| `firmware/` | ESP32 and robot-platform firmware |
| `vision/` | Image collection, toy detection/classification, and model evaluation |
| `navigation/` | Robot movement and target-location logic |
| `manipulation/` | Gripper and toy-pickup or pushing logic |
| `integration/` | Raspberry Pi, ESP32, camera, and subsystem integration |
| `tests/` | Component and end-to-end verification |

## Development setup

Clone the repository and open the project:

```bash
git clone https://github.com/ozhershko/toy-sorty.git
cd toy-sorty
```

The repository currently contains documentation and empty module directories only, so there are no build or run commands yet. When implementation begins, each module should document its board, dependencies, wiring, and run/test instructions. Do not expect a trained model, toy dataset, or operational robot from this scaffold.

## Team contribution workflow

The project team is Oz Hershkovitz and Merav Leibovitze. Each student should use their own GitHub account and commit their own work with a meaningful message, as required by the course guidelines.

1. Get repository access from the owner before pushing to this private repository.
2. Create a focused branch for your change.
3. Commit with a message that describes the change (for example, `Add camera calibration notes`).
4. Push the branch and open a pull request for review.

Set your local Git author name and email to match your own GitHub account. Do not share account credentials. The owner must grant repository access to each teammate before direct collaboration can begin.

## Evaluation plan

The report proposes measuring per-class precision and recall on held-out images under varied lighting and occlusion; end-to-end sorting accuracy and task time in mixed-toy scenes; and grasp, transport, and placement reliability across repeated trials. Proposed targets include 90–95% precision among automatically sorted toys, a 15–20% maximum rejection rate, and complete cycles in controlled trials. These are targets from the report, not achieved results.

## Project management

Use the [Notion Project Home](https://app.notion.com/p/419dd5f0c83d81c59c41f715ae176f6f?pvs=204) for the project timeline, task board, requirements tracker, and progress log. The repository is for version-controlled project files and code.
