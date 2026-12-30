# Toy Sorty

Follow CLAUDE.md for the historical experiments. English only. Use Python 3.12, type hints and pathlib. Reuse vision/common.py, split by video and write new run directories. Keep raw assets, kit files, reports and credentials local. Respect existing work on the task branch.

Read the applicable .agents/skills/toy-sorty-*/SKILL.md via docs/SKILLS_GUIDE.md. Python owns perception and deterministic decisions. ESP32 owns bounded commands, stop and watchdog. Require independent measurements, valid calibration and verified load margins. No autonomous hardware activation from example values. No physical tests without explicit supervised commissioning.

Run python -m pytest and python -m integration.simulate. For protocol changes run tests/test_firmware.py on Linux or WSL too. Record failures and remaining physical checks. Keep the two CODEX checkpoints consistent on resumed work.
