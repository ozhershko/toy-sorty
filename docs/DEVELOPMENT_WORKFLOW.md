# Local development

Use the existing dedicated branch. Check git status, docs/CODEX_STATUS.json, docs/CODEX_PROGRESS.md and unfinished outputs before resuming. Reproduce failures with a small deterministic test. Follow the observation, decision, command, acknowledgement and independent measurement in order. Add regression coverage before broadening a fix.

From the root in Windows PowerShell with native Python 3.12 run

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --only-binary=:all: -r requirements.txt -c constraints.txt
git config core.hooksPath .githooks
& $py -m pytest -q
& $py -m ruff check .
& $py -m ruff format --check .
& $py -m integration.simulate
```

On Linux use python3.12 and .venv/bin/python. For the C++ host command see [protocol](COMMUNICATION_PROTOCOL.md). constraints.txt pins the versions that passed. The hook runs tests/test_repository.py before every commit. It rejects unexpected file types, large files, user folders, email addresses and keys. Stage files by name and never with git add -A. The C++ tests need g++ and are skipped on native Windows. Run them in WSL or in the GitHub workflow.

Keep the clone outside folders that Google Drive or OneDrive synchronizes. Drive writes desktop.ini files into .git/refs, which breaks git fetch, and it uploads local/ too.

No ROS service or network required after setup. Optional model and camera dependencies are separate. Review wheels and licenses for the destination platform. Compare traces before and after changes, inspect git diff and untracked files for private data and record evidence in docs/TEST_REPORT.md. Keep commissioning separate from software testing.

This sandbox exposes Git metadata read-only. Changes remain in the existing working tree. Any local commit requires the repository owner's normal writable Git session. Review and stage only intended public source files.
