---
name: toy-sorty-hardware
description: Check kit wiring, Arduino integration and startup hazards before changing firmware.
---

Match Step 30 against the actual harness. Trace ARM_init through its servo writes and delays before considering any attach. PtpCmd returns void and can print an error after side effects. Never translate that into measured completion. Isolate drive stop and watchdog from any blocking call. Keep motion disabled until the team verifies units, power, limits and physical cutoff.

Read [the project guide](../../../docs/HARDWARE_CHECKLIST.md) for evidence and checks.
