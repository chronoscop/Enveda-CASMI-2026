---
name: run-commands-when-user-away
description: If the user does not respond to a command I gave (they are away, e.g. gym or sleep), run it myself; when they are back, return to giving them the commands
metadata:
  type: feedback
---

On 2026-10-09 the user said: when I give a command and they do not reply, assume they are away and execute it myself; when they come back they will interact again and we go back to the usual mode (I give commands, they run them).

**Why:** they do not want the pipeline to stall while they are away.
**How to apply:** after reminding once without a reply, run the pending pipeline commands myself (in `screen`, logs in runs/logs/). This does not cover outward actions: Kaggle uploads, submissions and git pushes still wait for their explicit yes. Related: [[user-runs-commands]], [[session-heartbeat-and-reminders]], [[git-commit-push-policy]].
