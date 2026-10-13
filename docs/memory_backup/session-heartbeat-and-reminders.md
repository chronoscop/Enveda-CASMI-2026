---
name: session-heartbeat-and-reminders
description: Keep the session alive with a 30-min Monitor heartbeat re-armed on every expiry, and remind the user (with the full command) when a command they should run has not been started
metadata:
  type: feedback
---

On 2026-10-09 the user told me: the conversation goes inactive after ~60 minutes, so re-activate before then (at 50–55 min) and make sure the heartbeat stays effective long-term; and if they have not run a command I gave them, remind them and give the command again.

**Why:** background monitors died once when the session ended; jobs on the pod kept running but nobody watched them, and queued follow-ups were not started.
**How to apply:** while jobs run, keep a Monitor (max 30 min) that tails the relevant logs for key events (fold results, stage ends, errors) plus an anon-memory alarm; on each expiry notice, check `screen -ls` and the logs, then re-arm immediately. If a command I gave is not running (not in `screen -ls`), repost the full command and say why it matters. Background `Bash run_in_background` waits do not survive a session end, so prefer chains that run inside `screen` on the pod. Related: [[user-runs-commands]], [[project-state-2026-10-09]].
