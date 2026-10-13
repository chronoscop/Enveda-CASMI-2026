---
name: polling-cadence
description: "When only waiting for results, rely on timed monitors/heartbeats instead of frequent manual status checks"
metadata:
  node_type: memory
  type: feedback
  originSessionId: f0883f0e-d9cd-4ec5-93cf-1e6a35b32447
  modified: 2026-10-10T19:54:30.231Z
---

On 2026-10-10 (Arizona afternoon) the user noticed I was checking status very frequently while only waiting for jobs, and said: if it is just waiting for results, no need to poll so often — use timed monitoring as before (the 30-minute heartbeat Monitor plus background "until" waits that notify on completion). Frequent activity is fine when actually improving or coding something.

**Why:** frequent polling burns context and adds noise without changing outcomes.

**How to apply:** when a job is running and nothing else needs doing, arm a background wait / Monitor that fires on completion or failure and stop issuing manual checks; use the waiting time for real work (analysis, code) or stay idle. Related: [[session-heartbeat-and-reminders]], [[sequential-resources-quality-focus]].
