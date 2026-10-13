---
name: user-timezone-arizona
description: "The user is at ASU and uses Arizona time (MST, UTC-7, no daylight saving); every time in a report must be Arizona time, never UTC"
metadata:
  node_type: memory
  type: user
  originSessionId: f0883f0e-d9cd-4ec5-93cf-1e6a35b32447
  modified: 2026-10-11T21:19:33.960Z
---

On 2026-10-09 the user said they are at ASU (Arizona State University), so their clock is Arizona time: MST, UTC−7 all year (Arizona does not observe daylight saving). The pod and logs use UTC. On 2026-10-10 and again on 2026-10-11 they had to remind me ("please use arizona time to report") after I reported UTC times.

**How to apply:** convert EVERY time I tell the user to Arizona time (UTC−7): ETAs, start/finish times, "submitted at", log timestamps — e.g. 21:20 UTC = 14:20 Arizona, 05:10 UTC = 22:10 the previous evening. Only docs/experiments.md rows stay in UTC (label them). They write in Chinese; "明早" means their Arizona morning. Related: [[user-runs-commands]], [[periodic-result-reports]].
