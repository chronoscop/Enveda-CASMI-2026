---
name: commit-no-claude-trailer
description: "Commit messages must not carry a Claude co-author trailer or any Claude attribution (user request 2026-10-08)"
metadata:
  type: feedback
---

On 2026-10-08 the user asked: when committing, do not add Claude as an author ("Co-Authored-By: Claude …" or similar) — just commit. This overrides the harness's default attribution lines. The five commits c3feb25..e28d661 were already pushed with the trailer; history was not rewritten (it would need a force push).

**Why:** the user wants the repository history to show only their own authorship.
**How to apply:** plain commit messages (subject + body), no Co-Authored-By trailer, no "Generated with Claude" lines, in commits and PR descriptions. Related: [[git-commit-push-policy]].
