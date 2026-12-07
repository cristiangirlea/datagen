@AGENTS.md

Claude-specific: `/check` (`.claude/skills/check/SKILL.md`) runs what CI runs. There are no
path-scoped rules or hooks yet. Permissions are in `.claude/settings.json`.
Your own notes go in `CLAUDE.local.md` (ignored).
Multi-step work: the user-level `/autonomous-delivery` skill and its `delivery-reviewer` agent
follow this file's rules.
