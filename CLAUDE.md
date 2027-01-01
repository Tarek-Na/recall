# CLAUDE.md (repository root)

Project overview and the rules shared with Codex are in `AGENTS.md`. Perception rules are in `Project-Alzheimer/CLAUDE.md`.

## Working with Codex: Claude plans, Codex implements

Codex runs through the CLI bundled with its VS Code extension: `.\tools\codex.ps1` finds the current `codex.exe`.

1. **Plan.** Read the code, agree the task with the user, then write `.handoff/NNN-slug.task.md`: Goal, Files in scope, Constraints (cite the rules that apply), Done when (exact commands).
2. **Ask** the user before dispatching each task.
3. **Dispatch** from the repository root:
   ```powershell
   Get-Content .handoff\NNN-slug.task.md -Raw | .\tools\codex.ps1 exec -s workspace-write -C . -o .handoff\NNN-slug.result.md -
   ```
   Use `run_in_background` for long tasks.
4. **Review.** Read the result file and `git diff`, and run the Done-when commands myself. Do not trust the report alone.
5. **Correct** if needed, in the same Codex session:
   `.\tools\codex.ps1 exec resume --last "<specific corrections>"`
6. **Report** to the user: what changed, test results, what is still unverified. Committing is the user's call.

Keep one task in flight at a time, and do not edit the files Codex is working on while it runs.
