# Runs the Codex CLI bundled with the Codex VS Code extension (openai.chatgpt).
# Finds the newest installed extension version, so it keeps working after updates.
# Usage: .\tools\codex.ps1 <any codex arguments>, e.g. .\tools\codex.ps1 exec "task"
$ext = Get-ChildItem "$env:USERPROFILE\.vscode\extensions" -Directory -Filter 'openai.chatgpt-*' |
    Sort-Object LastWriteTime -Descending |
    ForEach-Object { Join-Path $_.FullName 'bin\windows-x86_64\codex.exe' } |
    Where-Object { Test-Path $_ } |
    Select-Object -First 1
if (-not $ext) { Write-Error 'codex.exe not found: is the Codex VS Code extension installed?'; exit 1 }
# Forward piped input (e.g. a task file) to codex's stdin.
$piped = @($input)
if ($piped.Count) { ($piped -join "`n") | & $ext @args } else { & $ext @args }
exit $LASTEXITCODE
