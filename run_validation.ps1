$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
& python (Join-Path $repoRoot "tools\verify_repository.py")
exit $LASTEXITCODE
