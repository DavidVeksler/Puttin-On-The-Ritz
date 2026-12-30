param([switch]$Yes)
$ErrorActionPreference = 'Stop'
$bash = Join-Path (Split-Path (Split-Path (Get-Command git.exe).Source)) 'bin/bash.exe'
& $bash "$PSScriptRoot/deploy-cloudflare.sh"
exit $LASTEXITCODE
