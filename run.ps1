# FigHarvest 起動スクリプト (Windows 10/11)
#
# 使い方 (PowerShell):
#   powershell -ExecutionPolicy Bypass -File $HOME\Documents\FigHarvest\run.ps1
#
# ブラウザで http://localhost:8502/ を開きます。
# 停止するには Ctrl+C。

$ErrorActionPreference = "Stop"

$RepoDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$EnvName = if ($env:ENV_NAME) { $env:ENV_NAME } else { "LineFormer" }
$Port    = if ($env:PORT)     { $env:PORT }     else { "8502" }
$Address = if ($env:ADDRESS)  { $env:ADDRESS }  else { "127.0.0.1" }

$StreamlitExe = Join-Path $HOME "miniforge3\envs\$EnvName\Scripts\streamlit.exe"

if (-not (Test-Path $StreamlitExe)) {
    Write-Host "✖ Streamlit が見つかりません: $StreamlitExe" -ForegroundColor Red
    Write-Host "  install.ps1 を先に実行してください。" -ForegroundColor Red
    exit 1
}

Set-Location $RepoDir

Write-Host ""
Write-Host "▶ FigHarvest 起動中… http://${Address}:${Port}/"
Write-Host "  停止: Ctrl+C"
Write-Host ""

& $StreamlitExe run src/FigHarvest.py --server.port $Port --server.address $Address
