@echo off
setlocal
title DMS - localhost:8000
cd /d "%~dp0" || exit /b 1
set "DMS_OPTION=%~1"
echo Checking DMS at http://localhost:8000/ ...
powershell.exe -NoProfile -Command ^
  "$ErrorActionPreference='Stop';" ^
  "$url='http://localhost:8000/';" ^
  "function Get-DmsStatus {" ^
  "  $req=[Net.WebRequest]::Create($url+'api/state'); $req.Proxy=$null; $req.Timeout=4000; $req.ReadWriteTimeout=4000;" ^
  "  try { $res=$req.GetResponse() } catch [Net.WebException] { if ($_.Exception.Status -eq 'ConnectFailure') { return 'offline' }; throw };" ^
  "  try { $reader=[IO.StreamReader]::new($res.GetResponseStream(),[Text.Encoding]::UTF8); $s=ConvertFrom-Json -InputObject ($reader.ReadToEnd()) } finally { $res.Close() };" ^
  "  if ($s.error) { throw $s.error }; if ($s.loading) { return 'loading' };" ^
  "  if ($null -eq $s.browser_camera) { throw 'Another service is using port 8000.' }; return 'ready' };" ^
  "$status=Get-DmsStatus; $proc=$null;" ^
  "if ($env:DMS_OPTION -eq '--check') { Write-Host ('DMS status: '+$status); exit 0 };" ^
  "if ($status -eq 'offline') {" ^
  "  Write-Host 'Starting DMS in WSL. Keep this window open. Press Ctrl+C to stop.';" ^
  "  $proc=Start-Process -FilePath wsl.exe -ArgumentList ('bash -lc '+[char]34+'exec ~/.venvs/dms/bin/python web_app.py --source data/demo_scenario.mp4 --no-loop'+[char]34) -NoNewWindow -PassThru;" ^
  "};" ^
  "$limit=(Get-Date).AddSeconds(90);" ^
  "while ($status -ne 'ready') {" ^
  "  if ($proc -and $proc.HasExited) { throw 'DMS exited during startup. Check the messages above.' };" ^
  "  if ((Get-Date) -gt $limit) { throw 'DMS startup timed out.' };" ^
  "  Start-Sleep -Seconds 1; $status=Get-DmsStatus" ^
  "};" ^
  "Write-Host ('DMS ready: '+$url); if ($env:DMS_OPTION -ne '--no-browser') { Start-Process $url };" ^
  "if ($proc) { $proc.WaitForExit(); exit $proc.ExitCode }"
if errorlevel 1 (
  echo DMS startup or runtime error.
  pause
  exit /b 1
)
