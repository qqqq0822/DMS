param([switch]$Stop)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$cli = @('D:\Program Files\Tailscale\tailscale.exe','C:\Program Files\Tailscale\tailscale.exe') |
    Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
if (!$cli) { throw 'Tailscale is not installed. Install it first, then sign in.' }
$access = Join-Path $root 'data\remote-user.txt'
$target = 'http://127.0.0.1:8000'
$existing = & $cli serve status --json | ConvertFrom-Json
if ($LASTEXITCODE -ne 0) { throw 'Cannot check Tailscale Serve status.' }
if ($Stop) {
    if (Test-Path -LiteralPath $access) {
        Set-Content -LiteralPath $access -Value '' -Encoding utf8
        foreach ($entry in $existing.Web.PSObject.Properties) {
            if ($entry.Name -match ':(443|8443)$' -and $entry.Value.Handlers.'/'.Proxy -eq $target) {
                $port = $Matches[1]
                & $cli serve --https=$port --set-path=/ off
            }
        }
    }
    return
}
$status = & $cli status --json | ConvertFrom-Json
if ($status.BackendState -ne 'Running') {
    throw 'Please sign in to Tailscale on the host first.'
}
$uid = [string]$status.Self.UserID
$user = $status.User.$uid.LoginName
if (!$user) { throw 'No personal Tailscale account detected.' }
$dns = $status.Self.DNSName.TrimEnd('.')
try {
    $api = Invoke-RestMethod "$target/openapi.json" -TimeoutSec 5
    if (!$api.paths.'/api/camera/start') { throw 'DMS camera endpoint missing.' }
} catch {
    throw 'Start the DMS service on 127.0.0.1:8000 before enabling private access.'
}
if ($existing.AllowFunnel) { throw 'Check existing public sharing before enabling private DMS access.' }
if ($existing.TCP.'443' -and $existing.Web."${dns}:443".Handlers.'/'.Proxy -ne $target) {
    throw 'Port 443 is already reserved for another Tailscale service.'
}
Set-Content -LiteralPath $access -Value $user -Encoding utf8
& $cli serve --bg --https=443 $target
if ($LASTEXITCODE -ne 0) { throw 'Serve is not ready. Check Tailscale HTTPS settings.' }
Write-Output "DMS private address: https://${dns}/"
Write-Output 'Use the same personal Tailscale login on the camera computer.'
