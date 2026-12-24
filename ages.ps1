$ErrorActionPreference = 'Continue'; $ProgressPreference = 'SilentlyContinue'
$d = Join-Path $env:USERPROFILE 'Downloads'; New-Item -ItemType Directory -Force $d | Out-Null
& wevtutil.exe sl 'Microsoft-Windows-SmartScreen/Debug' /e:true /q:true 2>$null
$all = gh release list -R unslothai/unsloth -L 80 --json tagName,publishedAt | ConvertFrom-Json | Where-Object tagName -Match '^v0\.1\.9\d\d-beta$|^v0\.1\.[78]\d\d-beta$' | Select-Object -First 2
foreach ($r in $all) { foreach ($name in 'Unsloth-Desktop-Windows-x64.exe', 'Unsloth-Desktop-Windows.exe', 'Unsloth-Desktop-Windows-ARM64.exe') {
    $f = Join-Path $d "$($r.tagName)-$name"
    gh release download $r.tagName -R unslothai/unsloth -p $name -O $f --clobber 2>$null
    if (-not (Test-Path $f)) { "ROW $($r.tagName) $name : no such file"; continue }
    "[ZoneTransfer]`r`nZoneId=3`r`nHostUrl=https://github.com/unslothai/unsloth/releases/download/$($r.tagName)/$name" | Set-Content -LiteralPath $f -Stream Zone.Identifier -Encoding Ascii
    $c = (Get-AuthenticodeSignature $f).SignerCertificate; $t0 = Get-Date
    # /? would run it: only the question is wanted, so the asking process is ended after the answer is in the log.
    $p = Start-Process powershell.exe -PassThru -ArgumentList '-NoProfile', '-Command', "`$i = New-Object Diagnostics.ProcessStartInfo '$f', '/S /D=C:\none'; `$i.UseShellExecute = `$true; [void][Diagnostics.Process]::Start(`$i)"
    $e = $null
    foreach ($n in 1..20) { Start-Sleep 1; $e = Get-WinEvent -LogName 'Microsoft-Windows-SmartScreen/Debug' -Oldest -ErrorAction SilentlyContinue | Where-Object { $_.Id -eq 1000 -and $_.TimeCreated -ge $t0 -and $_.ToXml() -match [regex]::Escape((Split-Path $f -Leaf)) } | Select-Object -Last 1; if ($e) { break } }
    $x = if ($e) { (([xml]$e.ToXml()).Event.EventData.Data | Where-Object Name -eq 'Experience').'#text' } else { 'no answer' }
    "ROW $($r.tagName) $($r.publishedAt.ToString('MM-dd HH:mm')) $name : $x  ($($c.Issuer -replace '^CN=([^,]+).*', '$1'))"
    Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue; Get-Process | Where-Object { $_.Path -like "$d*" } | Stop-Process -Force -ErrorAction SilentlyContinue; Remove-Item $f -Force -ErrorAction SilentlyContinue
} }
