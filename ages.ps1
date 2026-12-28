$ErrorActionPreference = 'Continue'; $ProgressPreference = 'SilentlyContinue'
$d = Join-Path $env:USERPROFILE 'Downloads'; New-Item -ItemType Directory -Force $d | Out-Null
& wevtutil.exe sl 'Microsoft-Windows-SmartScreen/Debug' /e:true /q:true 2>$null
New-Item -ItemType Directory -Force C:\ss | Out-Null
foreach ($v in 'v0.1.942-beta', 'v0.1.941-beta', 'v0.1.940-beta') { foreach ($k in '', '-x64', '-ARM64') { gh release download $v -R unslothai/unsloth -p "Unsloth-Desktop-Windows$k.exe" -O "C:\ss\public-$($v.Substring(1, 7))$k.exe" } }
"NOW $((Get-Date).ToUniversalTime().ToString('MM-dd HH:mm')) UTC"
foreach ($s in Get-ChildItem C:\ss\*.exe) { foreach ($name in @($s.Name)) {
    $f = Join-Path $d $name; Copy-Item $s.FullName $f -Force
    "[ZoneTransfer]`r`nZoneId=3`r`nHostUrl=https://github.com/unslothai/unsloth/releases/download/v0.1.942-beta/$name" | Set-Content -LiteralPath $f -Stream Zone.Identifier -Encoding Ascii
    $c = (Get-AuthenticodeSignature $f).SignerCertificate; $t0 = Get-Date
    # /? would run it: only the question is wanted, so the asking process is ended after the answer is in the log.
    $p = Start-Process powershell.exe -PassThru -ArgumentList '-NoProfile', '-Command', "`$i = New-Object Diagnostics.ProcessStartInfo '$f', '/S /D=C:\none'; `$i.UseShellExecute = `$true; [void][Diagnostics.Process]::Start(`$i)"
    $e = $null
    foreach ($n in 1..20) { Start-Sleep 1; $e = Get-WinEvent -LogName 'Microsoft-Windows-SmartScreen/Debug' -Oldest -ErrorAction SilentlyContinue | Where-Object { $_.Id -eq 1000 -and $_.TimeCreated -ge $t0 -and $_.ToXml() -match [regex]::Escape((Split-Path $f -Leaf)) } | Select-Object -Last 1; if ($e) { break } }
    $x = if ($e) { (([xml]$e.ToXml()).Event.EventData.Data | Where-Object Name -eq 'Experience').'#text' } else { 'no answer' }
    "ROW $name : $x  ($($c.Issuer -replace '^CN=([^,]+).*', '$1'))"
    Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue; Get-Process | Where-Object { $_.Path -like "$d*" } | Stop-Process -Force -ErrorAction SilentlyContinue; Remove-Item $f -Force -ErrorAction SilentlyContinue
} }
