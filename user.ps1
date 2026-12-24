param([string]$Tag, [string]$Name)
$ErrorActionPreference = 'Continue'; $ProgressPreference = 'SilentlyContinue'
$d = 'C:\look'; New-Item -ItemType Directory -Force $d, report | Out-Null
& icacls.exe $d /grant 'Users:(OI)(CI)F' | Out-Null
gh release download $Tag -R unslothai/unsloth -p $Name -D $d --clobber
$f = Join-Path $d $Name
"[ZoneTransfer]`r`nZoneId=3`r`nReferrerUrl=https://github.com/`r`nHostUrl=https://github.com/unslothai/unsloth/releases/download/$Tag/$Name" | Set-Content -LiteralPath $f -Stream Zone.Identifier -Encoding Ascii
& wevtutil.exe sl 'Microsoft-Windows-SmartScreen/Debug' /e:true /q:true 2>$null
"SAC state $((Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\CI\Policy').VerifiedAndReputablePolicyState)  UAC $((Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Policies\System').EnableLUA)"
# An ordinary user, not the built-in administrator of the runner.
$pw = [guid]::NewGuid().ToString('N') + 'aA1!'; $sec = ConvertTo-SecureString $pw -AsPlainText -Force
New-LocalUser -Name lookuser -Password $sec -AccountNeverExpires | Out-Null; Add-LocalGroupMember -Group Users -Member lookuser -ErrorAction SilentlyContinue
$cred = New-Object Management.Automation.PSCredential 'lookuser', $sec
Set-Content C:\look\go.ps1 "`$i = New-Object Diagnostics.ProcessStartInfo '$f'; `$i.UseShellExecute = `$true; 'user ' + [Environment]::UserName | Set-Content C:\look\start.txt; try { `$x = [Diagnostics.Process]::Start(`$i); 'started ' + `$x.Id | Add-Content C:\look\start.txt } catch { `$_.Exception.Message | Add-Content C:\look\start.txt }"
Get-Process WindowsTerminal, hosted-compute-agent -ErrorAction SilentlyContinue | Out-Null
$p = Start-Process powershell.exe -PassThru -Credential $cred -WorkingDirectory C:\look -ArgumentList '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', 'C:\look\go.ps1'
. ./wins.ps1
foreach ($n in 1..4) {
    Start-Sleep 8
    "--- $n $((Get-Content C:\look\start.txt -ErrorAction SilentlyContinue) -join ' | ')"
    [Wins]::All() | Where-Object { $_ -notmatch 'DummyDWM|EdgeUi' } | ForEach-Object { "  window $_" }
    try { $b = [Windows.Forms.SystemInformation]::VirtualScreen; $m = New-Object Drawing.Bitmap $b.Width, $b.Height; $g = [Drawing.Graphics]::FromImage($m); $g.CopyFromScreen($b.Location, [Drawing.Point]::Empty, $b.Size); $m.Save("$PWD\report\screen$n.png"); $g.Dispose(); $m.Dispose() } catch { "  no screenshot: $($_.Exception.Message)" }
}
Get-WinEvent -LogName 'Microsoft-Windows-SmartScreen/Debug' -Oldest -ErrorAction SilentlyContinue | Where-Object Id -eq 1000 | ForEach-Object { "SmartScreen event: " + ((([xml]$_.ToXml()).Event.EventData.Data | Where-Object { $_.Name -in 'FilePath', 'Enforcement', 'Experience', 'Sid' } | ForEach-Object { "$($_.Name)=$($_.'#text')" }) -join '; ') }
