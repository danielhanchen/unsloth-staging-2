param([string]$Tag, [string]$Name)
$ErrorActionPreference = 'Continue'; $ProgressPreference = 'SilentlyContinue'
$d = Join-Path $env:USERPROFILE 'Downloads'; New-Item -ItemType Directory -Force $d, report | Out-Null
gh release download $Tag -R unslothai/unsloth -p $Name -D $d --clobber
$f = Join-Path $d $Name
"[ZoneTransfer]`r`nZoneId=3`r`nHostUrl=https://github.com/unslothai/unsloth/releases/download/$Tag/$Name" | Set-Content -LiteralPath $f -Stream Zone.Identifier -Encoding Ascii
'SmartScreen settings:'; (Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Explorer' -Name SmartScreenEnabled -ErrorAction SilentlyContinue).SmartScreenEnabled
Get-ItemProperty 'HKLM:\SOFTWARE\Policies\Microsoft\Windows\System' -ErrorAction SilentlyContinue | Select-Object EnableSmartScreen, ShellSmartScreenLevel | Format-List
(Get-CimInstance Win32_OperatingSystem).Caption; "signature $((Get-AuthenticodeSignature $f).Status)"
& wevtutil.exe sl 'Microsoft-Windows-SmartScreen/Debug' /e:true /q:true 2>$null
$before = Get-Process | ForEach-Object Id
$t0 = Get-Date
# In a process of its own: ShellExecute returns only when the question is answered.
$p = Start-Process powershell.exe -PassThru -WindowStyle Hidden -ArgumentList '-NoProfile', '-Command', "`$i = New-Object Diagnostics.ProcessStartInfo '$f', '/S'; `$i.UseShellExecute = `$true; try { `$x = [Diagnostics.Process]::Start(`$i); 'started ' + `$x.Id | Set-Content '$PWD\report\start.txt'; `$x.WaitForExit(); 'exit ' + `$x.ExitCode | Add-Content '$PWD\report\start.txt' } catch { `$_.Exception.Message | Set-Content '$PWD\report\start.txt' }"
Add-Type -AssemblyName System.Windows.Forms, System.Drawing
foreach ($n in 1..6) {
    Start-Sleep 10
    "--- $([int]((Get-Date) - $t0).TotalSeconds) s: $(Get-Content report\start.txt -ErrorAction SilentlyContinue)"
    Get-Process | Where-Object { $_.Id -notin $before -or $_.MainWindowTitle } | ForEach-Object { "  $($_.ProcessName) $($_.Id) '$($_.MainWindowTitle)'" }
    try {
        $b = [Windows.Forms.SystemInformation]::VirtualScreen; $m = New-Object Drawing.Bitmap $b.Width, $b.Height; $g = [Drawing.Graphics]::FromImage($m)
        $g.CopyFromScreen($b.Location, [Drawing.Point]::Empty, $b.Size); $m.Save("$PWD\report\screen$n.png"); $g.Dispose(); $m.Dispose()
    } catch { "  no screenshot: $($_.Exception.Message)" }
    if ($p.HasExited) { break }
}
Get-WinEvent -LogName 'Microsoft-Windows-SmartScreen/Debug' -Oldest -ErrorAction SilentlyContinue | Select-Object -Last 20 | ForEach-Object { "SmartScreen event $($_.Id): $($_.Message)" }
Get-ChildItem "$env:LOCALAPPDATA" -Filter 'Unsloth*' -Directory | ForEach-Object FullName
