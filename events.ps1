param([string]$Step, [datetime]$Since)
$rows = foreach ($e in Get-WinEvent -FilterHashtable @{ LogName = 'Microsoft-Windows-CodeIntegrity/Operational'; Id = 3077; StartTime = $Since } -ErrorAction SilentlyContinue) {
    $d = @{}; foreach ($x in ([xml]$e.ToXml()).Event.EventData.Data) { if ($x.Name) { $d[$x.Name] = $x.'#text' } }
    "$($d['File Name'])  started by $($d['Process Name'])  status $($d['Status'])"
}
$rows = @($rows | Where-Object { $_ -notmatch 'unsigned-[0-9a-f]{8}\.exe' })
"EVENTS $Step : $($rows.Count) refused"
$rows | Group-Object | ForEach-Object { "EVENTS   $($_.Count)x $($_.Name)" }
