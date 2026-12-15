# Starts the real gui-uv.bat (the way a Windows user does), waits for the GUI to answer,
# checks that it is the right GUI (v2 or --classic) and the console printed its ready line,
# then kills the whole process tree. Prints the log when anything fails.
#   pwsh .github/scripts/check-gui-start.ps1 -Gui v2 -Port 7861
#   pwsh .github/scripts/check-gui-start.ps1 -Gui classic -Port 7862
param(
    [Parameter(Mandatory)][ValidateSet('v2', 'classic')][string]$Gui,
    [Parameter(Mandatory)][int]$Port,
    # The first `uv run` may sync the environment before the GUI starts.
    [int]$TimeoutSec = 240
)

$ErrorActionPreference = 'Stop'

# Each GUI has a tab the other lacks (a tab label is a "label" prop in Gradio's /config).
$tabOnlyInV2 = '"label"\s*:\s*"Queue"'
$tabOnlyInClassic = '"label"\s*:\s*"Dreambooth"'
if ($Gui -eq 'v2') {
    $require = $tabOnlyInV2; $forbid = $tabOnlyInClassic; $flags = ''
} else {
    $require = $tabOnlyInClassic; $forbid = $tabOnlyInV2; $flags = '--classic'
}

$tmp = if ($env:RUNNER_TEMP) { $env:RUNNER_TEMP } else { $env:TEMP }
$log = Join-Path $tmp "gui-$Gui.log"
Remove-Item $log -ErrorAction SilentlyContinue
$url = "http://127.0.0.1:$Port"

$ok = $false
$proc = $null
try {
    # cmd does the redirect, so stdout and stderr land in one file in order. /s strips only the
    # outer quotes, so the quoted log path survives a temp folder with spaces.
    $argLine = "/d /s /c `".\gui-uv.bat $flags --listen 127.0.0.1 --server_port $Port --headless > `"$log`" 2>&1`""
    Write-Host "Starting: cmd.exe $argLine"
    $proc = Start-Process -FilePath cmd.exe -ArgumentList $argLine -PassThru -WindowStyle Hidden
    $null = $proc.Handle  # keeps ExitCode readable

    # Poll /config, the page's server-side description of the app (tabs, labels).
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    $config = $null
    while (-not $config) {
        if ($proc.HasExited) { throw "gui-uv.bat exited (code $($proc.ExitCode)) before the GUI answered." }
        if ((Get-Date) -gt $deadline) { throw "The GUI did not answer at $url/config within $TimeoutSec s." }
        try {
            $r = Invoke-WebRequest "$url/config" -UseBasicParsing -TimeoutSec 5
            if ($r.StatusCode -eq 200) { $config = [string]$r.Content }
        } catch {
            Start-Sleep -Seconds 3
        }
    }
    Write-Host "The GUI answered at $url/config ($($config.Length) bytes)."

    if ($config -cnotmatch $require) { throw "$Gui GUI: /config has no tab matching $require." }
    if ($config -cmatch $forbid) { throw "$Gui GUI: /config has a tab matching $forbid, which belongs to the other GUI." }

    # The ready line (#3699) comes just after the server answers; give the console a moment.
    $readyDeadline = (Get-Date).AddSeconds(30)
    $ready = $false
    while (-not $ready) {
        $text = Get-Content $log -Raw -ErrorAction SilentlyContinue
        if ($text -cmatch 'The GUI is ready: open ') { $ready = $true; break }
        if ((Get-Date) -gt $readyDeadline) { throw "The log has no 'The GUI is ready' line." }
        Start-Sleep -Seconds 1
    }
    Write-Host "$Gui GUI OK: right tabs, ready line printed."
    $ok = $true
} catch {
    Write-Host "::error::$($_.Exception.Message)"
} finally {
    if ($proc) {
        # /T takes the whole tree: cmd, uv, python and anything it started.
        & taskkill.exe /T /F /PID $proc.Id
        Write-Host "taskkill exit code: $LASTEXITCODE"
        $null = $proc.WaitForExit(30000)
    }
    if (-not $ok) {
        Write-Host "::group::$Gui GUI log ($log)"
        Get-Content $log -ErrorAction SilentlyContinue | Write-Host
        Write-Host '::endgroup::'
    }
}
Write-Host "check-gui-start ($Gui) exit code: $(if ($ok) { 0 } else { 1 })"
if (-not $ok) { exit 1 }
