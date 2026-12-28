param([int]$WaitForEmber, [switch]$Upgrade)
$ErrorActionPreference = "Stop"

if ($WaitForEmber) {
    $stage = Split-Path -Parent $PSScriptRoot
    $temp = [IO.Path]::GetTempPath().TrimEnd('\')
    if ((Split-Path -Parent $stage) -ne $temp -or
        (Split-Path -Leaf $stage) -notmatch '^EmberInstall-[0-9a-f]{32}$' -or
        (Split-Path -Leaf $PSScriptRoot) -ne 'package') { throw "Unexpected update path." }
    try {
        $chat = Get-Process -Id $WaitForEmber -ErrorAction SilentlyContinue
        if ($chat -and !$chat.WaitForExit(30000)) { throw "Ember is still running." }
        & $PSCommandPath -Upgrade
        Write-Host "Update complete. Start Ember again to resume your chat."
        Start-Sleep -Seconds 3
    } catch {
        Write-Host "Ember update failed. $($_.Exception.Message)"
        Read-Host "Press Enter to close"
        exit 1
    } finally {
        Remove-Item -LiteralPath $stage -Recurse -Force -ErrorAction SilentlyContinue
    }
    exit 0
}

$packageExe = Join-Path $PSScriptRoot "ember.exe"
if (-not (Test-Path -LiteralPath $packageExe -PathType Leaf)) {
    throw "ember.exe is missing. Keep Install-Ember.ps1 beside ember.exe."
}
$installDirectory = Join-Path $env:LOCALAPPDATA "Programs\Ember"
$installedExe = Join-Path $installDirectory "ember.exe"
New-Item -ItemType Directory -Force -Path $installDirectory | Out-Null
foreach ($file in "Uninstall-Ember.ps1", "install.ps1") {
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot $file) -Destination $installDirectory -Force
}

$stagedExe = Join-Path $installDirectory ("ember-" + [Guid]::NewGuid().ToString("N") + ".new")
Copy-Item -LiteralPath $packageExe -Destination $stagedExe -Force
try {
    if (Test-Path -LiteralPath $installedExe) {
        [IO.File]::Replace($stagedExe, $installedExe, [System.Management.Automation.Language.NullString]::Value)
    } else {
        [IO.File]::Move($stagedExe, $installedExe)
    }
} catch {
    Remove-Item -LiteralPath $stagedExe -Force -ErrorAction SilentlyContinue
    throw "Close running Ember windows and try again. $($_.Exception.Message)"
}

if ($Upgrade) { return }

$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
$entries = @($userPath -split ";" | Where-Object { $_.Trim() })
$alreadyPresent = $false
foreach ($entry in $entries) {
    if ([string]::Equals($entry.TrimEnd("\"), $installDirectory.TrimEnd("\"), [StringComparison]::OrdinalIgnoreCase)) {
        $alreadyPresent = $true
        break
    }
}
if (-not $alreadyPresent) {
    $entries += $installDirectory
    [Environment]::SetEnvironmentVariable("Path", ($entries -join ";"), "User")
}

$env:Path = "$installDirectory;$env:Path"
Write-Host ""
Write-Host "Ember is installed at $installedExe" -ForegroundColor Green
Write-Host 'Open a new PowerShell window, then run:'
Write-Host '  ember "C:\path to your model.gguf"'
Write-Host ""
Write-Host "Download a compatible GGUF model separately. Ember does not include model weights."
Write-Host "Uninstall with: $installDirectory\Uninstall-Ember.ps1"
