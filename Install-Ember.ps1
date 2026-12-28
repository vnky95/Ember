$ErrorActionPreference = "Stop"

$packageExe = Join-Path $PSScriptRoot "ember.exe"
if (-not (Test-Path -LiteralPath $packageExe -PathType Leaf)) {
    throw "ember.exe is missing. Keep Install-Ember.ps1 beside ember.exe."
}
$installDirectory = Join-Path $env:LOCALAPPDATA "Programs\Ember"
$installedExe = Join-Path $installDirectory "ember.exe"
New-Item -ItemType Directory -Force -Path $installDirectory | Out-Null
Copy-Item -LiteralPath (Join-Path $PSScriptRoot "Uninstall-Ember.ps1") -Destination (Join-Path $installDirectory "Uninstall-Ember.ps1") -Force

$stagedExe = Join-Path $installDirectory "ember.exe.new"
Copy-Item -LiteralPath $packageExe -Destination $stagedExe -Force
try {
    Move-Item -LiteralPath $stagedExe -Destination $installedExe -Force
} catch {
    Remove-Item -LiteralPath $stagedExe -Force -ErrorAction SilentlyContinue
    throw "Close running Ember windows and try again. $($_.Exception.Message)"
}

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
