$ErrorActionPreference = "Stop"

$installDirectory = Join-Path $env:LOCALAPPDATA "Programs\Ember"
foreach ($file in "install.ps1", "latest.txt") {
    Remove-Item -LiteralPath (Join-Path $installDirectory $file) -Force -ErrorAction SilentlyContinue
}
$installedExe = Join-Path $installDirectory "ember.exe"
if (Test-Path -LiteralPath $installedExe) {
    Remove-Item -LiteralPath $installedExe -Force
}
Remove-Item -LiteralPath (Join-Path $installDirectory "ember.exe.new") -Force -ErrorAction SilentlyContinue

$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
$entries = @($userPath -split ";" | Where-Object { $_.Trim() })
$entries = @($entries | Where-Object {
    -not [string]::Equals($_.TrimEnd("\"), $installDirectory.TrimEnd("\"), [StringComparison]::OrdinalIgnoreCase)
})
[Environment]::SetEnvironmentVariable("Path", ($entries -join ";"), "User")

if (Test-Path -LiteralPath $installDirectory) {
    if (@(Get-ChildItem -LiteralPath $installDirectory -Force).Count -eq 0) {
        Remove-Item -LiteralPath $installDirectory
    }
}
Write-Host "Ember was removed. Saved chats and model files were left in place."
