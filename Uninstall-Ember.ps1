param([int]$WaitForEmber)

$ErrorActionPreference = "Stop"

if ($WaitForEmber -gt 0) {
    $emberProcess = Get-Process -Id $WaitForEmber -ErrorAction SilentlyContinue
    if ($emberProcess -and -not $emberProcess.WaitForExit(30000)) {
        Write-Host "Ember is still running. Close it and run ember uninstall again."
        Read-Host "Press Enter to close"
        exit 1
    }
}

$otherEmberProcesses = @(Get-Process -Name "ember" -ErrorAction SilentlyContinue)
if ($otherEmberProcesses.Count -gt 0) {
    Write-Host "Close all other Ember windows, then run ember uninstall again."
    Read-Host "Press Enter to close"
    exit 1
}

$installDirectory = Join-Path $env:LOCALAPPDATA "Programs\Ember"
$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
$entries = @($userPath -split ";" | Where-Object { $_.Trim() })
$entries = @($entries | Where-Object {
    -not [string]::Equals($_.TrimEnd("\"), $installDirectory.TrimEnd("\"), [StringComparison]::OrdinalIgnoreCase)
})
$pathUpdated = $true
try {
    [Environment]::SetEnvironmentVariable("Path", ($entries -join ";"), "User")
} catch {
    $pathUpdated = $false
    Write-Warning "Windows blocked the user PATH update. Ember will be removed, but its old PATH entry may remain."
}

$temporaryDirectory = [IO.Path]::GetTempPath()
$cleanupScript = Join-Path $temporaryDirectory ("EmberUninstall-" + [Guid]::NewGuid().ToString("N") + ".cmd")
$installDirectoryForCmd = $installDirectory.Replace("%", "%%")
$cleanupBody = @"
@echo off
timeout /t 2 /nobreak >nul
for /l %%i in (1,1,30) do (
  if not exist "$installDirectoryForCmd" goto cleanup_done
  rmdir /s /q "$installDirectoryForCmd" 2>nul
  timeout /t 1 /nobreak >nul
)
:cleanup_done
del "%~f0"
"@
Set-Content -LiteralPath $cleanupScript -Value $cleanupBody -Encoding ascii
Set-Location -LiteralPath $temporaryDirectory
Start-Process -FilePath $env:ComSpec -WorkingDirectory $temporaryDirectory -WindowStyle Hidden `
    -ArgumentList "/d /c `"$cleanupScript`""

if ($pathUpdated) {
    Write-Host "Ember has been uninstalled. Model files and saved chats were left in place."
} else {
    Write-Host "Ember's program files have been removed. Remove its old PATH entry if it remains."
}
if ($WaitForEmber -gt 0) { Start-Sleep -Seconds 3 }
