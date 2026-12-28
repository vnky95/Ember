param([version]$CurrentVersion, [switch]$CheckOnly, [int]$ParentId)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

if ([Environment]::OSVersion.Platform -ne [PlatformID]::Win32NT) {
    throw "The Ember installer currently supports Windows only."
}

$releaseBase = "https://github.com/vnky95/Ember/releases/latest/download"
if ($CurrentVersion) {
    $release = Invoke-RestMethod -UseBasicParsing -TimeoutSec 8 -Uri "https://api.github.com/repos/vnky95/Ember/releases/latest"
    if ($release.tag_name -cnotmatch '^v([0-9]+\.[0-9]+\.[0-9]+)$') { throw "Invalid release tag." }
    $next = $Matches[1]
    if ([version]$next -le $CurrentVersion) { exit 0 }
    if ($CheckOnly) {
        Set-Content -LiteralPath (Join-Path $PSScriptRoot "latest.txt") -Value $next -Encoding ascii
        exit 10
    }
    $releaseBase = "https://github.com/vnky95/Ember/releases/download/v$next"
}

$handedOff = $false
$temporaryDirectory = Join-Path ([IO.Path]::GetTempPath()) ("EmberInstall-" + [Guid]::NewGuid().ToString("N"))
$archivePath = Join-Path $temporaryDirectory "Ember-win-x64.zip"
$checksumPath = Join-Path $temporaryDirectory "Ember-win-x64.zip.sha256"
$packageDirectory = Join-Path $temporaryDirectory "package"

New-Item -ItemType Directory -Path $packageDirectory -Force | Out-Null
try {
    Write-Host "Downloading the latest Ember for Windows release..."
    Invoke-WebRequest -Uri "$releaseBase/Ember-win-x64.zip" -UseBasicParsing -TimeoutSec 90 -OutFile $archivePath
    Invoke-WebRequest -Uri "$releaseBase/Ember-win-x64.zip.sha256" -UseBasicParsing -TimeoutSec 90 -OutFile $checksumPath

    $checksumText = (Get-Content -LiteralPath $checksumPath -Raw).Trim()
    if ($checksumText -notmatch "^(?<hash>[0-9a-fA-F]{64})\s+Ember-win-x64\.zip$") {
        throw "The release checksum file has an unexpected format."
    }
    $expectedHash = $Matches.hash.ToLowerInvariant()
    $actualHash = (Get-FileHash -LiteralPath $archivePath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actualHash -ne $expectedHash) {
        throw "The downloaded Ember package failed SHA-256 verification."
    }
    Write-Host "Package checksum verified."

    Expand-Archive -LiteralPath $archivePath -DestinationPath $packageDirectory -Force
    $installerPath = Join-Path $packageDirectory "Install-Ember.ps1"
    if (-not (Test-Path -LiteralPath $installerPath -PathType Leaf) -or
        -not (Test-Path -LiteralPath (Join-Path $packageDirectory "ember.exe") -PathType Leaf)) {
        throw "The release ZIP does not contain the Ember installer and executable."
    }

    if ($CurrentVersion) {
        if ($ParentId -le 0) { throw "Missing Ember process ID." }
        $candidate = Join-Path $packageDirectory "ember.exe"
        $reported = & $candidate --version
        if ($LASTEXITCODE -ne 0 -or "$reported" -cne "Ember $next") { throw "Unexpected Ember version." }
        # A separate console stays open for errors after the chat process exits.
        $shell = Join-Path $PSHOME "powershell.exe"
        Start-Process -FilePath $shell -WorkingDirectory $env:LOCALAPPDATA -ArgumentList @(
            "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", ('"' + $installerPath + '"'), "-WaitForEmber", $ParentId
        )
        $handedOff = $true
        exit 11
    }

    $currentPowerShell = (Get-Process -Id $PID).Path
    & $currentPowerShell -NoLogo -NoProfile -ExecutionPolicy Bypass -File $installerPath
    if ($LASTEXITCODE -ne 0) {
        throw "The Ember installer exited with code $LASTEXITCODE."
    }
} finally {
    if (!$handedOff -and (Test-Path -LiteralPath $temporaryDirectory)) {
        Remove-Item -LiteralPath $temporaryDirectory -Recurse -Force
    }
}
