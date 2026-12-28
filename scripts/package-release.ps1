$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
& (Join-Path $PSScriptRoot "build.ps1")
if ($LASTEXITCODE -and $LASTEXITCODE -ne 0) { throw "Ember build failed with exit code $LASTEXITCODE" }

$releaseExe = Join-Path (Join-Path $projectRoot "build") "ember.exe"
if (-not (Test-Path -LiteralPath $releaseExe -PathType Leaf)) {
    throw "The release build did not produce build\ember.exe."
}

$outputDirectory = Join-Path $projectRoot "out"
New-Item -ItemType Directory -Force -Path $outputDirectory | Out-Null
$archive = Join-Path $outputDirectory "Ember-win-x64.zip"
$staging = Join-Path ([IO.Path]::GetTempPath()) ("EmberPackage-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $staging | Out-Null
try {
    Copy-Item -LiteralPath $releaseExe -Destination (Join-Path $staging "ember.exe")
    Copy-Item -LiteralPath (Join-Path $projectRoot "Install-Ember.ps1") -Destination $staging
    Copy-Item -LiteralPath (Join-Path $projectRoot "Uninstall-Ember.ps1") -Destination $staging
    Copy-Item -LiteralPath (Join-Path $projectRoot "Install Ember.cmd") -Destination $staging
    Copy-Item -LiteralPath (Join-Path $projectRoot "README-release.txt") -Destination (Join-Path $staging "README.txt")
    Copy-Item -LiteralPath (Join-Path $projectRoot "licenses") -Destination $staging -Recurse
    Compress-Archive -Path (Join-Path $staging "*") -DestinationPath $archive -Force
} finally {
    Remove-Item -LiteralPath $staging -Recurse -Force
}

$hash = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant()
Set-Content -LiteralPath "$archive.sha256" -Value "$hash  Ember-win-x64.zip" -Encoding ascii
Write-Output "Created $archive"
Write-Output "SHA-256 $hash"
