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
    Copy-Item -LiteralPath (Join-Path $projectRoot "install.ps1") -Destination $staging
    Copy-Item -LiteralPath (Join-Path $projectRoot "Install-Ember.ps1") -Destination $staging
    Copy-Item -LiteralPath (Join-Path $projectRoot "Uninstall-Ember.ps1") -Destination $staging
    Copy-Item -LiteralPath (Join-Path $projectRoot "Install Ember.cmd") -Destination $staging
    $guide = @'
EMBER

Ember runs supported Qwen2 and Qwen3.5 GGUF models locally on Windows x64.

INSTALL

1. Download and extract Ember-win-x64.zip.
2. Double-click Install Ember.cmd.
3. Open a new PowerShell window and run:

   ember "C:\path to your model.gguf"

For the optimized CPU preset, add --fast:

   ember "C:\path to your model.gguf" --fast

The installer puts Ember in %LOCALAPPDATA%\Programs\Ember and adds that folder
to your user PATH. It needs no administrator access. Your model stays in its
current folder. Download a compatible GGUF from its publisher and follow its
model license. Ember does not download or bundle model weights.

Use / for chat commands and ? for keyboard shortcuts. Type `ember uninstall`
in PowerShell or Command Prompt to remove Ember. Close other Ember windows
first. Model files and saved chats remain in place.
'@
    Set-Content -LiteralPath (Join-Path $staging "README.txt") -Value $guide -Encoding utf8
    Copy-Item -LiteralPath (Join-Path $projectRoot "licenses") -Destination $staging -Recurse
    Compress-Archive -Path (Join-Path $staging "*") -DestinationPath $archive -Force
} finally {
    Remove-Item -LiteralPath $staging -Recurse -Force
}

$hash = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant()
Set-Content -LiteralPath "$archive.sha256" -Value "$hash  Ember-win-x64.zip" -Encoding ascii
Write-Output "Created $archive"
Write-Output "SHA-256 $hash"
