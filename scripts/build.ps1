param([switch]$PrefillCheck)
$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
$bin = "C:\msys64\ucrt64\bin"
$compiler = Join-Path $bin "g++.exe"
if (-not (Test-Path -LiteralPath $compiler)) {
    $gccOnPath = Get-Command g++ -ErrorAction SilentlyContinue
    if ($gccOnPath) {
        $compiler = $gccOnPath.Source
        $bin = Split-Path -Parent $compiler
    } else {
        $clangInDefaultBin = Join-Path $bin "clang++.exe"
        if (Test-Path -LiteralPath $clangInDefaultBin) {
            $compiler = $clangInDefaultBin
        } else {
            $clangOnPath = Get-Command clang++ -ErrorAction Stop
            $compiler = $clangOnPath.Source
            $bin = Split-Path -Parent $compiler
        }
    }
}
$buildDirectory = Join-Path $projectRoot "build"
$tempDirectory = Join-Path $env:TEMP "ember-build"
New-Item -ItemType Directory -Force -Path $buildDirectory, $tempDirectory | Out-Null
$output = Join-Path $buildDirectory "ember.exe"
$sources = @("src/main.cpp", "src/chat_cli.cpp", "src/cpu_features.cpp", "src/dense.cpp", "src/gguf.cpp", "src/mapped_file.cpp", "src/repack.cpp", "src/thread_pool.cpp", "src/qwen2.cpp", "src/qwen2_decoder.cpp", "src/qwen35.cpp", "src/q6k.cpp", "src/qwen35_ffn.cpp", "src/qwen35_attention.cpp", "src/qwen35_deltanet.cpp", "src/qwen35_decoder.cpp", "src/qwen35_tokenizer.cpp", "src/generation.cpp")
$oldPath, $oldTemp, $oldTmp = $env:Path, $env:TEMP, $env:TMP
Push-Location $projectRoot
try {
    # Resolve compiler helper DLLs from the same toolchain as the driver.
    $env:Path = "$bin;$oldPath"
    $env:TEMP = $tempDirectory
    $env:TMP = $tempDirectory
    $flags = @("-std=c++20", "-O3", "-Wall", "-Wextra", "-Wpedantic", "-static", "-I", "include")
    if ($env:GITHUB_REF_TYPE -eq "tag") {
        if ($env:GITHUB_REF_NAME -cnotmatch '^v(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$') {
            throw "Expected a release tag like v0.1.1"
        }
        $flags += "-DEMBER_VERSION=$($env:GITHUB_REF_NAME.Substring(1))"
    }
    if ($PrefillCheck) {
        $output = Join-Path $buildDirectory "check_prefill.exe"
        $object = Join-Path $tempDirectory "prefill_q6k.o"
        & $compiler @flags -Dquantized_matvec=real_matvec -Dquantized_matvec_pair=real_matvec_pair -c src/q6k.cpp -o $object
        if ($LASTEXITCODE -ne 0) { throw "Fixture compiler exited with code $LASTEXITCODE" }
        $sources = @($sources | Where-Object { $_ -notin @("src/main.cpp", "src/chat_cli.cpp", "src/qwen2.cpp", "src/qwen2_decoder.cpp", "src/q6k.cpp") })
        $sources += @("scripts/check_prefill.cpp", $object)
    }
    & $compiler @flags @sources -o $output
    if ($LASTEXITCODE -ne 0) { throw "Compiler exited with code $LASTEXITCODE" }
    if (-not $PrefillCheck) {
        Copy-Item -LiteralPath $output -Destination (Join-Path $buildDirectory "pocketforge.exe") -Force
    }
    Write-Output "Built $output with $compiler"
} finally {
    $env:Path, $env:TEMP, $env:TMP = $oldPath, $oldTemp, $oldTmp
    Pop-Location
}


