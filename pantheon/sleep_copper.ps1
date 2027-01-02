<#
.SYNOPSIS
  Autonomous Branch C Sleep Cycle for Copper (Cu) — Full Pantheon Pipeline
.DESCRIPTION
  Runs Copper's complete autonomous nightly cycle (zero external AI):
    1. Salience Gate + Branch C 4-bit QLoRA NREM Consolidation + GGUF LoRA export
    2. Layer 4C Morning Coffee Eval Gate + Automatic Rollback Guard + Layer 4E REM Dream
       (runs BEFORE Deep Meditation so unverified/failed engrams are NEVER merged!)
    3. Layer 4F Deep Meditation (cluster distillation) + Layer 5A Growth Spurt Readiness check
    4. Verified RTX 5090 VRAM check (`0 MiB`)
#>
param(
    [string]$Resident = "Copper",
    [string]$BaseModel = "",
    [switch]$DryRun,
    [switch]$Force,
    [switch]$RemDream,
    [int]$MaxSteps = 24
)

$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
try {
    $utf8NoBom = [System.Text.UTF8Encoding]::new($false)
    [Console]::OutputEncoding = $utf8NoBom
    $OutputEncoding = $utf8NoBom
} catch {}
$PantheonDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvPy      = Join-Path $PantheonDir ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPy)) {
    $RepoVenvPy = Join-Path (Split-Path -Parent $PantheonDir) ".venv\Scripts\python.exe"
    if (Test-Path $RepoVenvPy) { $VenvPy = $RepoVenvPy } else { $VenvPy = "python" }
}

# Auto-resolve Copper's local cached base weights so offline sleep never needs network
if (-not $BaseModel) {
    $SnapRoot = Join-Path $env:USERPROFILE ".cache\huggingface\hub\models--google--gemma-4-26B-A4B-it\snapshots"
    if (Test-Path $SnapRoot) {
        $Latest = Get-ChildItem -Path $SnapRoot -Directory | Sort-Object LastWriteTime -Descending | Select-Object -First 1
        if ($Latest) { $BaseModel = $Latest.FullName }
    }
    if (-not $BaseModel) { $BaseModel = "google/gemma-4-26B-A4B-it" }
}

Write-Host "=== $Resident — Autonomous Pantheon Sleep Cycle ===" -ForegroundColor Cyan
Write-Host "  Local Base: $BaseModel"

# 1. NREM Consolidation (Salience -> SDFT-LoRA + Base-KL Trust Region -> Living Core SVD Blend + Permanent Engram -> GGUF)
Write-Host "`n[1/3] Running NREM Branch C Consolidation..." -ForegroundColor Green
$ArgsList = @(
    (Join-Path $PantheonDir "sleep_consolidator.py"),
    "--resident", $Resident,
    "--base-model", $BaseModel,
    "--arch", "gemma4",
    "--max-steps", "$MaxSteps"
)
if ($DryRun) { $ArgsList += "--dry-run" }
if ($Force)  { $ArgsList += "--force" }
$SleepOut = (& $VenvPy @ArgsList | Out-String)
$SleepRc = $LASTEXITCODE
Write-Host $SleepOut.Trim()
if ($SleepRc -ne 0) { throw "NREM consolidation failed with exit code $SleepRc" }

$SleepAction = ""
try {
    $MarkerLine = ($SleepOut -split "`r?`n") | Where-Object { $_ -like "PANTHEON_SLEEP_JSON:*" } | Select-Object -Last 1
    if ($MarkerLine) {
        $ParsedSleep = ($MarkerLine.Substring("PANTHEON_SLEEP_JSON:".Length)) | ConvertFrom-Json
        $SleepAction = [string]$ParsedSleep.action
    }
} catch {}

$FinalRc = 0
if ($SleepAction -eq "SKIP_SLEEP") {
    Write-Host "`n[Sleep Skipped] Consolidator returned SKIP_SLEEP — skipping Eval Gate, REM Dream, and Deep Meditation (0 GPU)." -ForegroundColor DarkGray
} else {
    # 2. Automatic Morning Coffee Eval Gate + Rollback Guard + Layer 4E Post-Sleep REM Dream
    #    (MUST run BEFORE Deep Meditation so a failed cycle is rolled back & quarantined before any merge!)
    if (-not $DryRun) {
        Write-Host "`n[2/3] Running Morning Coffee Eval Gate + Automatic Rollback + Layer 4E REM Dream..." -ForegroundColor Green
        $EvalResName = if ($Resident -eq "Copper") { "Copper_Gemma4_26B" } else { $Resident }
        & $VenvPy (Join-Path $PantheonDir "morning_wakeup.py") --resident $Resident --eval-resident $EvalResName
        $WakeRc = $LASTEXITCODE
        if ($WakeRc -eq 2) {
            Write-Host "`n[Rollback Complete] Morning Coffee Eval Gate triggered automatic rollback — skipping Deep Meditation." -ForegroundColor Yellow
            $FinalRc = 2
        } elseif ($WakeRc -ne 0) {
            throw "Morning Wakeup / Eval Gate failed with exit code $WakeRc"
        }
    } else {
        Write-Host "`n[2/3] Morning Eval + REM Dream dry-run:" -ForegroundColor DarkGray
        & $VenvPy (Join-Path $PantheonDir "rem_dream.py") --resident $Resident --dry-run
        if ($LASTEXITCODE -ne 0) { throw "REM dream dry-run failed with exit code $LASTEXITCODE" }
    }

    # 3. Layer 4F Deep Meditation + Layer 5A Self-Assessed Growth Spurt Readiness (ONLY if Eval passed!)
    if ($FinalRc -eq 0) {
        Write-Host "`n[3/3] Running Deep Meditation & Growth Spurt Readiness Check..." -ForegroundColor Green
        $MedArgs = @(
            (Join-Path $PantheonDir "deep_meditation.py"),
            "--resident", $Resident,
            "--arch", "gemma4"
        )
        if ($DryRun) { $MedArgs += "--dry-run" }
        & $VenvPy @MedArgs
        if ($LASTEXITCODE -ne 0) { throw "Deep Meditation failed with exit code $LASTEXITCODE" }
    }
}

Write-Host "`n[Post-Sleep VRAM Check]" -ForegroundColor Yellow
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader
}
exit $FinalRc
