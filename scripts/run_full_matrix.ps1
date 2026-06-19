param(
    [int]$DqnSteps = 500000,
    [int]$PpoSteps = 500000,
    [int]$TrainEvalInterval = 50000,
    [int]$TrainEvalEpisodes = 20,
    [int]$FinalEvalEpisodes = 100,
    [int]$Seed = 0,
    [int]$EvalSeed = 1000,
    [string]$Device = "cuda",
    [string]$CheckpointDir = "checkpoints\full_matrix",
    [string]$LogDir = "logs\full_matrix"
)

$ErrorActionPreference = "Stop"
$env:PYTHONUNBUFFERED = "1"

New-Item -ItemType Directory -Force -Path $CheckpointDir | Out-Null
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$timestamp = Get-Date -Format "yyyyMMdd-HHmmss"
$transcript = Join-Path $LogDir "run_full_matrix_$timestamp.log"
Start-Transcript -Path $transcript | Out-Null

function Invoke-Step {
    param(
        [string]$Name,
        [string[]]$Command
    )

    Write-Host ""
    Write-Host "===== $Name ====="
    Write-Host ($Command -join " ")

    $exe = $Command[0]
    $args = $Command[1..($Command.Length - 1)]
    & $exe @args
    if ($LASTEXITCODE -ne 0) {
        throw "Step '$Name' failed with exit code $LASTEXITCODE"
    }
}

$dqnCommon = @(
    "--total-steps", "$DqnSteps",
    "--eval-interval", "$TrainEvalInterval",
    "--eval-episodes", "$TrainEvalEpisodes",
    "--eval-seed", "$EvalSeed",
    "--log-interval", "10000",
    "--reward-mode", "log2",
    "--device", "$Device",
    "--seed", "$Seed",
    "--ckpt-dir", "$CheckpointDir",
    "--log-dir", (Join-Path $LogDir "dqn")
)

$ppoCommon = @(
    "--total-steps", "$PpoSteps",
    "--eval-interval", "$TrainEvalInterval",
    "--eval-episodes", "$TrainEvalEpisodes",
    "--eval-seed", "$EvalSeed",
    "--log-interval", "10000",
    "--reward-mode", "log2",
    "--device", "$Device",
    "--seed", "$Seed",
    "--ckpt-dir", "$CheckpointDir",
    "--log-dir", (Join-Path $LogDir "ppo")
)

foreach ($arch in @("mlp", "cnn", "transformer")) {
    $runName = "full_dqn_${arch}_seed$Seed"
    Invoke-Step "train dqn $arch" (@(
        "python", "-m", "train.train_dqn",
        "--arch", $arch,
        "--run-name", $runName
    ) + $dqnCommon)
}

foreach ($arch in @("mlp", "cnn", "transformer")) {
    $runName = "full_ppo_${arch}_seed$Seed"
    Invoke-Step "train ppo $arch" (@(
        "python", "-m", "train.train_ppo",
        "--arch", $arch,
        "--run-name", $runName
    ) + $ppoCommon)
}

New-Item -ItemType Directory -Force -Path (Join-Path $LogDir "eval") | Out-Null

foreach ($arch in @("mlp", "cnn", "transformer")) {
    $ckpt = Join-Path $CheckpointDir "full_dqn_${arch}_seed${Seed}_best.pt"
    Invoke-Step "eval dqn $arch" @(
        "python", "-m", "eval.evaluate",
        "--agent", "dqn",
        "--checkpoint", $ckpt,
        "--episodes", "$FinalEvalEpisodes",
        "--seed", "$EvalSeed",
        "--device", "$Device",
        "--log-dir", (Join-Path $LogDir "eval"),
        "--quiet"
    )
}

foreach ($arch in @("mlp", "cnn", "transformer")) {
    $ckpt = Join-Path $CheckpointDir "full_ppo_${arch}_seed${Seed}_best.pt"
    Invoke-Step "eval ppo $arch" @(
        "python", "-m", "eval.evaluate",
        "--agent", "ppo",
        "--checkpoint", $ckpt,
        "--episodes", "$FinalEvalEpisodes",
        "--seed", "$EvalSeed",
        "--device", "$Device",
        "--log-dir", (Join-Path $LogDir "eval"),
        "--quiet"
    )
}

Write-Host ""
Write-Host "Full matrix run completed."
Write-Host "Transcript: $transcript"
Stop-Transcript | Out-Null
