<#
.SYNOPSIS
    Single canonical verifier for the Adaptive Robot swarm. Run by MOTHER ONLY.
.DESCRIPTION
    Serial, deterministic gate: pytest -> 6-scenario simulation -> paper-target verify.
    Writes a full log and exit file under %USERPROFILE%. Never run from a worker.
.EXAMPLE
    powershell -File tools/verify_central.ps1 -LogName gate_d010
#>
[CmdletBinding()]
param(
    [string]$LogName = "gate",
    [switch]$SkipSimulation
)

# PowerShell 5.1: native stderr must not become a terminating NativeCommandError.
$ErrorActionPreference = "Continue"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = Split-Path -Parent $scriptDir
Set-Location -LiteralPath $repoRoot

$logPath = Join-Path $env:USERPROFILE "$LogName.log"
$exitPath = Join-Path $env:USERPROFILE "$LogName.exit"
$simDir = Join-Path $repoRoot "runs\verifier_$LogName"
# Never let a previous gate's report be mistaken for this gate's evidence.
if (Test-Path -LiteralPath $simDir) {
    Remove-Item -LiteralPath $simDir -Recurse -Force
}

function Write-Log {
    param([string]$Text)
    $Text | Out-File -LiteralPath $logPath -Append -Encoding utf8
}

function Invoke-GateStep {
    param([string]$Name, [string[]]$CmdArgs)
    Write-Log "--- $Name : python $($CmdArgs -join ' ') ---"
    $captured = & python @CmdArgs 2>&1 | Out-String
    $code = $LASTEXITCODE
    Write-Log $captured
    Write-Log "--- $Name exit=$code ---"
    return [pscustomobject]@{ Name = $Name; Code = $code; Output = $captured }
}

"=== ADAPTIVE ROBOT VERIFIER $LogName  $(Get-Date -Format o) ===" |
    Out-File -LiteralPath $logPath -Encoding utf8
Write-Log "repo=$repoRoot"

$results = @()
$results += Invoke-GateStep -Name "pytest" -CmdArgs @("-m", "pytest", "-q")
if (-not $SkipSimulation) {
    $results += Invoke-GateStep -Name "simulate" -CmdArgs @(
        "-m", "adaptive_robot", "simulate", "--out", $simDir, "--scenarios", "6"
    )
    $report = Join-Path $simDir "simulation_report.json"
    if (Test-Path -LiteralPath $report) {
        $results += Invoke-GateStep -Name "verify" -CmdArgs @(
            "-m", "adaptive_robot", "verify", $report
        )
    } else {
        $results += [pscustomobject]@{
            Name = "verify"; Code = 99; Output = "MISSING REPORT: $report"
        }
        Write-Log "MISSING REPORT: $report"
    }
}

$failed = @($results | Where-Object { $_.Code -ne 0 })
$overall = if ($failed.Count -eq 0) { 0 } else { 1 }
$overall | Out-File -LiteralPath $exitPath -Encoding ascii

Write-Host "=== VERIFIER $LogName : $(if ($overall -eq 0) {'GREEN'} else {'RED'}) ==="
foreach ($r in $results) {
    Write-Host ("  {0,-10} exit={1}" -f $r.Name, $r.Code)
}
if ($failed.Count -gt 0) {
    Write-Host "=== FAILURE DETAIL (full, untruncated) ==="
    foreach ($r in $failed) {
        Write-Host "--- $($r.Name) ---"
        Write-Host $r.Output
    }
} else {
    Write-Host "=== pytest summary ==="
    Write-Host (($results[0].Output -split "`n" | Select-Object -Last 4) -join "`n")
    if (-not $SkipSimulation) {
        Write-Host "=== simulate summary ==="
        Write-Host (($results[1].Output -split "`n" | Select-Object -Last 8) -join "`n")
        Write-Host "=== verify summary ==="
        Write-Host (($results[2].Output -split "`n" | Select-Object -Last 12) -join "`n")
    }
}
Write-Host "log=$logPath"
Write-Host "exit=$exitPath"
exit $overall
