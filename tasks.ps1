<#
.SYNOPSIS
  Windows/PowerShell equivalents of the Makefile targets.
.EXAMPLE
  .\tasks.ps1 setup
  .\tasks.ps1 data
  .\tasks.ps1 train
#>
param(
    [Parameter(Position = 0)]
    [ValidateSet("setup", "data", "eda", "train", "eval", "test", "serve", "clean", "help")]
    [string]$Task = "help"
)

$ErrorActionPreference = "Stop"
$py = "python"

switch ($Task) {
    "setup" {
        & $py -m venv .venv
        & .\.venv\Scripts\python.exe -m pip install --upgrade pip
        & .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    }
    "data"  { & $py scripts/download_data.py }
    "eda"   { jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb }
    "train" { & $py -m ml_project.train }
    "eval"  { & $py -m ml_project.evaluate }
    "test"  { & $py -m pytest }
    "serve" { & $py -m uvicorn app.main:app --reload }
    "clean" {
        Remove-Item -Recurse -Force -ErrorAction SilentlyContinue `
            data/processed/*, models/*, .pytest_cache, .ruff_cache
    }
    default {
        Write-Host "Tasks: setup | data | eda | train | eval | test | serve | clean"
        Write-Host "Usage: .\tasks.ps1 <task>"
    }
}
