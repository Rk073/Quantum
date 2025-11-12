param(
  [string]$OutDir = "outputs",
  [string]$ReportFigDir = "reports/phd/figures",
  [string]$BenchSizes = "4,6,8",
  [string]$BenchNoise = "0.0,0.01",
  [int]$BenchSeeds = 5
)

# Requires an activated venv with required packages installed.
Write-Host "Running benchmark to produce CSV..." -ForegroundColor Cyan
python src\main.py --benchmark --bench-sizes $BenchSizes --bench-noise $BenchNoise --bench-seeds $BenchSeeds --outdir $OutDir

$csv = Join-Path $OutDir 'phd_benchmark.csv'
if (!(Test-Path $csv)) { throw "Benchmark CSV not found: $csv" }

Write-Host "Generating report figures from benchmark CSV..." -ForegroundColor Cyan
python src\portfolio\reporting.py --csv $csv --outdir $ReportFigDir

Write-Host "Done. Figures in $ReportFigDir" -ForegroundColor Green

