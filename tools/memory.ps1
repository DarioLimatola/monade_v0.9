# Monade: phase 0 of the memory plan (0.9.11), the small profile: training 18 MB + held-out 2 MB.
# Run from the repository folder:   powershell -ExecutionPolicy Bypass -File tools\memory.ps1
# Results go to runs\ (send them back). Same held-out works as tools\t11.ps1 (--held 2: same
# fingerprint); the training is 18 MB instead of 20 so that the whole run stays within 20 MB.
#
# 1. The curve of bits per character against the table: 64, 256, 512, 1024 MB (mixer on).
# 2. The census of the trained mind at 1024 MB (0.9.12: also the packs): records in use, nodes, leaves by links, and per
#    order the contexts the training text left, with those that guess first as their parent.

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [Text.UTF8Encoding]::new()

$ref = "C:\monade-data\ref-0.9.6"
$run = ".\target\release\monade-run.exe"

if (-not (Get-Command 7z -ErrorAction SilentlyContinue)) {
    if (Test-Path "C:\Program Files\7-Zip\7z.exe") { $env:Path += ";C:\Program Files\7-Zip" }
}
New-Item -ItemType Directory -Force runs | Out-Null

cargo build --release -p monade-run
if ($LASTEXITCODE -ne 0) { exit 1 }

foreach ($mb in 64, 256, 512) {
    & $run bench --corpus $ref --memory-mb $mb --held 2 --limit 18 | Tee-Object "runs\memory-$mb.txt"
}
& $run bench --corpus $ref --memory-mb 1024 --held 2 --limit 18 --census yes |
    Tee-Object "runs\memory-1024.txt"
# 3. (0.9.12) The single contexts that repeat their parent's first guess, left out as if pruned:
#    compare with runs\memory-256.txt (same table, same corpus).
& $run bench --corpus $ref --memory-mb 256 --held 2 --limit 18 --redundant skip |
    Tee-Object "runs\memory-256-skip.txt"
Write-Host "Done. Send the files runs\memory-*.txt."
