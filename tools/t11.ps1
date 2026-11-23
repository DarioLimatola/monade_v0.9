# Monade: reference run and learn curve (T11), in one go.
# Run from the repository folder:   powershell -ExecutionPolicy Bypass -File tools\t11.ps1
# Results go to runs\ (send them to the council). See prereg\v0.9.7.md, section T11.

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [Text.UTF8Encoding]::new()

$ref  = "C:\monade-data\ref-0.9.6"
$wiki = "C:\monade-data\corpus\wikisource"
$mind = "C:\monade-data\mind-t11"
$run  = ".\target\release\monade-run.exe"

# 7-Zip on the PATH for the PPMd rows (cold and conditional).
if (-not (Get-Command 7z -ErrorAction SilentlyContinue)) {
    if (Test-Path "C:\Program Files\7-Zip\7z.exe") { $env:Path += ";C:\Program Files\7-Zip" }
    else { Write-Host "7-Zip not found: the PPMd rows will say 'not installed'." }
}
if (Test-Path $mind) {
    Write-Host "$mind exists: rename it (for example mind-t11-old) and run again."
    exit 1
}
New-Item -ItemType Directory -Force runs | Out-Null

cargo build --release -p monade-run
if ($LASTEXITCODE -ne 0) { exit 1 }

# 1. Reference run (training 20 MB inside the bench), mixer on (default) and off.
& $run bench --corpus $ref --memory 1 --held 2 --limit 20 | Tee-Object runs\ref-0.9.9.txt
& $run bench --corpus $ref --memory 1 --held 2 --limit 20 --mixer off | Tee-Object runs\ref-0.9.9-vote.txt

# 2. Held-out list of the reference corpus (validation and test works).
& $run bench --corpus $ref --write-held prereg\held-ref.txt

# 3. Learn 20, then 80 more (100), then 400 more (500 MB); bench from the mind after each step.
$total = 0
foreach ($mb in 20, 80, 400) {
    $total += $mb
    $t = Measure-Command {
        & $run learn --corpus $wiki --mind $mind --memory 6 --limit $mb --exclude prereg\held-ref.txt |
            Tee-Object "runs\t11-learn-$total.txt" | Out-Host
    }
    "learn time: $([int]$t.TotalSeconds) s" | Tee-Object -Append "runs\t11-learn-$total.txt"
    & $run bench --corpus $ref --memory 1 --held 2 --mind $mind | Tee-Object "runs\t11-bench-$total.txt"
}
Write-Host "Done. Send the files runs\ref-0.9.9*.txt and runs\t11-*.txt."
