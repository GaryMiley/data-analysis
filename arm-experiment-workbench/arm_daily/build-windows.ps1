param(
    [string] $OutputDirectory = "dist",
    [string] $ArchiveDll
)

$ErrorActionPreference = 'Stop'
$project = (Resolve-Path "$PSScriptRoot\..").Path
if (-not $ArchiveDll) {
    $ArchiveDll = python -c "from pathlib import Path; import sys; print(Path(sys.base_prefix) / 'Library' / 'bin' / 'archive.dll')"
}
$ArchiveDll = (Resolve-Path -LiteralPath $ArchiveDll).Path
$destination = [IO.Path]::GetFullPath($OutputDirectory)
$buildCache = Join-Path (Split-Path -Parent $destination) (".arm-build-" + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $buildCache | Out-Null
$previousPath = $env:Path
$env:Path = (Split-Path -Parent $ArchiveDll) + ';' + $previousPath
Push-Location $project
try {
    python -m PyInstaller --noconfirm --log-level INFO --name ARM-Experiment-Workbench --onedir --windowed `
        --paths $project --distpath $destination --workpath "$buildCache\work" --specpath $buildCache `
        --add-data "$project/arm_daily/static:arm_daily/static" --add-binary "${ArchiveDll}:Library/bin" `
        --hidden-import matplotlib.backends.backend_agg --exclude-module PyQt5 --exclude-module PyQt6 `
        --exclude-module pandas --exclude-module IPython --exclude-module tkinter `
        --exclude-module dask --exclude-module numba --exclude-module pytest --exclude-module sphinx `
        --exclude-module torch --exclude-module pyarrow --exclude-module xarray arm_daily/windows_entry.py
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller exited with code $LASTEXITCODE." }
} finally {
    Pop-Location
    $env:Path = $previousPath
}
