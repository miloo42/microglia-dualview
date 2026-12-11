# =============================================================================
# Dual-view single-channel pipeline, all steps, for a list of acquisitions:
#   0. diSPIM_utils preprocessing (read_metadata + write_h5), raw data read where it is
#      (e.g. a network drive), everything else written to $OutRoot\<parent folder>\<dataset>_out
#   1. BigStitcher: find interest points   (01_find_interest_points.ijm)
#   2. BigStitcher: register               (02_register.ijm)
#   3. BigStitcher: export views to zarr   (03_export_views_zarr.ijm)
#      -> <dataset>_out\views\<xml name>_views.zarr
#
# Run in PowerShell, in the diSPIM_utils environment:
#   conda activate diSPIM_utils_py312
#   powershell -ExecutionPolicy Bypass -File .\run_all.ps1
# Copy it, edit the settings below (Fiji, diSPIM_utils, output folder, acquisitions) and run the
# copy; set $Macros to this folder (bigstitcher-macros-singlechannel).
#
# You can run it again: a dataset whose views zarr exists is skipped, and preprocessing
# is skipped when the _out folder already has its xml.
# =============================================================================

# ---- settings ---------------------------------------------------------------
$Fiji        = "D:\USR\Milo\Fiji_24112025\fiji-windows-x64.exe"
$Macros      = "D:\USR\Milo\Code\microglia-dualview\bigstitcher-macros-singlechannel"
$DispimUtils = "D:\USR\Milo\Code\diSPIM_utils"
$DispimBranch = "dev_milo"
$OutRoot     = "D:\RAW_DATA\dSPIM\2025_11_dualview"
$Python      = "python"     # the diSPIM_utils environment's python (conda activate it first)
# Blocks resampled in parallel. "auto": by the free GPU memory, up to 8 (diSPIM_utils README, Resampling);
# a number to fix it (0 = one per CPU core). The output is the same for any number.
$ResamplingWorkers = "auto"
# Resampling method: "accurate" (cubic B-spline, GPU), "fast" (trilinear, GPU) or "legacy" (quadratic, CPU)
$ResamplingMethod = "fast"

$Acquisitions = @(
    "Y:\Lightsheet\microscopypc_backup\2025_12_02_Iba13674\2025_12_05_3674_Iba1_dw_640_700_MFS05_1x1_50ms",
    "Y:\Lightsheet\microscopypc_backup\2025_12_02_Iba13674\2025_12_05_3674_Iba1_dw_640_700_MFS05_1x1_50ms_1",
    "Y:\Lightsheet\microscopypc_backup\2025_12_05_E4FAD1\2025_12_11_E4FAD1_dw_640_700_MFS05_1x1_50ms_1",
    "Y:\Lightsheet\microscopypc_backup\2025_12_05_E4FAD1\2025_12_11_E4FAD1_dw_640_700_MFS05_1x1_50ms_2"
)
# -----------------------------------------------------------------------------

$ErrorActionPreference = "Stop"

# ---- checks -----------------------------------------------------------------
foreach ($p in @($Fiji, $DispimUtils, "$Macros\01_find_interest_points.ijm",
                 "$Macros\02_register.ijm", "$Macros\03_export_views_zarr.ijm")) {
    if (-not (Test-Path $p)) { throw "Not found: $p" }
}
foreach ($a in $Acquisitions) {
    if (-not (Test-Path $a)) { throw "Acquisition not found: $a" }
}

# ---- diSPIM_utils: latest version of the branch -------------------------------
$branch = (git -C $DispimUtils rev-parse --abbrev-ref HEAD).Trim()
if ($branch -ne $DispimBranch) {
    throw "diSPIM_utils is on branch '$branch', expected '$DispimBranch' (git -C $DispimUtils checkout $DispimBranch)"
}
git -C $DispimUtils pull --ff-only origin $DispimBranch
if ($LASTEXITCODE -ne 0) { throw "git pull of diSPIM_utils failed: fix it, or comment out the pull to run the version you have" }
Write-Host "diSPIM_utils: $(git -C $DispimUtils log -1 --format='%h %ad %s' --date=short)"

# ---- the preprocessing, as a small Python script -------------------------------
# It fills the latest launcher/config_template.py the way the launcher does (resolution from MFS,
# binning from metadata.txt), with only output_folder changed to the D: folder, then runs
# read_metadata and write_h5. The config is saved in the _out folder.
$PreprocessPy = Join-Path $env:TEMP "dispim_preprocess_to_folder.py"
@'
import importlib.util
import os
import shutil
import sys

repo, acq, out_folder, workers, method = sys.argv[1:6]
sys.path.insert(0, repo)
sys.path.insert(0, os.path.join(repo, "launcher"))
import jobs  # noqa: E402

acq = os.path.normpath(acq)
info = jobs.inspect_acquisition(acq)
mfs, name_binning = jobs.guess_from_name(acq)
if not mfs:
    sys.exit(f"no MFS in the folder name {os.path.basename(acq)}")
binning = info.binning or name_binning
if not binning:
    sys.exit("binning not found in metadata.txt or the folder name")
print(info.describe(), flush=True)

job = jobs.Job(
    acquisitions=[info],
    channel_names=[jobs.guess_channel_name(acq)],
    dataset=os.path.basename(acq),
    res=float(jobs.MFS_TO_RES[mfs]),
    binning=int(binning),
    meta=True,
    h5=True,
    fuse=False,
    mfs=mfs,
    resampling_workers=None if workers == "auto" else int(workers),
    resampling=method,
)
values = jobs.config_values(job)
values["output_folder"] = out_folder
os.makedirs(out_folder, exist_ok=True)
with open(jobs.TEMPLATE_PY, encoding="utf-8") as f:
    text = jobs.fill_config(f.read(), values)
config_py = os.path.join(out_folder, f"config_{job.dataset}.py")
with open(config_py, "w", encoding="utf-8") as f:
    f.write(text)
print(f"config: {config_py}", flush=True)

from src.dataset import DataSet  # noqa: E402

spec = importlib.util.spec_from_file_location("config", config_py)
config = importlib.util.module_from_spec(spec)
spec.loader.exec_module(config)
ds = DataSet(config)
print("=== read_metadata ===", flush=True)
ds.read_metadata()
print("=== write_h5 ===", flush=True)
temp_zarr = os.path.join(out_folder, "temp.zarr")
try:
    ds.write_h5()
finally:
    if os.path.isdir(temp_zarr):
        shutil.rmtree(temp_zarr, ignore_errors=True)
print(f"XML={ds.xml_fn}", flush=True)
sys.stdout.flush()
os._exit(0)  # interpreter teardown can hang after write_h5
'@ | Set-Content -Path $PreprocessPy -Encoding utf8

function Get-DatasetXml($outFolder) {
    # the BigStitcher xml written by write_h5 (not the .xml~N backups BigStitcher makes)
    Get-ChildItem -Path $outFolder -Filter "*.xml" -File -ErrorAction SilentlyContinue |
        Where-Object { $_.Extension -eq ".xml" } | Select-Object -First 1
}

function Invoke-FijiMacro($macro, $xml, $log) {
    Write-Host "--- Fiji: $(Split-Path $macro -Leaf)"
    Add-Content -Path $log -Encoding utf8 -Value "--- $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') Fiji: $macro $xml"
    # Start-Process -Wait: in PowerShell the Fiji exe returns at once, before Fiji finishes
    $p = Start-Process -FilePath $Fiji -Wait -NoNewWindow -PassThru `
        -ArgumentList "--headless -macro `"$macro`" `"$xml`""
    if ($p.ExitCode -ne 0) { throw "Fiji exited with code $($p.ExitCode) on $macro" }
}

# ---- main loop -----------------------------------------------------------------
$summary = @()
foreach ($acq in $Acquisitions) {
    $dataset   = Split-Path $acq -Leaf
    $parent    = Split-Path (Split-Path $acq -Parent) -Leaf
    $outFolder = Join-Path (Join-Path $OutRoot $parent) ($dataset + "_out")
    $log       = Join-Path $outFolder ($dataset + "_pipeline.log")
    $t0 = Get-Date
    Write-Host ""
    Write-Host "=================================================================="
    Write-Host "$dataset"
    Write-Host "  raw: $acq"
    Write-Host "  out: $outFolder"
    Write-Host "=================================================================="
    New-Item -ItemType Directory -Force -Path $outFolder | Out-Null

    try {
        # --- 0. preprocessing ---
        $xmlItem = Get-DatasetXml $outFolder
        if ($xmlItem) {
            Write-Host "--- preprocessing: skipped, xml exists ($($xmlItem.Name))"
        } else {
            Write-Host "--- preprocessing (diSPIM_utils)"
            $env:DISPIM_LOG_TO_STDOUT = "1"
            $env:PYTHONIOENCODING = "utf-8"
            $ErrorActionPreference = "Continue"   # python's stderr must not stop the script
            & $Python -u $PreprocessPy $DispimUtils $acq $outFolder $ResamplingWorkers $ResamplingMethod 2>&1 |
                ForEach-Object { "$_" } | Tee-Object -FilePath $log -Append
            $rc = $LASTEXITCODE
            $ErrorActionPreference = "Stop"
            if ($rc -ne 0) { throw "preprocessing failed (exit code $rc), see $log" }
            $xmlItem = Get-DatasetXml $outFolder
            if (-not $xmlItem) { throw "no xml in $outFolder after preprocessing" }
        }
        $xml = $xmlItem.FullName
        $viewsZarr = Join-Path (Join-Path $outFolder "views") ($xmlItem.BaseName + "_views.zarr")
        if (Test-Path $viewsZarr) {
            Write-Host "--- BigStitcher: skipped, views zarr exists ($viewsZarr)"
            $summary += "SKIPPED  $dataset (views zarr exists)"
            continue
        }

        # --- 1. interest points ---
        Invoke-FijiMacro "$Macros\01_find_interest_points.ijm" $xml $log
        if (-not (Select-String -Path $xml -Pattern 'label="beads"' -Quiet)) {
            throw "no 'beads' interest points in $xml after step 1"
        }
        # --- 2. registration ---
        Invoke-FijiMacro "$Macros\02_register.ijm" $xml $log
        # --- 3. export views ---
        Invoke-FijiMacro "$Macros\03_export_views_zarr.ijm" $xml $log
        if (-not (Test-Path $viewsZarr)) { throw "views zarr not written: $viewsZarr" }

        $dt = (Get-Date) - $t0
        $summary += "OK       $dataset ({0:hh\:mm\:ss}) -> $viewsZarr" -f $dt
    }
    catch {
        $ErrorActionPreference = "Stop"
        Write-Host "ERROR: $_" -ForegroundColor Red
        Add-Content -Path $log -Encoding utf8 -Value "ERROR: $_"
        $summary += "FAILED   $dataset : $_"
    }
}

Write-Host ""
Write-Host "=================================================================="
Write-Host "SUMMARY"
$summary | ForEach-Object { Write-Host $_ }
Write-Host "=================================================================="
