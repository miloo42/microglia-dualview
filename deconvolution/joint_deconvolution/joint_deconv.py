"""Dual-view joint Richardson-Lucy deconvolution, with traditional or unmatched
(Wiener-Butterworth) back projectors, after Guo et al. 2020.

Guo, M. et al. Rapid image deconvolution and multiview fusion for optical
microscopy. Nat Biotechnol 38, 1337-1346 (2020). Code: regDeconProject,
WBDeconvolution/DeconDualView.m (joint deconvolution) and BackProjector.m
(back projectors), ported here.

Joint deconvolution keeps one estimate of the object, starts it from the mean
of the two views, and in every iteration updates it with view A (PSF A) and then
with view B (PSF B). The per-view alternative (deconvolve each view, then fuse by
geometric mean) is in ../dualview_deconv.py. The bare algorithm, without the
processing around it, is in joint_deconv_basics.ipynb.

Checked against Guo's test data (WBDeconvolution/DataForTest_lightsheet): the
same functions reproduce his single-view traditional RL result (10 iterations)
to within 1 grey level of his 16-bit output.

Edit the CONFIG section below and run:  python joint_deconv.py
Or import it and call run_dataset() / joint_rl() from a notebook.

Inputs: the two views, registered to each other and with the same shape (e.g.
exported from BigStitcher), as tif or zarr; one PSF per view, in the same axis
order and voxel size as the views (e.g. ../theoretical-psf/psfr1.tiff, psfr2.tiff).
The whole volume is held on the GPU: about 10 float32/complex64 copies of the
stack, so crop large volumes first (see TODO).

TODO
- Process large volumes in overlapping subvolumes (dask map_overlap); see
  ../chunk_overlap_notes.md for the overlap. Guo et al. use 640^3 subvolumes and crop
  45 px from each edge (ClearedTissueProcessing/BigData_Postprocessing.m).
- Background subtraction before deconvolution (see the plan in the README): RL
  treats the camera offset as signal.
- Benchmark: traditional vs Wiener-Butterworth back projector (iterations needed,
  time, artefacts) and joint vs per-view + geometric mean (../dualview_deconv.py).
- Done: unmatched back projectors (BP_TYPE); theoretical PSF tried (R6, Nov 2025);
  saved iterations stacked with the iteration as the first axis, so napari shows
  it as a slider.
"""
import time
from pathlib import Path

import numpy as np

# ============================== CONFIG ==============================
# One entry per pair of registered views; all pairs use the same PSFs.
DATASETS = [
    {"name": "<dataset name>",
     "view_a": r"<path to view A: .tif, or .zarr array>",
     "view_b": r"<path to view B: .tif, or .zarr array>"},
]
PSF_A = r"<path to PSF of view A (.tif)>"
PSF_B = r"<path to PSF of view B (.tif)>"
OUT_DIR = r"<output folder>"

ITERATIONS = 10
SAVE_ITERATIONS = [1, 2, 3, 5, 10]   # also saved, stacked (iteration = axis 0); [] for none
SMALL_VALUE = 0.01                   # floor of data and estimate (Guo: smallValue)

# Back projector: "traditional" (flipped PSF, plain RL), "wiener",
# "butterworth" or "wiener-butterworth" (Guo's WB). Ignored for "traditional".
BP_TYPE = "wiener-butterworth"
BP_ALPHA = 0.05     # Wiener parameter; 1 = use the flipped PSF's OTF gain at the cutoff
BP_BETA = 1         # OTF gain of the back projector at the cutoff; 1 = as the flipped PSF
BP_ORDER = 10       # Butterworth order n
BP_RES = None       # resolution cutoff per axis in voxels; None = the PSF's FWHM

USE_GPU = True
GPU_ID = 0
SAVE_FORMAT = "zarr"          # "zarr" or "tif"
OUT_DTYPE = "float32"         # "float32" or "uint16" (clipped)
SAVE_COMPARISONS = True       # also save mean and geometric mean of the raw views
SAVE_BACK_PROJECTORS = True   # save the back projectors as tif, to check them
# ====================================================================


# ---------------------------- backend -----------------------------
def get_xp(use_gpu=True, gpu_id=0):
    """Return cupy (on device gpu_id) or numpy if no GPU is usable."""
    if use_gpu:
        try:
            import cupy as cp
            cp.cuda.Device(gpu_id).use()
            cp.zeros(1)
            return cp
        except Exception as e:  # no cupy, no GPU, driver problem
            print(f"GPU not usable ({e}); running on the CPU")
    return np


def to_numpy(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


def free_gpu(xp):
    if xp is not np:
        xp.get_default_memory_pool().free_all_blocks()
        xp.get_default_pinned_memory_pool().free_all_blocks()
        xp.fft.config.get_plan_cache().clear()


def gpu_memory(xp):
    if xp is np:
        return ""
    free, total = xp.cuda.runtime.memGetInfo()
    return f"GPU {(total - free) / 2**30:.1f} / {total / 2**30:.1f} GB used"


# ------------------------------ I/O -------------------------------
def load_stack(path):
    """Load a 3D stack from a tif or a zarr array, as float32."""
    path = str(path)
    if ".zarr" in path:
        import dask.array as da
        return da.from_zarr(path).compute().astype(np.float32)
    from tifffile import imread
    return imread(path).astype(np.float32)


def save_stack(arr, path, fmt=SAVE_FORMAT, dtype=OUT_DTYPE):
    """Save arr as <path>.zarr or <path>.tif, as float32 or clipped uint16."""
    arr = to_numpy(arr)
    if dtype == "uint16":
        arr = np.clip(arr, 0, 65535).astype(np.uint16)
    else:
        arr = arr.astype(np.float32)
    path = Path(path)
    if fmt == "zarr":
        import dask.array as da
        da.from_array(arr).to_zarr(str(path.with_suffix(".zarr")), overwrite=True)
    else:
        from tifffile import imwrite
        imwrite(path.with_suffix(".tif"), arr, imagej=arr.ndim <= 5 and dtype == "uint16")


# --------------------------- algorithm ----------------------------
def mround(x):
    """MATLAB round (half away from zero) for x >= 0."""
    return int(np.floor(x + 0.5))


def align_size(img, shape, pad_value=0):
    """Centre img in an array of the given shape, padding and/or cropping (Guo's align_size)."""
    big = tuple(max(a, b) for a, b in zip(img.shape, shape))
    tmp = np.full(big, pad_value, dtype=img.dtype)
    o = [mround((b - s) / 2) for b, s in zip(big, img.shape)]
    tmp[o[0]:o[0] + img.shape[0], o[1]:o[1] + img.shape[1], o[2]:o[2] + img.shape[2]] = img
    o = [mround((b - s) / 2) for b, s in zip(big, shape)]
    return tmp[o[0]:o[0] + shape[0], o[1]:o[1] + shape[1], o[2]:o[2] + shape[2]]


def fwhm_1d(y):
    """FWHM of a peak in samples, by linear interpolation at half maximum (Guo's fwhm)."""
    y = np.asarray(y, dtype=float)
    y = y / y.max()
    n = len(y)
    above = y > 0.5
    i = 1
    while i < n and above[i] == above[i - 1]:
        i += 1
    if i == n:
        return np.nan
    lead = (i - 1) + (0.5 - y[i - 1]) / (y[i] - y[i - 1])
    i = int(np.argmax(y)) + 1
    while i < n - 1 and above[i] == above[i - 1]:
        i += 1
    if i >= n - 1:
        return np.nan
    trail = (i - 1) + (0.5 - y[i - 1]) / (y[i] - y[i - 1])
    return trail - lead


def fwhm_psf(psf):
    """FWHM along each axis, on the lines through the brightest voxel."""
    c = np.unravel_index(np.argmax(psf), psf.shape)
    return (fwhm_1d(psf[:, c[1], c[2]]),
            fwhm_1d(psf[c[0], :, c[2]]),
            fwhm_1d(psf[c[0], c[1], :]))


def back_projector(psf_fp, bp_type="wiener-butterworth", alpha=0.05, beta=1, n=10,
                   res=None, verbose=True):
    """Back projector for RL, in real space and at the PSF's size (Guo's BackProjector.m).

    bp_type: "traditional" (flipped PSF), "wiener", "butterworth" or "wiener-butterworth".
    alpha:   Wiener parameter (Guo: 0.0001-0.001, 0.05 in his light-sheet example);
             1 = the flipped PSF's OTF gain at the resolution cutoff.
    beta:    OTF gain of the back projector at the cutoff (0.001-0.01); 1 = as the flipped PSF.
    n:       Butterworth order (4-15).
    res:     resolution cutoff per axis, in voxels; None = the PSF's FWHM.
    """
    psf_fp = np.asarray(psf_fp, dtype=np.float32)
    shape = np.array(psf_fp.shape)
    c = (shape - 1) / 2                       # centre, 0-based (Guo: (S+1)/2, 1-based)
    flipped = psf_fp[::-1, ::-1, ::-1].copy()
    if bp_type == "traditional":
        return flipped

    res = np.asarray(fwhm_psf(psf_fp) if res is None else res, dtype=float)
    t = shape / res                           # frequency cutoff, in Fourier-grid pixels

    otf_flip = np.fft.fftn(np.fft.ifftshift(flipped))
    otf_abs = np.fft.fftshift(np.abs(otf_flip))
    m = otf_abs.max()

    def gain_at_cutoff(profile, d):
        i1 = max(mround(c[d] - t[d]), 0)
        i2 = min(mround(c[d] + t[d]), shape[d] - 1)
        return (profile[i1] + profile[i2]) / 2

    beta_fp = np.mean([gain_at_cutoff((otf_abs / m).max(axis=tuple(a for a in range(3) if a != d)), d)
                       for d in range(3)])
    if alpha == 1:
        alpha = beta_fp
    if beta == 1:
        beta = beta_fp

    w = sum(g ** 2 for g in np.meshgrid(*[(np.arange(s) - c[d]) / t[d] for d, s in enumerate(shape)],
                                        indexing="ij"))

    def butterworth(ee):
        if ee < 0:
            print(f"warning: Butterworth ee = {ee:.3g} < 0; lower beta or alpha")
        return np.fft.ifftshift(1 / np.sqrt(1 + ee * w ** n))

    otf_wiener = (otf_flip / m) / (np.abs(otf_flip / m) ** 2 + alpha)
    if bp_type == "wiener":
        otf_bp = otf_wiener
    elif bp_type == "butterworth":
        otf_bp = butterworth(1 / beta ** 2 - 1)
    elif bp_type == "wiener-butterworth":
        plane = np.fft.fftshift(np.abs(otf_wiener))[:, :, mround((shape[2] + 1) / 2) - 1]
        beta_wiener = gain_at_cutoff(plane.max(axis=1), 0)
        otf_bp = butterworth(beta_wiener / beta ** 2 - 1) * otf_wiener
    else:
        raise ValueError(f"unknown bp_type {bp_type!r}")
    if verbose:
        print(f"back projector {bp_type}: FWHM/cutoff {np.round(res, 2)} voxels, "
              f"alpha {alpha:.3g}, beta {beta:.3g}, n {n}")
    return np.fft.fftshift(np.real(np.fft.ifftn(otf_bp))).astype(np.float32)


def otf(psf, shape, xp=np):
    """OTF of a PSF normalised to sum 1, centred and padded/cropped to shape."""
    p = align_size((psf / psf.sum()).astype(np.float32), shape)
    return xp.fft.fftn(xp.fft.ifftshift(xp.asarray(p))).astype(xp.complex64)


def conv(vol, otf_, xp=np):
    """Circular 3D convolution with an OTF (Guo's ConvFFT3_S)."""
    return xp.real(xp.fft.ifftn(xp.fft.fftn(vol) * otf_)).astype(xp.float32)


def joint_rl(stack_a, stack_b, otfs, iterations, keep=(), small=SMALL_VALUE, xp=np, verbose=True):
    """Joint dual-view RL (Guo's DeconDualView.m).

    otfs: (otf_a_fp, otf_a_bp, otf_b_fp, otf_b_bp), each from otf().
    keep: iteration numbers (1 = after the first) to return as numpy copies.
    Returns the final estimate (numpy) and a dict {iteration: estimate}.
    """
    a_fp, a_bp, b_fp, b_bp = otfs
    a = xp.maximum(xp.asarray(stack_a, dtype=xp.float32), small)
    b = xp.maximum(xp.asarray(stack_b, dtype=xp.float32), small)
    est = (a + b) / 2
    kept = {}
    for it in range(1, iterations + 1):
        t0 = time.time()
        est = xp.maximum(est * conv(a / conv(est, a_fp, xp), a_bp, xp), small)
        est = xp.maximum(est * conv(b / conv(est, b_fp, xp), b_bp, xp), small)
        if it in keep:
            kept[it] = to_numpy(est).copy()
        if verbose:
            print(f"  iteration {it}/{iterations}: {time.time() - t0:.1f} s  {gpu_memory(xp)}")
    return to_numpy(est), kept


# --------------------------- processing ---------------------------
def make_back_projectors(psf_a, psf_b, out_dir=None):
    bps = []
    for name, psf in (("A", psf_a), ("B", psf_b)):
        bp = back_projector(psf, BP_TYPE, BP_ALPHA, BP_BETA, BP_ORDER, BP_RES)
        bps.append(bp)
        if out_dir is not None and SAVE_BACK_PROJECTORS:
            from tifffile import imwrite
            imwrite(Path(out_dir) / f"bp_{name}_{BP_TYPE}.tif", bp)
    return bps


def run_dataset(ds, psf_a, psf_b, bp_a, bp_b, xp, otf_cache):
    name = ds["name"]
    out = Path(OUT_DIR) / name
    out.mkdir(parents=True, exist_ok=True)
    print(f"\n{name}: loading")
    a = load_stack(ds["view_a"])
    b = load_stack(ds["view_b"])
    if a.shape != b.shape:
        raise ValueError(f"{name}: views differ in shape, {a.shape} vs {b.shape}")
    print(f"  shape {a.shape}")

    if SAVE_COMPARISONS:
        save_stack((a + b) / 2, out / "mean_raw")
        save_stack(np.sqrt(np.maximum(a, 0) * np.maximum(b, 0)), out / "gmean_raw")

    if a.shape not in otf_cache:   # the OTFs depend on the stack shape only
        otf_cache.clear()
        free_gpu(xp)
        otf_cache[a.shape] = (otf(psf_a, a.shape, xp), otf(bp_a, a.shape, xp),
                              otf(psf_b, a.shape, xp), otf(bp_b, a.shape, xp))

    t0 = time.time()
    est, kept = joint_rl(a, b, otf_cache[a.shape], ITERATIONS, keep=SAVE_ITERATIONS, xp=xp)
    print(f"  {ITERATIONS} iterations in {time.time() - t0:.0f} s")

    tag = f"joint_{BP_TYPE}_it{ITERATIONS}"
    save_stack(est, out / tag)
    if kept:
        its = sorted(kept)
        save_stack(np.stack([kept[i] for i in its]), out / f"joint_{BP_TYPE}_iterations")
        (out / f"joint_{BP_TYPE}_iterations.txt").write_text(
            "axis 0 = iterations " + ", ".join(map(str, its)) + "\n")
    return est


def main():
    xp = get_xp(USE_GPU, GPU_ID)
    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
    psf_a = load_stack(PSF_A)
    psf_b = load_stack(PSF_B)
    bp_a, bp_b = make_back_projectors(psf_a, psf_b, OUT_DIR)
    otf_cache = {}
    for ds in DATASETS:
        run_dataset(ds, psf_a, psf_b, bp_a, bp_b, xp, otf_cache)
    otf_cache.clear()
    free_gpu(xp)
    print("\ndone")


if __name__ == "__main__":
    main()
