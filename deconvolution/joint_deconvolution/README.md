# Joint dual-view deconvolution

Richardson-Lucy (RL) deconvolution of two registered views into one estimate, after Guo et al. 2020 (*Rapid image
deconvolution and multiview fusion for optical microscopy*, Nat Biotechnol 38, 1337; code: regDeconProject,
`WBDeconvolution/DeconDualView.m` and `BackProjector.m`). The estimate starts as the mean of the two views; each iteration
updates it with view A and PSF A, then with view B and PSF B.

The per-view alternative, where each view is deconvolved on its own and the two are fused by geometric mean, is
`../dualview_deconv.py`.

## Files

- `joint_deconv_basics.ipynb`: the bare algorithm. Parameters, convolution, back projectors, joint RL, then a run of both
  methods with a max-projection comparison. Uses CuPy if a GPU is available, otherwise NumPy.
- `joint_deconv.py`: the same functions with the processing around them. Edit the CONFIG block at the top and run
  `python joint_deconv.py`, or import it in a notebook. It:
  - processes a list of view pairs in turn
  - falls back to the CPU if no GPU is usable
  - reads tif or zarr, writes zarr or tif as float32 or uint16
  - builds the OTFs once per stack shape
  - optionally saves the mean and geometric mean of the raw views, and the back projectors
  - prints the time and GPU memory of each iteration
  - saves the chosen iterations stacked with the iteration as the first axis, which napari shows as a slider

  The to-do list is in its docstring.

## Back projectors

- **traditional**: the flipped PSF, i.e. plain RL. Needs tens of iterations.
- **wiener-butterworth** (WB): Guo's unmatched back projector, a Wiener filter times a Butterworth low-pass. It boosts the
  frequencies the PSF passes weakly, so 1-2 iterations are enough. It is built from the PSF (port of `BackProjector.m`).
  The parameters are `alpha` (Wiener), `beta` (gain at the resolution cutoff), `n` (Butterworth order) and `res` (cutoff
  per axis in voxels; default the PSF's FWHM).
- The script also has Guo's `wiener` and `butterworth` back projectors on their own.

## Inputs

- The two views, registered to each other and with the same shape (e.g. exported from BigStitcher), as tif or zarr.
- One PSF per view, in the same axis order and voxel size as the views (e.g. `../theoretical-psf/psfr1.tiff`,
  `psfr2.tiff`).
- The whole volume is held in memory (about 10 float32/complex64 copies of the stack), so crop large volumes first.

## Checks

- On Guo's test data (`WBDeconvolution/DataForTest_lightsheet`), these functions reproduce his single-view traditional
  RL result (10 iterations) to within 1 grey level of his 16-bit output.
- On a synthetic sample (points; PSF A elongated along z, PSF B along x; Poisson noise), the median point FWHM
  (z / y / x, voxels) was:

  | | z | y | x |
  |---|---|---|---|
  | view A | 9.3 | 2.5 | 2.5 |
  | view B | 2.6 | 2.6 | 8.2 |
  | mean of views | 7.3 | 2.9 | 6.0 |
  | RL, 5 iterations | 2.6 | 1.8 | 2.6 |
  | RL, 20 iterations | 1.8 | 1.4 | 1.7 |
  | WB, 1 iteration | 2.6 | 1.9 | 2.7 |
  | WB, 3 iterations | 1.9 | 1.5 | 2.0 |

- The WB result has not been compared with Guo's own: his WB test-output folder is empty.

## Earlier notebooks

This replaces three notebooks and two scripts from 2025:

- `D:\Data\Microglia\2025_07_new_dw_pipeline\wbdeconvtest\`: `dualvew_deconv_python.ipynb`,
  `dualview_deconv_WB_claude.py`, `dualview_deconv_WB_claude_v2.py`
- `D:\Data\Microglia\2025_10_28_R6_dw_fusion_deconv_testing\dualvew_deconv.ipynb`
- `Y:\RAW_DATA\dSPIM\2025_11_dualview\R6_dw\dualvew_deconv_python.ipynb`

All of them used traditional RL only. The two scripts could also load a WB back projector from a file, but couldn't build
one.

In `2025_10_28_R6_dw_fusion_deconv_testing\dualvew_deconv.ipynb`, `output1.zarr` ... `output8.zarr` are the estimates after
2 ... 9 iterations (0-based indexing), not 1 ... 8.
