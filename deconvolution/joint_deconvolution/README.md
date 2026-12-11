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


