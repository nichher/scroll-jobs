# Turns of PHerc0139, the whole scroll

First writing: grid of 20 voxels, settings of SpiraFolia 0.5.0. Written by run 52578095648 of [nichher/scroll-jobs](https://github.com/nichher/scroll-jobs). Method, scores and limits are on its [main page](https://github.com/nichher/scroll-jobs/blob/main/foliation_mem/README.md).

- `turns_wAAA-wBBB.tar` (5 files, 378 MB in all): 1611 tifxyz folders `wNNN_K` with `x.tif`, `y.tif`, `z.tif` and `meta.json`. NNN is the turn number and K is 0 for the largest piece of that turn. Coordinates are voxels of scan 20250728140407 (9.362 um). Every tar file can be used alone. Sizes and SHA-256 are in [INDEX.md](INDEX.md).
- `turns.json`: every piece with its turn number, its height, its area and the share of its area that bridges holes.
- `plane_z10643.npz`: where the turns cross plane 10643 of the scan, and the scan there.

One file without git: `https://github.com/nichher/scroll-jobs/raw/pherc0139-turns/<file>`

The numbers count turns from an arbitrary start. Pieces other than the largest of a turn are right less often (`unverified` in `turns.json`). A few small stray pieces carry numbers far from those of their neighbours.

Derived from the Vesuvius Challenge open data (scan and surface prediction of PHerc0139); the terms of that data apply to these files. Code: MIT.
