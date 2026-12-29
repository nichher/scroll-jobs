# A whole scroll unwrapped on 16 GB of memory, at no cost

**What this is.** A memory-lean version of [foliation](https://github.com/saksham-loonker/SpiraFolia) (SpiraFolia 0.5.0, MIT licence) and a chain of jobs that runs it over a whole scroll on 4-core machines with 16 GB of memory. We used GitHub's free public runners. foliation gives every wrap of a scroll its number, starting from the scroll team's surface prediction. Its own page says that a whole-scroll solve of PHerc0139 is unfinished. Here it runs over all 20,974 slices of PHerc0139 and writes 161 turns as tifxyz surfaces.

**It is the same method.** On the author's test region (19 slabs, z 3072 to 7936) this version writes the same bytes as the original: all 3,091 files (relations, numbers, surfaces, `turns.json`, every tifxyz file) are identical. The whole-scroll run uses the author's settings. Only the use of memory and the cutting into jobs are new. Two optional changes that do alter the output are listed apart, below.

Nothing here is peer reviewed. The code, the runs and this text were made by an AI assistant (Claude) directed by Nicholas Hernandez. No other person has run it yet.

## Numbers

Test region, original against this version on the same kind of machine:

| stage | peak memory, original | peak memory, this version |
|---|---|---|
| relations | 7.8 GB | 1.5 GB |
| solve | 5.1 GB | 1.8 GB |
| surfaces | 4.3 GB | 2.8 GB |

Whole PHerc0139 (scan 20250728140407, 9.36 µm):

| | |
|---|---|
| size | 20,974 slices in 82 slabs; 325 million patches, 24.0 million groups of patches, 147 million relations |
| patches and relations | 14 jobs of 27 to 74 minutes |
| solve | one job, 4.9 hours, peak 9.1 GB, certified optimal |
| surfaces | 14 jobs of 17 to 82 minutes |
| turns | 1,611 surface pieces of 161 turns; 7.2 hours in two jobs, peak 10.2 GB |
| in all | about 40 hours of a 4-core machine, about 16 hours by the clock, $0 |

Scores against the scroll team's traces (w023 to w059), with SpiraFolia's own `bench/surfaces.py`: a traced point is *covered* if a written surface passes within 3 voxels, and *right* if that surface has the right wrap number.

Whole traced height (29 slabs), both scored here in one run (`.github/workflows/whole_compare.yml`):

| | covered | right, of covered | at most one off | right, of all points |
|---|---|---|---|---|
| this run, as first written | 73.7% | 88.1% | 98.1% | 64.9% |
| [pherc139-unrolled](https://github.com/AndreasHad04/pherc139-unrolled), its turns of 28 December (commit `ded75e7`) | 76.3% | 88.3% | 97.9% | 67.4% |

The two programs are equally often right; pherc139-unrolled covers more. Both fall to 46 to 60% right on the same two slabs. A second writing of our turns with the settings of the last line of the next table is running; its numbers will be added here.

Test region (19 slabs):

| | covered | right, of covered | right, of all points |
|---|---|---|---|
| foliation 0.5.0, as published by its author | 74.8% | 91.5% | 68.4% |
| this version, author's settings | 74.8% | 91.5% | 68.4% |
| pherc139-unrolled 1.1 (number from the SpiraFolia page) | 77.6% | 91.9% | 71.3% |
| this version, other weights and other writing with a 5-voxel grid (see below; weights chosen on these same traces) | 77.9% | 91.2% | 71.1% |

Wrap numbers of the patches themselves (`bench/winding.py`), whole traced height: 87.1% exact and 97.8% within one, on 10.2 million traced points.

## What was changed

Same output, less memory (files in `own/foliation/`, laid over the pinned source):
- Relations are built slab by slab in 32-bit columns, without keeping three whole slabs in memory.
- The solver's starting guess is computed without storing its matrices; groups of patches are merged without 64-bit products.
- The solve saves its state and can go on after an interruption. Turns are written largest first, within a memory budget, and a turn that is written is not written again.
- The scroll is cut into 14 parts of 6 slabs for patches and relations, and for surfaces.

Changes that alter the output:
- **Seams between parts.** Parts number the patches of a shared slab differently, so the relations across 5 of the 13 part boundaries had to be built again (`seam.py`). Without this the whole scroll scored 52.2% right; with it 88.1%.
- **Optional weights** (`var.py`: `a` 0.15, `settle` 0, contact weights squared). On the test region they raise the right share of the patches from 90.4% to 91.0%. They were chosen on the same traces, so that gain is too optimistic. The whole-scroll run does not use them.
- **Optional writing** (`more.py`, `stage_c.py`): surface points are moved onto the patch of their own wrap (0.3 to 0.4 voxels on average), holes up to 500 voxels wide are closed instead of 200, small pieces are kept, and the grid is 5 to 8 voxels instead of 20. On the test region this raises coverage from 74.4% to 77.5–77.9%, and the right share falls by about one point because bridged places are less often right.

Tried without gain, so that nobody has to repeat it: weakening links that a classifier calls doubtful (features: shape, the scan along the link, the local spacing of wraps, loops through other links; best score 0.75 where 0.5 is chance); shifting the surfaces along their normal (the traces sit centred on the predicted sheet, median 0.2 voxels); using half of the traces as fixed truth (the other half does not improve).

## Run it

Each stage is one command on files in a work folder. The jobs in `.github/workflows/` (`foliation_mem_c`, `foliation_seam`, `foliation_mem_d`, `foliation_mem_e`) run exactly these on `ubuntu-24.04` and pass the files on as artifacts.

```bash
. foliation_mem/common.sh; get_source; ours          # pinned SpiraFolia source, our files laid over it, pinned packages
export P SRC PYTHONPATH=$ROOT/ours; cd $ROOT
python foliation_mem/part_c.py work 0 5              # patches and relations of slabs 0 to 5; repeat for 6-11, ... 78-81
python foliation_mem/stage_c.py work solve           # numbers of all wraps; needs every part
python foliation_mem/stage_c.py work surface 0 5     # level sets; repeat for the other parts
python foliation_mem/stage_c.py work snap 0 5        # optional: move the surfaces onto the patches
WRITE=8,250,0 python foliation_mem/stage_c.py work turns turns 9   # tifxyz turns; 9 = memory budget in GB
```

`common.sh` fixes one instruction set for numpy and numba, so that results are the same on every x86-64 machine. The volume and the box of PHerc0139 are set in `common.sh` and `part_c.py`.

## Output

One folder per surface piece in tifxyz form (`x.tif`, `y.tif`, `z.tif`, `meta.json` with the turn number), and `turns.json`. The turns of the first writing are the artifact `fm-E-turns` of [this run](https://github.com/nichher/scroll-jobs/actions/runs/52578095648) (368 MB, kept until 29 March 2027; GitHub asks for a login to download artifacts). Scores and logs of every stage are in the branch [`foliation-results`](https://github.com/nichher/scroll-jobs/tree/foliation-results).

## Limits

- One scroll so far, and PHerc0139 is not one of the Grand Prize scrolls.
- It is as often right as the best published unrolling of this scroll, not more often.
- The reference is not exact. Two independent programs fail on the same slabs, the SpiraFolia page reports 6.3% of points where two programs agree against the traces, and 22% of the traced points lie more than 3 voxels from the predicted sheet, so no program that follows the prediction can cover them.
- The solve needed 9.1 GB for this scroll. A larger scroll may not fit into 16 GB.
- Slabs 0 to 2 (below the scroll) are left out. x86-64 Linux only.

## Credit and licence

foliation is by the SpiraFolia author (saksham-loonker); this version starts from commit `0f862a7` and keeps its MIT licence and copyright notice (`own/LICENSE`). The files in `own/foliation/` are changed copies of his; everything else in this folder is ours, also under MIT. The reference traces, the scan and the surface prediction are the Vesuvius Challenge team's. pherc139-unrolled is by AndreasHad04.
