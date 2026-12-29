# A whole scroll unwrapped on 16 GB of memory, at no cost

**What this is.** A memory-lean version of [foliation](https://github.com/saksham-loonker/SpiraFolia) (SpiraFolia 0.5.0, MIT licence) and a chain of jobs that runs it over a whole scroll on 4-core machines with 16 GB of memory. We used GitHub's free public runners. foliation gives every wrap of a scroll its number, starting from the scroll team's surface prediction. Its own page says that a whole-scroll solve of PHerc0139 is unfinished; its tallest released region is 46 mm of the 196 mm. Here it runs over all 20,974 slices of PHerc0139 and writes the turns as tifxyz surfaces that anyone can download.

**It is the same method.** On the author's test region (19 slabs, z 3072 to 7936) this version writes the same bytes as the original: all 3,091 files (relations, numbers, surfaces, `turns.json`, every tifxyz file) are identical ([digests and verdict](https://github.com/nichher/scroll-jobs/tree/foliation-results/B-52187676720/fm-B-res)). The whole-scroll run uses the author's settings. Only the use of memory and the cutting into jobs are new. Changes that do alter the output are listed apart, below.

**Other work on this scroll.** [pherc139-unrolled](https://github.com/AndreasHad04/pherc139-unrolled) (VOLUTA) published turns of the whole of PHerc0139 before this run, 118 turns in its version 1.1; its page says that the code follows in January. [windvote](https://github.com/Polymindefinitivo/windvote) solves whole scrolls on two CPU cores (PHerc0332, PHerc1667) and reports a 4.9 mm slab of PHerc0139. As far as we know this is the first run of SpiraFolia's method over a whole scroll, and all of its code is here to run again.

Nothing here is peer reviewed. The code, the runs and this text were made by an AI assistant (Claude) directed by Nicholas Hernandez. Nobody else has run it yet.

## Numbers

Test region, original against this version on the same kind of machine:

| stage | peak memory, original | peak memory, this version |
|---|---|---|
| relations | 7.8 GB | 1.5 GB |
| solve | 5.1 GB | 2.0 GB |
| surfaces | 4.3 GB | 2.8 GB |

Whole PHerc0139 (scan 20250728140407, 9.36 µm): 20,974 slices in 82 slabs, 325 million patches, 24.0 million groups of patches, 147 million relations.

| stage | jobs | time | peak memory |
|---|---|---|---|
| patches (4 slabs at once) and relations | 14 | 27 to 74 minutes each | 11.4 GB |
| seams between the parts | 5 | 13 to 22 minutes each | not measured |
| solve, certified optimal | 1 | 4.9 hours | 9.1 GB, under a hard limit of 14 GB without swap |
| surfaces | 14 | 18 to 82 minutes each | 11.5 GB |
| turns | 2, the first ran out of time | 7.3 hours | 10.2 GB |
| in all | | about 39 hours of a 4-core machine, about 16 hours by the clock | $0 |

Memory is the sum over the job's processes, read once a second. At every measured peak at least 3.5 GB of the machine's 16 GB were still free.

Scores against the scroll team's traces (w023 to w059), with SpiraFolia's own `bench/surfaces.py`: a traced point is *covered* if a written surface passes within 3 voxels, and *right* if that surface has the right wrap number.

Whole traced height (29 slabs), both scored here in one run (`.github/workflows/whole_compare.yml`):

| | covered | right, of covered | at most one off | right, of all points |
|---|---|---|---|---|
| this run, as first written | 73.7% | 88.1% | 98.1% | 64.9% |
| pherc139-unrolled, its turns of 28 December (commit `ded75e7`) | 76.3% | 88.3% | 97.9% | 67.4% |

The two programs are equally often right; pherc139-unrolled covers more. Both fall to 46 to 60% right on the same two slabs. A second writing of our turns with the other writing described below is running; its numbers will be added here.

Test region (19 slabs):

| | covered | right, of covered | right, of all points |
|---|---|---|---|
| foliation 0.5.0, as published by its author | 74.8% | 91.5% | 68.4% |
| this version, author's settings | 74.8% | 91.5% | 68.4% |
| pherc139-unrolled 1.1 (number from the SpiraFolia page) | 77.6% | 91.9% | 71.3% |
| this version, other weights and other writing (see below; the weights were chosen on these same traces) | 77.5 to 77.9% | 91.1 to 91.3% | 70.7 to 71.1% |

Wrap numbers of the patches themselves (`bench/winding.py`), whole traced height: 87.1% exact and 97.8% within one, on 10.2 million traced points.

**What was written.** 1,611 pieces, 12,500 cm² in all, of which 10,100 cm² lie on predicted sheet and the rest bridges holes. They carry 161 turn numbers. 121 numbers in a row (45 to 165) hold 99.4% of the area, each with more than 17 cm². pherc139-unrolled counts 118 turns. By SpiraFolia's own measure of the flattening (`stretch95` in `turns.json`), 370 pieces with 90.7% of the area lie flat: 95% of their area is stretched by less than 1.5. 903 pieces with 2.6% of the area fold over or collapse when flattened, among them the largest piece of all, `w055_0` (165 cm²).

![Plane 10,643 of the scan with the written turns](docs/plane10643.png)

*Plane 10,643 of the scan, at mid-height (the plane that pherc139-unrolled shows on its page), with the turns as first written. **a**, every piece of line where a written surface crosses the plane, coloured by its turn number. Magenta: pieces that do not lie flat when unrolled, 13% of the line in this plane: bridges across the scroll, pieces along the edge of the masked scan, and stretches of the outermost turns. The thin grey line left of the core is where one turn ends and the next begins. **b**, the framed 3.9 mm at the full resolution of the scan. 127 turn numbers cross this plane, with 8.6 m of line. Drawn by `figure_plane.py` from `plane_z10643.npz` in the branch of the turns.*

**A check without traces.** In that plane, along 720 rays from the axis, the turn number rises from one written sheet to the next at 99.7% of 62,820 steps: by one at 86.4%, by two at 11.2% (a sheet without a written surface lies between, or a number is skipped) and by more at 2.1%. It repeats at 0.3% and falls at 0.1%. This checks the order of the numbers on the pieces that lie flat, not that the numbers are right.

## What was changed

Same output, less memory (files in `own/foliation/`, laid over the pinned source):
- Relations are built slab by slab in 32-bit columns, without keeping three whole slabs in memory.
- The solver's starting guess is computed without storing its matrices; groups of patches are merged without 64-bit products.
- The solve saves its state and can go on after an interruption. Turns are written largest first, within a memory budget, and a turn that is written is not written again.
- The scroll is cut into 14 parts of 6 slabs for patches and relations, and for surfaces.

A separate line-by-line review of the changed files against the original (read access only, not by the author of the changes) found the relation and solver steps bit for bit equal on made-up inputs. It found one real difference: hole-bridging weights of 0.000025 or less are dropped, where the original keeps them. On the test region the output is identical all the same.

Changes that alter the output:
- **Seams between parts.** The parts are made on separate machines. At 5 of the 13 part boundaries the two parts had numbered the patches of the shared slab differently, so the links across them pointed at the wrong patches. `diag_seams.py` finds such boundaries and `seam.py` builds their relations again. Without this the whole scroll scored 52.2% right; with it 88.1%.
- **Optional weights** (`var.py`: `a` 0.15, `settle` 0, contact weights squared). On the test region they raise the right share of the patches from 90.4% to 91.0%. They were chosen on the same traces, so that gain is too optimistic. The whole-scroll run does not use them.
- **Optional writing** (`more.py`, `stage_c.py`): surface points are moved onto the patch of their own wrap (0.3 to 0.4 voxels on average), holes up to about 500 voxels across are closed instead of 200, small pieces are kept, and the grid is 5 to 8 voxels instead of 20. On the test region this raises coverage from 74.4% to between 77.5% and 77.9%, and the right share falls by about one point because bridged places are less often right. Closing still larger holes lowers coverage again (76.2% with no limit).

Tried without gain, so that nobody has to repeat it: weakening links that a classifier calls doubtful (features: shape, the scan along the link, the local spacing of wraps, loops through other links; best score 0.75 where 0.5 is chance); shifting the surfaces along their normal (the traces sit centred on the predicted sheet, median 0.2 voxels); using half of the traces as fixed truth (the other half does not improve).

## Run it

The jobs in `.github/workflows/` run in this order and pass their files on as artifacts: `foliation_mem_c` (14 parts), `foliation_seam`, `foliation_mem_d` (solve, then 14 surface jobs), `foliation_mem_e` (turns and score). `after.sh` starts each next job and starts a job again that ran out of time. Each job runs one of these commands on `ubuntu-24.04`:

```bash
git clone --depth 1 https://github.com/nichher/scroll-jobs && cd scroll-jobs
export GITHUB_WORKSPACE=$PWD H=$PWD/foliation_mem        # the scripts look for the checkout here
. $H/common.sh; get_source; ours                         # pinned SpiraFolia source, our files laid over it, pinned packages
export P SRC PYTHONPATH=$ROOT/ours; cd $ROOT
python $H/part_c.py work 0 5                             # one part: patches and relations of slabs 0 to 5
python $H/seam.py work kept/work out 11                  # one boundary again, in the numbering that the parts kept
python $H/stage_c.py work solve                          # numbers of all wraps; needs the relations of every part
python $H/stage_c.py work surface 0 5                    # level sets of one part
python $H/stage_c.py work snap 0 5                       # optional: move the surfaces onto the patches
WRITE=8,250,0 python $H/stage_c.py work turns turns 9    # tifxyz turns; 9 = memory budget in GB
```

A region that fits one machine runs with one command, as SpiraFolia's own `foliation-scroll` does; `job_b.sh` does that for the test region and compares every file with the original. `plane.py` cuts the written turns with one plane of the scan and `figure_plane.py` draws the picture above. `common.sh` fixes one instruction set for numpy and numba, so that results are the same on every x86-64 machine, and reads the scan over HTTP with `net.py`. The turns stage holds 64 GB of files.

## Output

One folder per surface piece in tifxyz form (`x.tif`, `y.tif`, `z.tif`, `meta.json` with the turn number), and `turns.json`. **Download without a login:** branch [`pherc0139-turns`](https://github.com/nichher/scroll-jobs/tree/pherc0139-turns), tar files of whole turns under 100 MB each, with a list and SHA-256. Scores and logs of every stage are in the branch [`foliation-results`](https://github.com/nichher/scroll-jobs/tree/foliation-results).

## Limits

- One scroll so far, and PHerc0139 is not one of the Grand Prize scrolls. The chain is still tied to it: volume, box and axis file are set in `common.sh` and `part_c.py`, and the list of seams in two job files.
- It is as often right as the best published unrolling of this scroll, not more often, and it covers less.
- Outside the traced height (29 of 82 slabs) nothing checks the numbers.
- Not every piece is a turn. `w055_0` and `w056_0` (165 and 128 cm², two to three times a neighbouring turn) run over the whole height and do not flatten; the sheets of turns 55 and 56 are the second pieces there. 30 small stray pieces have numbers far below their neighbours' (5 to 43). 1,451 of the 1,611 pieces are not the largest of their turn; SpiraFolia finds such pieces right less often and marks them `unverified` in `turns.json`. Use `stretch95` and `iso10` to keep the good pieces.
- The reference is not exact. Two independent programs fail on the same slabs. The SpiraFolia page reports that where foliation and another program both have a surface, at 6.3% of the points they agree with each other against the trace. On the test region 22% of the traced points lie more than 3 voxels from the predicted sheet, so no program that follows the prediction can cover them.
- The solve needed 9.1 GB for this scroll. A larger scroll may not fit into 16 GB.
- Slabs 0 to 2 hold no patches and are left out. x86-64 Linux only.

## Credit and licence

foliation is by the SpiraFolia author (saksham-loonker); this version starts from commit `0f862a7` and keeps its MIT licence and copyright notice (`own/LICENSE`). The files in `own/foliation/` are changed copies of his; everything else in this folder is ours, also under MIT. The reference traces, the scan and the surface prediction are the Vesuvius Challenge team's. pherc139-unrolled is by AndreasHad04, windvote by Polymindefinitivo.
