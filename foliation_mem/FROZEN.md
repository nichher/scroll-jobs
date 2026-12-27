# Frozen before any change (2026-12-27)
Base: foliation 0.5.0, commit 0f862a7, PHerc0139 z 3072 to 7936 (19 slabs), no fibres, author's command.
"Same result" = with the same package versions and instruction set (common.sh), on the same patches:
 1. every array of layers*.npz (number per patch x, sheet, use, up, dn, pitch, optimal) has the same bytes; relations*.npz and surface*.npz too (value and dtype);
 2. turns.json and every written tifxyz file have the same bytes;
 3. the author's scores: 90.43 % exact / 99.13 % within one (winding.py), 91.45 % (surfaces.py);
 4. the author's own tests pass.
A change of storage type is allowed only between functions, never in a file.
Bar: peak (largest RSS of one process, and sum of PSS of all) of the whole run at most half of the unchanged run on the same machine type; time at most 1.5 x.
Step C bar: all 82 slabs, sum of PSS under 14 GB on a 16 GB runner (2 GB for the system), certified optimal, scored with the author's scripts.
