# Can the June Paris grid be repaired without moving the old vertices?

Yes, for 43 recurring stripes in PHercParis4 w038–045. The June flattened mesh retains coordinates lost during normalization. Transferring them back and replaying the fourfold export preserves every previously valid vertex. **260 short-lived, eight-wide row gaps remain.** The result is useful when an application still depends on the old June UV layout.

The [original report and discussion](https://github.com/ScrollPrize/villa/issues/2923) identified this defect, the 43 stripes and the quarter-scale explanation. This follow-up tests a source-based repair against published coordinates and the later July mesh. It also reprojects existing 3D ink scores in 43 local windows. Physical layer identity and text interpretation remain open.

[Before and after instructions](#reprojecting-3d-ink-scores) · [Geometry results and SHA-256 hashes](results/metrics.json) · [Python analysis](validate.py) · [C++ distance search](closest.cpp) · [Verification](check.py) · [Tests](tests/test_validation.py)

## Reproduce the results

From the repository root, use a fresh Python 3.11+ environment, a C++17 compiler and a Unix shell. The test suite uses `c++`. The study reads 12 public TIFF planes, about 672 MiB total. It reuses a local cache and needs a new output directory. Allow 2 GiB of free disk and at least 4 GiB of available memory. A cached run on macOS arm64 took 87 seconds with Python 3.15.2, NumPy 2.5.5, SciPy 1.18.1 and Apple Clang 21.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt pytest
python -m pytest -q
c++ -std=c++17 -O3 addendum/closest.cpp -o ./closest
python -m addendum.validate --cache cache --out june-check --exe ./closest
python -m addendum.check june-check
```

The last command compares every aggregate field, including all input hashes, and checks counts against the generated run and flag files. It allows small last-place differences in floating-point summaries. If it fails, check the hashes, environment and first differing field before interpreting a new result.

- `metrics.json` records both diagonal choices, per-stripe results and holdouts by column and position.
- `runs.csv` has one row per completely filled interior run. Empty spacing ratios indicate insufficient nearby support. Distances use the first diagonal.
- `unusual-spacing.csv` lists the 72 runs outside the exploratory spacing interval.
- `large-distance.csv` lists 3,416 repaired points farther than 40 native voxels from the July reference under the first diagonal.

These three CSVs stay local. All indices start at zero. For a separate copy of the coordinate rasters or the three CT inspections, see the [main study](../README.md).

## Reprojecting 3D ink scores

To see the before and after panels, run the [projection](projection.py) and [viewer](viewer.py) from the repository root. This needs the Python dependencies above and a build of `imagecodecs` with Blosc and Zstandard. The projection can run by itself without compiling the distance helper. A cold run downloads about 471 MiB across 69 objects, including nine TIFF planes shared with the geometric study. A cached run took about eight seconds. No GPU is required.

```sh
python -m addendum.projection --cache cache --out strips
python -m addendum.viewer strips
```

Open `strips/review.html` locally. Select any of the 43 normalized columns. The two panels show the released image and a fresh projection at the same pixel locations and native display scale. Hover or touch to inspect scores. The outlines can be hidden. The optional `--ko` flag on the viewer writes `review-ko.html` instead. Keep the generated HTML and `windows.npz` local. Only [aggregate results and hashes](results/projection.json) ship here.

### Data and method

The public PHercParis4 catalog links the June 2D max projection to the native 2.4 µm mesh and model 20260428123845. We read the **existing 3D model output** on scan 20260411134726. This step rerenders the scores from the volume without running a new model on the CT. No image pixels are interpolated across the gap.

We independently implemented the sampling conventions documented in the public rendering provenance and the upstream [renderer](https://github.com/ScrollPrize/villa/blob/87757aa400e795582c5bb4203386d62fc1246373/volume-cartographer/apps/src/vc_render_tifxyz.cpp), [surface](https://github.com/ScrollPrize/villa/blob/87757aa400e795582c5bb4203386d62fc1246373/volume-cartographer/core/src/QuadSurface.cpp), [normal](https://github.com/ScrollPrize/villa/blob/87757aa400e795582c5bb4203386d62fc1246373/volume-cartographer/core/src/Geometry.cpp) and [sampler](https://github.com/ScrollPrize/villa/blob/87757aa400e795582c5bb4203386d62fc1246373/volume-cartographer/core/src/Slicing.cpp) at the cataloged revision.

1. Read rows 5,888 through 6,015 of the released level-0 2D projection. This single 128-row block includes native row 1,200 from the earlier CT inspection. Keep all 43 stripes. Each window spans 256 output pixels horizontally, with 50 central pixels and 103 controls on each side.
2. Map output index `u` to approximately `(u + 0.5) / 5` in native mesh indices. Preserve the tile origin and float32 rounding of the reference renderer. Bilinearly evaluate 3D coordinates and divide by four for level 2 of the 3D predictions. Compute the normal from central differences at the nearest mesh vertex.
3. Take the maximum uint8 score over 11 nearest-voxel samples at offsets −5 through +5 along the unit normal. This uses 57 public 3D chunks. A missing input object stops the run.
4. Compare to the old projection on the flanks. Check intact strips separately by masking the same shifted normalized positions as the geometric trials, refitting the source map and replacing all eight native positions that affect those strips. Compare both the source and a straight 3D chord to the published scores at the same locations. The 2D reference never selects positions or fits coordinates.

### Results and limitations

Eight missing mesh columns also invalidate normals on both neighboring columns. At five pixels per native step that produces a 50-pixel band in these windows. All **275,200** pixel values in the published central bands were zero. After reprojection the median score was 2, the 95th percentile 158 and the maximum 253. Of those pixels 15,304 scored at least 128. This midpoint is a descriptive count only. Low positive values occur throughout the background.

| Comparison to the existing projection | Pixels | Exact matches | Mean absolute score difference | Maximum |
|---|---:|---:|---:|---:|
| Untouched flanks | 1,133,824 | 1,133,700 (99.989%) | 0.00158 | 123 |
| Held out, source replay | 524,800 | 524,708 (99.982%) | 0.00228 | 88 |
| Held out, straight chord | 524,800 | 484,161 (92.256%) | 1.48407 | 250 |

The source had lower mean absolute error in all 82 held-out windows. Rounding near voxel boundaries can produce large individual score changes. The viewer checks input hashes and local summaries, and reports any difference from the archived platform. A high agreement rate on intact windows tests **projection replay**. There is no valid June ink target in the actual gaps. One 128-row block does not represent the full height. Nearby layers can contribute to a normal maximum. A bright region is insufficient to identify ink, a character or a reading.

## What changed in June

The released June 23 native grid measures 2,376 × 9,268. We checked the original support mask at every location. The maximum replay deviation on previously valid coordinates was 0.01162 native voxels. The output keeps the original float32 bit patterns at all 19,554,616 of those vertices. The check compares the unsigned 32-bit representation of each non-edited coordinate, including the remaining missing-value sentinels. The repair adds 716,048 vertices, bringing the supported count to 20,270,664.

A run means exactly eight consecutive missing positions in one row between two valid positions. A recurring start occurs in at least 10% of all rows.

| Check | Released | Repaired |
|---|---:|---:|
| Interior eight-wide runs | 89,682 | 260 |
| Distinct starts | 103 | 65 |
| Recurring starts | 43 | 0 |
| Most rows at one start | 2,140 | 4 |

The repair fills 89,442 complete runs, or 715,536 vertices. Another 512 recovered positions lie outside those complete runs. Of the remaining 260 runs, 240 already had the same start and width. Twenty gaps became eight wide after a partial fill. No recurring eight-wide bands appeared in the transposed check. These counts concern only this particular gap width.

### Local spacing

A missing normalized column `c` removes native columns `4c−2 … 4c+5` wherever the flanks are intact. Connecting the endpoints at `4c−3` and `4c+6` gives **nine** intervals. We divide the repaired path length by nine and then by the median of four untouched steps on each side. The 64 runs missing part of that comparison neighborhood remain in the other analyses.

| Quantity on 89,378 comparable runs | 5th percentile | Median | 95th percentile |
|---|---:|---:|---:|
| Mean repaired step / local step | 0.99372 | 0.99990 | 1.00488 |
| Straight chord per interval / local step | 0.98946 | 0.99962 | 1.00355 |

The repaired ratio ranged from 0.81848 to 1.15768. We retain all runs and flag those outside 0.90–1.10. Neither threshold certifies a particular sheet.

## Hiding known coordinates

We moved the 43 normalized trial columns five positions left and five positions right in separate trials. A first pass triggered the missing-source safeguard on columns with existing single-cell gaps. We then excluded every proposed column containing any such gap, two per side. The excluded columns were 1,597 and 1,825 on the left, and 1,194 and 1,483 on the right.

For each of the 41 remaining columns per side we hide all positions with valid immediate neighbors before fitting the index map. The original normalized values at hidden positions and their native counterparts do not enter the fit. The flattened parent still contains the source coordinates. Each fit recovered the map `(594−r, 2317−c)` on the surviving grid. We score only complete eight-position strips with untouched native endpoints. This leaves 992 and 880 positions outside the paired comparison. We still checked source recovery on those partial strips. Their maximum error was 0.00829 voxels on each side. Both predictions use the same float32 output precision. The chord places points at fractions 1/9 through 8/9 between the published anchors.

| Trial | Scored points | Source P95 | Chord P95 | Source maximum |
|---|---:|---:|---:|---:|
| Five left | 726,784 | 0.00437 | 5.57949 | 0.00895 |
| Five right | 726,304 | 0.00437 | 5.48588 | 0.01587 |

All distances are Euclidean in native 2.4 µm voxels. The source has smaller P95 error in every tested column. This measures recovery of **published coordinates** on intact strips. The missing strips themselves have no June target. The chord is an unconditional geometric baseline. We did not reproduce another program's eligibility filters.

## Cross-check against the July reconstruction

Both native meshes use scan 20260411134726. July 1 has different surface parameters and extent. We therefore compare in 3D, building two triangles for each of 31,098,193 fully supported July quads. A hierarchy of bounding boxes prunes regions by their minimum possible distance. Each remaining triangle is tested against the query point, including edges and degenerate faces. Every repaired point is included. No closest quad for a repaired point had a missing neighbor in its 3 × 3 neighborhood.

| Distance to the July triangles, NW–SE diagonal | Count | Median | P95 | Maximum |
|---|---:|---:|---:|---:|
| All restored coordinates | 716,048 | 1.431 | 13.655 | 118.738 |
| Restored in complete runs | 715,536 | 1.431 | 13.662 | 118.738 |
| Straight chord in those runs | 715,536 | 1.982 | 14.407 | 111.411 |
| Untouched endpoints of those runs | 178,884 | 1.486 | 13.743 | 108.031 |

On mean distance per run the source was closer in 54,850 of 89,442 runs (61.32%). The chord was closer in the remaining 34,592. Omitting one stripe at a time gave shares from 61.12% to 61.56%. Adjacent rows are correlated, so this is a sensitivity check only.

The worst point was June row 906, column 5,087. Its two original anchors were already 55.78 and 102.57 voxels from July. Of the 705 complete runs with any repaired distance over 40, zero had **both** anchor distances at or below 10. These exploratory cutoffs help prioritize inspection. They cannot distinguish registration drift, an adjacent layer, segmentation differences or a poor reconstruction.

Switching to the NE–SW diagonal gave a median of 1.431, P95 of 13.662 and maximum of 118.784 at the same June position. The number of distances over 40 changed to 3,417. The P95 absolute change across the two triangulations was 0.128 voxel.

**Limitation.** The July reference is a second reconstruction of the same scan. A nearest triangle can belong to another layer. The maximum above is a discrepancy between reconstructions. A true maximum error against the papyrus in the CT remains unknown. The 3D score projection above cannot resolve this ambiguity.

## Credit and scope

See the [data attribution and license](../README.md#data-attribution-and-license) and [Vesuvius data terms](https://scrollprize.org/data#licenses). The [MIT license](../LICENSE) covers the new software and documentation. The upstream scans and meshes remain subject to their own terms. No original TIFFs or volume samples are distributed here. OpenAI Codex implemented and ran this analysis with an independent AI review by Antigravity.
