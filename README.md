# Seamcheck 1.2 for Vesuvius tifxyz meshes

Seamcheck recovers coordinates that survived in a flattened parent grid but disappeared in a normalized export. It finds the index mapping from measured XYZ points, checks every surviving vertex and copies only supported one-cell gaps. It writes separate coordinate rasters and an edit mask. The original remains untouched.

## Try the Paris repair with six files

For the June PHercParis4 w038–045 mesh in [villa issue 2923](https://github.com/ScrollPrize/villa/issues/2923), the older flattened grid still contains the missing coordinates. The short check downloads six public XYZ planes (25.9 MiB) and verifies their SHA-256 hashes. It needs no CT volumes, compiler or catalog scan.

From a copy of this repository, with Python 3.11+ and a Unix shell, run

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m seamcheck.paris --cache cache
```

Expect **43 columns, 20,489 restored vertices and 1,249,927 original valid vertices unchanged**. The rule leaves 322 other parent-only positions untouched. On a separate test at 23,853 hidden intact positions, the 95th percentile XYZ error is 0.000488 normalized voxels for the source copy and 1.981359 for the neighbor midpoint.

To inspect the actual coordinates and masks, add the three native 4× planes (252 MiB extra).

```sh
python -m seamcheck.paris --cache cache --native4 --out paris-review
```

In the 4× mesh the check restores **716,048 vertices**, keeps 19,554,616 valid vertices bit for bit and leaves 260 short eight-wide runs. Inspect the sheet in the CT before tracing. These figures measure support and agreement with published coordinates. The repaired regions have no June ground truth.

- Use a new output directory outside the cache on a filesystem supporting hard links. Under `normalized/` and `native-4x/`, `edited.tif` marks added vertices with 1 beside the three XYZ planes. Use a run only if `audit.json` is present. It appears after the saved planes and masks pass readback.
- Omit `--out` for a check without review copies. Add `--offline` to reuse a complete cache without network access. Without `--cache`, the check uses temporary storage. The code and tests are MIT licensed. Public data retain their own terms.

## How much does the choice of repair matter?

Both a straight bridge and the source repair support the same 114 previously unsupported samples among [3,024 published trace samples](tracks/README.md). Coverage alone cannot tell them apart.

We also hid intact strips and checked how closely each method reproduced the original projected scores. **Source replay gave fewer differing pixels in all 82 paired windows** from a single 128-row block. Of 524,800 pixels, 92 differed with source replay and 40,639 with the straight chord. This tests an existing 3D ink model's scores. It cannot establish layer identity or letter legibility in missing areas.

![Score differences per held-out window. Source replay has a median of 1 pixel and the straight chord has a median of 388.](addendum/results/holdout.svg)

[June and July geometry and score checks](addendum/README.md) · [Per-window values](addendum/results/projection.json) · [Figure code](addendum/score_plot.py) · [Full study](#reproduce)

## Other measurements

**Corpus screen.** A screen of 314 normalized meshes from 14 scrolls found two with repeated interior column losses. The affected PHerc1667 w011 mesh has 41 affected columns and 12,444 recoverable vertices. The June PHercParis4 w038–045 mesh has 43 affected columns and 20,489 recoverable vertices. The tool also maps the w011 repairs to the 2.399 µm and 1.129 µm releases after checking the official transformations against all surviving points. Replaying the validated 4× export for Paris restores 716,048 previously invalid high-resolution vertices. In three test strips, sampling CT through this geometry returns intensity in a blank region of the published surface volume. No text or ink identification is claimed.

**New diagnostic.** [Why these stripes appear](#why-these-stripes-appear) documents a mask replay across seven real parent / child pairs. The read-only diagnostic distinguishes a floating-point coverage pattern from ordinary open boundaries. Run it before deciding whether to inspect a candidate repair.

![Average published and resampled intensities at three columns](results/profiles.png)

Each point averages 41 rows and 8 adjacent columns. Shading identifies the 160-pixel core in each 321-pixel window. The flank correlations use unsmoothed pixel pairs outside the transition zones. [Binned values](results/profiles.csv) · [Section offsets](results/sections.json)

[Audit](results/audit.json) · [Full screen and file hashes](results/catalog.csv) · [Study input hashes](results/checksums.json) · [Geometry tests](tests/test_grid.py) · [Registration tests](tests/test_register.py)

## Why this matters

A missing column in a mesh interrupts tracing and sampling even if the CT data are present. One hole at the source can also invalidate both adjacent bilinear stencils. Interpolating straight across the two surviving neighbors can cut a corner on a curved sheet. For these exports, the earlier XYZ coordinates are still available.

The starting observation, the corrected count of 43 columns in Paris, the fourfold resampling hypothesis and its mask check come from [ScrollPrize/villa #2923 and its discussion](https://github.com/ScrollPrize/villa/issues/2923). The additional work here is a corpus screen, a second measured case on PHerc1667, a guarded source-transfer tool, a registration replay for the two r2 high-resolution exports, a blind control on intact columns, and a check against the original CT. The July Paris release is a useful negative control. This is a way to preserve the indexing of the older release where downstream work depends on it.

## Evidence

| Measurement | PHercParis4, June | PHerc1667, w011 |
|---|---:|---:|
| Normalized grid, height × width | 594 × 2,317 | 628 × 9,204 |
| Matched source row, column for target (r,c) | (594−r, 2317−c) | (707−r, 9203−c) |
| All existing coordinates checked | 1,249,927 | 4,393,003 |
| Largest measured Euclidean difference, voxels | 0.00360 | 0.04887 |
| Repeated single-cell columns | 43 | 41 |
| Coordinates recovered from the parent | 20,489 | 12,444 |
| Other parent-only coordinates left out | 322 | 1,555 |
| Originally valid vertices changed | 0 | 0 |
| Intact control vertices masked and retested | 23,853 | 13,346 |
| Source-copy error, 95th percentile, voxels | 0.00049 | 0.00063 |
| Neighbor midpoint error, 95th percentile, voxels | 1.98136 | 3.55995 |

### PHerc1667 across three scans

The native PHerc1667 7.91 µm mesh matches the normalized XYZ planes bit for bit. The 2.399 µm and 1.129 µm `-t2` exports share the missing mask but are in different scan frames. Copying coordinates directly into either would be wrong.

The study independently evaluates the published r2 inverse affine and thin-plate spline corrections. It keeps float64 precision between transforms and rounds once at each output, just before comparison. In **each** export the pre-repair support mask agrees exactly and all 4,393,003 surviving vertices agree to within 0.00001 target voxel. An incorrect chain or a changed mask stops the transfer. The old vertices, even those outside the scan, remain untouched.

| w011 cross-scan replay | 2.399 µm | 1.129 µm |
|---|---:|---:|
| Existing vertices checked | 4,393,003 | 4,393,003 |
| Largest replay error, float32 target voxels¹ | 0 | 1.16 × 10⁻¹⁰ |
| Candidate points in bounds and written | 12,418 | 8,007 |
| Candidate points outside scan and skipped | 26 | 4,437 |
| P95 error on the same 13,346 masked controls | 0.00218 | 0.00437 |
| Nonzero CT center samples out of 41 columns | 24 | 19 |
| Stored zero / absent chunk at the other sites | 2 / 15 | 0 / 22 |

¹ Single-run values. Last-bit differences can depend on the math library. These are **replay** errors against the released meshes. They do not measure physical alignment accuracy between scans. The counts are different projections of the same holes and must not be added together as new defects.

An in-bounds repair is a geometry candidate. It does not guarantee unmasked papyrus. For each scan the CT check probes the middle edited row of every qualifying column (upper middle for even counts), using the nearest voxel in the masked CT. Missing objects in these sparse Zarr volumes represent fill values, and are reported separately from stored zeros. Inspect the local scan mask before interpreting a patch. This is a sparse diagnostic, not an estimate of ink coverage.

### PHercParis4 across releases

The existing June Paris 2.4 µm release has 19,554,616 valid vertices out of 22,020,768. The inferred mask disagrees at zero positions and the maximum error on existing coordinates is 0.01162 voxels. After transfer 20,270,664 vertices are valid. All previous values are unchanged. The later July w038–045 X grid contains zero interior eight-column runs recurring across 10% of rows.

### Does the CT contain signal there?

We sample the first, middle and last affected Paris columns at native mesh row 1200. Each patch spans 41 × 321 pixels at layer 54 of 109. The fixed 41 × 160 core excludes the transition zone. We independently map the repaired surface to the 2.4 µm masked CT and sample with trilinear interpolation. The two outer flanks give a separate check on spatial agreement with the published layer.

| Normalized column | Original nonzero core pixels | Resampled nonzero core pixels | Pearson r on 3,321 flank pixels | Median absolute flank difference (8-bit levels) |
|---|---:|---:|---:|---:|
| 1168 | 0 | 6,560 | 0.994 | 2.04 |
| 1602 | 0 | 6,560 | 0.984 | 2.11 |
| 2036 | 0 | 6,560 | 0.991 | 2.26 |

One missing Zarr chunk in each reference patch is counted as its defined zero fill, never as a measured black voxel. CT chunks must exist. Nonzero intensity establishes that the recovered coordinates can be sampled. Flank agreement checks the local mapping. Neither check proves the missing region's text, ink, or precise surface position. Independent inspection is still warranted before re-rendering a production volume.

## Reproduce

Use Python 3.11+ and a fresh virtual environment. Tested on macOS arm64 with Python 3.15.2. Commands below assume a Unix shell.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt pytest
python -m pytest -q
python -m seamcheck study --cache cache --out study --review
python -m seamcheck scan --cache cache --out catalog.csv
```

Open `study/review.html` locally to see three before/after pairs and straight CT cross-sections. Toggle each overlay to check whether the sampling path appears consistent with the surrounding layers. The section is a fixed plane through both ends of the strip, with the vertical axis normal to the endpoint chord and the average transverse tangent. The repaired sheet is projected onto that plane. Maximum out-of-plane offsets are 2.48, 1.08 and 0.80 voxels, respectively. The middle window, column 1,602, contains closely spaced structures and is particularly hard to interpret. A view alone cannot certify that the path stays on the same sheet.

The study downloads just the named cases. Use `--ct` in place of `--review` to emit the aggregate profile CSV without the local images and section diagnostics. Leave off both flags to skip CT chunk sampling. The Zarr headers are still needed for bounds. Add `--write-grids` to save the normalized, Paris 4× and w011 cross-scan coordinates and edit masks locally. This adds about 505 MiB. The separate catalog scan downloads all three normalized TIFF axes for the current public index. Allow roughly 4 GB of disk space for both commands and extra space for optional copies. A fresh output path is required on each run. Reuse the cache for repeat runs. A later public catalog can contain more entries or changed data. The reference CSV includes all 942 plane hashes for this snapshot.

To repair a local pair, point the first two arguments at the corresponding normalized and flattened TIFF directories. Remove `--native4` unless the target uses the exact verified fourfold transform.

```sh
python -m seamcheck repair path/to/tifxyz_normalized path/to/tifxyz_flattened \
    --native4 path/to/native-4x.tifxyz --out review-copy
```

Each new subdirectory contains `x.tif`, `y.tif`, `z.tif` and a binary `edited.tif` (1 for restored cells). The report includes row and column transforms, error measurements, counts and preservation checks. These are review rasters. The program does not copy stale bounding boxes or UUIDs, register a new segment, or overwrite a dataset. Recompute metadata when incorporating an approved repair into a rendering pipeline.

## Method and limits

1. The screen checks finite XYZ support on both axes across 245,198,528 grid locations. A candidate is exactly one missing interior cell flanked by two valid cells. The same column or row must have at least 10 such gaps and reach 10% support. No row passed. Only the vertical case is repaired. Ordinary edges and broader holes are excluded.
2. Up to 384 evenly spaced valid vertices vote for two flips and an integer offset, with at least 90% unique matches and 98% consensus. The tool rejects ambiguous sentinels, non-finite inputs, ties, unsupported source regions or a single measured disagreement greater than 0.05 voxels. This parent matching step rejects arbitrary rotations and scale changes.
3. At least three recurring columns are required. Every proposed cell must be an all-axis −1 sentinel and have a valid parent. Only those XYZ triples are copied. Existing float32 values are compared by their bit patterns. This is a narrow rule for the observed failure mode. Similar gaps can be intentional in other meshes. Inspect the edit mask.
4. The control masks eligible vertices three columns to the right of each detected column and reruns registration without these vertices. Columns already containing isolated gaps are excluded. All 43 Paris and 38 of 41 PHerc1667 control columns qualified. All 37,199 hidden positions were recovered. This checks registration on held-out positions within each pair. The true positions of originally absent vertices are not independently observed.
5. For the native 4× output, source indices are clamped pixel centers `(index + 0.5) / 4 − 0.5`. All four surrounding source points must exist. The XYZ result is scaled by four. The complete pre-repair mask and all pre-existing coordinates must agree first. Only the increase in support is written.
6. For the CT check the release grid has 20 pixels per cell. Linear interpolation in mesh space gives the XYZ sampling positions. The underlying CT is indexed Z,Y,X. The flank comparison uses pixels with offsets below −40 or at least 200 from the first restored column, in the fixed window −80…240.
7. For w011 the official [volreg transformation schema](https://github.com/ScrollPrize/villa/blob/main/foundation/volume-registration/pipeline/volreg/cores/transform_schema.json) defines an inverse affine plus a radial and polynomial residual on normalized coordinates. The first map takes 7.91 to 2.399 µm, the second takes that result to 1.129 µm. A point must lie within the full-resolution Zarr array after conversion to float32. The study uses the exact public transform objects named in the manifest. No transform is fitted to the held-out data.

## Why these stripes appear

The [historical UV rasterizer](https://github.com/ScrollPrize/villa/blob/bc061746a460ce7fb503931d25545bfcc333a9f3/volume-cartographer/apps/src/vc_obj2tifxyz.cpp#L328-L393) used floating-point barycentric tests. [Upstream PR #1091](https://github.com/ScrollPrize/villa/pull/1091) already addressed rounding in July 2026. The diagnostic here concerns previously exported data.

For a small example, take the Paris grid of 594 × 2,317. In binary32 the map `x → (x / 2316) × 2316` moves column 1168 slightly left and 1169 slightly right, each by 1/8192 grid cell. At row 97, column 1168 of a full rectangle with both axes reversed, two incident triangles test the point near the same edge. One rejects it with a weight of about −2.91 × 10⁻¹¹. The other gets exactly zero with separate products and about −5.96 × 10⁻⁸ when the first multiplication and subtraction are fused. A nonnegative test therefore excludes the point from both triangles in the latter calculation. This is one reason a simple rectangular grid can lose a column.

### Test on published data

1. Using **only the 314 height/width pairs** in the catalog, simulate a complete lattice in four axis-flip orders. Flag a shape if the contracted arithmetic misses any interior vertex in any order. Seven shapes qualify. Shape alone gives no basis for a repair.
2. For each flagged pair, recover the integer transform from XYZ coordinates and verify every measured coordinate as in the main study. Use the aligned parent validity mask to form complete quads. Only now compare the predicted masks with the normalized mask.
3. Score disagreements over every location, including empty background. One floating-point model rounds both products separately. The other rounds the trailing product and fuses the leading multiplication with subtraction. For exact lattice references, retain all vertices incident on a complete quad or retain one fixed corner per quad. We test all four single corners. The table shows the lower-left one in output coordinates. The other three mismatch every pair at least once.

| Pair | Mask bits tested | Separate products | Contract first product | All incident vertices | One corner per quad |
|---|---:|---:|---:|---:|---:|
| PHerc0172 20251115002741 | 1,770,635 | 7,323 | 23,975 | 7,406 | **0** |
| PHerc1667 w011 | 5,780,112 | 12,503 | **0** | 13,815 | 28,701 |
| PHercParis4 w053-058 | 1,420,575 | 3,563 | 5,894 | 3,559 | **0** |
| PHercParis4 w038-045 | 1,376,298 | 20,469 | **0** | 20,712 | 23,772 |
| PHercParis4 w059-063 | 1,325,919 | 2,971 | 6,661 | 3,389 | **0** |
| PHercParis4 w104-106 | 1,449,098 | 3,461 | 6,410 | 3,548 | **0** |
| PHercParis4 w113-115 | 1,532,500 | 3,400 | 21,924 | 3,648 | **0** |

Entries in the four right columns count disagreements. The contracted calculation reproduces both striped masks across 7,156,410 locations. For each of the five controls, the one-corner rule reproduces the mask exactly. The same arithmetic on their dimensions alone also predicted a risk. This is why the paired test matters.

In the two striped meshes, 32,772 missing vertices have all nine parent samples in their 3 × 3 neighborhood. Seamcheck selects all of them. The other 161 selections lack that full neighborhood and warrant particular attention along boundaries. These are subsets of the same 32,933 normalized repairs reported above.

This is a retrospective reconstruction. We explored the models on these examples. Both matches to the contracted calculation use the two-axis flip. We have no real positive case for the three other orders. The 307 shapes outside the screen were not compared against parents here. A zero risk on a complete rectangle can miss losses on an irregular boundary or beside a crop. The integer transform uses the surviving observations, and we have no historical build logs. Agreement supports a mechanism but does not establish the original executable, compiler flags, or operator intent. Different rules can yield identical masks. The dimension screen covers regular aligned grids with a specific triangulation. We did not test arbitrary UV layouts. No inference here certifies physical alignment or text recovery.

### Run the diagnostic

The [Python module](seamcheck/fingerprint.py) writes no coordinate files. `shape` and `pair` are offline. The catalog command uses the checked-in catalog and downloads or reuses just the seven flagged pairs (42 TIFFs, about 303 MiB for this snapshot). Give it a new output path. Compare with the [reference report and SHA-256 hashes](results/fingerprint.json). [Regression tests](tests/test_fingerprint.py) include a deliberately altered bit and an example where several rules agree.

```sh
python -m seamcheck.fingerprint shape 594 2317
python -m seamcheck.fingerprint pair path/to/tifxyz_normalized path/to/tifxyz_flattened
python -m seamcheck.fingerprint catalog --cache cache --out replay.json
```

## Data, attribution and license

[The Vesuvius Challenge](https://scrollprize.org/data) hosts the public data. Data used in this analysis include the **EduceLab-Scrolls** dataset and newer Vesuvius Challenge scans. See Parsons, S., Parker, C. S., Chapman, C., Hayashida, M., & Seales, W. B. (2023), [EduceLab-Scrolls: Verifiable Recovery of Text from Herculaneum Papyri using X-ray CT](https://doi.org/10.48550/arXiv.2304.02084). We thank the original issue reporter and contributors to [#2923](https://github.com/ScrollPrize/villa/issues/2923) for the Paris observation and discussion.

The MIT license covers the new software and documentation. Original scan data, meshes, and renderings are excluded. Their [data licenses and attribution requirements](https://scrollprize.org/data#licenses) still apply. This repository contains software, documentation, identifiers, hashes and aggregate validation results. The optional local review page includes scan excerpts and is not part of this release. Do not redistribute local review outputs without observing the data licenses. OpenAI Codex developed the software and ran the analysis. Antigravity provided an independent AI review of the core method.
