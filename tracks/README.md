# Do the missing stripes affect published lines?

On the June 23 PHercParis4 w038–045 grid, **114 of 3,024 published samples in 45 of 97 inkwind collections lack support on the original mesh**. The source repair and the existing straight bridge both support all 3,024. This is a replay of a fixed set of already selected points. It does not establish new readings, more correct windings or better trace detection.

## What moved

We used [Apoorv Darshan's inkwind data and bridge specification](https://github.com/apoorvdarshan/inkwind/tree/bbb1f7b3e472122c7cd6171d59899a1d93bf2a63), linked from [issue 2923](https://github.com/ScrollPrize/villa/issues/2923). We implemented the baseline independently. The check uses the published bridged results, so it cannot recover traces omitted by that pipeline.

The rounded XYZ coordinates at 9.6 µm admit a box of ±0.002 native voxels per component after conversion to 2.4 µm. We search every supported bilinear cell on the bridged mesh using tile and cell bounds. After 14 bisections in each direction, each possible location is enclosed within 0.0005 cell per axis. A strict interior forward witness reproduces each rounded point on the bridge. The witness check can fail on ties or very narrow regions. Bounds come from all retained rectangles, with corner displacements interpolated directly and a numerical margin. See [inverse.py](inverse.py).

The 2,910 unaffected samples stay fixed. Across all samples the median and P95 shifts are zero. For the 114 affected samples only, the median shift is 1.63 µm, P95 is 7.98 µm and the maximum is 20.81 µm. The 75 listed winding pairs belong to the original project. We did not rerun the winding counter.

## Where to inspect

The bridge adds 713,520 vertices and the source adds 716,048. They share 711,600. The 1,920 bridge-only positions and 4,448 source-only positions are outside the paired analysis. We used the level 3 Lasagna cosine field at 19.2 µm and the threshold 0.5 from inkwind's on_papyrus.py. Values below show the counts at or above this threshold.

| Sample set | Nearest bridge | Nearest source | Trilinear bridge | Trilinear source |
|---|---:|---:|---:|---:|
| 114 affected trace samples | 99 | 97 | 93 | 94 |
| 711,600 common vertices | 593,871 | 599,375 | 599,794 | 605,172 |
| 669 vertices with shifts over 50 µm | 433 | 578 | 425 | 589 |

For traces, the direction changes with sampling. The larger advantage on the rare extreme vertices should not be generalized. Nearby samples are correlated and the field may have influenced fitting. It is a diagnostic only. Even the largest shift of 112.87 µm leaves both placements below 0.5 with trilinear sampling. Inspect the local CT before drawing conclusions about the sheet.

## Reproduce from the repository root

Use Python 3.11+ and the root requirements. Use a fresh output path per run. The first command uses nine June TIFFs and two pinned JSON files. Omit the optional field argument to skip about 1 GiB of additional downloads. The final two commands generate a private offline viewer of four deliberately selected cases using the native CT.
 
```sh
python -m tracks.replay --cache cache --inkwind lines-cache --field field-cache --out lines-report
python -m tracks.sections --cache cache --field field-cache --out ct-report
python -m tracks.viewer ct-report
```

Open ct-report/review.html. Two unchanged endpoints and the selected repaired point define the plane. The view includes maximum displacement, largest trilinear drop and gain among shifts over 50 µm, and maximum July discrepancy from the earlier study. The July case shows two June positions. A dark gap can occur under either marker.

Compare [aggregate results](results/metrics.json) and [section checksums](results/sections.json). Local CSVs record witness locations, bounds, counts and per-stripe sensitivity. No source TIFFs, CT pixels or upstream trace files are redistributed. See [data terms](https://scrollprize.org/data#licenses) and [attribution](../README.md#data-attribution-and-license). The repository MIT license covers our new code. OpenAI Codex implemented the study with an independent mathematical review by Antigravity.
