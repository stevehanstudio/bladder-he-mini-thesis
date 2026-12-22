# 20x vs native 40x Cellpose comparison

These results are for review. The main mini-thesis pipeline was not changed.

H&E crops, masks, and figures in this folder are local only. Do not share or upload them.

## Setup

- Slide calibration: OpenSlide `mpp-x/y = 0.263012` µm/px, objective 40x.
- Six identical physical fields, each 269 µm wide: 512 x 512 at 20x and 1024 x 1024 at 40x.
- 20x images were produced by LANCZOS downsampling of the native 40x crop.
- Cellpose 4.0.9 `CellposeModel` default CPSAM, CPU, RGB, `channel_axis=-1`.
- Experiments: A 20x diameter 25; B 20x diameter None; C 40x diameter 50; D 40x diameter None.
- Post-filters: tissue centroid, min area 25 px² at 20x and 100 px² at 40x.
- Cellpose default `min_size=15` was left unchanged.
- No QuPath nuclear annotations were available, so precision/recall/IoU were not computed.

## Aggregate metrics

| Experiment | Median retained nuclei | Mean nuclei / mm² tissue | Median area µm² | Median equiv. diameter µm | Total runtime s |
|---|---:|---:|---:|---:|---:|
| A 20x diam 25 | 740 | 11,655 | 14.39 | 4.28 | 38.5 |
| B 20x diam None | 759 | 11,918 | 14.25 | 4.26 | 38.8 |
| C 40x diam 50 | 753 | 12,037 | 14.28 | 4.26 | 46.2 |
| D 40x diam None | 766 | 12,658 | 14.04 | 4.23 | 103.4 |

Peak process RSS stayed about 4.1 GB after model load. Per-crop RSS deltas were not informative after the first run.

## Main findings

1. Native 40x did not increase measured nuclear size. Median equivalent diameter stayed near 4.2-4.3 µm in every configuration.
2. Diameter-based rescaling had little effect at 20x. At 40x, diameter None detected more objects and ran about twice as long as diameter 50.
3. Visual review showed smoother nuclear contours at 40x, especially on larger epithelial-like and elongated stromal nuclei. Detection counts remained similar.
4. Experiment D produced extra objects in the vessel lumen of the sparse RBC field. A color check flagged 21 RBC-like masks for D, versus 0 for A and C.
5. Tissue-fold nuclei remained difficult at both resolutions.
6. The current 4.2 µm median is not explained by downsampling or by an incorrect MPP. Full-ROI masks have median area 51 px² at 20x, which converts to 4.24 µm. About 80% of ROI 1 nuclei are below 5 µm equivalent diameter.
7. Partial masks contribute to the small diameters. On isolated nuclei, a local dark-blob estimate was larger than the Cellpose mask in about 70-89% of cases. This is a proxy, not a pathologist annotation.
8. Lymphocyte-like nuclei are abundant and pull the median downward, but they do not fully explain diameters near 4 µm if the visible nuclear contour is closer to 6-8 µm.

## Recommendation for review

Do not change the main pipeline yet. If a working resolution is chosen after review, 40x with diameter 50 is the more conservative native-resolution option. Diameter None at 40x needs RBC filtering before it could be used. Hematoxylin-channel segmentation is the next planned experiment.
