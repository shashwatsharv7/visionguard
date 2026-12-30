# VisionGuard · Which defects does a patch detector miss?

A detector that caught **62 of 63 defective bottles** missed **91 of 119 defective screws**. I compared a simple reference image with nearest-neighbor search over pretrained ResNet-18 features to see how much the answer depends on the part being inspected.

![Detection and localization results by product](comparison.png)

## Results at the original brightness

Each product has its own reference and threshold. Both methods use the same split and the same image score. The 448 px screw run was a follow-up after inspecting the 224 px results.

| Product | Model | Image AUROC | Pixel AP | Defects caught | Good parts flagged |
|---|---|---:|---:|---:|---:|
| [Bottle](bottle.csv) | Template | 0.859 | 0.258 | 17/63 | 0/20 |
| Bottle | Patches | 0.999 | 0.666 | 62/63 | 0/20 |
| [Cable](cable.csv) | Template | 0.562 | 0.138 | 2/92 | 0/58 |
| Cable | Patches | 0.997 | 0.627 | 90/92 | 3/58 |
| [Screw](screw.csv) | Template | 0.089 | 0.011 | 0/119 | 3/41 |
| Screw | Patches | 0.579 | 0.047 | 28/119 | 3/41 |
| [Screw at 448 px](screw448.csv) | Patches | 0.671 | 0.205 | 25/119 | 0/41 |

**Why the last two rows matter.** Doubling resolution improved the ranking of defective images and pixels, yet three fewer defects crossed the recalibrated threshold. Better ranking alone would have been a poor reason to deploy this change. Resolution also changes the density of the sampled memory bank and mask rasterization. A follow-up should vary the bank size separately and compare masks at a common resolution.

**Lighting.** Multiplying RGB intensities by 0.85 or 1.15 with clipping introduced one false alarm among the 20 normal bottles in each condition. The detection count stayed at 62. The CSVs include both methods and all gains. These are paired simulations on the same images, not independent camera trials.

## Reproduce

Use Python 3.12 and the [MVTec AD dataset](https://www.mvtec.com/research-teaching/datasets/mvtec-ad). Follow the dataset license. The first run downloads ImageNet weights through torchvision.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
for part in bottle cable screw; do
    python benchmark.py "data/raw/mvtec_ad/$part" --out "outputs/$part"
done
python benchmark.py data/raw/mvtec_ad/screw --size 448 --out outputs/screw448
```

Each category needs `train/good`, `test` and `ground_truth`. The script writes metrics and a local diagnostic panel for every test image, with the source, patch overlay and reference mask side by side. The overlay saturates at the image cutoff and is a visual aid, not a calibrated pixel probability. Reported results use CPU. The optional MPS and CUDA paths are unverified.

## How it works

1. Shuffle normal training paths with seed 42. Hold out 40 for calibration. Fit on 169 bottles, 184 cables or 280 screws. No test image enters a bank.
2. The template measures mean absolute RGB difference from the average good image. The patch model combines layer 2 and 3 features, pools 3 × 3 neighborhoods and normalizes each descriptor. It draws 4,096 normal patches uniformly and searches by cosine distance in bounded chunks.
3. Average the highest 1% of map values per image. Flag scores strictly above the calibration 95th percentile using the higher order statistic. Keep the threshold fixed when simulating exposure changes.
4. Compute image AUROC and average precision over all pixels, including defect-free images. Masks use nearest-neighbor resizing. Forty calibration images provide only a rough estimate of the upper tail.

The [original notebook](notebooks/03_classical_baseline.ipynb) used grayscale images, all 209 training bottles and the maximum residual. Its 0.907 AUROC belongs to that different protocol. The [ResNet exploration](notebooks/04_deep_feature_baseline.ipynb) led to the [benchmark](benchmark.py). The patch method draws on [Roth et al., CVPR 2022](https://arxiv.org/abs/2106.08265) but uses random sampling instead of a greedy coreset and a different image score.
