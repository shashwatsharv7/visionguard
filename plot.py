"""Render the README figure from the four published CSVs (requires matplotlib)."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt

root = Path(__file__).parent
fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout='constrained')
labels = ['Bottle', 'Cable', 'Screw', 'Screw · 448 px']
rows = []
for name in ('bottle', 'cable', 'screw', 'screw448'):
    with (root / f'{name}.csv').open() as f:
        rows.append(next(r for r in csv.DictReader(f)
                         if r['method'] == 'patches' and float(r['gain']) == 1))
colors = ['#12645d', '#12645d', '#af512d', '#af512d']
for ax, title, scores in zip(axes, ['Defect recall at the cutoff', 'Pixel average precision'],
                             [[int(r['detected']) / int(r['defects']) for r in rows],
                              [float(r['pixel_ap']) for r in rows]]):
    ax.barh(labels, scores, color=colors, height=.55)
    for i, val in enumerate(scores):
        ax.text(val + .02, i, f'{val:.3f}', va='center', fontsize=10)
    ax.set(xlim=(0, 1.2), xticks=[0, .5, 1])
    ax.set_title(title, loc='left', pad=14, fontweight='bold')
    ax.invert_yaxis()
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)
    ax.grid(axis='x', color='#dce4e3')
fig.savefig(root / 'comparison.png', dpi=155)
