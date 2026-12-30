"""Compare a normal-image template with a bank of normal ResNet patches."""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
from torch.nn import functional as F
from torchvision.models import resnet18, ResNet18_Weights


def read_image(path, mask=False, size=224):
    with Image.open(path) as image:
        mode = 'L' if mask else 'RGB'
        method = Image.Resampling.NEAREST if mask else Image.Resampling.BILINEAR
        return np.asarray(image.convert(mode).resize((size, size), method))


def split(paths):
    """Reserve normal calibration images before computing either reference."""
    ids = np.random.default_rng(42).permutation(len(paths))
    if len(ids) < 50:
        raise ValueError('Expected at least 50 training images')
    return [paths[i] for i in ids[40:]], [paths[i] for i in ids[:40]]


def embed(model, images, device):
    x = torch.from_numpy(images).to(device).permute(0, 3, 1, 2).float() / 255
    x = (x - x.new_tensor([.485, .456, .406])[None, :, None, None]) / x.new_tensor(
        [.229, .224, .225])[None, :, None, None]
    x = model.maxpool(model.relu(model.bn1(model.conv1(x))))
    fine = model.layer2(model.layer1(x))
    coarse = model.layer3(fine)
    coarse = F.interpolate(coarse, size=fine.shape[-2:], mode='bilinear', align_corners=False)
    features = F.avg_pool2d(torch.cat((fine, coarse), dim=1), 3, 1, 1)
    return F.normalize(features, dim=1).permute(0, 2, 3, 1).contiguous()


def nearest(query, bank, chunk=1024):
    """Cosine distances for unit vectors. Bound the temporary similarity matrix."""
    distances = [1 - (part @ bank.T).amax(1) for part in query.split(chunk)]
    return torch.cat(distances).clamp(min=0)


def batches(images):
    for offset in range(0, len(images), 8):
        yield images[offset:offset + 8]


def patch_maps(model, bank, images, device):
    maps = []
    for batch in batches(images):
        features = embed(model, batch, device)
        distances = nearest(features.flatten(0, 2), bank)
        grid = distances.reshape(features.shape[:3]).cpu()
        maps.append(F.interpolate(grid[:, None], size=batch.shape[1:3], mode='bilinear',
                                  align_corners=False)[:, 0].numpy())
    return np.concatenate(maps)


def score(maps):
    flat = maps.reshape(len(maps), -1)
    k = int(np.ceil(flat.shape[1] * .01))
    return np.partition(flat, -k, axis=1)[:, -k:].mean(axis=1)


def evaluate(labels, masks, maps, threshold):
    scores = score(maps)
    alerts = scores > threshold
    return dict(auroc=round(roc_auc_score(labels, scores), 5),
                pixel_ap=round(average_precision_score(masks.ravel(), maps.ravel()), 5),
                detected=int(sum(alerts & labels)), defects=int(sum(labels)),
                false_alarms=int(sum(alerts & ~labels)), good=int(sum(~labels)))


@torch.inference_mode()
def run(root, out, device, size):
    torch.set_num_threads(4)
    train, cal = split(sorted((root / 'train/good').glob('*.png')))
    test = sorted((root / 'test').glob('*/*.png'))
    labels = np.array([p.parent.name != 'good' for p in test])
    if not labels.any() or labels.all():
        raise ValueError('Need normal and defective test examples')
    masks = np.stack([read_image(root / 'ground_truth' / p.parent.name /
                                 (p.stem + '_mask.png'), True, size) > 0 if bad else
                      np.zeros((size, size), bool) for p, bad in zip(test, labels)])
    fit, calibration, images = [np.stack([read_image(p, size=size) for p in group])
                                for group in (train, cal, test)]
    reference = fit.mean(axis=0, dtype=np.float32)
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).eval().to(device)
    # Draw global patch indices before extraction so memory stays bounded at 448 px.
    per_image = (size // 8) ** 2
    sample = torch.randperm(len(fit) * per_image, generator=torch.Generator().manual_seed(42))[:4096]
    chunks = []
    start = 0
    for batch in batches(fit):
        patches = embed(model, batch, device).cpu().flatten(0, 2)
        assert len(patches) == len(batch) * per_image
        keep = sample[(sample >= start) & (sample < start + len(patches))]
        chunks.append(patches[keep - start])
        start += len(patches)
    bank = torch.cat(chunks).to(device)
    print(f'{device}: {len(train)} fit, {len(cal)} calibration, {len(test)} test')
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for method, predict in [
        ('template', lambda x: np.abs(x - reference).mean(axis=3)),
        ('patches', lambda x: patch_maps(model, bank, x, device)),
    ]:
        threshold = np.quantile(score(predict(calibration)), .95, method='higher')
        for gain in (1., .85, 1.15):
            shifted = np.clip(np.rint(images.astype(np.float32) * gain), 0, 255).astype(np.uint8)
            maps = predict(shifted)
            row = dict(method=method, gain=gain, threshold=float(threshold),
                       **evaluate(labels, masks, maps, threshold))
            print(row, flush=True)
            results.append(row)
            if gain == 1. and method == 'patches':
                # Local diagnostic images only. Never redistribute the dataset.
                folder = out / 'examples'
                folder.mkdir(exist_ok=True)
                for path, image, heat, truth in zip(test, images, maps, masks):
                    red = np.clip(heat / max(threshold, 1e-9), 0, 1)
                    overlay = image * (1 - .7 * red[..., None]) + .7 * red[..., None] * [255, 65, 0]
                    panel = np.hstack([image, overlay, np.repeat(truth[..., None], 3, 2) * 255])
                    Image.fromarray(panel.astype(np.uint8)).save(folder / f'{path.parent.name}_{path.name}')
    with (out / 'metrics.csv').open('w', newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=results[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('category', type=Path)
    parser.add_argument('--out', type=Path, default=Path('outputs'))
    parser.add_argument('--device', default='cpu', choices=['cpu', 'mps', 'cuda'])
    parser.add_argument('--size', type=int, choices=[224, 448], default=224)
    args = parser.parse_args()
    run(args.category, args.out, args.device, args.size)
