# dataset.py — ISL-WLVD RGB frame dataset for signer-independent word-level SLR
from pathlib import Path
import random
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms.functional as TF

# Dataset root (space in folder name handled by Path)
DATA_ROOT = Path.home() / "Downloads" / "Video2Frames SLR"

# DINOv2 / ImageNet normalization
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD  = [0.229, 0.224, 0.225]


def build_index(root=DATA_ROOT):
    root = Path(root)
    classes = sorted([d.name for d in root.iterdir() if d.is_dir()])
    class_to_idx  = {c: i for i, c in enumerate(classes)}
    signer_to_idx = {f"S{i}": i - 1 for i in range(1, 6)}
    light_to_idx  = {"L1": 0, "L2": 1}

    samples = []
    for c in classes:
        for clip in sorted((root / c).iterdir()):
            if not clip.is_dir():
                continue
            parts  = clip.name.split("_")
            signer = parts[-1]
            light  = parts[-2]
            cls    = "_".join(parts[:-2])
            samples.append((clip, class_to_idx[cls],
                            signer_to_idx[signer], light_to_idx[light]))
    return samples, class_to_idx, signer_to_idx, light_to_idx


def sample_indices(n_frames, num_segments, train):
    if n_frames <= num_segments:
        return np.linspace(0, n_frames - 1, num_segments).astype(int)
    seg = n_frames / num_segments
    base = np.arange(num_segments) * seg
    if train:
        offs = base + np.random.uniform(0, seg, num_segments)
    else:
        offs = base + seg / 2.0
    return np.clip(offs.astype(int), 0, n_frames - 1)


class ISLWLVD(Dataset):
    def __init__(self, samples, num_segments=16, img_size=224,
                 train=True, hflip=True):
        self.samples = samples
        self.num_segments = num_segments
        self.img_size = img_size
        self.train = train
        self.hflip = hflip

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        clip_dir, y, signer, light = self.samples[i]
        files = sorted(clip_dir.glob("*.jpg"))
        idxs  = sample_indices(len(files), self.num_segments, self.train)
        imgs  = [Image.open(files[j]).convert("RGB") for j in idxs]
        imgs  = [TF.resize(im, 256) for im in imgs]

        if self.train:
            i0, j0, h, w = _rand_crop_params(imgs[0], self.img_size)
            flip = self.hflip and (random.random() < 0.5)
            proc = []
            for im in imgs:
                im = TF.crop(im, i0, j0, h, w)
                if flip:
                    im = TF.hflip(im)
                proc.append(TF.normalize(TF.to_tensor(im), NORM_MEAN, NORM_STD))
        else:
            proc = [TF.normalize(TF.to_tensor(TF.center_crop(im, self.img_size)),
                                 NORM_MEAN, NORM_STD) for im in imgs]

        x = torch.stack(proc)
        return x, y, signer, light


def _rand_crop_params(img, size):
    w, h = img.size
    i0 = random.randint(0, h - size)
    j0 = random.randint(0, w - size)
    return i0, j0, size, size


def get_cv_folds(samples):
    folds = []
    for test_signer in range(5):
        train = [s for s in samples if s[2] != test_signer]
        test  = [s for s in samples if s[2] == test_signer]
        folds.append((train, test))
    return folds


if __name__ == "__main__":
    samples, c2i, s2i, l2i = build_index()
    print(f"Total clips : {len(samples)}")
    print(f"Classes ({len(c2i)}): {list(c2i)}")

    from collections import Counter
    print("Per-signer  :", dict(Counter(s[2] for s in samples)))
    print("Per-lighting:", dict(Counter(s[3] for s in samples)))

    folds = get_cv_folds(samples)
    for k, (tr, te) in enumerate(folds):
        print(f"  Fold {k+1}: train={len(tr)}  test={len(te)} (test signer S{k+1})")

    ds = ISLWLVD(samples, num_segments=16, train=True)
    x, y, sg, lt = ds[0]
    print(f"Sample tensor: {tuple(x.shape)}  | class={y} signer={sg} light={lt}")
