from pathlib import Path
import json
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter

RECIPES = ('geometry', 'photometric', 'photometric_sky')
VIEWS = ('train', 'validation', 'shifted', 'test')

def adjust_sky(rgb):
    """Shift each RGB channel so its 16-pixel outer border median sits at 30/255."""
    border = np.concatenate([rgb[:16].reshape(-1, 3), rgb[-16:].reshape(-1, 3),
                             rgb[16:-16, :16].reshape(-1, 3), rgb[16:-16, -16:].reshape(-1, 3)])
    offset = 30 - np.median(border, axis=0)
    return np.clip(rgb + offset, 0, 255).astype(np.uint8)

def photometric_view(rgb, rng):
    """Apply random brightness/contrast/saturation jitter, occasional hue shift, and mild blur."""
    image = Image.fromarray(rgb)
    for enhancer in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
        image = enhancer(image).enhance(rng.uniform(0.8, 1.2))
    # Occasional hue rotation in HSV space to simulate green/magenta tints.
    if rng.random() < 0.25:
        hsv = np.array(image.convert('HSV'))
        hue = hsv[:, :, 0].astype(np.int16) + int(rng.uniform(-0.15, 0.15) * 255)
        hsv[:, :, 0] = hue % 256
        image = Image.frombytes('HSV', image.size, hsv.tobytes()).convert('RGB')
    # Occasional mild Gaussian blur to simulate lower-detail test observations.
    if rng.random() < 0.20:
        image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.6, 1.4)))
    return np.asarray(image)

class GalaxyDataset:
    """Map-style PyTorch dataset returning (CHW float32 tensor, label) or (CHW float32, test ID)."""
    def __init__(self, root, fold=0, view='train', recipe='geometry', seed=42):
        if fold not in range(5) or view not in VIEWS or recipe not in RECIPES:
            raise ValueError('Use fold 0..4 and one of the documented views and recipes.')
        root = Path(root)
        self.data = next(root / n for n in ('Data', 'data') if (root / n / 'train.csv').is_file())
        shared = root / 'outputs' / 'shared'
        self.view, self.recipe, self.seed, self.epoch = view, recipe, seed, 0

        # Load only eligible retained rows for train/val/shifted, or full submission order for test.
        if view == 'test':
            self.rows = pd.read_csv(shared / 'test_manifest.csv')
        else:
            manifest = pd.read_csv(shared / 'train_manifest.csv')
            in_split = manifest.fold.ne(fold) if view == 'train' else manifest.fold.eq(fold)
            self.rows = manifest.loc[manifest.keep & in_split].reset_index(drop=True)

        # Load training-only channel mean/std for the selected fold and representation.
        with (shared / 'fold_stats.json').open() as stream:
            fold_stats = json.load(stream)[str(fold)]
        transform = 'sky' if recipe == 'photometric_sky' else 'rgb'
        self.mean = np.asarray(fold_stats[transform]['mean'], dtype=np.float32)
        self.std = np.asarray(fold_stats[transform]['std'], dtype=np.float32)

    def set_epoch(self, epoch):
        """Advance the per-epoch RNG seed so training augmentations refresh every epoch."""
        self.epoch = int(epoch)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        split = 'test' if self.view == 'test' else 'train'
        with Image.open(self.data / split / (row.id + '.png')) as image:
            rgb = np.array(image)
        image_number = int(row.id.split('_')[-1])

        if self.view == 'train':
            # Per-epoch, per-image deterministic RNG for reproducible online augmentation.
            rng = np.random.default_rng([self.seed, self.epoch, image_number, 0])
            rgb = np.rot90(rgb, int(rng.integers(4)))
            if rng.random() < 0.5:
                rgb = np.fliplr(rgb)
            if self.recipe != 'geometry':
                rgb = photometric_view(rgb, rng)
        elif self.view == 'shifted':
            # Fixed perturbation per image ID so shifted validation is identical across models.
            rng = np.random.default_rng([self.seed, image_number, 1])
            rgb = photometric_view(rgb, rng)

        if self.recipe == 'photometric_sky':
            rgb = adjust_sky(rgb)

        # Normalize to zero mean / unit variance and convert HWC -> CHW for PyTorch.
        x = (rgb.astype(np.float32) / 255 - self.mean) / self.std
        target = row.id if self.view == 'test' else int(row.label)
        return np.ascontiguousarray(x.transpose(2, 0, 1)), target
