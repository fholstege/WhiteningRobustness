"""Build Waterbirds tensors with fixed paper splits and background classes."""
from io import BytesIO
import argparse
from hashlib import sha256
from pathlib import Path
import pickle
import random

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torchvision import transforms

from paper_inputs import verify_labels

ROOT = Path('data/WB')
ORIG = ROOT / 'orig'
PLACES = ORIG / 'places365'
CUB = ORIG / 'CUB_200_2011'
SPLITS = ('train', 'val', 'test')
MEAN = (.485, .456, .406)
STD = (.229, .224, .225)
CATEGORIES = (('bamboo_forest', 'forest-broadleaf'), ('ocean', 'lake-natural'))
WATER_BIRDS = ('albatross', 'auklet', 'cormorant', 'frigatebird', 'fulmar', 'gull',
              'jaeger', 'kittiwake', 'pelican', 'puffin', 'tern', 'gadwall', 'grebe',
              'mallard', 'merganser', 'guillemot', 'pacific_loon')


def file_hash(path):
    h = sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8*1024**2), b''):
            h.update(block)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def image_transform():
    # JSE transform_cub; tuple resize deliberately does not preserve aspect ratio.
    return transforms.Compose([transforms.Resize((256, 256)), transforms.CenterCrop((224, 224)),
                               transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def crop_and_resize(background, size):
    """group_DRO/JSE center crop and LANCZOS resize, including integer rounding."""
    sw, sh = background.size
    tw, th = size
    if sw < tw or sh < th:
        wh = (tw, int(tw/sw*sh))
        if wh[1] < th:
            wh = (int(th/sh*sw), th)
        return crop_and_resize(background.resize(wh, Image.Resampling.LANCZOS), size)
    if sw/sh > tw/th:
        offset = (sw-int(tw/th*sh))//2
        box = (offset, 0, sw-offset, sh)
    else:
        offset = (sh-int(sw/(tw/th)))//2
        box = (0, offset, sw, sh-offset)
    return background.crop(box).resize(size, Image.Resampling.LANCZOS)


def composite(bird, segmentation, background):
    bird_array = np.asarray(bird.convert('RGB'))
    mask = np.asarray(segmentation.convert('RGB'), dtype=np.float64)/255
    require(bird_array.shape == mask.shape, 'CUB image and mask dimensions differ')
    resized = np.asarray(crop_and_resize(background.convert('RGB'), bird.size))
    # Preserve JSE's soft masks and its separate rounding of the two components.
    front = np.around(bird_array*mask).astype(np.uint8)
    back = np.around(resized*(1-mask)).astype(np.uint8)
    return Image.fromarray(front+back)


def assign_backgrounds(metadata, inventory, seed):
    result = metadata.copy()
    rng = np.random.RandomState(seed)
    train = result.split == 0
    result.loc[train, 'place'] = 0
    for y in (0, 1):
        ids = result.index[train & (result.y == y)].to_numpy()
        require(len(ids) > 0, f'Missing training class {y}')
        chosen = rng.choice(ids, size=int(np.round(.5*len(ids))), replace=False)
        result.loc[chosen, 'place'] = 1
    # Deduplicate by byte content as well as path, then shuffle the pooled categories.
    inventory = inventory.sort_values('place_filename').drop_duplicates('sha256')
    shuffler = random.Random(seed)
    for place, categories in enumerate(CATEGORIES):
        pool = inventory.loc[inventory.category.isin(categories), 'place_filename'].tolist()
        shuffler.shuffle(pool)
        ids = result.index[train & (result.place == place)]
        require(len(pool) >= len(ids), f'Need {len(ids)} unique {categories} backgrounds; found {len(pool)}')
        result.loc[ids, 'place_filename'] = pool[:len(ids)]
    return result


def assignments():
    rows = pd.read_csv(Path(__file__).with_name('waterbirds_assignments.csv'))
    names = pd.read_csv(CUB/'images.txt', sep=r'\s+', names=['id', 'name']).sort_values('id')
    require(names.id.tolist() == list(range(1, len(rows)+1)), 'Unexpected CUB IDs')
    rows['cub_filename'] = names.name.to_list()
    rows['y'] = [int(any(w in path.split('/')[0].lower() for w in WATER_BIRDS))
                 for path in rows.cub_filename]
    return rows


def assign_original_classes(rows, inventory, seed):
    # Original background image IDs were not recorded. Reuse only place classes.
    rows = rows.copy()
    inventory = inventory.sort_values('place_filename').drop_duplicates('sha256')
    rng = random.Random(seed)
    for place, categories in enumerate(CATEGORIES):
        pool = inventory.loc[inventory.category.isin(categories), 'place_filename'].tolist()
        rng.shuffle(pool)
        ids = rows.index[rows.place == place]
        require(len(pool) >= len(ids), 'Insufficient backgrounds')
        rows.loc[ids, 'place_filename'] = pool[:len(ids)]
    return rows


def render(row, hashes, transform):
    path = PLACES / row.place_filename
    require(file_hash(path) == hashes[row.place_filename], f'Background hash mismatch: {path}')
    mask = (ORIG/'segmentations'/row.cub_filename).with_suffix('.png')
    with Image.open(CUB/'images'/row.cub_filename) as bird, Image.open(mask) as seg, Image.open(path) as bg:
        combined = composite(bird, seg, bg)
    buffer = BytesIO()
    combined.save(buffer, format='JPEG', quality=75, subsampling=2)
    with Image.open(buffer) as image:
        return transform(image.convert('RGB'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variant', choices=['control', 'reconstruct95'])
    parser.add_argument('--background-seed', type=int, help='Required for new 95/5 composites')
    args = parser.parse_args()
    control = args.variant == 'control'
    if control == (args.background_seed is not None):
        parser.error('Specify --background-seed only for reconstruct95 (required there)')
    destination = ROOT / ('data_WB_50.pkl' if control else 'data_WB_95.pkl')
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    inventory = pd.read_csv(PLACES/'inventory.csv')
    rows = assignments()
    if control:
        rows = assign_backgrounds(rows, inventory, 20261108)
    else:
        print('New backgrounds: these images will differ from the original WB-95 run.')
        rows = assign_original_classes(rows, inventory, args.background_seed)
    parts = {s: rows[rows.split == i] for i, s in enumerate(SPLITS)}
    verify_labels('WB_no_spurious' if control else 'WB',
                  {s: (p.y, 2*p.y+p.place) for s, p in parts.items()})
    hashes = inventory.set_index('place_filename').sha256
    transform = image_transform()
    data = {}
    if control:
        with (ROOT/'data_WB_95.pkl').open('rb') as handle:
            data = pickle.load(handle)  # trusted local source only
        verify_labels('WB', {s: (data[f'y_{s}'], 2*data[f'y_{s}']+data[f'c_{s}']) for s in SPLITS})
        del data['X_train']
    for name, part in parts.items():
        if control and name != 'train':
            continue
        data[f'y_{name}'] = torch.tensor(part.y.to_numpy(), dtype=torch.float32)
        data[f'c_{name}'] = torch.tensor(part.place.to_numpy(), dtype=torch.float32)
        images = torch.empty(len(part), 3, 224, 224)
        for index, row in enumerate(part.itertuples()):
            images[index] = render(row, hashes, transform)
        data[f'X_{name}'] = images
    partial = destination.with_suffix('.pkl.partial')
    with partial.open('xb') as handle:
        pickle.dump(data, handle, protocol=pickle.HIGHEST_PROTOCOL)
    partial.rename(destination)
    print(destination)


if __name__ == '__main__':
    main()
