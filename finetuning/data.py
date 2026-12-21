import torch
from typing import Optional
from .utils import set_seed
import os
import pickle
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets, transforms
from copy import copy


class Data:
    """Base class for data generation and handling."""

    def reset_train_val_split(self, seed):
        """Reset the train/val split using a random permutation seeded by ``seed``."""

        # get the number of datapoints
        n_train = len(self.y_train)
        n_val = len(self.y_val)
        n = n_train + n_val

        # Combine features for train and val.
        # Some datasets (e.g. CelebA finetuning) store image paths instead of
        # preloaded tensors, so support both representations.
        X_train = getattr(self, 'X_train', None)
        X_val = getattr(self, 'X_val', None)
        img_paths_train = getattr(self, 'img_paths_train', None)
        img_paths_val = getattr(self, 'img_paths_val', None)

        has_tensor_X = X_train is not None and X_val is not None
        has_img_paths = img_paths_train is not None and img_paths_val is not None

        if has_tensor_X:
            X = torch.cat([X_train, X_val], dim=0)
        elif has_img_paths:
            X = None
            img_paths = list(img_paths_train) + list(img_paths_val)
        else:
            raise AttributeError(
                "reset_train_val_split requires either X_train/X_val tensors or "
                "img_paths_train/img_paths_val lists."
            )

        y = torch.cat([self.y_train, self.y_val], dim=0)
        if self.g_train is not None and self.g_val is not None:
            g = torch.cat([self.g_train, self.g_val], dim=0)
        else:
            g = None
        if self.a_train is not None and self.a_val is not None:
            a = torch.cat([self.a_train, self.a_val], dim=0)
        else:
            a = None

        set_seed(seed)
        perm = torch.randperm(n)
        train_idx = perm[:n_train]
        val_idx = perm[n_train:]

        if has_tensor_X:
            self.X_train = X[train_idx]
            self.X_val = X[val_idx]
        else:
            train_idx_list = train_idx.tolist()
            val_idx_list = val_idx.tolist()
            self.img_paths_train = [img_paths[i] for i in train_idx_list]
            self.img_paths_val = [img_paths[i] for i in val_idx_list]

        self.y_train = y[train_idx]
        self.y_val = y[val_idx]
        if g is not None:
            self.g_train = g[train_idx]
            self.g_val = g[val_idx]
        if a is not None:
            self.a_train = a[train_idx]
            self.a_val = a[val_idx]

        # Store the indices (into the combined train+val pool) so callers can
        # persist them alongside embeddings for later reproducibility checks.
        self.split_train_idx = train_idx
        self.split_val_idx = val_idx


    def create_loaders(self, batch_size: int, shuffle_train: bool = True, augmentation: bool = False) -> dict:
        """Create DataLoaders for train, val, and test splits."""
        loaders = {}
        if getattr(self, 'X_train', None) is not None and self.y_train is not None:
            loaders['train'] = DataLoader(
                TensorDataset(self.X_train, self.y_train),
                batch_size=batch_size, shuffle=shuffle_train
            )
        if getattr(self, 'X_val', None) is not None and self.y_val is not None:
            loaders['val'] = DataLoader(
                TensorDataset(self.X_val, self.y_val),
                batch_size=batch_size, shuffle=False
            )
        if getattr(self, 'X_test', None) is not None and self.y_test is not None:
            loaders['test'] = DataLoader(
                TensorDataset(self.X_test, self.y_test),
                batch_size=batch_size, shuffle=False
            )
        return loaders

class EmbeddingData(Data):
    """Group labels and image loaders shared by the benchmark datasets."""

    # ------------------------------------------------------------------ groups
    def group(self, y, a) -> int:
        """Map (y, a) → group id. (y=0,a=0)→1, (y=0,a=1)→2, (y=1,a=0)→3, (y=1,a=1)→4."""
        return int(y) * 2 + int(a) + 1

    def get_group_vectorized(self, y: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """Vectorised version of group(): y*2 + a + 1."""
        y = y.long() if y.dtype != torch.long else y
        a = a.long() if a.dtype != torch.long else a
        return y * 2 + a + 1

    def create_image_loaders(self, batch_size: int, shuffle_train: bool = True,
                             augmentation: bool = False, normalize: bool = True,
                             num_workers: int = 4, prefetch_factor: int = 2) -> dict:
        """Create image DataLoaders for train/val/test (for finetuning; images loaded on-the-fly).

        Args:
            batch_size: Batch size.
            shuffle_train: Whether to shuffle the training set.
            augmentation: Apply random crop / flip augmentation on the training set.
            normalize: Apply ImageNet mean/std normalisation. Set False for modalities
                       where pixel-level normalisation is not meaningful.
            num_workers: Number of worker processes for image decoding/augmentation.
            prefetch_factor: Number of batches prefetched by each worker.
        """
        if not getattr(self, 'loaded', False):
            raise RuntimeError("Data not loaded. Call load() first.")

        _normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        base_ops = [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
        ]
        if normalize:
            base_ops.append(_normalize)
        eval_transform = transforms.Compose(base_ops)

        if augmentation:
            aug_ops = [
                transforms.RandomResizedCrop(224, scale=(0.7, 1.0), ratio=(0.75, 4.0 / 3.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
            ]
            if normalize:
                aug_ops.append(_normalize)
            train_transform = transforms.Compose(aug_ops)
        else:
            train_transform = eval_transform

        loader_kwargs = {
            'num_workers': num_workers,
            'pin_memory': torch.cuda.is_available(),
        }
        if num_workers > 0:
            loader_kwargs.update({
                'persistent_workers': True,
                'prefetch_factor': prefetch_factor,
            })

        return {
            'train': DataLoader(
                _ImageDataset(self.img_paths_train, self.y_train, train_transform),
                batch_size=batch_size, shuffle=shuffle_train, **loader_kwargs,
            ),
            'val': DataLoader(
                _ImageDataset(self.img_paths_val, self.y_val, eval_transform),
                batch_size=batch_size, shuffle=False, **loader_kwargs,
            ),
            'test': DataLoader(
                _ImageDataset(self.img_paths_test, self.y_test, eval_transform),
                batch_size=batch_size, shuffle=False, **loader_kwargs,
            ),
        }


class _ImageDataset(torch.utils.data.Dataset):
    """Generic dataset that loads images from disk on the fly."""

    def __init__(self, img_paths, y, transform=None):
        self.img_paths = img_paths
        self.y = y
        self.transform = transform

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        from PIL import Image
        img = Image.open(self.img_paths[idx]).convert('RGB')
        if self.transform is not None:
            img = self.transform(img)
        return img, self.y[idx]


class MultiNLI(EmbeddingData):
    """
    MultiNLI dataset.

    Label / attribute definitions
    -----------------------------
    y  = gold_label         in {0, 1, 2}
           0 -> contradiction
           1 -> entailment
           2 -> neutral

    a  = sentence2_has_negation  in {0, 1}
           0 -> hypothesis does NOT contain negation
           1 -> hypothesis DOES contain negation
           (~93 % of examples have a=0, making a=1 the minority attribute)

    g  = y * 2 + a  in {0, ..., 5}
           (y=0, a=0) -> g=0   contradiction,  no negation
           (y=0, a=1) -> g=1   contradiction,  has negation
           (y=1, a=0) -> g=2   entailment,     no negation
           (y=1, a=1) -> g=3   entailment,     has negation
           (y=2, a=0) -> g=4   neutral,        no negation
           (y=2, a=1) -> g=5   neutral,        has negation

    Data source
    -----------
    metadata_random.csv  - full MultiNLI (412 349 examples) with a *random*
                           train / val / test split (col `split`: 0/1/2).  The
                           "random" in the filename refers to the splitting
                           strategy (not the official matched/mismatched dev
                           sets).  The file contains every example from the
                           original dataset.
    """

    def __init__(self):
        super().__init__()
        self.metadata_path    = "data/multiNLI/metadata_random.csv"
        self.bert_features_dir = "data/multiNLI/multiNLI_bert_features"
        self.debertav3_features_dir = "data/multiNLI/multiNLI_debertav3_features"
        self.embeddings_dir   = "data/embeddings/multiNLI"   # for pre-computed .pt files
        self.num_classes      = 3   # contradiction / entailment / neutral
        self.g_train = None
        self.g_val   = None
        self.g_test  = None
        self.loaded  = False

    # ------------------------------------------------------------------
    # Group / attribute helpers
    # ------------------------------------------------------------------

    def group(self, y: int, a: int) -> int:
        """Map (y, a) to zero-based group id using g = y * 2 + a."""
        return int(y) * 2 + int(a)

    def get_group_vectorized(self, y: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """Vectorised group id: g = y * 2 + a (works for y in {0,1,2})."""
        y = y.long() if y.dtype != torch.long else y
        a = a.long() if a.dtype != torch.long else a
        return y * 2 + a

    def get_a(self, g: torch.Tensor) -> torch.Tensor:
        """Derive sentence2_has_negation from zero-based group id: a = g % 2."""
        return g % 2

    # ------------------------------------------------------------------
    # Transformer feature caches
    # ------------------------------------------------------------------

    def _feature_cache_id(self, feature_model: str) -> str:
        aliases = {
            'bert': 'bert-base-uncased',
            'bert-base-uncased': 'bert-base-uncased',
            'debertav3': 'deberta-v3-base',
            'deberta-v3': 'deberta-v3-base',
            'deberta-v3-base': 'deberta-v3-base',
            'microsoft/deberta-v3-base': 'deberta-v3-base',
        }
        model = (feature_model or 'bert').strip()
        return aliases.get(model.lower(), model.rstrip('/').split('/')[-1])

    def _feature_cache_dir(self, cache_model_id: str, features_dir: Optional[str] = None) -> str:
        if features_dir:
            return features_dir

        candidates = []
        if cache_model_id == 'bert-base-uncased':
            candidates.append(self.bert_features_dir)
        elif cache_model_id == 'deberta-v3-base':
            candidates.extend([
                self.debertav3_features_dir,
                'data/multiNLI/multiNLI_deberta-v3-base_features',
            ])
        else:
            safe_id = cache_model_id.replace('/', '_')
            candidates.append(f'data/multiNLI/multiNLI_{safe_id}_features')

        for candidate in candidates:
            if os.path.isdir(candidate):
                return candidate
        return candidates[0]

    def load_bert_features(
            self,
            feature_model: str = 'bert',
            features_dir: Optional[str] = None,
            max_seq_length: int = 128):
        """Load cached HuggingFace transformer features for MultiNLI.

        The cached files store a list of InputFeatures objects (or dicts) with
        input_ids, attention_mask/input_mask, optional token_type_ids/segment_ids,
        and label.  All three split files are concatenated in order
        (train -> dev -> dev-mm) and matched against metadata_random.csv row-by-row
        to recover the random split assignment.

        feature_model selects the cache naming convention. Use 'bert' for the
        existing bert-base-uncased caches and 'debertav3' for caches generated
        with microsoft/deberta-v3-base token IDs.
        """
        import pandas as pd

        if not os.path.exists(self.metadata_path):
            raise FileNotFoundError(f"Metadata not found at {self.metadata_path}")

        cache_model_id = self._feature_cache_id(feature_model)
        feature_dir = self._feature_cache_dir(cache_model_id, features_dir=features_dir)

        file_order = [
            os.path.join(feature_dir, f"cached_train_{cache_model_id}_{max_seq_length}_mnli"),
            os.path.join(feature_dir, f"cached_dev_{cache_model_id}_{max_seq_length}_mnli"),
            os.path.join(feature_dir, f"cached_dev_{cache_model_id}_{max_seq_length}_mnli-mm"),
        ]
        missing = [path for path in file_order if not os.path.exists(path)]
        if missing:
            expected = '\n  '.join(file_order)
            raise FileNotFoundError(
                f"Cached MultiNLI transformer features not found for feature_model='{feature_model}'.\n"
                f"Expected files:\n  {expected}\n"
                "For DeBERTa-v3, generate caches with the microsoft/deberta-v3-base "
                "tokenizer or pass --features_dir to the directory containing them."
            )

        all_features = []
        for path in file_order:
            batch = torch.load(path, map_location='cpu', weights_only=False)
            all_features.extend(batch)

        def _get_any(feature, names, default=None):
            for attr in names:
                if isinstance(feature, dict) and attr in feature:
                    return feature[attr]
                if not isinstance(feature, dict) and hasattr(feature, attr):
                    return getattr(feature, attr)
            if default is not None:
                return default
            raise AttributeError(f"Feature is missing all of these fields: {names}")

        input_ids = torch.tensor([_get_any(f, ('input_ids',)) for f in all_features], dtype=torch.long)
        attention_mask = torch.tensor(
            [_get_any(f, ('attention_mask', 'input_mask')) for f in all_features],
            dtype=torch.long,
        )
        token_type_ids = torch.tensor(
            [_get_any(f, ('token_type_ids', 'segment_ids'), default=[0] * len(_get_any(f, ('input_ids',))))
             for f in all_features],
            dtype=torch.long,
        )
        X_all = torch.stack([input_ids, attention_mask, token_type_ids], dim=2).float()

        df = pd.read_csv(self.metadata_path)
        if len(df) != len(all_features):
            raise ValueError(
                f"Feature count mismatch: {len(all_features)} features vs "
                f"{len(df)} metadata rows. Check file order in load_bert_features()."
            )

        y_all = torch.tensor(df['gold_label'].values, dtype=torch.long)
        feature_labels = torch.tensor(
            [_get_any(f, ('label_id', 'label')) for f in all_features],
            dtype=torch.long,
        )
        if not torch.equal(feature_labels, y_all):
            mismatch_idx = (feature_labels != y_all).nonzero(as_tuple=True)[0][:10].tolist()
            raise ValueError(
                "Cached MultiNLI labels do not match metadata_random.csv "
                f"after concatenating train/dev/dev-mm. First mismatches: {mismatch_idx}."
            )
        a_all = torch.tensor(df['sentence2_has_negation'].values, dtype=torch.long)
        g_all = self.get_group_vectorized(y_all, a_all)
        split_all = torch.tensor(df['split'].values, dtype=torch.long)
        split_counts = {int(k): int(v) for k, v in df['split'].value_counts().sort_index().items()}
        expected_split_counts = {0: 206175, 1: 82462, 2: 123712}
        if split_counts != expected_split_counts:
            raise ValueError(f"Unexpected MultiNLI split counts: {split_counts}; expected {expected_split_counts}.")

        for split_val, split_name in [(0, 'train'), (1, 'val'), (2, 'test')]:
            idx = (split_all == split_val).nonzero(as_tuple=True)[0]
            setattr(self, f'X_{split_name}', X_all[idx])
            setattr(self, f'y_{split_name}', y_all[idx])
            setattr(self, f'a_{split_name}', a_all[idx])
            setattr(self, f'g_{split_name}', g_all[idx])
            ug, gc = torch.unique(g_all[idx], return_counts=True)
            setattr(self, f'n_per_group_{split_name}', {int(k): int(v) for k, v in zip(ug.cpu().numpy(), gc.cpu().numpy())})

        self.loaded = True
        print(
            f"Loaded MultiNLI {cache_model_id} features: {len(self.y_train)} train / "
            f"{len(self.y_val)} val / {len(self.y_test)} test"
        )

    # ------------------------------------------------------------------
    # DataLoaders (no image transforms needed for text data)
    # ------------------------------------------------------------------

    def create_loaders(self, batch_size: int, shuffle_train: bool = True,
                       augmentation: bool = False) -> dict:
        """Create DataLoaders for train / val / test.

        `augmentation` is accepted for API compatibility but ignored — MultiNLI
        is a text dataset and does not use image augmentation or normalisation.
        """
        if not getattr(self, 'loaded', False):
            raise RuntimeError("Data not loaded. Call load_bert_features() first.")
        return super().create_loaders(batch_size=batch_size, shuffle_train=shuffle_train,
                                      augmentation=False)


class WB(EmbeddingData):
    """Waterbirds dataset; no_spurious selects the balanced 50/50 raw pickle."""

    def __init__(self, no_spurious: bool = False):
        super().__init__()
        self.no_spurious = no_spurious
        self.data_path_raw = f"data/WB/data_WB_{50 if no_spurious else 95}.pkl"
        self.data_path = "data/embeddings/WB"           # embeddings dir for last-layer
        self.img_dir = "data/WB"                        # root dir for images
        self.num_classes = 1  # Binary classification
        self.g_train = None  # Group labels for training
        self.g_val = None    # Group labels for validation
        self.g_test = None   # Group labels for test

    def get_a(self, g: torch.Tensor) -> torch.Tensor:
        """Derive attribute a from group: g∈{1,3} → a=1, g∈{2,4} → a=0."""
        a = torch.zeros_like(g)
        a[g == 1] = 1
        a[g == 3] = 1
        return a

    def create_image_loaders(self, batch_size: int, shuffle_train: bool = True,
                             augmentation: bool = False, normalize: bool = True,
                             num_workers: int = 0, prefetch_factor: int = 2) -> dict:
        """WB pickle stores pre-loaded image tensors, so use TensorDataset directly."""
        if not getattr(self, 'loaded', False):
            raise RuntimeError("Data not loaded. Call load() first.")
        return {
            split: DataLoader(
                TensorDataset(getattr(self, f'X_{split}'), getattr(self, f'y_{split}')),
                batch_size=batch_size,
                shuffle=(split == 'train' and shuffle_train),
                num_workers=0,
                pin_memory=torch.cuda.is_available(),
            )
            for split in ('train', 'val', 'test')
        }

    def load(self):
        """Load raw Waterbirds data from pickle (for finetuning a full model)."""
        if not os.path.exists(self.data_path_raw):
            raise FileNotFoundError(f"Raw dataset not found at {self.data_path_raw}")
        with open(self.data_path_raw, 'rb') as f:
            data = pickle.load(f)

        for split_name in ('train', 'val', 'test'):
            y = data.get(f'y_{split_name}')
            c = data.get(f'c_{split_name}')
            X = data.get(f'X_{split_name}')

            setattr(self, f'y_{split_name}', y)
            setattr(self, f'X_{split_name}', X)

            if y is not None and c is not None:
                g = self.get_group_vectorized(y, c)
                setattr(self, f'g_{split_name}', g)
                setattr(self, f'a_{split_name}', self.get_a(g))

        self.loaded = True
        print(f"Loaded raw Waterbirds dataset from {self.data_path_raw}")


class CelebA(EmbeddingData):
    """CelebA dataset (Blond Hair prediction, Female as spurious attribute)."""

    def __init__(self):
        super().__init__()
        self.data_dir = "data/CelebA"
        self.image_dir = "data/CelebA/images"
        self.metadata_path = "data/CelebA/metadata_celeba_Blond_Hair_Female.csv"
        self.num_classes = 1  # Binary classification
        self.g_train = None
        self.g_val = None
        self.g_test = None
        self.loaded = False

        # define the y column
        self.y_col = 'Blond_Hair'

    def get_a(self, g: torch.Tensor) -> torch.Tensor:
        """Derive attribute a (Female) from group: g∈{2,4} → a=1, g∈{1,3} → a=0."""
        a = torch.zeros_like(g)
        a[g == 2] = 1
        a[g == 4] = 1
        return a

    def load(self):
        """Load metadata and image paths for finetuning (images loaded on the fly)."""
        import pandas as pd
        if not os.path.exists(self.metadata_path):
            raise FileNotFoundError(f"Metadata not found at {self.metadata_path}")

        df = pd.read_csv(self.metadata_path)

        for split_val, split_name in [(0, 'train'), (1, 'val'), (2, 'test')]:

            # define the split dataframe
            split_df = df[df['split'] == split_val].reset_index(drop=True)

            # define y, turn to 0/1 and convert to torch tensor
            y = torch.tensor((split_df[self.y_col].values + 1) // 2, dtype=torch.float32)

            # define a,  turn to 0/1 and convert to torch tensor
            a = torch.tensor(((split_df['Female'].values + 1) // 2), dtype=torch.float32)

            # compute group labels using the vectorized method
            g = self.get_group_vectorized(y.long(), a.long())
            img_paths = [
                os.path.join(self.image_dir, fname)
                for fname in split_df['img_filename'].values
            ]

            setattr(self, f'y_{split_name}', y)
            setattr(self, f'a_{split_name}', a)
            setattr(self, f'g_{split_name}', g)
            setattr(self, f'img_paths_{split_name}', img_paths)

        self.loaded = True
        print(
            f"Loaded CelebA metadata: {len(self.y_train)} train / "
            f"{len(self.y_val)} val / {len(self.y_test)} test samples"
        )


class CIFAR10(EmbeddingData):
    """Torchvision CIFAR-10 with an optional holdout from the training split."""

    VALIDATION_SPLIT_SEED = 0
    VALIDATION_EXAMPLES_PER_CLASS = 1000

    def __init__(self):
        super().__init__()
        self.data_dir = "data/CIFAR10"
        self.num_classes = 10
        self.loaded = False
        for split in ('train', 'val', 'test'):
            for field in ('y', 'a', 'g'):
                setattr(self, f'{field}_{split}', None)

    def load(self, validation_split_seed: Optional[int] = None):
        train = datasets.CIFAR10(self.data_dir, train=True, download=True)
        test = datasets.CIFAR10(self.data_dir, train=False, download=True)
        train_targets = torch.tensor(train.targets, dtype=torch.long)
        self.datasets = {'train': train, 'test': test}
        self.y_train = train_targets
        self.y_val = None
        self.y_test = torch.tensor(test.targets, dtype=torch.long)
        self.split_train_idx = self.split_val_idx = None

        if validation_split_seed is not None:
            generator = torch.Generator().manual_seed(validation_split_seed)
            val_mask = torch.zeros(len(train), dtype=torch.bool)
            for label in range(self.num_classes):
                indices = (train_targets == label).nonzero(as_tuple=True)[0]
                order = torch.randperm(len(indices), generator=generator)
                val_mask[indices[order[:self.VALIDATION_EXAMPLES_PER_CLASS]]] = True

            self.split_train_idx = (~val_mask).nonzero(as_tuple=True)[0]
            self.split_val_idx = val_mask.nonzero(as_tuple=True)[0]
            self.datasets = {
                'train': Subset(train, self.split_train_idx.tolist()),
                'val': Subset(train, self.split_val_idx.tolist()),
                'test': test,
            }
            self.y_train = train_targets[self.split_train_idx]
            self.y_val = train_targets[self.split_val_idx]
        self.loaded = True

    def create_image_loaders(self, batch_size: int, shuffle_train: bool = True,
                             augmentation: bool = False, normalize: bool = True,
                             num_workers: int = 4, prefetch_factor: int = 2) -> dict:
        if not self.loaded:
            raise RuntimeError("Data not loaded. Call load() first.")
        loader_kwargs = dict(num_workers=num_workers, pin_memory=torch.cuda.is_available())
        if num_workers > 0:
            loader_kwargs.update(persistent_workers=True, prefetch_factor=prefetch_factor)
        loaders = {}
        for split, source in self.datasets.items():
            ops = ([transforms.RandomResizedCrop(256, scale=(0.65, 1.0)),
                    transforms.RandomHorizontalFlip()]
                   if split == 'train' and augmentation else [transforms.Resize(256)])
            ops.append(transforms.ToTensor())
            if normalize:
                ops.append(transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]))
            dataset = copy(source.dataset if isinstance(source, Subset) else source)
            dataset.transform = transforms.Compose(ops)
            if isinstance(source, Subset):
                dataset = Subset(dataset, source.indices)
            loaders[split] = DataLoader(
                dataset, batch_size=batch_size,
                shuffle=(split == 'train' and shuffle_train), **loader_kwargs)
        return loaders


def get_data_obj(data_name: str, **kwargs) -> Data:
    """Factory function to get data object and generate data."""
    no_spurious = kwargs.pop('no_spurious', False)
    if no_spurious and data_name != 'wb':
        raise ValueError("no_spurious is only supported for the 'wb' dataset")
    if data_name == 'wb':
        data_obj = WB(no_spurious=no_spurious)
    elif data_name == 'celeba':
        data_obj = CelebA()
    elif data_name == 'cifar10':
        data_obj = CIFAR10()
    elif data_name == 'multinli':
        data_obj = MultiNLI()
    else:
        raise ValueError(f"Unsupported dataset: {data_name}")

    return data_obj
