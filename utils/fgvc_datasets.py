import glob
import os
from torchvision.datasets.folder import ImageFolder, default_loader
from torch.utils.data import DataLoader, DistributedSampler, SequentialSampler
import torch

from .datasets import build_transform

class FG(ImageFolder):
    """
    FGVC dataset class adapted from the original FG.py helper.
    """
    def __init__(self, root, dataset, split_, transform, log_file=None):
        self.root = root
        self.dataset = dataset.replace('-FS', '') 

        self.loader = default_loader
        self.target_transform = None
        self.transform = transform

        list_paths = []
        if 'train_val' in split_:
            train_list_path = os.path.join(self.root, 'annotation', self.dataset, 'train.txt')
            val_list_path = os.path.join(self.root, 'annotation', self.dataset, 'val.txt')
            list_paths = [train_list_path, val_list_path]
            print(f'[fgvc_datasets] Using split: train + val')
        elif 'train' in split_:
            list_paths.append(os.path.join(self.root, 'annotation', self.dataset, 'train.txt'))
        elif 'val' in split_:
            list_paths.append(os.path.join(self.root, 'annotation', self.dataset, 'val.txt'))
        elif 'test' in split_:
            list_paths.append(os.path.join(self.root, 'annotation', self.dataset, 'test.txt'))
        else:
            raise NotImplementedError(f"Unknown split: {split_}")

        if not list_paths:
             raise ValueError(f"No list paths found for split: {split_}")
        
        print(f'[fgvc_datasets] Loading from: {list_paths}')

        self.samples = []
        for list_path in list_paths:
            self._append_samples_from_list(list_path, split_)

        # Local Flowers102 copies may only ship train/val folders even when test.txt exists.
        if (not self.samples) and ('test' in split_):
            fallback_list_path = os.path.join(self.root, 'annotation', self.dataset, 'val.txt')
            if os.path.exists(fallback_list_path):
                print(f"[fgvc_datasets] No samples resolved from test split. Falling back to: {fallback_list_path}")
                self._append_samples_from_list(fallback_list_path, 'val')

        if not self.samples:
            raise RuntimeError(
                f"No samples found for dataset={self.dataset}, split={split_}, root={self.root}. "
                f"Please check annotation files and local directory layout."
            )

    def _append_samples_from_list(self, list_path, split_):
        with open(list_path, 'r') as f:
            for line in f:
                img_name, label = line.strip().split()
                img_path = self._resolve_image_path(img_name, int(label), split_)
                if img_path is None:
                    print(f"Warning: Image path not found for {img_name} (label={label})")
                    continue

                self.samples.append((img_path, int(label)))

    def _resolve_image_path(self, img_name, label, split_):
        dataset_root = os.path.join(self.root, self.dataset)

        # Older local copies sometimes store images directly under the dataset root.
        direct_candidates = [
            os.path.join(dataset_root, img_name),
            os.path.join(self.root, img_name),
        ]
        for candidate in direct_candidates:
            if os.path.exists(candidate):
                return candidate

        # Newer local copies may use dataset/{train,val}/class_id/image.jpg.
        if 'train_val' in split_:
            split_dirs = ['train', 'val']
        elif 'train' in split_:
            split_dirs = ['train']
        elif 'val' in split_:
            split_dirs = ['val']
        elif 'test' in split_:
            # Oxford Flowers102 often stores the paper test split under val/.
            split_dirs = ['test', 'val']
        else:
            split_dirs = []

        class_dirs = [f"{label + 1:03d}", f"{label:03d}"]
        for split_dir in split_dirs:
            for class_dir in class_dirs:
                candidate = os.path.join(dataset_root, split_dir, class_dir, img_name)
                if os.path.exists(candidate):
                    return candidate

        # Last-resort fallback for unexpected nested layouts.
        for split_dir in split_dirs:
            matches = glob.glob(os.path.join(dataset_root, split_dir, '*', img_name))
            if matches:
                return matches[0]

        return None

def get_fgvc_num_classes(dataset_name):
    """
    Return the number of classes for a named FGVC dataset.
    """
    if 'fgvc-aircraft' in dataset_name:
        return 100
    elif 'food101' in dataset_name:
        return 101
    elif 'oxford-flowers102' in dataset_name:
        return 102
    elif 'oxford-pets' in dataset_name:
        return 37
    elif 'standford-cars' in dataset_name:
        return 196
    else:
        raise ValueError(f"Unknown FGVC dataset name: {dataset_name}")

def build_fgvc_dataset(args):
    """
    Build FGVC train/validation datasets and data loaders.
    """
    args.nb_classes = get_fgvc_num_classes(args.data_set)
    print(f"Building FGVC dataset: {args.data_set} with {args.nb_classes} classes.")

    transform_train = build_transform(is_train=True, args=args)
    transform_val = build_transform(is_train=False, args=args)
    print(f"Train Transforms: {transform_train}")
    print(f"Val Transforms: {transform_val}")

    dataset_train = FG(root=args.data_path, dataset=args.data_set, split_='train_val', transform=transform_train)
    dataset_val = FG(root=args.data_path, dataset=args.data_set, split_='test', transform=transform_val)

    sampler_train = SequentialSampler(dataset_train)
    sampler_val = SequentialSampler(dataset_val)

    data_loader_train = DataLoader(
        dataset_train, sampler=sampler_train,
        batch_size=args.lp_batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=True,
    )

    data_loader_val = DataLoader(
        dataset_val, sampler=sampler_val,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=False
    )
    
    return dataset_train, dataset_val, data_loader_train, data_loader_val, args.nb_classes
