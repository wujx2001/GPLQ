
# Copyright (c) 2015-present, Facebook, Inc.
# All rights reserved.
import os
import json

from torchvision import datasets, transforms
from torchvision.datasets.folder import ImageFolder, default_loader

from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.data import create_transform
import numpy as np
from PIL import Image
from torch.utils.data import Dataset

class FG(ImageFolder):
    """
    Dataset wrapper used for fine-grained visual classification (FGVC).
    """
    def __init__(self, root, dataset, split_='train', transform=None, target_transform=None, loader=default_loader):
        self.root = root
        self.dataset = dataset.replace('-FS', '')
        self.loader = loader
        self.target_transform = target_transform
        self.transform = transform

        list_paths = []
        if 'train_val' in split_:
            list_paths.append(os.path.join(self.root, 'annotation', self.dataset, 'train.txt'))
            list_paths.append(os.path.join(self.root, 'annotation', self.dataset, 'val.txt'))
            print(f'[FG Dataset] Loading splits: train + val')
        elif 'train' in split_:
            list_paths.append(os.path.join(self.root, 'annotation', self.dataset, 'train.txt'))
            print(f'[FG Dataset] Loading split: train')
        elif 'val' in split_:
            list_paths.append(os.path.join(self.root, 'annotation', self.dataset, 'val.txt'))
            print(f'[FG Dataset] Loading split: val')
        elif 'test' in split_:
            list_paths.append(os.path.join(self.root, 'annotation', self.dataset, 'test.txt'))
            print(f'[FG Dataset] Loading split: test')
        else:
            raise NotImplementedError(f"Split '{split_}' not recognized.")

        self.samples = []
        for list_path in list_paths:
            if not os.path.exists(list_path):
                raise FileNotFoundError(f"Annotation file not found: {list_path}")
            with open(list_path, 'r') as f:
                for line in f:
                    img_name, label = line.strip().split()
                    img_path = os.path.join(self.root, self.dataset, img_name)
                    if not os.path.exists(img_path):
                        img_path_alt = os.path.join(self.root, self.dataset, 'images', img_name)
                        if os.path.exists(img_path_alt):
                            img_path = img_path_alt
                        else:
                             print(f"Warning: Image file not found at {img_path} or {img_path_alt}. Skipping.")
                             continue
                    self.samples.append((img_path, int(label)))
        
        if not self.samples:
            raise RuntimeError(f"No samples found for dataset {self.dataset} at path {self.root} with split {split_}")
        
        try:
            test_list_path = os.path.join(self.root, 'annotation', self.dataset, 'test.txt')
            labels = set()
            with open(test_list_path, 'r') as f:
                for line in f:
                    _, label = line.strip().split()
                    labels.add(int(label))
            self.nb_classes = max(labels) + 1 
            print(f'[FG Dataset] Inferred {self.nb_classes} classes from test split (max label {max(labels)}).')
        except Exception as e:
            print(f"Warning: Could not infer nb_classes from test split. Error: {e}")
            labels_from_current = set(s[1] for s in self.samples)
            self.nb_classes = max(labels_from_current) + 1
            print(f"Warning: Using max label {self.nb_classes-1} from current split as nb_classes.")

class INatDataset(ImageFolder):
    def __init__(self, root, train=True, year=2018, transform=None, target_transform=None,
                 category='name', loader=default_loader):
        self.transform = transform
        self.loader = loader
        self.target_transform = target_transform
        self.year = year
        # assert category in ['kingdom','phylum','class','order','supercategory','family','genus','name']
        path_json = os.path.join(root, f'{"train" if train else "val"}{year}.json')
        with open(path_json) as json_file:
            data = json.load(json_file)

        with open(os.path.join(root, 'categories.json')) as json_file:
            data_catg = json.load(json_file)

        path_json_for_targeter = os.path.join(root, f"train{year}.json")

        with open(path_json_for_targeter) as json_file:
            data_for_targeter = json.load(json_file)

        targeter = {}
        indexer = 0
        for elem in data_for_targeter['annotations']:
            king = []
            king.append(data_catg[int(elem['category_id'])][category])
            if king[0] not in targeter.keys():
                targeter[king[0]] = indexer
                indexer += 1
        self.nb_classes = len(targeter)

        self.samples = []
        for elem in data['images']:
            cut = elem['file_name'].split('/')
            target_current = int(cut[2])
            path_current = os.path.join(root, cut[0], cut[2], cut[3])

            categors = data_catg[target_current]
            target_current_true = targeter[categors[category]]
            self.samples.append((path_current, target_current_true))

    # __getitem__ and __len__ inherited from ImageFolder

class IndexDataset(Dataset):
    """
    Wrap a dataset and additionally return the sample index.
    """
    def __init__(self, original_dataset):
        self.dataset = original_dataset
        
    def __getitem__(self, index):
        data, label = self.dataset[index]
        return data, label, index
        
    def __len__(self):
        return len(self.dataset)

def build_Index_dataset(is_train, args):
    transform = build_transform(is_train, args)

    if args.data_set == 'CIFAR':
        dataset = datasets.CIFAR100(args.data_path, train=is_train, transform=transform)
        nb_classes = 100
    elif args.data_set == 'IMNET':
        root = os.path.join(args.data_path, 'train' if is_train else 'val')
        dataset = datasets.ImageFolder(root, transform=transform)
        nb_classes = 1000
    elif args.data_set == 'FGVC':
        split_ = args.fgvc_train_split if is_train else args.fgvc_test_split
        dataset = FG(root=args.data_path, dataset=args.fgvc_dataset, split_=split_, transform=transform)
        nb_classes = dataset.nb_classes
    elif args.data_set == 'INAT':
        dataset = INatDataset(args.data_path, train=is_train, year=2018,
                              category=args.inat_category, transform=transform)
        nb_classes = dataset.nb_classes
    elif args.data_set == 'INAT19':
        dataset = INatDataset(args.data_path, train=is_train, year=2019,
                              category=args.inat_category, transform=transform)
        nb_classes = dataset.nb_classes
    else:
        raise ValueError(f"Unknown data_set {args.data_set} in build_Index_dataset")

    dataset = IndexDataset(dataset)
    
    return dataset, nb_classes

def build_dataset(is_train, args, download=True ):
    transform = build_transform(is_train, args)

    if args.data_set == 'CIFAR':
        dataset = datasets.CIFAR100(args.data_path, train=is_train, transform=transform, download=True)
        nb_classes = 100
    elif args.data_set == 'IMNET':
        root = os.path.join(args.data_path, 'train' if is_train else 'val')
        dataset = datasets.ImageFolder(root, transform=transform)
        nb_classes = 1000
    elif args.data_set == 'IMNETV2':
        root = args.data_path
        dataset = ImageNetV2Dataset(location=root, transform=transform)
        nb_classes = 1000
    elif args.data_set == 'FGVC':
        split_ = args.fgvc_train_split if is_train else args.fgvc_test_split
        dataset = FG(root=args.data_path, dataset=args.fgvc_dataset, split_=split_, transform=transform)
        nb_classes = dataset.nb_classes
    elif args.data_set == 'INAT':
        dataset = INatDataset(args.data_path, train=is_train, year=2018,
                              category=args.inat_category, transform=transform)
        nb_classes = dataset.nb_classes
    elif args.data_set == 'INAT19':
        dataset = INatDataset(args.data_path, train=is_train, year=2019,
                              category=args.inat_category, transform=transform)
        nb_classes = dataset.nb_classes
    else:
        raise ValueError(f"Unknown data_set {args.data_set} in build_dataset")

    return dataset, nb_classes

def build_transform(is_train, args):
    resize_im = args.input_size > 32
    if is_train:
        # this should always dispatch to transforms_imagenet_train
        transform = create_transform(
            input_size=args.input_size,
            is_training=True,
            color_jitter=args.color_jitter,
            auto_augment=args.aa,
            interpolation=args.train_interpolation,
            re_prob=args.reprob,
            re_mode=args.remode,
            re_count=args.recount,
        )
        if not resize_im:
            # replace RandomResizedCropAndInterpolation with
            # RandomCrop
            transform.transforms[0] = transforms.RandomCrop(
                args.input_size, padding=4)
        return transform

    t = []
    if resize_im:
        eval_crop_pct = getattr(args, "eval_crop_pct", None)
        if eval_crop_pct is not None:
            size = int(args.input_size / float(eval_crop_pct))
        else:
            # Swin checkpoints are typically evaluated with crop_pct=0.9
            # (Resize(248) + CenterCrop(224) for 224x224 inputs). Keeping the
            # generic 256->224 path for Swin underestimates the FP32 baseline
            # and, in turn, the downstream GPLQ W4A4 result.
            if getattr(args, "model", "").startswith("swin_"):
                size = int(args.input_size / 0.9)
            else:
                size = int((256 / 224) * args.input_size)
        t.append(
            transforms.Resize(size, interpolation=3),  # to maintain same ratio w.r.t. 224 images
        )
        t.append(transforms.CenterCrop(args.input_size))

    t.append(transforms.ToTensor())
    t.append(transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD))
    return transforms.Compose(t)

V2_DATASET_SIZE = 10000
VAL_DATASET_SIZE = 50000
import pathlib
import tarfile
import requests
import shutil

from PIL import Image
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from torchvision.datasets import ImageFolder
class ImageNetV2Dataset(Dataset):
    def __init__(self, variant="matched-frequency", transform=None, location="."):
        self.dataset_root = pathlib.Path(f"{location}/imagenetv2-{variant}/")
        self.tar_root = pathlib.Path(f"{location}/imagenetv2-{variant}.tar.gz")
        self.fnames = list(self.dataset_root.glob("**/*.jpeg"))
        self.transform = transform
        # assert variant in URLS, f"unknown V2 Variant: {variant}"
        print('dataset_root: ', self.dataset_root)
        if not self.dataset_root.exists() or len(self.fnames) != V2_DATASET_SIZE:
            if not self.tar_root.exists():
                print(f"Dataset {variant} not found on disk, downloading....")
                # response = requests.get(URLS[variant], stream=True)
                # ...
                # progress_bar.close()
                # if total_size_in_bytes != 0 and progress_bar.n != total_size_in_bytes:
                #     assert False, f"Downloading from {URLS[variant]} failed"
                print("Skipping download logic...")
            print("Extracting....")
            # tarfile.open(self.tar_root).extractall(f"{location}")
            # shutil.move(f"{location}/{FNAMES[variant]}", self.dataset_root)
            print("Skipping extraction logic...")
            self.fnames = list(self.dataset_root.glob("**/*.jpeg"))
        

    def __len__(self):
        return len(self.fnames)

    def __getitem__(self, i):
        img, label = Image.open(self.fnames[i]), int(self.fnames[i].parent.name)
        if self.transform is not None:
            img = self.transform(img)
        return img, label
