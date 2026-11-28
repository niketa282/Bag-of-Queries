"""Evaluate the best checkpoint of each training condition on the test sets.

Test sets are in the VPR-datasets-downloader format: image names start with
@UTM_east@UTM_north@, and a database image is a positive for a query if it lies
within 25 m (for Nordland, the coordinates are frame indices scaled so that 25
corresponds to +/-10 frames).

Checkpoints are read from ./logs/<backbone>_<condition>_s<seed>/version_*/checkpoints,
as written by train.py (the baseline folder is <backbone>_noaug_s<seed>).

Usage:
    python eval.py                                   # all conditions, all test sets
    python eval.py --conditions none rotate --datasets pitts30k_test nordland
    python eval.py --seed 1                          # another seed
"""
import argparse
import csv
import glob
import os
import re
from os.path import join

import numpy as np
import torch
import torchvision
from lightning.pytorch.core.saving import load_hparams_from_yaml
from sklearn.neighbors import NearestNeighbors
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2 as T

from src.backbones import ResNet
from src.boq import BoQ
from src.model import BoQModel
from src.utils import compute_recall_performance

GEOSETS = '/iridisfs/geosets'

# name: (database folder, queries folder)
TEST_SETS = {
    'pitts30k_test':  ('pitts30k/images/test/database', 'pitts30k/images/test/queries'),
    'nordland':       ('nordland/images/test/database', 'nordland/images/test/queries'),
    'svox':           ('svox/images/test/gallery',      'svox/images/test/queries'),
    'svox_night':     ('svox/images/test/gallery',      'svox/images/test/queries_night'),
    'svox_overcast':  ('svox/images/test/gallery',      'svox/images/test/queries_overcast'),
    'svox_rain':      ('svox/images/test/gallery',      'svox/images/test/queries_rain'),
    'svox_snow':      ('svox/images/test/gallery',      'svox/images/test/queries_snow'),
    'svox_sun':       ('svox/images/test/gallery',      'svox/images/test/queries_sun'),
    'pitts250k_test': ('pitts250k/images/test/database', 'pitts250k/images/test/queries'),
    'msls_val':       ('msls/val/database',             'msls/val/queries'),
    'tokyo247':       ('tokyo247/images/test/database', 'tokyo247/images/test/queries'),
    'tokyo247_day':    ('tokyo247/images/test/database', 'tokyo247/images/test/queries', 'D'),
    'tokyo247_sunset': ('tokyo247/images/test/database', 'tokyo247/images/test/queries', 'S'),
    'tokyo247_night':  ('tokyo247/images/test/database', 'tokyo247/images/test/queries', 'N'),
    'sf_xl_small':    ('small/test/database',           'small/test/queries_v1'),
    'amstertime':     ('amstertime/images/test/database', 'amstertime/images/test/queries'),  # 1-to-1 pairs, 1000 m apart
    'st_lucia':       ('st_lucia/images/test/database', 'st_lucia/images/test/queries'),
    'eynsham':        ('eynsham/images/test/database',  'eynsham/images/test/queries'),
}

TOKYO_META = join(GEOSETS, 'tokyo247_unformatted/247query_subset_v2')

def tokyo_query_ids(time_code):
    """Original Tokyo 24/7 query numbers (e.g. '00012') taken at time_code: 'D' day, 'S' sunset, 'N' night."""
    ids = set()
    for path in glob.glob(join(TOKYO_META, '*.csv')):
        with open(path) as f:
            fields = f.readline().strip().split(',')
        if fields[5] == time_code:
            ids.add(fields[0][:-len('.jpg')])
    return ids

CONDITIONS = ['none', 'randaugment', 'colour_plus_one']

POS_DIST_THRESHOLD = 25  # metres (frames x 2.4 for Nordland)
K_VALUES = [1, 5, 10, 15, 20, 50, 100]


def eval_transform(img_size):
    # same as the validation transform used during training (VPRDataModule.val_transform)
    return T.Compose([
        T.Resize(img_size, interpolation=3),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


class TestDataset(Dataset):
    """Database images followed by query images, like PittsburghDataset during validation."""

    def __init__(self, db_dir, q_dir, transform, q_ids=None):
        self.db_paths = sorted(glob.glob(join(db_dir, '**', '*.jpg'), recursive=True))
        self.q_paths = sorted(glob.glob(join(q_dir, '**', '*.jpg'), recursive=True))
        if q_ids is not None:
            # query name: @east@north@zone@band@lat@lon@<original name>.jpg@...
            self.q_paths = [p for p in self.q_paths if os.path.basename(p).split('@')[7][:-len('.jpg')] in q_ids]
        if not self.db_paths or not self.q_paths:
            raise FileNotFoundError(f'No images found in {db_dir} or {q_dir}')
        self.images = self.db_paths + self.q_paths
        self.num_references = len(self.db_paths)
        self.num_queries = len(self.q_paths)
        self.transform = transform

    @staticmethod
    def utm(paths):
        # @UTM_east@UTM_north@...jpg
        return np.array([(float(os.path.basename(p).split('@')[1]),
                          float(os.path.basename(p).split('@')[2])) for p in paths])

    def get_positives(self):
        knn = NearestNeighbors(n_jobs=-1)
        knn.fit(self.utm(self.db_paths))
        return knn.radius_neighbors(self.utm(self.q_paths), radius=POS_DIST_THRESHOLD,
                                    return_distance=False)

    def __getitem__(self, index):
        img = torchvision.io.decode_image(self.images[index], mode='RGB')
        return self.transform(img), index

    def __len__(self):
        return len(self.images)


def run_dir(condition, seed, backbone, logs_dir):
    return join(logs_dir, f"{backbone}_{'noaug' if condition == 'none' else condition}_s{seed}")


def latest_version(condition, seed, backbone, logs_dir):
    """The most recent version_N folder that contains checkpoints."""
    versions = [v for v in glob.glob(join(run_dir(condition, seed, backbone, logs_dir), 'version_*'))
                if glob.glob(join(v, 'checkpoints', '*.ckpt'))]
    if not versions:
        raise FileNotFoundError(f'No checkpoints found for condition {condition}, seed {seed} in {run_dir(condition, seed, backbone, logs_dir)}')
    return max(versions, key=lambda v: int(v.rsplit('_', 1)[1]))


def best_checkpoint(version_dir):
    """Highest pitts30k-val R@1 in the filename; ties go to the later epoch."""
    ckpts = glob.glob(join(version_dir, 'checkpoints', '*.ckpt'))

    def key(path):
        r1 = float(re.search(r'R@1\[([\d.]+)\]', path).group(1))
        epoch = int(re.search(r'epoch\[(\d+)\]', path).group(1))
        return (r1, epoch)

    return max(ckpts, key=key)


def load_model(version_dir, ckpt):
    """Rebuild the model from the run's hparams.yaml and load the checkpoint weights."""
    hparams = load_hparams_from_yaml(join(version_dir, 'hparams.yaml'))
    # pretrained=False: every weight is overwritten by the checkpoint below
    backbone = ResNet(backbone_name=hparams['backbone_name'], pretrained=False,
                      unfreeze_n_blocks=hparams['unfreeze_n_blocks'], crop_last_block=True)
    aggregator = BoQ(
        in_channels=backbone.out_channels,
        proj_channels=hparams['channel_proj'],
        num_queries=hparams['num_queries'],
        num_layers=hparams['num_layers'],
        row_dim=hparams['output_dim'] // hparams['channel_proj'],
    )
    model = BoQModel(backbone, aggregator)
    state_dict = torch.load(ckpt, map_location='cpu', weights_only=False)['state_dict']
    model.load_state_dict(state_dict)
    return model.cuda().eval(), hparams


@torch.no_grad()
def compute_descriptors(model, dataset, batch_size, num_workers):
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers,
                        shuffle=False, pin_memory=True)
    descriptors = []
    for images, _ in loader:
        # fp16 autocast, as in training/validation (precision="16-mixed")
        with torch.autocast('cuda', dtype=torch.float16):
            desc, _ = model(images.cuda(non_blocking=True))
        descriptors.append(desc.float().cpu())
    return torch.cat(descriptors, dim=0).numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--conditions', nargs='+', default=CONDITIONS, choices=CONDITIONS)
    parser.add_argument('--datasets', nargs='+', default=list(TEST_SETS), choices=list(TEST_SETS))
    parser.add_argument('--backbone', default='resnet50')
    parser.add_argument('--logs_dir', default='./logs')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--out', default=None)
    parser.add_argument('--seed', type=int, default=190223)
    args = parser.parse_args()
    if args.out is None:
        args.out = f'results/seed{args.seed}/test_results.csv'

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    write_header = not os.path.exists(args.out)

    with open(args.out, 'a', newline='') as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(['seed', 'condition', 'dataset', 'R1', 'R5', 'R10', 'num_db', 'num_queries', 'checkpoint'])

        for condition in args.conditions:
            version_dir = latest_version(condition, args.seed, args.backbone, args.logs_dir)
            ckpt = best_checkpoint(version_dir)
            print(f'\n===== {condition}: {ckpt}')
            model, hparams = load_model(version_dir, ckpt)
            transform = eval_transform(tuple(hparams.get('val_img_size', (384, 384))))

            for name in args.datasets:
                db_dir, q_dir = (join(GEOSETS, d) for d in TEST_SETS[name][:2])
                q_ids = tokyo_query_ids(TEST_SETS[name][2]) if len(TEST_SETS[name]) == 3 else None
                dataset = TestDataset(db_dir, q_dir, transform, q_ids=q_ids)
                feats = compute_descriptors(model, dataset, args.batch_size, args.num_workers)

                recalls = compute_recall_performance(
                    feats, dataset.num_references, dataset.num_queries,
                    dataset.get_positives(), k_values=K_VALUES,
                )
                print(f'{name} ({condition}): R@1 {100 * recalls[1]:.2f}  R@5 {100 * recalls[5]:.2f}  R@10 {100 * recalls[10]:.2f}')
                writer.writerow([args.seed, condition, name,
                                 f'{100 * recalls[1]:.2f}', f'{100 * recalls[5]:.2f}', f'{100 * recalls[10]:.2f}',
                                 dataset.num_references, dataset.num_queries, ckpt])
                f.flush()

            del model
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
