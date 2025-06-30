import os
import shutil
import random
from glob import glob

SRC_DIR = '../UCF-101'  # Change this to your UCF-101 extracted path
DST_DIR = '../Action Recognition/data'  # Where to put the split data
SELECTED_CLASSES = [
    # Fill this with your 25 class names, e.g. 'ApplyEyeMakeup', 'Archery', ...
]
TRAIN_SPLIT = 0.75

os.makedirs(DST_DIR, exist_ok=True)
for split in ['train', 'val']:
    os.makedirs(os.path.join(DST_DIR, split), exist_ok=True)

for cls in SELECTED_CLASSES:
    videos = glob(os.path.join(SRC_DIR, cls, '*.avi'))
    random.shuffle(videos)
    n_train = int(len(videos) * TRAIN_SPLIT)
    train_videos = videos[:n_train]
    val_videos = videos[n_train:]
    for split, split_videos in zip(['train', 'val'], [train_videos, val_videos]):
        split_cls_dir = os.path.join(DST_DIR, split, cls)
        os.makedirs(split_cls_dir, exist_ok=True)
        for v in split_videos:
            shutil.copy(v, split_cls_dir)
print('Done splitting dataset.') 