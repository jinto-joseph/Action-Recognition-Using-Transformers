import os
import random
import torch
from torch.utils.data import Dataset
from torchvision import transforms
import cv2
import numpy as np

class VideoDataset(Dataset):
    def __init__(self, root_dir, classes, num_frames=8, transform=None):
        self.root_dir = root_dir
        self.classes = classes
        self.num_frames = num_frames
        self.transform = transform
        self.samples = []
        for label, cls in enumerate(classes):
            cls_dir = os.path.join(root_dir, cls)
            for fname in os.listdir(cls_dir):
                if fname.endswith('.avi'):
                    self.samples.append((os.path.join(cls_dir, fname), label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        video_path, label = self.samples[idx]
        frames = self._load_frames(video_path)
        if self.transform:
            frames = [self.transform(frame) for frame in frames]
        frames = torch.stack(frames)  # [T, C, H, W]
        return frames, label

    def _load_frames(self, video_path):
        cap = cv2.VideoCapture(video_path)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        indices = self._sample_indices(frame_count)
        frames = []
        for i in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ret, frame = cap.read()
            if not ret:
                # Create a black frame if read fails
                frame = np.zeros((224, 224, 3), dtype=np.uint8)
            else:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = transforms.ToPILImage()(frame)
            frames.append(frame)
        cap.release()
        return frames

    def _sample_indices(self, num_frames_total):
        if num_frames_total < self.num_frames:
            return [i % num_frames_total for i in range(self.num_frames)]
        else:
            interval = num_frames_total // self.num_frames
            return [i * interval for i in range(self.num_frames)] 