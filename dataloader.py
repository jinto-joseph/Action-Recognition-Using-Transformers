import os
import cv2
import torch
from torch.utils.data import Dataset
from torchvision import transforms
import random

class VideoDataset(Dataset):
    def __init__(self, root_dir, num_frames=8, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.num_frames = num_frames
        self.samples = []
        self.classes = sorted(os.listdir(root_dir))
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.classes)}

        for class_name in self.classes:
            class_path = os.path.join(root_dir, class_name)
            for video_name in os.listdir(class_path):
                video_path = os.path.join(class_path, video_name)
                self.samples.append((video_path, self.class_to_idx[class_name]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        video_path, label = self.samples[idx]
        frames = self._extract_frames(video_path)
        if self.transform:
            frames = [self.transform(frame) for frame in frames]
        frames = torch.stack(frames)
        return frames, label

    def _extract_frames(self, video_path):
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_indices = sorted(random.sample(range(total_frames), min(self.num_frames, total_frames)))
        frames = []

        for i in range(total_frames):
            ret, frame = cap.read()
            if not ret: break
            if i in frame_indices:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = cv2.resize(frame, (224, 224))
                frames.append(torch.tensor(frame).permute(2, 0, 1) / 255.0)

        cap.release()
        return frames
