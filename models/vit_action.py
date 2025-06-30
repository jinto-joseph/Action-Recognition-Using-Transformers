import torch
import torch.nn as nn
from torchvision.models import vit_b_16, ViT_B_16_Weights

class ViTActionClassifier(nn.Module):
    def __init__(self, num_classes, num_frames=8, pretrained=False):
        super().__init__()
        # Load ViT without pre-trained weights to avoid download issues
        self.vit = vit_b_16(weights=None)  # Changed to None to avoid download
        # Remove the classification head by replacing it with identity
        self.vit.heads = nn.Sequential(nn.Identity())
        self.num_frames = num_frames
        self.feature_dim = self.vit.hidden_dim
        # Temporal aggregation (mean pooling)
        self.classifier = nn.Linear(self.feature_dim, num_classes)

    def forward(self, x):
        # x: [B, T, 3, H, W] (batch, time, channel, height, width)
        B, T, C, H, W = x.shape
        x = x.view(B * T, C, H, W)
        feats = self.vit(x)  # [B*T, feature_dim]
        feats = feats.view(B, T, -1)  # [B, T, feature_dim]
        feats = feats.mean(dim=1)     # [B, feature_dim]
        out = self.classifier(feats)  # [B, num_classes]
        return out 