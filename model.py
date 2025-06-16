import torch
import torch.nn as nn
import timm

class TransformerActionModel(nn.Module):
    def __init__(self, num_classes=10):
        super(TransformerActionModel, self).__init__()
        self.backbone = timm.create_model('vit_base_patch16_224', pretrained=True)
        self.backbone.head = nn.Identity()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(self.backbone.num_features, num_classes)

    def forward(self, x):
        # x shape: (batch, frames, channels, height, width)
        b, f, c, h, w = x.size()
        x = x.view(b * f, c, h, w)  # Merge batch and frames
        features = self.backbone(x)
        features = features.view(b, f, -1)  # Unmerge
        pooled = self.pool(features.permute(0, 2, 1)).squeeze(-1)
        return self.classifier(pooled)
