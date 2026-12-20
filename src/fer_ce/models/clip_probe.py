import torch
from torch import nn
from transformers import CLIPModel


class CLIPLinearProbe(nn.Module):
    def __init__(self, model_name, num_classes, freeze_backbone=True, dropout=0.0):
        super().__init__()
        clip = CLIPModel.from_pretrained(model_name)
        self.vision = clip.vision_model
        self.projection = clip.visual_projection
        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            for module in (self.vision, self.projection):
                for param in module.parameters():
                    param.requires_grad = False
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(clip.config.projection_dim, num_classes),
        )

    def encode(self, pixel_values):
        if self.freeze_backbone:
            with torch.no_grad():
                pooled = self.vision(pixel_values=pixel_values).pooler_output
                features = self.projection(pooled)
        else:
            pooled = self.vision(pixel_values=pixel_values).pooler_output
            features = self.projection(pooled)
        return features / features.norm(dim=-1, keepdim=True)

    def forward(self, pixel_values):
        return self.head(self.encode(pixel_values))

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_backbone:
            self.vision.eval()
            self.projection.eval()
        return self
