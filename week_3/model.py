import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights


class petResNet50(nn.Module):
    def __init__(self, num_classes=37, freeze_backbone=True):
        super(petResNet50, self).__init__()
        weights=ResNet50_Weights.IMAGENET1K_V2
        self.backbone =resnet50(weights=weights)

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad=False
        in_features=self.backbone.fc.in_features
        self.backbone.fc=nn.Sequential(
            nn.Linear(in_features,num_classes)
        )

    def unfreeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad=True
    
    def forward(self,x):
        return self.backbone(x)

    def count_required_grad_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad )


