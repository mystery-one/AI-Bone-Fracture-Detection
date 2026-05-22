import torch
import torch.nn as nn
import torchvision.models as models

class UNetResNet50(nn.Module):
    def __init__(self):
        super().__init__()

        base = models.resnet50(pretrained=True)

        self.encoder = nn.Sequential(*list(base.children())[:-2])

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(2048, 512, 2, stride=2),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(512, 256, 2, stride=2),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 64, 2, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, kernel_size=1)
        )

        self.classifier = nn.Linear(2048, 2)
        self.depth_head = nn.Linear(2048, 1)

    def forward(self, x):
        feat = self.encoder(x)

        seg = self.decoder(feat)

        pooled = torch.mean(feat, dim=[2, 3])

        cls = self.classifier(pooled)
        depth = self.depth_head(pooled)

        return seg, cls, depth.squeeze(1)
