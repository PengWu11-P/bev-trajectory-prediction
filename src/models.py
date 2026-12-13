import torch
import torch.nn as nn
import torchvision


class BEVNet(nn.Module):
    def __init__(self, state_dim=3, future_steps=12):
        super().__init__()
        resnet = torchvision.models.resnet18(weights='IMAGENET1K_V1')
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])

        self.head = nn.Sequential(
            nn.Linear(512 + state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, future_steps * 2),
        )
        self.future_steps = future_steps
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, img, state):
        feat = self.backbone(img)
        feat = feat.flatten(1)
        x = torch.cat([feat, state], dim=1)
        out = self.head(x)
        t = torch.arange(1, self.future_steps + 1, device=img.device) * 0.5
        cv = torch.zeros(img.shape[0], self.future_steps, 2, device=img.device)
        cv[:, :, 1] = state[:, :1] * t
        return cv + out.view(-1, self.future_steps, 2)

if __name__ == '__main__':
    model = BEVNet()
    out = model(torch.randn(2, 3, 500, 500), torch.randn(2, 3))
    print(out.shape)
