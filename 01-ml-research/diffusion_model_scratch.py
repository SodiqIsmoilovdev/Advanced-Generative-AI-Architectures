import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleUNet(nn.Module):
    """A simplified UNet for DDPM image generation."""
    def __init__(self, in_channels=1, out_channels=1, n_feat=64):
        super(SimpleUNet, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.n_feat = n_feat

        self.init_conv = nn.Sequential(nn.Conv2d(in_channels, n_feat, 3, 1, 1), nn.BatchNorm2d(n_feat), nn.ReLU())
        self.down1 = nn.Sequential(nn.Conv2d(n_feat, n_feat*2, 4, 2, 1), nn.ReLU())
        self.up1 = nn.Sequential(nn.ConvTranspose2d(n_feat*2, n_feat, 4, 2, 1), nn.ReLU())
        self.out_conv = nn.Conv2d(n_feat, out_channels, 3, 1, 1)

    def forward(self, x, t):
        # Time embedding would usually be added here
        x1 = self.init_conv(x)
        x2 = self.down1(x1)
        x3 = self.up1(x2)
        return self.out_conv(x3 + x1)

class DiffusionModel:
    def __init__(self, timesteps=1000):
        self.timesteps = timesteps
        self.beta = torch.linspace(1e-4, 0.02, timesteps)
        self.alpha = 1 - self.beta
        self.alpha_cumprod = torch.cumprod(self.alpha, dim=0)

    def add_noise(self, x_0, t):
        """Forward process: add noise to image."""
        noise = torch.randn_like(x_0)
        sqrt_alpha_cumprod = torch.sqrt(self.alpha_cumprod[t])[:, None, None, None]
        sqrt_one_minus_alpha_cumprod = torch.sqrt(1 - self.alpha_cumprod[t])[:, None, None, None]
        return sqrt_alpha_cumprod * x_0 + sqrt_one_minus_alpha_cumprod * noise, noise

if __name__ == "__main__":
    model = SimpleUNet()
    diffusion = DiffusionModel()
    sample_img = torch.randn(2, 1, 28, 28)
    t = torch.randint(0, 1000, (2,))
    noisy_img, noise = diffusion.add_noise(sample_img, t)
    print(f"Diffusion Noisy Image Shape: {noisy_img.shape}")
    print("Diffusion Model Research implementation ready.")
