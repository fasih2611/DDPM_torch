import torch
import torch.nn as nn
import math

class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings

class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_emb_dim, groups=8):
        super().__init__()
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_channels)
        )
        
        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU()
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU()
        )
        self.res_conv = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x, t):
        h = self.block1(x)
        time_emb = self.time_mlp(t)[:, :, None, None]
        h = h + time_emb
        h = self.block2(h)
        return h + self.res_conv(x)

class UNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, base_channels=32):
        super().__init__()
        time_emb_dim = base_channels * 4
        
        # Time 
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(base_channels),
            nn.Linear(base_channels, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )

        # Initial 
        self.init_conv = nn.Conv2d(in_channels, base_channels, 3, padding=1)

        # Downsampling
        self.down1 = ResBlock(base_channels, base_channels, time_emb_dim) # 32
        self.pool1 = nn.Conv2d(base_channels, base_channels, 4, 2, 1)    # 28 -> 14
        
        self.down2 = ResBlock(base_channels, base_channels * 2, time_emb_dim) # 64
        self.pool2 = nn.Conv2d(base_channels * 2, base_channels * 2, 4, 2, 1) # 14 -> 7
        
        self.down3 = ResBlock(base_channels * 2, base_channels * 4, time_emb_dim) #  128
        
        # Bottleneck
        self.bottleneck = ResBlock(base_channels * 4, base_channels * 4, time_emb_dim)

        # Upsampling
        self.up1 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, 4, 2, 1) # 7 -> 14
        self.up_res1 = ResBlock(base_channels * 4, base_channels * 2, time_emb_dim) # 64+64 
        
        self.up2 = nn.ConvTranspose2d(base_channels * 2, base_channels, 4, 2, 1)   # 14 -> 28
        self.up_res2 = ResBlock(base_channels * 2, base_channels, time_emb_dim)    # 32+32 

        self.final_conv = nn.Conv2d(base_channels, out_channels, 1)

    def forward(self, x, t):
        # x: (B, C, H, W)
        # t: (B,)
        # Time 
        t = self.time_mlp(t)
        # Init
        x = self.init_conv(x)
        # Down
        h1 = self.down1(x, t)  # 28x28
        x = self.pool1(h1)      # 14x14
        h2 = self.down2(x, t)  # 14x14
        x = self.pool2(h2)      # 7x7
        h3 = self.down3(x, t)  # 7x7
        # Bottleneck
        x = self.bottleneck(h3, t)
        # Up
        x = self.up1(x)         # 14x14
        x = torch.cat([x, h2], dim=1)
        x = self.up_res1(x, t)
        x = self.up2(x)         # 28x28
        x = torch.cat([x, h1], dim=1)
        x = self.up_res2(x, t)
        return self.final_conv(x)

if __name__ == "__main__":
    model = UNet()
    x = torch.randn(8, 1, 28, 28)
    t = torch.randint(0, 1000, (8,))
    y = model(x, t)
    print(f"Input: {x.shape}")
    print(f"Output: {y.shape}")
    assert x.shape == y.shape
    print("CORRECT")