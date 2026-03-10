import torch
import torchvision
from torchvision.datasets import MNIST
from diffusion.forward import q_sample, sample_timesteps
from diffusion.schedule import make_beta_schedule
from diffusion.sampling import p_sample_loop
from torch.nn import functional as F
from models.unet import UNet
import matplotlib.pyplot as plt
from tqdm import tqdm
import os

BATCH_SIZE = 256
EPOCHS = 50
SAMPLE_EVERY = 5 # Epochs
LOG_EVERY = 50 # Iterations
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs("outputs/samples", exist_ok=True)
os.makedirs("outputs/plots", exist_ok=True)

transform = torchvision.transforms.Compose([
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize((0.5,), (0.5,)), 
])

train_dataset = MNIST(root="data", train=True, download=True, transform=transform)
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

model = UNet().to(DEVICE)
schedule = make_beta_schedule(1000, "linear", 1e-4, 0.02)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

stats = {
    "train_loss": [],
    "grad_norm": [],
    "param_norm": [],
}


for epoch in range(EPOCHS):
    model.train()
    pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
    epoch_losses = []
    
    for i, (x_0, _) in enumerate(pbar):
        x_0 = x_0.to(DEVICE)
        batch_size = x_0.shape[0]
        
        timesteps = sample_timesteps(batch_size, device=DEVICE)
        eps = torch.randn_like(x_0)
        x_t = q_sample(x_0, timesteps, eps, schedule=schedule)
        
        eps_hat = model(x_t, timesteps)
        loss = F.mse_loss(eps_hat, eps)
        optimizer.zero_grad()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0).item()
        param_norm = torch.norm(torch.stack([torch.norm(p.data, 2) for p in model.parameters()]), 2).item()
        optimizer.step()
        
        stats["train_loss"].append(loss.item())
        stats["grad_norm"].append(grad_norm)
        stats["param_norm"].append(param_norm)
        epoch_losses.append(loss.item())
        
        if i % LOG_EVERY == 0:
            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "grad": f"{grad_norm:.2f}",
                "param": f"{param_norm:.2f}"
            })


    if epoch % SAMPLE_EVERY == 0 or epoch == EPOCHS - 1:
        print(f"\nGenerating samples for epoch {epoch}:")
        samples, sample_steps = p_sample_loop(model, (64, 1, 28, 28), schedule, sample_every=10, device=DEVICE)
        # Denormalize
        samples = (samples + 1) / 2
        grid = torchvision.utils.make_grid(samples, nrow=4)
        torchvision.utils.save_image(grid, f"outputs/samples/epoch_{epoch}.png")

        sample_steps = torch.stack(sample_steps, dim=0)
        grid = torchvision.utils.make_grid(sample_steps[:, 0, :, :, :], nrow=10)
        torchvision.utils.save_image(grid, f"outputs/samples/epoch_{epoch}_evolution.png")
            
        # loss
        plt.figure(figsize=(10, 5))
        plt.subplot(1, 2, 1)
        plt.plot(stats["train_loss"], label="Train Loss")
        plt.yscale("log")
        plt.title("Training Loss")
        plt.legend()
        # norm
        plt.subplot(1, 2, 2)
        plt.plot(stats["grad_norm"], label="Grad Norm")
        plt.title("Gradient Norm")
        plt.legend()
        
        plt.tight_layout()
        plt.savefig("outputs/plots/curves.png")
        plt.close()

torch.save(model.state_dict(), "outputs/model.pth")