import torch
import torchvision
from torchvision.datasets import MNIST
from diffusion.forward import q_sample
import matplotlib.pyplot as plt

def visualize_forward_process():
    transform = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.5,), (0.5,)),
    ])
    dataset = MNIST(root="data", train=True, download=True, transform=transform)
    
    img, _ = dataset[0] 
    img = img.view(1, -1) 
    
    num_steps = 10
    timesteps = torch.linspace(0, 999, num_steps).long() 
    
    plt.figure(figsize=(15, 3))
    plt.suptitle("Forward Diffusion Process")
    
    for i, t in enumerate(timesteps):
        t_batch = torch.full((1,), t.item(), dtype=torch.long) 
        noise = torch.randn_like(img)
        
        x_t = q_sample(img, t_batch, noise)
        
        plt.subplot(1, num_steps, i + 1)
        plt.imshow(x_t[0].view(28, 28).cpu().numpy(), cmap="gray")
        plt.title(f"t={t.item()}")
        plt.axis("off")
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    visualize_forward_process()
