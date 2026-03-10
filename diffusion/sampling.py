import torch
from .posterior import p_sample_step

@torch.no_grad()
def p_sample_loop(model, shape, schedule,sample_every=10, device="cpu"):
    model.eval()
    b = shape[0]
    img = torch.randn(shape, device=device)
    imgs = []
    for i in reversed(range(0, 1000)):
        timesteps = torch.full((b,), i, device=device, dtype=torch.long)
        eps_hat = model(img, timesteps)
        img = p_sample_step(img, timesteps, eps_hat, schedule=schedule)
        if i % sample_every == 0:
            imgs.append(img.cpu())
    model.train()
    return img, imgs
