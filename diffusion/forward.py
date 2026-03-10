import torch
from .schedule import make_beta_schedule, NoiseSchedule

def extract(a, t, x_shape):
    batch_size = t.shape[0]
    out = a.gather(-1, t.to(a.device))
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1))).to(a.device)

def q_sample(x_0, i, eps, schedule: NoiseSchedule | None = None):
    if schedule is None:
        schedule = make_beta_schedule(1000, "linear", 1e-4, 0.02)
    device = schedule.betas.device
    x_0 = x_0.to(device)
    eps = eps.to(device)
    
    alpha_bar_sqrt = extract(schedule.alpha_bar_sqrt, i, x_0.shape)
    alpha_bar = extract(schedule.alpha_bar, i, x_0.shape)
    
    return (alpha_bar_sqrt * x_0) + torch.sqrt(1 - alpha_bar) * eps

def sample_timesteps(batch_size, device="cpu"):
    return torch.randint(0, 1000, (batch_size,), device=device)
