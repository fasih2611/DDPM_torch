import torch
from dataclasses import dataclass
import math
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@dataclass
class NoiseSchedule:
    betas: torch.Tensor
    alpha: torch.Tensor
    alpha_bar: torch.Tensor
    alpha_bar_sqrt: torch.Tensor
    alpha_bar_inv: torch.Tensor
    SNR: torch.Tensor

def make_beta_schedule(L, type, beta_min, beta_max):
    if type == "linear":
        betas = torch.linspace(beta_min, beta_max, L)
    elif type == "cosine":
        t = torch.linspace(0, math.pi, L)
        betas = (1 - torch.cos(t)) / 2
        betas = betas * (beta_max - beta_min) + beta_min
    else:
        raise ValueError(f"NAh didn't implement this noise schedule.")

    betas = betas.to(device)
    alpha = 1.0 - betas
    alpha_bar = torch.cumprod(alpha, dim=0)

    return NoiseSchedule(
        betas=betas,
        alpha=alpha,
        alpha_bar=alpha_bar,
        alpha_bar_sqrt=torch.sqrt(alpha_bar),
        alpha_bar_inv=1.0 / torch.sqrt(alpha_bar),
        SNR=alpha_bar / (1.0 - alpha_bar),
    )

if __name__ == "__main__":
    schedule = make_beta_schedule(1000, "linear", 1e-4, 0.02)
    SNR = schedule.SNR

    plt.plot(SNR.cpu().numpy())
    plt.yscale("log")
    plt.title("Signal to Noise Ratio")
    plt.xlabel("Diffusion step")
    plt.ylabel("SNR")
    plt.show()