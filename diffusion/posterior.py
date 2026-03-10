from diffusion.forward import extract
import torch
from .schedule import make_beta_schedule, NoiseSchedule

def q_posterior_mean_and_var(x0, xi, i, schedule: NoiseSchedule | None = None):
    "Returns the posterior mean and variance of x_{t-1} given x_t and x_0"
    if schedule is None:
        schedule = make_beta_schedule(1000, "linear", 1e-4, 0.02)
    
    alpha_bar_t = extract(schedule.alpha_bar, i, x0.shape)
    alpha_bar_t_minus_1 = extract(schedule.alpha_bar, torch.clamp(i - 1, min=0), x0.shape)
    beta_t = extract(schedule.betas, i, x0.shape)
    alpha_t = extract(schedule.alpha, i, x0.shape)
    mean = (alpha_bar_t_minus_1.sqrt() * beta_t) * x0 / (1 - alpha_bar_t) + \
    ((alpha_t.sqrt() * (1 - alpha_bar_t_minus_1)) / (1 - alpha_bar_t)) * xi

    var = beta_t * (1 - alpha_bar_t_minus_1) / (1 - alpha_bar_t)
    return mean, var

def predict_x0_from_eps(xi, i, eps_hat, schedule: NoiseSchedule | None = None):
    if schedule is None:
        schedule = make_beta_schedule(1000, "linear", 1e-4, 0.02)
    
    alpha_bar_t = extract(schedule.alpha_bar, i, xi.shape)
    beta_t = extract(schedule.betas, i, xi.shape)
    alpha_t = extract(schedule.alpha_bar, i, xi.shape)

    return 1/alpha_t.sqrt() * (xi - beta_t/ (1-alpha_bar_t).sqrt() * eps_hat)
   

def p_mean_from_eps(xi, i, eps_hat, schedule: NoiseSchedule | None = None):
    if schedule is None:
        schedule = make_beta_schedule(1000, "linear", 1e-4, 0.02)
    
    alpha_bar_t = extract(schedule.alpha_bar, i, xi.shape)
    beta_t = extract(schedule.betas, i, xi.shape)
    alpha_t = extract(schedule.alpha, i, xi.shape)

    return 1/alpha_t.sqrt() * (xi - beta_t/ (1-alpha_bar_t).sqrt() * eps_hat)

def p_sample_step(xi, i, eps_hat, schedule: NoiseSchedule | None = None):
    """Returns x_t-1 given x_t and eps_hat"""
    if schedule is None:
        schedule = make_beta_schedule(1000, "linear", 1e-4, 0.02)
    mean = p_mean_from_eps(xi, i, eps_hat, schedule)
    
    # variance
    alpha_bar_t = extract(schedule.alpha_bar, i, xi.shape)
    alpha_bar_t_minus_1 = extract(schedule.alpha_bar, torch.clamp(i - 1, min=0), xi.shape)
    beta_t = extract(schedule.betas, i, xi.shape)
    var = beta_t * (1 - alpha_bar_t_minus_1) / (1 - alpha_bar_t)
    
    # Only add noise if i > 0
    # i is (batch_size,)
    noise = torch.randn_like(xi)
    
    # a mask for cases where i > 0
    nonzero_mask = (i > 0).float()
    # Reshape nonzero_mask to match xi: (B, 1, 1, 1)
    nonzero_mask = nonzero_mask.view(-1, *([1] * (len(xi.shape) - 1)))
    
    return mean + nonzero_mask * var.sqrt() * noise

    