import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader
from diffusion.sampling import p_sample_loop
from diffusion.schedule import make_beta_schedule
from diffusion.posterior import q_posterior_mean_and_var, p_mean_from_eps, predict_x0_from_eps
from models.unet import UNet
import numpy as np
import scipy.linalg
import math
import os
from tqdm import tqdm

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.bn3 = nn.BatchNorm1d(128)
        self.fc2 = nn.Linear(128, 10)
        
    def forward(self, x, return_features=False):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = x.view(-1, 32 * 7 * 7)
        features = F.relu(self.bn3(self.fc1(x)))
        out = self.fc2(features)
        if return_features:
            return out, features
        return out

def get_trained_classifier(train_loader, device=DEVICE, epochs=5):
    os.makedirs("outputs", exist_ok=True)
    model_path = "outputs/mnist_classifier.pth"
    classifier = Classifier().to(device)
    if os.path.exists(model_path):
        classifier.load_state_dict(torch.load(model_path, map_location=device))
        classifier.eval()
        return classifier
    
    optimizer = torch.optim.Adam(classifier.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    classifier.train()
    for _ in range(epochs):
        for x, y in tqdm(train_loader, desc="Classifier Training"):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = classifier(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
    
    torch.save(classifier.state_dict(), model_path)
    classifier.eval()
    return classifier

@torch.no_grad()
def denoising_process_viz(model, schedule, device=DEVICE):
    os.makedirs("outputs/eval", exist_ok=True)
    model.eval()
    
    samples, _ = p_sample_loop(model, (64, 1, 28, 28), schedule, sample_every=1000, device=device)
    samples_01 = (samples + 1) / 2
    grid = torchvision.utils.make_grid(samples_01, nrow=8)
    torchvision.utils.save_image(grid, "outputs/eval/sample_grid_64.png")
    torch.manual_seed(42) # fixeed seed
    # Record at roughly L, 3L/4, L/2, L/4, 1
    # sample_every=10 -> we get 100 snapshots for L=1000
    _, snapshot_imgs = p_sample_loop(model, (8, 1, 28, 28), schedule, sample_every=10, device=device)
    
    # reversed indices because snapshot_imgs collects from i=999 down to i=0
    target_idx = [0, len(snapshot_imgs)//4, len(snapshot_imgs)//2, 3*len(snapshot_imgs)//4, -1]
    
    traj_list = [snapshot_imgs[i] for i in target_idx]
    traj_tensor = torch.stack(traj_list, dim=1).view(-1, 1, 28, 28) # shape: (8*5, 1, 28, 28)
    traj_01 = (traj_tensor + 1) / 2
    grid_traj = torchvision.utils.make_grid(traj_01, nrow=5)
    torchvision.utils.save_image(grid_traj, "outputs/eval/denoising_trajectory.png")

def compute_fid(mu1, sigma1, mu2, sigma2):
    mu1, mu2 = np.atleast_1d(mu1), np.atleast_1d(mu2)
    sigma1, sigma2 = np.atleast_2d(sigma1), np.atleast_2d(sigma2)
    diff = mu1 - mu2
    covmean, _ = scipy.linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * 1e-6
        covmean = scipy.linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
    return float(diff.dot(diff) + np.trace(sigma1 + sigma2 - 2 * covmean))

def polynomial_mmd(X, Y, degree=3, coef0=1):
    gamma = 1.0 / X.shape[1]
    K_XX = (gamma * (X @ X.T) + coef0) ** degree
    K_YY = (gamma * (Y @ Y.T) + coef0) ** degree
    K_XY = (gamma * (X @ Y.T) + coef0) ** degree
    n, m = X.shape[0], Y.shape[0]
    return float((K_XX.sum() - np.trace(K_XX)) / (n * (n - 1)) + 
                 (K_YY.sum() - np.trace(K_YY)) / (m * (m - 1)) - 
                 2 * K_XY.mean())

@torch.no_grad()
def evalute_model(model, classifier, schedule, test_loader, num_samples=1000, device=DEVICE):
    model.eval()
    classifier.eval()
    
    batch_size = test_loader.batch_size
    num_batches = (num_samples + batch_size - 1) // batch_size
    
    gen_features, gen_preds, gen_samples = [], [], []
    for _ in tqdm(range(num_batches), desc="Sampling Generator"):
        samples, _ = p_sample_loop(model, (batch_size, 1, 28, 28), schedule, sample_every=1000, device=device)
        gen_samples.append(samples.cpu())
        
        logits, feats = classifier(samples.to(device), return_features=True)
        gen_preds.append(torch.softmax(logits, dim=1).cpu().numpy())
        gen_features.append(feats.cpu().numpy())
        
    gen_features = np.concatenate(gen_features, axis=0)[:num_samples]
    gen_preds = np.concatenate(gen_preds, axis=0)[:num_samples]
    gen_samples = torch.cat(gen_samples, dim=0)[:num_samples]
    
    real_features = []
    for x, _ in tqdm(test_loader, desc="Real Features"):
        _, feats = classifier(x.to(device), return_features=True)
        real_features.append(feats.cpu().numpy())
    real_features = np.concatenate(real_features, axis=0)
    
    fid = compute_fid(np.mean(gen_features, axis=0), np.cov(gen_features, rowvar=False),
                      np.mean(real_features, axis=0), np.cov(real_features, rowvar=False))
    
    # KID 
    n_mmd = min(2000, num_samples, len(real_features))
    kid = polynomial_mmd(gen_features[:n_mmd], real_features[:n_mmd])
    
    class_counts = np.bincount(np.argmax(gen_preds, axis=1), minlength=10)
    class_probs = class_counts / class_counts.sum()
    entropy = -np.sum(class_probs * np.log(class_probs + 1e-10))
    
    metrics = {
        "Dataset-FID": fid,
        "Dataset-KID": kid,
        "Avg Confidence": np.mean(np.max(gen_preds, axis=1)),
        "Entropy": entropy
    }
    return metrics, gen_samples

@torch.no_grad()
def check_overfitting(gen_samples, test_loader, device=DEVICE, num_checks=16):
    gen_sub = gen_samples[:num_checks].to(device)
    gen_flat = gen_sub.view(num_checks, -1)
    
    min_dists = torch.full((num_checks,), float('inf'), device=device)
    nearest_imgs = torch.zeros_like(gen_sub)
    
    for x, _ in tqdm(test_loader, desc="NN Search on Test Set"):
        x = x.to(device)
        x_flat = x.view(x.shape[0], -1)
        dists = torch.cdist(gen_flat, x_flat, p=2)
        batch_min_dist, batch_min_idx = dists.min(dim=1)
        
        mask = batch_min_dist < min_dists
        min_dists[mask] = batch_min_dist[mask]
        nearest_imgs[mask] = x[batch_min_idx[mask]]
        
    pairs = torch.stack([(gen_sub.cpu()+1)/2, (nearest_imgs.cpu()+1)/2], dim=1).view(-1, 1, 28, 28)
    torchvision.utils.save_image(torchvision.utils.make_grid(pairs, nrow=2), "outputs/eval/nearest_neighbors.png")

@torch.no_grad()
def compute_nll(model, test_loader, schedule, device=DEVICE, num_batches=2):
    model.eval()
    total_bpd = 0.0
    count = 0
    L = len(schedule.betas)
    
    for b_idx, (x_0, _) in enumerate(tqdm(test_loader, desc="ELBO batches")):
        if b_idx >= num_batches: break
        x_0 = x_0.to(device)
        B, C, H, W = x_0.shape
        D = C * H * W
        bpd_batch = torch.zeros(B, device=device)
        
        var_L = 1.0 - schedule.alpha_bar[-1]
        mean_L = schedule.alpha_bar_sqrt[-1] * x_0
        # How FAR is the guassian piror from our q noise
        kl_prior = 0.5 * (var_L + mean_L**2 - 1 - math.log(var_L)).sum(dim=(1,2,3))
        bpd_batch += kl_prior
        
        for i in range(1, L):
            t = torch.full((B,), i, device=device, dtype=torch.long)
            eps = torch.randn_like(x_0)
            x_i = schedule.alpha_bar_sqrt[i] * x_0 + torch.sqrt(1 - schedule.alpha_bar[i]) * eps
            eps_hat = model(x_i, t)
            
            true_mean, true_var = q_posterior_mean_and_var(x_0, x_i, t, schedule)
            model_mean = p_mean_from_eps(x_i, t, eps_hat, schedule)
            # KL between how much our mean is off from the true mean
            kl = 0.5 * ((true_mean - model_mean)**2 / true_var).sum(dim=(1,2,3))
            bpd_batch += kl
            
        t0 = torch.zeros(B, device=device, dtype=torch.long)
        eps_0 = torch.randn_like(x_0)
        x_1 = schedule.alpha_bar_sqrt[1] * x_0 + torch.sqrt(1 - schedule.alpha_bar[1]) * eps_0
        eps_hat_1 = model(x_1, t0)
        x_0_hat = predict_x0_from_eps(x_1, t0, eps_hat_1, schedule)
        # Reconstruction loss the 3rd term in elbo
        # continous version of guassian nll
        recon = 0.5 * ((x_0 - x_0_hat)**2 / schedule.betas[1]).sum(dim=(1,2,3))
        bpd_batch += recon
        
        total_bpd += (bpd_batch / (math.log(2) * D)).sum().item()
        count += B
        
    return total_bpd / count

if __name__ == "__main__":
        transform = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.5,), (0.5,))
    ])
    
    train_dl = DataLoader(torchvision.datasets.MNIST(root="data", train=True, download=True, transform=transform), batch_size=256, shuffle=True)
    test_dl = DataLoader(torchvision.datasets.MNIST(root="data", train=False, download=True, transform=transform), batch_size=256, shuffle=False)
    
    model = UNet().to(DEVICE)
    model_path = "outputs/model.pth"
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    else:
        raise FileNotFoundError("Model path wrong or something check pls.")
    
    schedule = make_beta_schedule(1000, "linear", 1e-4, 0.02)
    os.makedirs("outputs/eval", exist_ok=True)
    denoising_process_viz(model, schedule, DEVICE)
    
    classifier = get_trained_classifier(train_dl, DEVICE)
    
    metrics, gen_samples = evalute_model(model, classifier, schedule, test_dl, num_samples=1000, device=DEVICE)
    for k,v in metrics.items(): 
        print(f"{k}: {v:.4f}")
    check_overfitting(gen_samples, test_dl, DEVICE)
    
    bpd = compute_nll(model, test_dl, schedule, DEVICE, num_batches=1)
    print(f"Bits per dimension: {bpd:.4f}")

