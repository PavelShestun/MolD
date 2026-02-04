import torch
import torch.nn as nn
import numpy as np
from .egcn import EGCN
from .bond_predictor import BondPredictor

class UEDM(nn.Module):
    def __init__(self, config):
        super(UEDM, self).__init__()
        self.config = config
        self.num_timesteps = config.get('num_timesteps', 1000)
        self.beta_start = config.get('beta_start', 0.0001)
        self.beta_end = config.get('beta_end', 0.02)
        self.max_nodes = config.get('max_nodes', 50)
        self.node_dim = config.get('node_dim', 16)
        
        # Линейное расписание шума (можно улучшить до cosine)
        betas = torch.linspace(self.beta_start, self.beta_end, self.num_timesteps)
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)

        self.register_buffer('betas', betas)
        self.register_buffer('alphas', alphas)
        self.register_buffer('alpha_bars', alpha_bars)
        
        # Компоненты модели
        self.egcn = EGCN(config)
        self.bond_predictor = BondPredictor(config)
        
    def forward(self, x, coords, pocket_x, pocket_coords, t):
        # EGCN теперь напрямую обрабатывает карман для лучшей обусловленности
        denoised_x, denoised_coords, edge_index, edge_attr = self.egcn(x, coords, pocket_x, pocket_coords, t)

        # Предсказание связей на основе очищенных признаков и координат
        bond_probs = self.bond_predictor(denoised_x, denoised_coords)

        return denoised_x, denoised_coords, bond_probs, edge_index, edge_attr
    
    def add_noise(self, x, coords, t):
        # t: [batch_size]
        batch_size = x.size(0)
        
        noise_x = torch.randn_like(x)
        noise_coords = torch.randn_like(coords)
        
        sqrt_alpha_bar = torch.sqrt(self.alpha_bars[t]).view(batch_size, 1, 1)
        sqrt_one_minus_alpha_bar = torch.sqrt(1 - self.alpha_bars[t]).view(batch_size, 1, 1)

        noisy_x = sqrt_alpha_bar * x + sqrt_one_minus_alpha_bar * noise_x
        noisy_coords = sqrt_alpha_bar * coords + sqrt_one_minus_alpha_bar * noise_coords

        # Объединенный шум для совместимости
        combined_noise = torch.cat([noise_x, noise_coords], dim=-1)

        return noisy_x, noisy_coords, combined_noise

    def sample(self, pocket_x, pocket_coords, num_samples, device='cuda', use_ddim=False, ddim_steps=50):
        self.eval()
        with torch.no_grad():
            x = torch.randn(num_samples, self.max_nodes, self.node_dim, device=device)
            coords = torch.randn(num_samples, self.max_nodes, 3, device=device)

            if use_ddim:
                # DDIM sampling
                times = torch.linspace(self.num_timesteps - 1, 0, ddim_steps, dtype=torch.long, device=device)
                for i in range(len(times)):
                    t = torch.full((num_samples,), times[i], dtype=torch.long, device=device)
                    # Модель предсказывает исходные x и coords (или шум, но здесь x0)
                    pred_x0, pred_coords0, _, _, _ = self.forward(x, coords, pocket_x, pocket_coords, t)

                    alpha_bar = self.alpha_bars[times[i]]
                    alpha_bar_prev = self.alpha_bars[times[i+1]] if i < len(times) - 1 else torch.tensor(1.0, device=device)

                    # Направление к предсказанному x0
                    x = torch.sqrt(alpha_bar_prev) * pred_x0 + torch.sqrt(1 - alpha_bar_prev) * (x - torch.sqrt(alpha_bar) * pred_x0) / torch.sqrt(1 - alpha_bar)
                    coords = torch.sqrt(alpha_bar_prev) * pred_coords0 + torch.sqrt(1 - alpha_bar_prev) * (coords - torch.sqrt(alpha_bar) * pred_coords0) / torch.sqrt(1 - alpha_bar)
            else:
                # DDPM sampling
                for t_idx in reversed(range(self.num_timesteps)):
                    t = torch.full((num_samples,), t_idx, dtype=torch.long, device=device)
                    pred_x0, pred_coords0, _, _, _ = self.forward(x, coords, pocket_x, pocket_coords, t)

                    # Стандартный шаг DDPM
                    beta = self.betas[t_idx]
                    alpha = self.alphas[t_idx]
                    alpha_bar = self.alpha_bars[t_idx]

                    mean_x = (1 / torch.sqrt(alpha)) * (x - (beta / torch.sqrt(1 - alpha_bar)) * (x - torch.sqrt(alpha_bar) * pred_x0) / torch.sqrt(1 - alpha_bar))
                    mean_coords = (1 / torch.sqrt(alpha)) * (coords - (beta / torch.sqrt(1 - alpha_bar)) * (coords - torch.sqrt(alpha_bar) * pred_coords0) / torch.sqrt(1 - alpha_bar))

                    if t_idx > 0:
                        noise_x = torch.randn_like(x)
                        noise_coords = torch.randn_like(coords)
                        x = mean_x + torch.sqrt(beta) * noise_x
                        coords = mean_coords + torch.sqrt(beta) * noise_coords
                    else:
                        x = mean_x
                        coords = mean_coords

            final_bonds = self.bond_predictor(x, coords)
            return x, coords, final_bonds
