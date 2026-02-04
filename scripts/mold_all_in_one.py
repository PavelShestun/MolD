import os
import torch
import torch.nn as nn
import numpy as np
import yaml
import gym
from rdkit import Chem
from rdkit.Chem import QED, Descriptors, AllChem
from torch_geometric.nn import MessagePassing
from e3nn import o3
from e3nn.nn import FullyConnectedNet
from e3nn.o3 import FullyConnectedTensorProduct, Linear as o3Linear
from stable_baselines3 import PPO

# --- 1. EGCN Architecture ---
class EGCNLayer(MessagePassing):
    def __init__(self, irreps_node, irreps_edge, hidden_dim):
        super(EGCNLayer, self).__init__(aggr='add')
        self.irreps_node = o3.Irreps(irreps_node)
        self.irreps_edge = o3.Irreps(irreps_edge)

        self.tp = FullyConnectedTensorProduct(
            self.irreps_node, self.irreps_edge, self.irreps_node,
            internal_weights=False, shared_weights=False
        )
        self.fc = FullyConnectedNet([self.irreps_edge.dim, hidden_dim, self.tp.weight_numel], act=torch.nn.ReLU())
        self.linear = o3Linear(self.irreps_node, self.irreps_node)

    def forward(self, h, edge_index, edge_attr):
        return self.propagate(edge_index, h=h, edge_attr=edge_attr)

    def message(self, h_j, edge_attr):
        weights = self.fc(edge_attr)
        return self.tp(h_j, edge_attr, weights)

    def update(self, aggr_out, h):
        return h + self.linear(aggr_out)

class EGCN(nn.Module):
    def __init__(self, config):
        super(EGCN, self).__init__()
        self.hidden_dim = config.get('hidden_dim', 128)
        self.num_layers = config.get('num_layers', 5)
        self.node_dim = config.get('node_dim', 16)
        self.cutoff = config.get('cutoff', 10.0)

        self.irreps_node = o3.Irreps(f"{self.node_dim}x0e + 1x1o")
        self.irreps_edge = o3.Irreps("1x0e + 1x1o")

        self.layers = nn.ModuleList([
            EGCNLayer(self.irreps_node, self.irreps_edge, self.hidden_dim)
            for _ in range(self.num_layers)
        ])

        self.time_embedding = nn.Sequential(
            nn.Linear(1, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.node_dim)
        )

    def forward(self, x, coords, pocket_x, pocket_coords, t):
        B, N, _ = x.size()
        _, Mp, _ = pocket_x.size()
        device = x.device

        t_embed = self.time_embedding(t.float().unsqueeze(-1)).unsqueeze(1)
        h = x + t_embed

        combined_h = torch.cat([h, pocket_x], dim=1)
        combined_coords = torch.cat([coords, pocket_coords], dim=1)
        total_nodes = N + Mp

        h_flat = combined_h.reshape(-1, self.node_dim)
        coords_flat = combined_coords.reshape(-1, 3)
        node_features = torch.cat([h_flat, coords_flat], dim=-1)

        adj = torch.ones((total_nodes, total_nodes), device=device)
        edge_index = adj.nonzero().t()
        offsets = torch.arange(B, device=device).repeat_interleave(total_nodes * total_nodes) * total_nodes
        edge_index = edge_index.repeat(1, B) + offsets

        src, dst = edge_index
        diff = coords_flat[src] - coords_flat[dst]
        dist = torch.norm(diff, dim=-1, keepdim=True)
        mask = dist.squeeze(-1) < self.cutoff
        edge_index, diff, dist = edge_index[:, mask], diff[mask], dist[mask]
        edge_attr = torch.cat([dist, diff], dim=-1)

        for layer in self.layers:
            node_features = layer(node_features, edge_index, edge_attr)

        ligand_out = node_features.reshape(B, total_nodes, -1)[:, :N, :]
        return ligand_out[..., :self.node_dim], ligand_out[..., self.node_dim:], edge_index, edge_attr

# --- 2. Bond Predictor ---
class BondPredictor(nn.Module):
    def __init__(self, config):
        super(BondPredictor, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(config.get('node_dim', 16) * 2 + 1, config.get('hidden_dim', 128)),
            nn.ReLU(),
            nn.Linear(config.get('hidden_dim', 128), 5)
        )

    def forward(self, x, coords):
        B, N, D = x.size()
        dist = torch.norm(coords.unsqueeze(2) - coords.unsqueeze(1), dim=-1, keepdim=True)
        x_i = x.unsqueeze(2).expand(-1, -1, N, -1)
        x_j = x.unsqueeze(1).expand(-1, N, -1, -1)
        return self.mlp(torch.cat([x_i, x_j, dist], dim=-1))

# --- 3. Diffusion Model ---
class UEDM(nn.Module):
    def __init__(self, config):
        super(UEDM, self).__init__()
        self.num_timesteps = config.get('num_timesteps', 100)
        self.node_dim = config.get('node_dim', 16)
        self.max_nodes = config.get('max_nodes', 10)

        betas = torch.linspace(0.0001, 0.02, self.num_timesteps)
        self.register_buffer('alphas', 1.0 - betas)
        self.register_buffer('alpha_bars', torch.cumprod(self.alphas, dim=0))

        self.egcn = EGCN(config)
        self.bond_predictor = BondPredictor(config)

    def forward(self, x, coords, pocket_x, pocket_coords, t):
        return self.egcn(x, coords, pocket_x, pocket_coords, t)

    def add_noise(self, x, coords, t):
        B = x.size(0)
        sqrt_ab = torch.sqrt(self.alpha_bars[t]).view(B, 1, 1)
        sqrt_1m_ab = torch.sqrt(1 - self.alpha_bars[t]).view(B, 1, 1)
        noise_x, noise_c = torch.randn_like(x), torch.randn_like(coords)
        return sqrt_ab * x + sqrt_1m_ab * noise_x, sqrt_ab * coords + sqrt_1m_ab * noise_c, torch.cat([noise_x, noise_c], dim=-1)

    def sample(self, px, pc, n, device='cpu'):
        x, c = torch.randn(n, self.max_nodes, self.node_dim, device=device), torch.randn(n, self.max_nodes, 3, device=device)
        for t_idx in reversed(range(self.num_timesteps)):
            t = torch.full((n,), t_idx, dtype=torch.long, device=device)
            px0, pc0, _, _ = self.forward(x, c, px, pc, t)
            x, c = px0, pc0 # Simplified for demo
        return x, c, self.bond_predictor(x, c)

# --- 4. Reward & Environment ---
class RewardFunction:
    def calculate_reward(self, mol, pocket_coords):
        if not mol or mol.GetNumAtoms() == 0: return 0.0
        try:
            qed = QED.qed(mol)
            return qed
        except: return 0.0

class MoleculeEnvironment(gym.Env):
    def __init__(self, config):
        self.max_nodes = config.get('max_nodes', 10)
        self.reward_fn = RewardFunction()
        self.observation_space = gym.spaces.Dict({
            'atom_types': gym.spaces.Box(low=0, high=100, shape=(self.max_nodes,), dtype=np.int32),
            'coords': gym.spaces.Box(low=-10, high=10, shape=(self.max_nodes, 3), dtype=np.float32)
        })
        self.action_space = gym.spaces.Discrete(3)
        self.mol = Chem.RWMol()

    def reset(self, **kwargs):
        self.mol = Chem.RWMol()
        return self._get_obs()

    def step(self, action):
        if action == 1: self.mol.AddAtom(Chem.Atom('C'))
        return self._get_obs(), self.reward_fn.calculate_reward(self.mol, None), False, {}

    def _get_obs(self):
        return {'atom_types': np.zeros(self.max_nodes, dtype=np.int32), 'coords': np.zeros((self.max_nodes, 3), dtype=np.float32)}

# --- 5. Main Demo ---
if __name__ == "__main__":
    cfg = {'hidden_dim': 64, 'num_layers': 3, 'node_dim': 16, 'max_nodes': 10, 'num_timesteps': 10}
    model = UEDM(cfg)
    env = MoleculeEnvironment(cfg)
    print("MolD Unified Script Initialized Successfully!")
    obs = env.reset()
    print("Environment Reset. Observation shapes:", {k: v.shape for k, v in obs.items()})
