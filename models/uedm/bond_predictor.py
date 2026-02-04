import torch
import torch.nn as nn

class BondPredictor(nn.Module):
    def __init__(self, config):
        super(BondPredictor, self).__init__()
        self.hidden_dim = config.get('hidden_dim', 128)
        self.node_dim = config.get('node_dim', 16)

        self.mlp = nn.Sequential(
            nn.Linear(self.node_dim * 2 + 1, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 5) # 0: no bond, 1: single, 2: double, 3: triple, 4: aromatic
        )

    def forward(self, x, coords):
        # x: [batch_size, num_nodes, node_dim]
        # coords: [batch_size, num_nodes, 3]
        batch_size, num_nodes, _ = x.size()

        # Compute pairwise distances
        dist = torch.norm(coords.unsqueeze(2) - coords.unsqueeze(1), dim=-1, keepdim=True) # [B, N, N, 1]

        # Concatenate features for each pair of nodes
        x_i = x.unsqueeze(2).expand(-1, -1, num_nodes, -1) # [B, N, N, D]
        x_j = x.unsqueeze(1).expand(-1, num_nodes, -1, -1) # [B, N, N, D]

        pair_features = torch.cat([x_i, x_j, dist], dim=-1) # [B, N, N, 2*D + 1]

        logits = self.mlp(pair_features) # [B, N, N, 5]
        return logits
