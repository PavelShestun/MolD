import torch
import torch.nn as nn
from torch_geometric.nn import MessagePassing
from e3nn import o3
from e3nn.nn import FullyConnectedNet
from e3nn.o3 import FullyConnectedTensorProduct, Linear as o3Linear

class EGCNLayer(MessagePassing):
    def __init__(self, irreps_node, irreps_edge, hidden_dim):
        super(EGCNLayer, self).__init__(aggr='add')
        self.irreps_node = o3.Irreps(irreps_node)
        self.irreps_edge = o3.Irreps(irreps_edge)

        self.tp = FullyConnectedTensorProduct(
            self.irreps_node,
            self.irreps_edge,
            self.irreps_node,
            internal_weights=False,
            shared_weights=False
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

        # Time embedding
        t_embed = self.time_embedding(t.float().unsqueeze(-1)).unsqueeze(1) # [B, 1, node_dim]
        h = x + t_embed # [B, N, node_dim]

        # Combine ligand and pocket
        combined_h = torch.cat([h, pocket_x], dim=1) # [B, N+Mp, node_dim]
        combined_coords = torch.cat([coords, pocket_coords], dim=1) # [B, N+Mp, 3]

        total_nodes = N + Mp

        # Flatten for PyG
        h_flat = combined_h.reshape(-1, self.node_dim)
        coords_flat = combined_coords.reshape(-1, 3)
        node_features = torch.cat([h_flat, coords_flat], dim=-1) # [B*(N+Mp), node_dim + 3]

        # Build batch index
        batch = torch.arange(B, device=device).repeat_interleave(total_nodes)

        # Build edges (Fully connected within each batch for small molecules/pockets)
        # Using a more efficient way to build edges if possible, but N+Mp is around 150.
        # 150^2 * B is small enough.

        # Simple all-to-all edges within each batch
        adj = torch.ones((total_nodes, total_nodes), device=device)
        edge_index = adj.nonzero().t() # [2, total_nodes^2]

        # Offset for batches
        offsets = torch.arange(B, device=device).repeat_interleave(total_nodes * total_nodes) * total_nodes
        edge_index = edge_index.repeat(1, B) + offsets

        # Filter by cutoff
        src, dst = edge_index
        diff = coords_flat[src] - coords_flat[dst]
        dist = torch.norm(diff, dim=-1, keepdim=True)

        mask = dist.squeeze(-1) < self.cutoff
        edge_index = edge_index[:, mask]
        diff = diff[mask]
        dist = dist[mask]

        edge_attr = torch.cat([dist, diff], dim=-1)

        # Message passing
        for layer in self.layers:
            node_features = layer(node_features, edge_index, edge_attr)

        # Extract ligand features only
        node_features = node_features.reshape(B, total_nodes, -1)
        ligand_out = node_features[:, :N, :] # [B, N, node_dim + 3]

        denoised_x = ligand_out[..., :self.node_dim]
        denoised_coords = ligand_out[..., self.node_dim:]

        return denoised_x, denoised_coords, edge_index, edge_attr
