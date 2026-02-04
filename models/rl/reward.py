import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import QED, Descriptors

class RewardFunction:
    def __init__(self, config):
        self.config = config

    def calculate_reward(self, mol, pocket_coords):
        """
        Расчет награды за молекулу.
        pocket_coords: Tensor [Mp, 3]
        """
        if mol is None or mol.GetNumAtoms() == 0:
            return 0.0

        try:
            # QED - оценка лекарственной схожести
            qed_score = QED.qed(mol)

            # LogP - коэффициент распределения (липофильность)
            logp = Descriptors.MolLogP(mol)
            # Оптимальный LogP обычно в районе 2.5
            logp_score = np.exp(-0.5 * ((logp - 2.5) / 2.0)**2)

            # Награда за близость к карману белка
            pocket_reward = 0.0
            if pocket_coords is not None:
                if isinstance(pocket_coords, torch.Tensor):
                    pocket_coords_np = pocket_coords.detach().cpu().numpy()
                else:
                    pocket_coords_np = pocket_coords

                if mol.GetNumConformers() > 0:
                    conf = mol.GetConformer()
                    mol_coords = np.array([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())])

                    # Минимальное расстояние между лигандами и карманом
                    # В SOTA моделях здесь используется Vina Score или глубокий скоринг
                    dists = np.linalg.norm(mol_coords[:, np.newaxis, :] - pocket_coords_np[np.newaxis, :, :], axis=-1)
                    min_dist = np.min(dists)
                    pocket_reward = np.exp(-0.2 * max(0, min_dist - 2.0)) # Экспоненциальное затухание после 2.0A

            return qed_score + 0.2 * logp_score + 0.3 * pocket_reward
        except Exception as e:
            return 0.0
