import torch
from rdkit import Chem
from models.rl.environment import MoleculeEnvironment
from models.rl.agent import RLAgent
import yaml
import os

def load_config(path):
    if os.path.exists(path):
        with open(path, 'r') as f:
            return yaml.safe_load(f)
    return {}

def optimize():
    rl_config_raw = load_config('configs/rl_config.yaml')
    rl_config = rl_config_raw.get('rl', {})

    env = MoleculeEnvironment(rl_config)
    agent = RLAgent(env, rl_config)

    # Загружаем последнюю версию обученного агента
    checkpoint_path = "checkpoints/rl_agent_final.zip"
    if os.path.exists(checkpoint_path):
        agent.load(checkpoint_path, env=env)
        print(f"Loaded RL agent from {checkpoint_path}")
    else:
        print("Warning: Trained agent not found, using uninitialized agent.")

    # Оптимизация на нескольких примерах
    for i in range(5):
        obs = env.reset()
        done = False
        total_reward = 0
        step = 0
        while not done and step < rl_config.get('max_steps', 20):
            action, _states = agent.model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action.item())
            total_reward += reward
            step += 1

        if env.mol:
            try:
                smiles = Chem.MolToSmiles(env.mol)
                print(f"Molecule {i+1}: SMILES: {smiles}, Total Reward: {total_reward:.4f}")
            except:
                print(f"Molecule {i+1}: Error generating SMILES")

if __name__ == '__main__':
    optimize()
