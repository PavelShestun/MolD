import os
import yaml
import torch
from models.rl.environment import MoleculeEnvironment
from models.rl.agent import RLAgent

def load_config(path):
    if os.path.exists(path):
        with open(path, 'r') as f:
            return yaml.safe_load(f)
    return {}

def train_rl():
    # Загрузка конфигураций
    rl_config_raw = load_config('configs/rl_config.yaml')
    rl_config = rl_config_raw.get('rl', {})

    # Создание директории для чекпоинтов
    os.makedirs('checkpoints', exist_ok=True)

    # Инициализация окружения и агента
    env = MoleculeEnvironment(rl_config)
    agent = RLAgent(env, rl_config)

    print("Начало обучения RL-агента...")
    agent.train(total_timesteps=rl_config.get('total_timesteps', 10000))

    # Сохранение обученного агента
    agent.save("checkpoints/rl_agent_final")
    print("Обучение завершено. Агент сохранен в checkpoints/rl_agent_final")

if __name__ == '__main__':
    train_rl()
