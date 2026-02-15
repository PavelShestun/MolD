from stable_baselines3 import PPO

class RLAgent:
    def __init__(self, env, config):
        self.config = config
        # Используем MultiInputPolicy для обработки Dict observation space
        self.model = PPO(
            "MultiInputPolicy",
            env,
            verbose=1,
            learning_rate=config.get('lr', 3e-4),
            gamma=config.get('gamma', 0.99),
            tensorboard_log="./runs/rl_training"
        )

    def train(self, total_timesteps=10000):
        self.model.learn(total_timesteps=total_timesteps)

    def save(self, path):
        self.model.save(path)

    def load(self, path, env=None):
        self.model = PPO.load(path, env=env)
