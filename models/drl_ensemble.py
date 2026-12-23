import os
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import pandas as pd
import torch

from stable_baselines3 import PPO, A2C, DDPG
from stable_baselines3.common.noise import NormalActionNoise

import config

class TradingEnvironment(gym.Env):
    """
    Custom Trading Environment that follows the gymnasium interface.
    
    State:
        - Predicted signals from prediction head
        - Portfolio state (holdings, cash, portfolio_value)
        - Regime label
        - Technical features
    
    Action:
        - Continuous array of size num_stocks, values in [-1, 1]
          (-1 = full sell, 0 = hold, 1 = full buy)
          
    Reward:
        - Risk-adjusted return (log return - 0.5 * variance penalty)
    """
    metadata = {'render_modes': ['human']}

    def __init__(self, price_data: np.ndarray, feature_data: np.ndarray, num_stocks: int):
        """
        Args:
            price_data: numpy array of shape (T, num_stocks) with stock prices.
            feature_data: numpy array of shape (T, num_features) with state features
                          (predicted signals, regime label, technical features).
            num_stocks: number of stocks in the portfolio.
        """
        super().__init__()
        self.price_data = price_data
        self.feature_data = feature_data
        self.num_stocks = num_stocks
        
        self.initial_capital = config.DRL_INITIAL_CAPITAL
        self.transaction_cost = config.DRL_TRANSACTION_COST
        
        # Action space: [-1, 1] for each stock
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self.num_stocks,), dtype=np.float32)
        
        # Observation space: holdings (num_stocks) + cash (1) + portfolio_val (1) + features
        obs_dim = self.num_stocks + 2 + self.feature_data.shape[1]
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)
        
        self.current_step = 0
        self.max_steps = len(self.price_data) - 1
        
        self.cash = self.initial_capital
        self.holdings = np.zeros(self.num_stocks, dtype=np.float32)
        self.portfolio_value = self.initial_capital
        
        self.portfolio_values = []
        self.returns = []

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.cash = self.initial_capital
        self.holdings = np.zeros(self.num_stocks, dtype=np.float32)
        self.portfolio_value = self.initial_capital
        self.portfolio_values = [self.initial_capital]
        self.returns = []
        
        return self._get_observation(), {}

    def _get_observation(self):
        features = self.feature_data[self.current_step]
        obs = np.concatenate([
            self.holdings,
            [self.cash, self.portfolio_value],
            features
        ])
        return obs.astype(np.float32)

    def step(self, action):
        prices = self.price_data[self.current_step]
        trades_executed = np.zeros(self.num_stocks, dtype=np.float32)
        
        # Execute actions: negative for sell, positive for buy
        # First process sells to free up cash
        for i in range(self.num_stocks):
            if action[i] < 0:
                # Sell proportion of current holdings
                sell_shares = self.holdings[i] * abs(action[i])
                trade_val = sell_shares * prices[i]
                cost = trade_val * self.transaction_cost
                
                self.cash += (trade_val - cost)
                self.holdings[i] -= sell_shares
                trades_executed[i] = -sell_shares

        # Then process buys
        buy_indices = np.where(action > 0)[0]
        if len(buy_indices) > 0:
            total_buy_signal = np.sum(action[buy_indices])
            available_cash = self.cash
            for i in buy_indices:
                # Allocate cash proportional to the buy signal strength
                cash_alloc = available_cash * (action[i] / total_buy_signal)
                # Calculate shares to buy, factoring in transaction costs
                buy_shares = cash_alloc / (prices[i] * (1 + self.transaction_cost))
                cost = buy_shares * prices[i] * self.transaction_cost
                
                # Check for max holdings constraint if desired
                # Here we strictly follow cash limits
                self.cash -= (buy_shares * prices[i] + cost)
                self.holdings[i] += buy_shares
                trades_executed[i] = buy_shares
                
        # Advance step
        self.current_step += 1
        
        # Calculate new portfolio value
        new_prices = self.price_data[self.current_step]
        new_portfolio_value = self.cash + np.sum(self.holdings * new_prices)
        
        # Calculate log return
        log_return = np.log(new_portfolio_value / self.portfolio_value) if self.portfolio_value > 0 else 0.0
        self.returns.append(log_return)
        
        # Reward: Risk-adjusted return (log return - 0.5 * variance penalty)
        var_penalty = np.var(self.returns) if len(self.returns) > 1 else 0.0
        reward = log_return - 0.5 * var_penalty
        
        # Scale reward
        reward *= config.DRL_REWARD_SCALING
        
        self.portfolio_value = new_portfolio_value
        self.portfolio_values.append(new_portfolio_value)
        
        done = self.current_step >= self.max_steps
        truncated = False
        
        info = {
            'portfolio_value': self.portfolio_value,
            'trades_executed': trades_executed,
            'current_holdings': self.holdings.copy()
        }
        
        return self._get_observation(), float(reward), done, truncated, info

    def render(self):
        print(f"Step: {self.current_step}, Portfolio Value: {self.portfolio_value:.2f}")


class DRLEnsembleAgent:
    """
    Ensemble Agent combining PPO, A2C, and DDPG.
    """
    def __init__(self):
        self.models = {}

    def train_agents(self, env: gym.Env):
        """
        Trains PPO, A2C, and DDPG agents on the provided environment.
        """
        print("Training PPO Agent...")
        ppo_model = PPO("MlpPolicy", env, learning_rate=config.DRL_LEARNING_RATE, 
                        gamma=config.DRL_GAMMA, verbose=0, device=config.DEVICE)
        ppo_model.learn(total_timesteps=config.DRL_TOTAL_TIMESTEPS)
        self.models['PPO'] = ppo_model

        print("Training A2C Agent...")
        a2c_model = A2C("MlpPolicy", env, learning_rate=config.DRL_LEARNING_RATE, 
                        gamma=config.DRL_GAMMA, verbose=0, device=config.DEVICE)
        a2c_model.learn(total_timesteps=config.DRL_TOTAL_TIMESTEPS)
        self.models['A2C'] = a2c_model
        
        print("Training DDPG Agent...")
        n_actions = env.action_space.shape[-1]
        action_noise = NormalActionNoise(mean=np.zeros(n_actions), sigma=0.1 * np.ones(n_actions))
        ddpg_model = DDPG("MlpPolicy", env, learning_rate=config.DRL_LEARNING_RATE, 
                          gamma=config.DRL_GAMMA, action_noise=action_noise, 
                          verbose=0, device=config.DEVICE)
        ddpg_model.learn(total_timesteps=config.DRL_TOTAL_TIMESTEPS)
        self.models['DDPG'] = ddpg_model
        
        print("Ensemble Training Completed.")

    def get_agent_actions(self, obs: np.ndarray) -> dict:
        """
        Gets the individual actions from each agent.
        """
        actions = {}
        for name, model in self.models.items():
            act, _ = model.predict(obs, deterministic=True)
            actions[name] = act
        return actions

    def predict_ensemble(self, obs: np.ndarray, regime_label: int) -> np.ndarray:
        """
        Predicts the ensemble action dynamically weighted based on the current market regime.
        
        Regime definitions:
            0: Bull
            1: Bear
            2: Sideways
            3: HighVol
        """
        actions = self.get_agent_actions(obs)
        ppo_act = actions.get('PPO', np.zeros_like(list(actions.values())[0]))
        a2c_act = actions.get('A2C', np.zeros_like(list(actions.values())[0]))
        ddpg_act = actions.get('DDPG', np.zeros_like(list(actions.values())[0]))
        
        # Ensemble weights based on regime
        if regime_label == 0:    # Bull
            weights = {'PPO': 0.4, 'A2C': 0.4, 'DDPG': 0.2}
        elif regime_label == 1:  # Bear (DDPG is often better at aggressive shorting)
            weights = {'PPO': 0.2, 'A2C': 0.2, 'DDPG': 0.6}
        elif regime_label == 2:  # Sideways
            weights = {'PPO': 1/3, 'A2C': 1/3, 'DDPG': 1/3}
        elif regime_label == 3:  # High Volatility (PPO most stable)
            weights = {'PPO': 0.5, 'A2C': 0.3, 'DDPG': 0.2}
        else:
            weights = {'PPO': 1/3, 'A2C': 1/3, 'DDPG': 1/3}
            
        final_action = (weights['PPO'] * ppo_act + 
                        weights['A2C'] * a2c_act + 
                        weights['DDPG'] * ddpg_act)
                        
        return final_action

    def save_agents(self, path: str):
        """
        Saves all trained agents to the specified path.
        """
        os.makedirs(path, exist_ok=True)
        for name, model in self.models.items():
            model_path = os.path.join(path, f"{name.lower()}_model")
            model.save(model_path)
            
    def load_agents(self, path: str):
        """
        Loads pre-trained agents from the specified path.
        """
        self.models['PPO'] = PPO.load(os.path.join(path, "ppo_model"), device=config.DEVICE)
        self.models['A2C'] = A2C.load(os.path.join(path, "a2c_model"), device=config.DEVICE)
        self.models['DDPG'] = DDPG.load(os.path.join(path, "ddpg_model"), device=config.DEVICE)
