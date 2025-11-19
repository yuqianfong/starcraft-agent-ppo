# train/agents/base.py
from abc import ABC, abstractmethod
from typing import Dict
import torch
from pysc2.lib import actions

class BaseAgent(ABC):
    @abstractmethod
    def process_observation(self, obs: dict) -> Dict[str, torch.Tensor]:
        """處理觀察數據"""
        pass

    @abstractmethod
    def select_action(self, state: Dict[str, torch.Tensor], available_actions) -> actions.FunctionCall:
        """選擇動作"""
        pass

    @abstractmethod
    def update(self) -> float:
        """更新策略"""
        pass

    @abstractmethod
    def compute_reward(self, obs: Dict, next_obs: Dict, action_taken: int) -> float:
        """計算獎勵"""
        pass