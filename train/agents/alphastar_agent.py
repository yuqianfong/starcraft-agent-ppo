# train/agents/alphastar_agent.py
import torch
import numpy as np
import random
import logging
from typing import List, Tuple
from pysc2.lib import actions
from .base import BaseAgent
from ..models import AlphaStarModel
from ..utils import ActionStats
from ..configs import ModelConfig, EnvironmentConfig


class AlphaStarAgent(BaseAgent):
    def __init__(self, model_config: ModelConfig, env_config: EnvironmentConfig):
        """初始化 AlphaStar 代理"""
        super().__init__()
        self.model = AlphaStarModel(model_config)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.entity_input_size = model_config.entity_input_size
        self.spatial_size = env_config.screen_size
        self.exploration_rate = model_config.exploration_rate
        self.stats = ActionStats()
        self.previous_state = None
        self.previous_action = None
        logging.info(f"模型已初始化於設備: {self.device}")

    def process_observation(self, obs: dict) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """處理觀察據"""
        try:
            scalar_features = self._process_scalar_features(obs['player'])
            entity_features = self._process_entity_features(obs.get('feature_units', []))
            spatial_features = self._process_spatial_features(obs['feature_screen'])
            return scalar_features, entity_features, spatial_features
        except Exception as e:
            logging.error(f"處理觀察數據時發生錯誤: {str(e)}")
            raise

    def _process_scalar_features(self, player_features) -> torch.Tensor:
        """處理玩家特徵"""
        try:
            scalar_features = np.array(player_features, dtype=np.float32).flatten()
            return torch.tensor(scalar_features, dtype=torch.float32, device=self.device).unsqueeze(0)
        except Exception as e:
            logging.error(f"處理玩家特徵時發生錯誤: {str(e)}")
            return torch.zeros((1, 11), dtype=torch.float32, device=self.device)

    def _process_entity_features(self, feature_units) -> torch.Tensor:
        """處理實體特徵"""
        try:
            # 確保輸入為 list
            if isinstance(feature_units, np.ndarray):
                feature_units = feature_units.tolist()

            # 檢查空���
            if not feature_units or len(feature_units) == 0:
                return torch.zeros((1, 1, self.entity_input_size),
                                   dtype=torch.float32, device=self.device)

            # 預分配記憶體
            num_units = len(feature_units)
            padded_features = np.zeros((num_units, self.entity_input_size))

            # 處理每個單位的特徵
            for i, unit in enumerate(feature_units):
                # 確保 unit 是一維數組或列表
                if isinstance(unit, (list, np.ndarray)):
                    features = np.array(unit).flatten()
                    length = min(len(features), self.entity_input_size)
                    padded_features[i, :length] = features[:length]

            # 轉換為 tensor
            entity_tensor = torch.tensor(padded_features,
                                         dtype=torch.float32,
                                         device=self.device)

            # 添加批次維度
            return entity_tensor.unsqueeze(0)

        except Exception as e:
            logging.error(f"處理實體特徵時發生錯誤: {str(e)}")
            return torch.zeros((1, 1, self.entity_input_size),
                               dtype=torch.float32, device=self.device)

    def _process_spatial_features(self, feature_screen) -> torch.Tensor:
        """處理空間特徵"""
        try:
            feature_screen = np.array(feature_screen)

            # 調整特徵維度
            if len(feature_screen.shape) == 3:
                feature_screen = feature_screen[:self.model.spatial_encoder.conv1.in_channels]
            elif len(feature_screen.shape) == 2:
                feature_screen = feature_screen[np.newaxis, :]

            spatial_features = torch.tensor(feature_screen, dtype=torch.float32, device=self.device)

            # 確保維度正確
            if len(spatial_features.shape) == 3:
                spatial_features = spatial_features.unsqueeze(0)

            return spatial_features

        except Exception as e:
            logging.error(f"處理空間特徵時發生錯誤: {str(e)}")
            return torch.zeros(
                (1, self.model.spatial_encoder.conv1.in_channels,
                 self.spatial_size, self.spatial_size),
                dtype=torch.float32, device=self.device
            )

    def _get_strategic_minimap_position(self) -> List[int]:
        """獲取小地圖戰略位置"""
        MINIMAP_SIZE = 64
        try:
            # 根據遊戲階段選擇不同的位置策略
            game_stage = self.step_count // 500
            if game_stage == 0:  # 早期：專注於基地附近
                return [MINIMAP_SIZE // 2, MINIMAP_SIZE // 2]
            elif game_stage == 1:  # 中期：開始探索
                return [
                    random.randint(10, MINIMAP_SIZE - 10),
                    random.randint(10, MINIMAP_SIZE - 10)
                ]
            else:  # 後期：更激進的探索
                return [
                    random.randint(5, MINIMAP_SIZE - 5),
                    random.randint(5, MINIMAP_SIZE - 5)
                ]
        except Exception as e:
            logging.error(f"獲取小地圖位置時發生錯誤: {str(e)}")
            return [MINIMAP_SIZE // 2, MINIMAP_SIZE // 2]

    def select_action(self, model_output, available_actions, obs) -> actions.FunctionCall:
        """選擇動作"""
        try:
            with torch.no_grad():
                # 從可用動作中移除 move_camera
                filtered_actions = {
                    action_id for action_id in available_actions 
                    if action_id != actions.FUNCTIONS.move_camera.id
                }
                
                # 如果沒有其他可用動作，則使用 no_op
                if not filtered_actions:
                    return actions.FunctionCall(actions.FUNCTIONS.no_op.id, [[0]])

                # 選擇動作 ID
                if random.random() < self.exploration_rate:
                    action_id = random.choice(list(filtered_actions))
                else:
                    action_id = self._get_action_from_policy(model_output, filtered_actions)

                # 處理其他動作
                if self._is_special_action(action_id):
                    action = self._handle_special_action(action_id)
                else:
                    target_location = np.array([32, 32])
                    args = self._get_action_args(action_id, target_location)
                    action = actions.FunctionCall(action_id, args)

                self.stats.record_action(action_id, True)
                self.previous_action = action
                return action

        except Exception as e:
            logging.error(f"選擇動作時發生錯誤: {str(e)}")
            return actions.FunctionCall(actions.FUNCTIONS.no_op.id, [[0]])

    def _get_action_from_policy(self, model_output, available_actions):
        """從策略中獲取動作"""
        action_probs = torch.softmax(model_output[0].detach(), dim=1)
        action_mask = torch.zeros_like(action_probs)

        for action_id in available_actions:
            weight = 1.0
            success_rate = self.stats.get_success_rate(action_id)
            if success_rate > 0:
                weight *= (1.0 + success_rate)
            action_mask[0, action_id] = weight

        masked_probs = action_probs * action_mask
        if masked_probs.sum() == 0:
            return actions.FUNCTIONS.no_op.id

        masked_probs = masked_probs / masked_probs.sum()
        return masked_probs.argmax(dim=1).item()

    def _is_special_action(self, action_id: int) -> bool:
        """檢查是否為特殊動作"""
        special_actions = {
            actions.FUNCTIONS.select_army.id,
            actions.FUNCTIONS.Attack_screen.id,
            actions.FUNCTIONS.Build_SupplyDepot_screen.id
        }
        return action_id in special_actions

    def _handle_special_action(self, action_id: int) -> actions.FunctionCall:
        """處理特殊動作"""
        try:
            if action_id == actions.FUNCTIONS.move_camera.id:
                # 移動攝影機到地圖中心
                return actions.FunctionCall(action_id, [[32, 32]])
            elif action_id == actions.FUNCTIONS.select_army.id:
                # 選擇所有軍隊
                return actions.FunctionCall(action_id, [[0]])
            elif action_id == actions.FUNCTIONS.select_idle_worker.id:
                # 選擇閒置工人
                return actions.FunctionCall(action_id, [[0]])
            else:
                # 其他特殊動作使用預設參數
                action_spec = actions.FUNCTIONS[action_id]
                args = [[0] if arg.name != 'minimap' else [32, 32] for arg in action_spec.args]
                return actions.FunctionCall(action_id, args)

        except Exception as e:
            logging.error(f"處理特殊動作時發生錯誤: {str(e)}")
            return actions.FunctionCall(actions.FUNCTIONS.no_op.id, [[0]])

    def _get_action_args(self, action_id: int, target_location: np.ndarray) -> List[List[int]]:
        """獲取動作參數"""
        try:
            args = []
            action_spec = actions.FUNCTIONS[action_id]

            for arg in action_spec.args:
                if arg.name == 'minimap':
                    # 始終返回兩個整數值的列表
                    args.append([32, 32])  # 預設使用地圖中心
                elif arg.name in ['screen', 'screen2']:
                    args.append([42, 42])  # 預設使用螢幕中心
                elif arg.name == 'queued':
                    args.append([0])
                else:
                    args.append([0])

            return args

        except Exception as e:
            logging.error(f"生成動作參數時發生錯誤: {str(e)}")
            return [[32, 32]]  # 確保返回有效的座標