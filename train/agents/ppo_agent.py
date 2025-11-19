#train/agents/ppo_agent.py
import gc
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import logging
import random
import traceback
from collections import deque
from typing import Dict, List, Tuple, Optional, Set, Any
from pysc2.lib import actions, features, units

from .base import BaseAgent
from ..models import AlphaStarModel
from ..utils import ActionStats
from ..configs import ModelConfig


class PPOMemory:
    def __init__(self, batch_size: int = 64, min_batch_size: int = 32, capacity: int = 20000):
        self.batch_size = batch_size
        self.min_batch_size = min_batch_size
        self.capacity = capacity
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 維度設定
        self.spatial_channels = 27
        self.entity_input_size = 26
        self.scalar_size = 11
        self.max_entities = 32

        # 記憶體監控
        self.memory_usage = deque(maxlen=1000)  # 限制記憶體使用紀錄的數量
        self.last_cleanup = 0
        self.cleanup_threshold = 0.75
        self.cleanup_ratio = 0.5

        # 優先級別設定 - 使用 numpy array 來優化記憶體使用
        self.priority_alpha = 0.6
        self.priority_beta = 0.4
        self.max_priority = 1.0

        # 初始化儲存區
        self.clear()

    def clear(self):
        """清除記憶"""
        # 使用 numpy array 儲存優先級別
        self.priorities = np.zeros(self.capacity, dtype=np.float32)
        self.priority_index = 0

        # 使用 deque 限制容量
        self.states = deque(maxlen=self.capacity)
        self.actions = deque(maxlen=self.capacity)
        self.rewards = deque(maxlen=self.capacity)
        self.values = deque(maxlen=self.capacity)
        self.log_probs = deque(maxlen=self.capacity)
        self.dones = deque(maxlen=self.capacity)
        self.advantages = deque(maxlen=self.capacity)
        self.returns = deque(maxlen=self.capacity)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            self._record_memory_usage()

    def _record_memory_usage(self):
        """記錄記憶體使用情況"""
        if torch.cuda.is_available():
            current_usage = torch.cuda.memory_allocated() / torch.cuda.max_memory_allocated()
            self.memory_usage.append(current_usage)

            if current_usage > self.cleanup_threshold:
                self._cleanup_old_data()
    def store(self, state: Dict[str, torch.Tensor], action: int,
              reward: Optional[float] = None, value: Optional[float] = None,
              log_prob: Optional[float] = None, done: bool = False):
        """存儲經驗"""
        try:
            # 資料型態檢查
            if not isinstance(state, dict):
                raise ValueError("state 必須是 dict 型態")
            if not isinstance(action, (int, np.integer)):
                raise ValueError("action 必須是整數型態")

            # 檢查可選參數
            if reward is not None and not isinstance(reward, (float, int, np.number)):
                raise ValueError("reward 必須是數值型態")
            if value is not None and not isinstance(value, (float, int, np.number)):
                raise ValueError("value 必須是數值型態")
            if log_prob is not None and not isinstance(log_prob, (float, int, np.number)):
                raise ValueError("log_prob 必須是數值型態")
            if not isinstance(done, bool):
                raise ValueError("done 必須是布林型態")

            # 處理狀態張量
            processed_state = {
                key: tensor.detach().to('cpu') if isinstance(tensor, torch.Tensor) else tensor
                for key, tensor in state.items()
            }

            # 計算優先級別 (使用預設值如果 reward 是 None)
            priority = abs(reward) + 1e-6 if reward is not None else 1e-6

            # 存儲資料
            self.states.append(processed_state)
            self.actions.append(action)
            self.rewards.append(float(reward) if reward is not None else 0.0)
            self.values.append(float(value) if value is not None else 0.0)
            self.log_probs.append(float(log_prob) if log_prob is not None else 0.0)
            self.dones.append(done)

            # 更新優先級別
            self.priorities[self.priority_index] = min(priority, self.max_priority)
            self.priority_index = (self.priority_index + 1) % self.capacity

            # 定期監控記憶體
            if len(self.states) % 100 == 0:
                self._record_memory_usage()

        except Exception as e:
            logging.error(f"存儲經驗時發生錯誤: {str(e)}\n{traceback.format_exc()}")
            raise
    def _get_priority_indices(self, batch_size: int) -> np.ndarray:
        """取得優先級別排序的索引"""
        if len(self.states) == 0:
            return np.array([], dtype=np.int32)

        # 計算取樣機率
        probs = self.priorities[:len(self.states)] ** self.priority_alpha
        probs /= probs.sum()

        # 計算重要性採樣權重
        weights = (len(self.states) * probs) ** (-self.priority_beta)
        weights /= weights.max()

        # 根據機率採樣
        indices = np.random.choice(
            len(self.states),
            size=min(batch_size, len(self.states)),
            p=probs,
            replace=False
        )

        return indices
    def get_batch(self, batch_size: Optional[int] = None) -> Optional[Tuple]:
        """取得批次資料"""
        try:
            if batch_size is None:
                batch_size = self.batch_size

            if len(self.states) < self.min_batch_size:
                return None

            # 根據優先級別選擇索引
            indices = self._get_priority_indices(batch_size)

            return self._process_batch(indices)

        except Exception as e:
            logging.error(f"取得批次時發生錯誤: {str(e)}\n{traceback.format_exc()}")
            return None

    def _process_batch(self, indices: np.ndarray) -> Optional[Tuple]:
        """處理批次資料"""
        try:
            batch_size = len(indices)
            if batch_size == 0:
                return None

            # 初始化張量
            scalar_features = torch.zeros(batch_size, self.scalar_size, device=self.device)
            entity_features = torch.zeros(batch_size, self.max_entities, self.entity_input_size, device=self.device)
            spatial_features = torch.zeros(batch_size, self.spatial_channels, 84, 84, device=self.device)

            actions = []
            log_probs = []
            advantages = []
            returns = []
            valid_indices = []

            for batch_idx, idx in enumerate(indices):
                try:
                    state = self.states[idx]

                    # 驗證狀態資料
                    if not self._validate_state(state):
                        continue

                    # 處理特徵
                    scalar_features[batch_idx] = self._process_scalar(state['scalar'])
                    entity_features[batch_idx] = self._process_entity(state['entity'])
                    spatial_features[batch_idx] = self._process_spatial(state['spatial'])

                    # 收集其他資料
                    actions.append(self.actions[idx])
                    log_probs.append(self.log_probs[idx])

                    if len(self.advantages) > idx:
                        advantages.append(self.advantages[idx])
                    if len(self.returns) > idx:
                        returns.append(self.returns[idx])

                    valid_indices.append(batch_idx)

                except Exception as e:
                    logging.error(f"處理批次索引 {idx} 時發生錯誤: {str(e)}")
                    continue

            if not valid_indices:
                return None

            # 構建回傳資料
            batch_states = {
                'scalar': scalar_features[valid_indices],
                'entity': entity_features[valid_indices],
                'spatial': spatial_features[valid_indices]
            }

            batch_actions = torch.tensor(actions, dtype=torch.long, device=self.device)
            batch_log_probs = torch.tensor(log_probs, dtype=torch.float32, device=self.device)
            batch_advantages = torch.tensor(advantages, dtype=torch.float32, device=self.device)
            batch_returns = torch.tensor(returns, dtype=torch.float32, device=self.device)

            return (batch_states, batch_actions, batch_returns, batch_advantages, batch_log_probs)

        except Exception as e:
            logging.error(f"處理批次資料時發生錯誤: {str(e)}\n{traceback.format_exc()}")
            return None

    def _validate_state(self, state: Dict) -> bool:
        """驗證狀態資料"""
        required_keys = ['scalar', 'entity', 'spatial']
        return all(key in state for key in required_keys)

    def _process_scalar(self, tensor: torch.Tensor) -> torch.Tensor:
        """處理標量特徵"""
        tensor = tensor.to(self.device)
        return tensor.view(-1, self.scalar_size)[0]

    def _process_entity(self, tensor: torch.Tensor) -> torch.Tensor:
        """處理實體特徵"""
        tensor = tensor.to(self.device)
        if len(tensor.shape) == 2:
            num_entities = min(tensor.shape[0], self.max_entities)
            processed = torch.zeros(self.max_entities, self.entity_input_size, device=self.device)
            processed[:num_entities] = tensor[:num_entities]
            return processed
        return tensor

    def _process_spatial(self, tensor: torch.Tensor) -> torch.Tensor:
        """處理空間特徵"""
        tensor = tensor.to(self.device)
        if len(tensor.shape) == 3:
            tensor = tensor.unsqueeze(0)
        return tensor[0]

    def __len__(self) -> int:
        return len(self.states)
    def _cleanup_old_data(self):
        """智能清理舊資料"""
        try:
            current_size = len(self.states)
            if current_size > self.capacity // 2:
                # 計算要保留的數量
                keep_size = int(current_size * self.cleanup_ratio)

                # 根據優先級別選擇要保留的資料
                priority_indices = self._get_priority_indices(keep_size)

                # 建立新的儲存區
                new_states = deque(maxlen=self.capacity)
                new_actions = deque(maxlen=self.capacity)
                new_rewards = deque(maxlen=self.capacity)
                new_values = deque(maxlen=self.capacity)
                new_log_probs = deque(maxlen=self.capacity)
                new_dones = deque(maxlen=self.capacity)
                new_advantages = deque(maxlen=self.capacity)
                new_returns = deque(maxlen=self.capacity)
                new_priorities = np.zeros(self.capacity, dtype=np.float32)

                # 複製要保留的資料
                for i, idx in enumerate(priority_indices):
                    new_states.append(self.states[idx])
                    new_actions.append(self.actions[idx])
                    new_rewards.append(self.rewards[idx])
                    new_values.append(self.values[idx])
                    new_log_probs.append(self.log_probs[idx])
                    new_dones.append(self.dones[idx])
                    if len(self.advantages) > idx:
                        new_advantages.append(self.advantages[idx])
                    if len(self.returns) > idx:
                        new_returns.append(self.returns[idx])
                    new_priorities[i] = self.priorities[idx]

                # 更新儲存區
                self.states = new_states
                self.actions = new_actions
                self.rewards = new_rewards
                self.values = new_values
                self.log_probs = new_log_probs
                self.dones = new_dones
                self.advantages = new_advantages
                self.returns = new_returns
                self.priorities = new_priorities
                self.priority_index = len(priority_indices)

                # 清理記憶體
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                self._record_memory_usage()

        except Exception as e:
            logging.error(f"清理資料時發生錯誤: {str(e)}\n{traceback.format_exc()}")
class PPOAgent(BaseAgent):
    def __init__(self, model: AlphaStarModel, optimizer: torch.optim.Optimizer,
                 device: torch.device, model_config: ModelConfig):
        super().__init__()
        self.device = device
        self.model = model.to(device)
        self.optimizer = optimizer
        self.model_config = model_config
        self.scaler = torch.cuda.amp.GradScaler()

        # 模型相關屬性
        self.max_entities = 32
        self.spatial_channels = 27
        self.entity_input_size = 26
        self.scalar_size = 11

        # PPO 超參數 (從配置獲取)
        self.batch_size = model_config.batch_size
        self.clip_epsilon = model_config.clip_epsilon
        self.value_coef = model_config.value_coef
        self.entropy_coef = model_config.entropy_coef
        self.max_grad_norm = model_config.max_grad_norm
        self.n_epochs = model_config.n_epochs
        self.gamma = model_config.gamma
        self.gae_lambda = model_config.gae_lambda

        # 探索參數
        self.exploration_rate = model_config.exploration_rate
        self.exploration_decay = model_config.exploration_decay
        self.min_exploration_rate = model_config.min_exploration_rate

        # 記憶體管理
        self.memory = PPOMemory(self.batch_size)
        self.min_batch_size = 32
        self.max_batch_size = 256
        self.current_batch_size = self.batch_size
        self.batch_size_step = 8

        # 預訓練知識整合
        self.pretrained_knowledge_ratio = 1.0  # 初始時完全使用預訓練知識
        self.min_knowledge_ratio = 0.3  # 最低保留預訓練知識的比例
        self.knowledge_decay = 0.995  # 預訓練知識的衰減率
        self.knowledge_update_steps = 0  # 追踪知識更新次數

        # 統計與追蹤
        self.experience_count = 0
        self.update_count = 0
        self.stats = ActionStats()
        self.step_count = 0
        self.reward_history = deque(maxlen=1000)
        self.value_history = deque(maxlen=1000)
        self.loss_history = deque(maxlen=1000)
        self.entropy_history = deque(maxlen=1000)

        # 動作相關的設定
        self.temperature = 1.0  # 用於控制探索
        self.action_specs = {
            'delay_size': 16,  # 延遲動作的數量
            'spatial_size': 84,  # 空間動作的尺寸
            'max_entities': 32  # 最大實體數量
        }

        # 動作類型分類
        self.location_actions = {
            actions.FUNCTIONS.Attack_screen.id,  # 攻擊指定位置
            actions.FUNCTIONS.Move_screen.id,  # 移動到位置
            actions.FUNCTIONS.Build_SupplyDepot_screen.id,  # 建造補給站
            actions.FUNCTIONS.Build_Barracks_screen.id,  # 建造兵營
            actions.FUNCTIONS.Build_MissileTurret_screen.id  # 建造飛彈塔
        }

        self.unit_selection_actions = {
            actions.FUNCTIONS.select_point.id,  # 選擇單點
            actions.FUNCTIONS.select_rect.id,  # 選擇區域
            actions.FUNCTIONS.select_army.id,  # 選擇軍隊
            actions.FUNCTIONS.select_idle_worker.id  # 選擇閒置工人
        }

        self.building_actions = {
            actions.FUNCTIONS.Train_Marine_quick.id,
            actions.FUNCTIONS.Train_SCV_quick.id,
            actions.FUNCTIONS.Train_Marauder_quick.id,
            actions.FUNCTIONS.Build_SupplyDepot_screen.id,
            actions.FUNCTIONS.Build_Barracks_screen.id
        }

        # 指揮中心相關動作
        self.command_center_actions = {
            actions.FUNCTIONS.no_op.id,  # 無動作
            actions.FUNCTIONS.Move_screen.id,  # 移動
            actions.FUNCTIONS.select_point.id,  # 選擇點
            actions.FUNCTIONS.select_rect.id,  # 選擇區域
            actions.FUNCTIONS.select_idle_worker.id  # 選擇閒置工人
        }

        # 新增對戰相關動作
        self.combat_actions = {
            actions.FUNCTIONS.Attack_screen.id,  # 攻擊位置
            actions.FUNCTIONS.select_army.id,  # 選擇軍隊
            actions.FUNCTIONS.Move_screen.id,  # 移動
            actions.FUNCTIONS.Patrol_screen.id  # 巡邏
        }
        # 遊戲狀態追蹤
        self._init_game_state_tracking()

    def _init_game_state_tracking(self):
        """初始化遊戲狀態追蹤"""
        self._last_resources = {'minerals': 0, 'vespene': 0}
        self._last_kills = 0
        self._last_units = 0
        self._last_buildings = 0
        self.action_cooldowns = {}
        self.last_positions = set()
    @torch.cuda.amp.autocast()
    def process_observation(self, obs: dict) -> Dict[str, torch.Tensor]:
        """處理觀察數據"""
        try:
            scalar_features = self._process_scalar_features(obs)
            entity_features = self._process_entity_features(obs)
            spatial_features = self._process_spatial_features(obs)

            processed_obs = {
                'scalar': scalar_features,
                'entity': entity_features,
                'spatial': spatial_features
            }

            # 驗證觀察數據
            self._validate_observation(processed_obs)

            return processed_obs

        except Exception as e:
            logging.error(f"處理觀察數據時發生錯誤: {str(e)}")
            return self._get_default_observation()
    def _validate_observation(self, obs: Dict[str, torch.Tensor]):
        """驗證觀察數據"""
        required_keys = ['scalar', 'entity', 'spatial']
        for key in required_keys:
            if key not in obs:
                raise ValueError(f"觀察缺少必要的鍵: {key}")

        # 確保張量維度正確
        if obs['scalar'].dim() != 2:
            obs['scalar'] = obs['scalar'].unsqueeze(0)
        if obs['entity'].dim() == 2:
            obs['entity'] = obs['entity'].unsqueeze(0)
        if obs['spatial'].dim() == 3:
            obs['spatial'] = obs['spatial'].unsqueeze(0)

    def _get_default_observation(self) -> Dict[str, torch.Tensor]:
        """獲取默認觀察數據"""
        return {
            'scalar': torch.zeros((1, self.scalar_size), device=self.device),
            'entity': torch.zeros((1, 1, self.entity_input_size), device=self.device),
            'spatial': torch.zeros((1, self.spatial_channels, 84, 84), device=self.device)
        }
    def _process_scalar_features(self, obs: dict) -> torch.Tensor:
        """處理標量特徵"""
        try:
            features = obs.get('player', None)
            if not isinstance(features, (list, np.ndarray)) or len(features) == 0:
                return torch.zeros((1, 11), device=self.device)

            features_array = np.array(features, dtype=np.float32)
            if features_array.size == 0:
                return torch.zeros((1, 11), device=self.device)

            # 分別處理資源特徵和其他特徵
            resource_features = features_array[:2]  # 礦物和瓦斯
            other_features = features_array[2:]

            # 資源特徵使用最小-最大標準化
            if resource_features.size > 0:
                resource_features = resource_features / (np.max(resource_features) + 1e-8)

            # 其他特徵使用 Z-score 標準化
            if other_features.size > 0:
                other_features = (other_features - np.mean(other_features)) / (np.std(other_features) + 1e-8)

            # 組合特徵
            normalized_features = np.concatenate([resource_features, other_features])

            # 確保特徵維度為11
            if normalized_features.size < 11:
                padding = np.zeros(11 - normalized_features.size)
                normalized_features = np.concatenate([normalized_features, padding])

            return torch.tensor(normalized_features, dtype=torch.float32, device=self.device).view(1, -1)

        except Exception as e:
            logging.error(f"處理標量特徵時發生錯誤: {str(e)}")
            return torch.zeros((1, 11), device=self.device)

    def _process_entity_features(self, obs: dict) -> torch.Tensor:
        """處理實體特徵"""
        try:
            units = obs.get('feature_units', [])
            if not isinstance(units, (list, np.ndarray)) or len(units) == 0:
                return torch.zeros((1, 1, self.entity_input_size), device=self.device)

            features_list = []
            for unit in units:
                if not hasattr(unit, 'unit_type'):
                    continue

                unit_features = np.array([
                    float(getattr(unit, 'unit_type', 0)),
                    float(getattr(unit, 'alliance', 0)),
                    float(getattr(unit, 'health', 0)) / 100.0,
                    float(getattr(unit, 'shield', 0)) / 100.0,
                    float(getattr(unit, 'energy', 0)) / 100.0,
                    1.0 if getattr(unit, 'is_selected', False) else 0.0,
                    float(getattr(unit, 'x', 0)) / 84.0,
                    float(getattr(unit, 'y', 0)) / 84.0,
                    float(getattr(unit, 'heading', 0)) / 360.0,
                    float(getattr(unit, 'radius', 0)) / 10.0,
                    float(getattr(unit, 'build_progress', 1.0)),
                    1.0 if getattr(unit, 'is_building', False) else 0.0,
                    1.0 if getattr(unit, 'is_worker', False) else 0.0,
                    1.0 if getattr(unit, 'is_idle', False) else 0.0,
                    float(getattr(unit, 'weapon_cooldown', 0)) / 100.0,
                    float(getattr(unit, 'order_length', 0)) / 10.0,
                    float(getattr(unit, 'attack_upgrade_level', 0)) / 3.0,
                    float(getattr(unit, 'armor_upgrade_level', 0)) / 3.0,
                    float(getattr(unit, 'shield_upgrade_level', 0)) / 3.0,
                    1.0 if getattr(unit, 'is_powered', True) else 0.0,
                    1.0 if getattr(unit, 'is_active', True) else 0.0,
                    float(getattr(unit, 'mineral_contents', 0)) / 1000.0,
                    float(getattr(unit, 'vespene_contents', 0)) / 1000.0,
                    float(getattr(unit, 'cargo_space_taken', 0)) / 8.0,
                    float(getattr(unit, 'cargo_space_max', 0)) / 8.0,
                    float(getattr(unit, 'assigned_harvesters', 0)) / 24.0
                ], dtype=np.float32)

                if len(unit_features) < self.entity_input_size:
                    padding = np.zeros(self.entity_input_size - len(unit_features))
                    unit_features = np.concatenate([unit_features, padding])
                else:
                    unit_features = unit_features[:self.entity_input_size]

                features_list.append(unit_features)

            if not features_list:
                return torch.zeros((1, 1, self.entity_input_size), device=self.device)

            try:
                features = np.stack(features_list, axis=0)
            except:
                return torch.zeros((1, 1, self.entity_input_size), device=self.device)

            if len(features) > self.max_entities:
                features = features[:self.max_entities]

            entity_tensor = torch.tensor(features, dtype=torch.float32, device=self.device)
            return entity_tensor.unsqueeze(0)

        except Exception as e:
            logging.error(f"處理實體特徵時發生錯誤: {str(e)}")
            return torch.zeros((1, 1, self.entity_input_size), device=self.device)

    def _process_spatial_features(self, obs: dict) -> np.ndarray:
        """處理空間特徵"""
        try:
            screen = obs.get('feature_screen', [])
            if not isinstance(screen, (list, np.ndarray)) or len(screen) == 0:
                return torch.zeros((1, self.spatial_channels, 84, 84), device=self.device)

            features = np.array(screen, dtype=np.float32)
            if features.size == 0:
                return torch.zeros((1, self.spatial_channels, 84, 84), device=self.device)

            # 標準化特徵並確保維度正確
            if len(features.shape) == 2:
                features = features[np.newaxis, ...]

            # 選擇特定的特徵通道（總共27個）
            selected_features = [
                'height_map',  # 地形高度
                'visibility',  # 可見度
                'creep',  # 蟲族蠕變
                'power',  # 神族能量場
                'player_id',  # 玩家ID
                'player_relative',  # 相對玩家位置
                'unit_type',  # 單位類型
                'selected',  # 選中狀態
                'unit_hit_points',  # 單位生命值
                'unit_hit_points_ratio',  # 單位生命值比例
                'unit_energy',  # 單位能量
                'unit_energy_ratio',  # 單位能量比例
                'unit_shields',  # 單位護盾
                'unit_shields_ratio',  # 單位護盾比例
                'unit_density',  # 單位密度
                'unit_density_aa',  # 防空單位密度
                'effects',  # 特效
                'hallucinations',  # 幻象
                'cloaked',  # 隱形
                'blip',  # 雷達標記
                'buffs',  # 增益效果
                'buff_duration',  # 增益持續時間
                'active',  # 活動狀態
                'buildable',  # 可建造
                'pathable',  # 可通行
                'placeholder',  # 佔位符
                'active_build_progress'  # 活動建築進度
            ]

            # 標準化特徵
            features = (features - np.mean(features)) / (np.std(features) + 1e-8)

            # 檢查並確保27個通道
            if features.shape[0] != self.spatial_channels:
                # 如果通道數不正確，進行適當的填充或裁剪
                if features.shape[0] < self.spatial_channels:
                    padding = np.zeros((self.spatial_channels - features.shape[0],) + features.shape[1:])
                    features = np.vstack([features, padding])
                else:
                    features = features[:self.spatial_channels]

            return torch.tensor(features, dtype=torch.float32, device=self.device).unsqueeze(0)

        except Exception as e:
            logging.error(f"處理空間特徵時發生錯誤: {str(e)}")
            return torch.zeros((1, self.spatial_channels, 84, 84), device=self.device)
    def select_action(self, state: Dict[str, torch.Tensor], available_actions) -> actions.FunctionCall:
        """選擇動作"""
        try:
            # 將 available_actions 轉換為集合
            available_actions = set(available_actions) if not isinstance(available_actions, set) else available_actions

            # 動作階層分解
            action_components = {
                'delay': None,  # 動作延遲
                'function': None,  # 基礎動作類型
                'target_unit': None,  # 目標單位
                'target_location': None  # 目標位置
            }

            with torch.no_grad():
                # 1. 預測動作延遲
                delay_logits = self.model.predict_delay(state)
                action_components['delay'] = self._sample_delay(delay_logits)

                # 2. 選擇基礎動作類型
                function_mask = self._get_function_mask(available_actions)
                outputs = self.model(
                    state['scalar'],
                    state['entity'],
                    state['spatial']
                )
                function_logits, value = outputs[0], outputs[1]  # 只取需要的兩個輸出
                action_components['function'] = self._sample_masked_action(
                    function_logits,
                    function_mask,
                    available_actions
                )

                # 3. 實體選擇(如果需要)
                if self._requires_unit_selection(action_components['function']):
                    unit_pointer_logits = self.model.predict_unit_selection(
                        state,
                        action_components['function']
                    )
                    action_components['target_unit'] = self._sample_unit(
                        unit_pointer_logits,
                        state['entity']
                    )

                # 4. 位置選擇(如果需要)
                if self._requires_location(action_components['function']):
                    location_logits = self.model.predict_location(
                        state,
                        action_components['function']
                    )
                    action_components['target_location'] = self._sample_location(location_logits)

            # 構建動作參數
            args = self._construct_action_args(action_components)

            # 儲存經驗
            if not self.model.training:
                self.memory.store(
                    state=state,
                    action=action_components,
                    value=value.item(),
                    log_prob=self._compute_log_prob(action_components)
                )

            # 記錄動作統計
            self.stats.record_action(action_components['function'], True)

            return actions.FunctionCall(action_components['function'], args)

        except Exception as e:
            logging.error(f"選擇動作時發生錯誤: {str(e)}")
            logging.error(traceback.format_exc())
            return actions.FunctionCall(actions.FUNCTIONS.no_op.id, [[0]])

    def _sample_delay(self, delay_logits: torch.Tensor) -> int:
        """採樣動作延遲"""
        try:
            delay_probs = F.softmax(delay_logits, dim=-1)
            delay = torch.multinomial(delay_probs, 1).item()
            return delay + 1  # 返回1-16的延遲值
        except Exception as e:
            logging.error(f"採樣延遲時發生錯誤: {str(e)}")
            return 1  # 錯誤時返回最小延遲

    def _get_function_mask(self, available_actions: Set[int]) -> torch.Tensor:
        """生成函數 mask"""
        try:
            mask = torch.zeros(len(actions.FUNCTIONS), device=self.device)
            for action_id in available_actions:
                mask[action_id] = 1.0
            return mask
        except Exception as e:
            logging.error(f"生成函數mask時發生錯誤: {str(e)}")
            return torch.ones(len(actions.FUNCTIONS), device=self.device)

    def _sample_masked_action(self, logits: torch.Tensor, mask: torch.Tensor, available_actions: set) -> int:
        try:
            # 確保維度匹配
            if logits.size(1) != mask.size(0):
                # 裁剪或填充 logits 來匹配 mask
                if logits.size(1) > mask.size(0):
                    logits = logits[:, :mask.size(0)]
                else:
                    new_logits = torch.zeros((logits.size(0), mask.size(0)),
                                             device=logits.device)
                    new_logits[:, :logits.size(1)] = logits
                    logits = new_logits

            # 應用 mask
            masked_logits = logits.masked_fill(mask == 0, float('-inf'))
            probs = F.softmax(masked_logits, dim=-1)

            # 採樣動作
            action = torch.multinomial(probs, 1).item()

            return action if action in available_actions else actions.FUNCTIONS.no_op.id

        except Exception as e:
            logging.error(f"採樣動作時發生錯誤: {str(e)}")
            return actions.FUNCTIONS.no_op.id

    def _requires_unit_selection(self, function_id: int) -> bool:
        """檢查動作是否需要選擇單位"""
        return function_id in self.unit_selection_actions

    def _requires_location(self, function_id: int) -> bool:
        """檢查動作是否需要位置參數"""
        return function_id in self.location_actions

    def _sample_unit(self, unit_logits: torch.Tensor, entities: torch.Tensor) -> int:
        """使用指針網路選擇單位"""
        try:
            attention = F.softmax(unit_logits, dim=-1)
            unit_index = torch.multinomial(attention, 1).item()
            return unit_index
        except Exception as e:
            logging.error(f"選擇單位時發生錯誤: {str(e)}")
            return 0

    def _sample_location(self, location_logits: torch.Tensor) -> Tuple[int, int]:
        """採樣位置"""
        try:
            x_logits, y_logits = location_logits
            x_probs = F.softmax(x_logits, dim=-1)
            y_probs = F.softmax(y_logits, dim=-1)

            x = torch.multinomial(x_probs, 1).item()
            y = torch.multinomial(y_probs, 1).item()
            return (x, y)
        except Exception as e:
            logging.error(f"採樣位置時發生錯誤: {str(e)}")
            return (0, 0)

    def _construct_action_args(self, components: Dict) -> List:
        """構建動作參數"""
        try:
            args = []
            function_id = components.get('function', actions.FUNCTIONS.no_op.id)
            action_spec = actions.FUNCTIONS[function_id]

            # 檢查並添加動作參數
            for arg in action_spec.args:
                if arg.name in ['screen', 'screen2']:
                    if components.get('target_location') is not None:
                        args.append([
                            components['target_location'][0],
                            components['target_location'][1]
                        ])
                    else:
                        args.append([0, 0])
                elif arg.name == 'minimap':  # 添加對 minimap 參數的處理
                    args.append([32, 32])  # 使用地圖中心點作為默認值
                elif arg.name == 'queued':
                    args.append([0])
                else:
                    args.append([0])

            return args

        except Exception as e:
            logging.error(f"構建動作參數時發生錯誤: {str(e)}")
            return [[0]]
    def _get_network_action(self, state: Dict[str, torch.Tensor], valid_actions: Set[int]) -> int:
        """使用神經網絡選擇動作"""
        with torch.no_grad():
            policy_output, _, *_ = self.model(
                state['scalar'],
                state['entity'],
                state['spatial']
            )

            # 創建動作遮罩
            action_mask = torch.zeros_like(policy_output)
            for aid in valid_actions:
                action_mask[0, aid] = 1.0

            # 應用遮罩和溫度
            masked_policy = policy_output * action_mask
            temperature = max(0.5, 1.0 - self.step_count / 10000)
            probs = F.softmax(masked_policy / temperature, dim=1)

            # 在預訓練知識的引導下進行選擇
            if random.random() < self.pretrained_knowledge_ratio:
                # 使用預訓練模型的建議
                action = probs.argmax(dim=1)
            else:
                # 加入一些隨機性
                action = torch.multinomial(probs, 1)

            return action.item()

    def _get_adaptive_exploration_rate(self) -> float:
        """自適應探索率"""
        base_rate = self.exploration_rate * (0.9995 ** (self.step_count // 100))

        # 根據預訓練知識和最近表現調整
        if self.pretrained_knowledge_ratio > 0.5:
            base_rate *= 0.9  # 當預訓練知識較強時減少探索

        # 根據最近表現調整
        recent_rewards = list(self.reward_history)
        if recent_rewards:
            avg_reward = np.mean(recent_rewards)
            if avg_reward < 0:
                base_rate *= 1.1  # 增加探索

        return max(self.min_exploration_rate, min(0.9, base_rate))
    def _adjust_batch_size(self, loss: float):
        """根據損失值動態調整批次大小"""
        if len(self.loss_history) > 10:  # 至少需要10個損失值來判斷
            recent_losses = list(self.loss_history)[-10:]
            loss_std = np.std(recent_losses)

            if loss_std > 0.5:  # 損失波動較大，增加批次大小
                self.current_batch_size = min(
                    self.max_batch_size,
                    self.current_batch_size + self.batch_size_step
                )
            elif loss_std < 0.1:  # 損失波動較小，減少批次大小
                self.current_batch_size = max(
                    self.min_batch_size,
                    self.current_batch_size - self.batch_size_step
                )

            logging.info(f"調整批次大小至: {self.current_batch_size} (損失標準差: {loss_std:.4f})")
    def compute_reward(self, obs: Dict, next_obs: Dict, action_taken: int) -> float:
        """計算獎勵"""
        try:
            return self.model_config.get_shaped_reward(
                raw_reward=super().compute_reward(obs, next_obs, action_taken),
                obs=next_obs,
                prev_obs=obs
            )
        except Exception as e:
            logging.error(f"計算獎勵時發生錯誤: {str(e)}")
            return -0.1
    def _strategic_explore(self, valid_actions: Set[int]) -> int:
        """策略性探索"""
        game_stage = self.step_count // 500
        action_weights = {}

        for aid in valid_actions:
            action_name = actions.FUNCTIONS[aid].name.lower()
            weight = self._get_action_weight(action_name, game_stage)
            action_weights[aid] = weight

        return self._weighted_random_choice(action_weights)

    def _get_action_weight(self, action_name: str, game_stage: int) -> float:
        """獲取動作權重"""
        base_weight = 1.0

        # 基於遊戲階段的權重
        stage_weights = {
            0: {  # 早期
                'train_scv': 3.0,
                'harvest': 2.5,
                'build_supply': 2.0
            },
            1: {  # 中期
                'build_barracks': 2.5,
                'build_refinery': 2.0,
                'train_marine': 2.0
            },
            2: {  # 後期
                'train_marine': 2.0,
                'train_marauder': 2.0,
                'attack': 1.5
            }
        }

        # 應用階段權重
        current_stage = stage_weights.get(game_stage, {})
        for key, weight in current_stage.items():
            if key in action_name:
                base_weight *= weight

        # 根據歷史成功率調整
        success_rate = self.stats.get_success_rate(action_name)
        if success_rate > 0:
            base_weight *= (1.0 + success_rate)

        return base_weight

    def _weighted_random_choice(self, weights: Dict[int, float]) -> int:
        """根據權重隨機選擇"""
        total = sum(weights.values())
        r = random.uniform(0, total)
        cumsum = 0
        for aid, weight in weights.items():
            cumsum += weight
            if r <= cumsum:
                return aid
        return list(weights.keys())[0]  # 保底選擇

    def _check_action_cooldown(self, action_id: int) -> bool:
        """檢查動作是否冷卻完成"""
        if action_id not in self.action_cooldowns:
            return True
        cooldown_time = 5  # 預設冷卻時間
        return (self.step_count - self.action_cooldowns[action_id]) >= cooldown_time

    def _update_action_cooldown(self, action_id: int):
        """更新動作冷卻時間"""
        self.action_cooldowns[action_id] = self.step_count

    def _get_action_args(self, action_id: int) -> List:
        """生成動作參數"""
        try:
            action_spec = actions.FUNCTIONS[action_id]
            args = []

            # 特殊動作處理
            if action_id == actions.FUNCTIONS.no_op.id:
                return []
            if action_id == actions.FUNCTIONS.select_army.id:
                return [[0]]
            if action_id in self.command_center_actions:
                return [[0]]

            # 檢查動作冷卻
            if not self._check_action_cooldown(action_id):
                return [[0]]

            # 依據動作類型選擇位置
            base_location = self.env._base_location if hasattr(self.env, '_base_location') else (32, 32)

            for arg in action_spec.args:
                if arg.name in ['screen', 'screen2', 'minimap']:
                    # 獲取智能位置
                    if action_id in self.building_actions:
                        position = self._get_base_adjacent_position()
                    elif action_id in self.combat_actions:
                        position = self._get_attack_position()
                    elif 'Move' in action_spec.name:
                        position = self._get_strategic_move_position()
                    else:
                        position = self._get_smart_position(action_id)

                    # 確保座標在有效範圍內
                    x, y = position
                    x = max(0, min(x, 83))
                    y = max(0, min(y, 83))
                    args.append([x, y])

                elif arg.name == 'queued':
                    # 是否需要排隊
                    should_queue = self._should_queue_action(action_id)
                    args.append([1 if should_queue else 0])
                else:
                    args.append([0])

            # 更新動作冷卻
            self._update_action_cooldown(action_id)

            return args

        except Exception as e:
            logging.error(f"生成動作參數時發生錯誤: {str(e)}")
            return [[0]]
    def _get_smart_position(self, action_id: int) -> List[int]:
        """智能位置選擇"""
        MAP_SIZE = 84
        MARGIN = 10
        CENTER = MAP_SIZE // 2

        try:
            action_name = actions.FUNCTIONS[action_id].name.lower()

            # 獲取基地位置（默認為地圖中心）
            base_loc = getattr(self, '_base_location', [CENTER, CENTER])
            base_x = base_loc[0] if isinstance(base_loc, (list, tuple)) and len(base_loc) > 0 else CENTER
            base_y = base_loc[1] if isinstance(base_loc, (list, tuple)) and len(base_loc) > 1 else CENTER

            # 建築放置邏輯
            if 'build_' in action_name:
                if 'supplydepot' in action_name:
                    # 供給倉放在基地附近
                    offset = random.randint(5, 15)
                    angle = random.uniform(0, 2 * np.pi)
                    x = int(base_x + offset * np.cos(angle))
                    y = int(base_y + offset * np.sin(angle))
                else:
                    # 其他建築放在較遠的位置
                    offset = random.randint(15, 25)
                    angle = random.uniform(0, 2 * np.pi)
                    x = int(base_x + offset * np.cos(angle))
                    y = int(base_y + offset * np.sin(angle))

            # 採礦動作
            elif 'harvest' in action_name or 'gather' in action_name:
                offset = random.randint(8, 12)
                angle = random.uniform(0, 2 * np.pi)
                x = int(base_x + offset * np.cos(angle))
                y = int(base_y + offset * np.sin(angle))

            # 攻擊動作
            elif 'attack' in action_name:
                if random.random() < 0.7:  # 70% 機率攻擊敵方基地方向
                    x = MAP_SIZE - base_x - random.randint(-10, 10)
                    y = MAP_SIZE - base_y - random.randint(-10, 10)
                else:  # 30% 機率選擇隨機位置
                    x = random.randint(MARGIN, MAP_SIZE - MARGIN)
                    y = random.randint(MARGIN, MAP_SIZE - MARGIN)

            # 移動/巡邏
            elif 'move' in action_name or 'patrol' in action_name:
                if random.random() < 0.6:  # 60% 機率向前移動
                    x = min(base_x + random.randint(10, 30), MAP_SIZE - MARGIN)
                    y = base_y + random.randint(-15, 15)
                else:  # 40% 機率隨機移動
                    x = random.randint(MARGIN, MAP_SIZE - MARGIN)
                    y = random.randint(MARGIN, MAP_SIZE - MARGIN)

            # 其他動作，選擇靠近基地的位置
            else:
                x = base_x + random.randint(-10, 10)
                y = base_y + random.randint(-10, 10)

            # 確保座標在有效範圍內
            x = max(MARGIN, min(x, MAP_SIZE - MARGIN))
            y = max(MARGIN, min(y, MAP_SIZE - MARGIN))

            return [x, y]

        except Exception as e:
            logging.error(f"選擇位置時發生錯誤: {str(e)}")
            # 發生錯誤時返回地圖中心位置
            return [CENTER, CENTER]

    def _get_base_adjacent_position(self) -> List[int]:
        """獲取基地附近的位置"""
        try:
            if hasattr(self, '_base_location'):
                base_x, base_y = self._base_location
                offset = random.randint(5, 15)
                direction = random.random() * 2 * np.pi

                return [
                    int(base_x + offset * np.cos(direction)),
                    int(base_y + offset * np.sin(direction))
                ]
            return [42, 42]  # 預設位置
        except Exception as e:
            logging.error(f"獲取基地附近位置時發生錯誤: {str(e)}")
            return [42, 42]

    def _get_defensive_position(self) -> List[int]:
        """獲取防守位置"""
        MAP_SIZE = 84
        try:
            if hasattr(self, '_base_location'):
                base_x, base_y = self._base_location
                # 在基地前方選擇位置
                offset_x = random.randint(10, 20)
                offset_y = random.randint(-10, 10)
                return [
                    min(max(base_x + offset_x, 0), MAP_SIZE - 1),
                    min(max(base_y + offset_y, 0), MAP_SIZE - 1)
                ]
            return [MAP_SIZE // 2, MAP_SIZE // 2]
        except Exception as e:
            logging.error(f"獲取防守位置時發生錯誤: {str(e)}")
            return [MAP_SIZE // 2, MAP_SIZE // 2]

    def _get_attack_position(self) -> List[int]:
        """獲取攻擊位置"""
        MAP_SIZE = 84
        try:
            # 優先攻擊敵方基地方向
            if hasattr(self, '_enemy_base_location'):
                return self._enemy_base_location
            # 否則選擇地圖對角
            return [MAP_SIZE - 20, MAP_SIZE - 20]
        except Exception as e:
            logging.error(f"獲取攻擊位置時發生錯誤: {str(e)}")
            return [MAP_SIZE - 20, MAP_SIZE - 20]

    def _get_strategic_move_position(self) -> List[int]:
        """獲取戰略移動位置"""
        MAP_SIZE = 84
        try:
            # 如果有上次的位置，考慮在附近移動
            if self.last_positions:
                last_x, last_y = list(self.last_positions)[-1]
                offset = random.randint(-15, 15)
                return [
                    min(max(last_x + offset, 0), MAP_SIZE - 1),
                    min(max(last_y + offset, 0), MAP_SIZE - 1)
                ]
            return [MAP_SIZE // 2, MAP_SIZE // 2]
        except Exception as e:
            logging.error(f"獲取移動位置時發生錯誤: {str(e)}")
            return [MAP_SIZE // 2, MAP_SIZE // 2]

    def _get_strategic_position(self, action_id: int) -> List[int]:
        """基於策略考慮的位置選擇"""
        try:
            base_x, base_y = self.env._base_location if hasattr(self.env, '_base_location') else (32, 32)

            if actions.FUNCTIONS[action_id].name in ['Build_SupplyDepot_screen', 'Build_Barracks_screen']:
                # 在基地附近建造建築
                offset = random.randint(5, 15)
                angle = random.uniform(0, 2 * np.pi)
                x = int(base_x + offset * np.cos(angle))
                y = int(base_y + offset * np.sin(angle))
            elif 'Attack' in actions.FUNCTIONS[action_id].name:
                # 攻擊時優先考慮敵方基地方向
                x = 84 - base_x  # 假設敵方基地在對角
                y = 84 - base_y
            else:
                # 其他動作在基地周圍進行
                x = base_x + random.randint(-20, 20)
                y = base_y + random.randint(-20, 20)

            return [max(0, min(x, 83)), max(0, min(y, 83))]

        except Exception as e:
            logging.error(f"獲取策略位置時發生錯誤: {str(e)}")
            return [base_x, base_y]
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

    def _is_building(self, unit) -> bool:
        """檢查單位是否為建築"""
        try:
            building_types = {
                units.Terran.CommandCenter,
                units.Terran.SupplyDepot,
                units.Terran.Barracks,
                units.Terran.Factory,
                units.Terran.Starport,
                units.Terran.EngineeringBay,
                units.Terran.Armory,
                units.Terran.FusionCore,
                units.Terran.GhostAcademy,
                units.Terran.Bunker,
                units.Terran.MissileTurret,
                units.Terran.Refinery,
                units.Terran.TechLab,
                units.Terran.Reactor
            }

            # 檢查單位類型
            if isinstance(unit, dict):
                unit_type = unit.get('unit_type')
            else:
                unit_type = getattr(unit, 'unit_type', None)

            return unit_type in building_types

        except Exception as e:
            logging.error(f"檢查建築類型時發生錯誤: {str(e)}")
            return False
    def _should_queue_action(self, action_id: int) -> bool:
        """決定是否應該將動作加入隊列"""
        try:
            action_name = actions.FUNCTIONS[action_id].name.lower()

            # 訓練單位時，如果資源充足則排隊
            if 'train_' in action_name:
                return self._has_sufficient_resources()

            # 建築時不排隊
            if 'build_' in action_name:
                return False

            # 採集動作可以排隊
            if 'harvest' in action_name:
                return True

            return random.random() < 0.2  # 20% 機率排隊其他動作

        except Exception as e:
            logging.error(f"檢查動作排隊時發生錯誤: {str(e)}")
            return False

    def _has_sufficient_resources(self) -> bool:
        """檢查資源是否充足"""
        try:
            return (self._last_resources['minerals'] > 200 and
                    self._last_resources['vespene'] > 100)
        except Exception as e:
            logging.error(f"檢查資源時發生錯誤: {str(e)}")
            return False

    def _get_best_unit_selection(self) -> int:
        """智能選擇最佳單位"""
        try:
            # 根據單位類型和狀態選擇
            # 這裡可以實現更複雜的選擇邏輯
            return 0  # 暫時返回第一個單位
        except Exception as e:
            logging.error(f"選擇單位時發生錯誤: {str(e)}")
            return 0

    def update(self) -> float:
        """更新策略網路"""
        try:
            memory_size = len(self.memory.states)
            logging.info(f"當前記憶體大小: {memory_size}/{self.current_batch_size}")

            # 檢查是否達到最小更新條件
            if memory_size < self.min_batch_size:
                logging.info(f"樣本數量不足 ({memory_size}/{self.min_batch_size}), 跳過更新")
                return None

            total_loss = 0.0
            n_updates = 0

            # 預處理數據
            with torch.no_grad():
                all_states = self.memory.states
                all_actions = torch.tensor(self.memory.actions, device=self.device)
                all_rewards = torch.tensor(self.memory.rewards, device=self.device)
                all_values = torch.tensor(self.memory.values, device=self.device)
                all_log_probs = torch.tensor(self.memory.log_probs, device=self.device)
                all_dones = torch.tensor(self.memory.dones, device=self.device)

                # 計算優勢和回報
                advantages = self._compute_gae(all_rewards, all_values, all_dones)
                returns = advantages + all_values[:-1]

                # 標準化優勢
                if len(advantages) > 0:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
            # 動態調整批次大小
            actual_batch_size = min(memory_size, self.current_batch_size)
            logging.info(f"使用批次大小: {actual_batch_size}")
            # 更新循環
            for epoch in range(self.n_epochs):
                # 生成批次索引
                indices = np.arange(len(all_states))
                np.random.shuffle(indices)

                # 按批次處理數據
                for i in range(0, len(indices), self.current_batch_size):
                    batch_indices = indices[i:i + self.current_batch_size]
                    batch_data = self.memory.get_batch(batch_indices)

                    if batch_data is None:
                        continue

                    loss = self._update_batch(*batch_data)
                    if loss is not None:
                        total_loss += loss
                        n_updates += 1

            # 清理記憶體
            self.memory.clear()
            self._cleanup_memory()

            # 計算平均損失
            avg_loss = total_loss / max(n_updates, 1)
            self.loss_history.append(avg_loss)
            self.update_count += 1

            # 根據損失調整批次大小
            self._adjust_batch_size(avg_loss)

            return avg_loss

        except Exception as e:
            logging.error(f"PPO更新錯誤: {str(e)}")
            logging.error(traceback.format_exc())
            return 0.0

    def _log_experience_progress(self):
        """記錄經驗收集進度"""
        memory_size = len(self.memory.states)
        progress = min(memory_size / self.min_batch_size * 20, 20)
        progress_bar = '=' * int(progress) + '-' * (20 - int(progress))
        logging.info(f"經驗收集進度: [{progress_bar}] {memory_size}/{self.current_batch_size}")

    def _compute_gae(self, rewards: torch.Tensor, values: torch.Tensor,
                     dones: torch.Tensor) -> torch.Tensor:
        """計算廣義優勢估計 (GAE)"""
        try:
            advantages = []
            gae = 0.0

            for t in reversed(range(len(rewards) - 1)):
                next_value = values[t + 1] if t + 1 < len(values) else 0.0
                mask = 1.0 - float(dones[t])

                delta = rewards[t] + self.gamma * next_value * mask - values[t]
                gae = delta + self.gamma * self.gae_lambda * mask * gae
                advantages.insert(0, gae)

            return torch.tensor(advantages, dtype=torch.float32, device=self.device)

        except Exception as e:
            logging.error(f"計算GAE時發生錯誤: {str(e)}")
            return torch.zeros(len(rewards) - 1, dtype=torch.float32, device=self.device)

    def _update_batch(self, batch_states, batch_actions, batch_returns,
                      batch_advantages, batch_old_log_probs, _) -> Optional[float]:
        """執行一次批次更新"""
        try:
            # 前向傳播
            with torch.cuda.amp.autocast():
                policy_output, value_output, *_ = self.model(
                    batch_states['scalar'],
                    batch_states['entity'],
                    batch_states['spatial']
                )

                # 計算新的動作概率
                probs = F.softmax(policy_output, dim=-1)
                dist = torch.distributions.Categorical(probs)
                new_log_probs = dist.log_prob(batch_actions)
                entropy = dist.entropy().mean()

                # 計算策略比率
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                ratio = torch.clamp(ratio, 1e-10, 10.0)

                # 根據預訓練知識的比例調整損失權重
                knowledge_weight = self.pretrained_knowledge_ratio

                # PPO 目標函數
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                # 值函數損失
                value_loss = F.mse_loss(value_output.squeeze(), batch_returns)

                # 總損失（包含知識保持）
                loss = (
                        (1.0 - knowledge_weight) * policy_loss +
                        self.value_coef * value_loss -
                        self.entropy_coef * entropy
                )

                # 記錄統計
                self.value_history.append(value_loss.item())
                self.entropy_history.append(entropy.item())

                # 反向傳播
                self.optimizer.zero_grad()
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)

                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.max_grad_norm
                )
                # 策略網路梯度裁剪
                policy_params = [p for name, p in self.model.named_parameters()
                                 if 'policy' in name]
                if policy_params:
                    torch.nn.utils.clip_grad_norm_(
                        policy_params,
                        self.max_grad_norm * 0.7  # 策略網路使用較小的閾值
                    )

                # 值函數網路梯度裁剪
                value_params = [p for name, p in self.model.named_parameters()
                                if 'value' in name]
                if value_params:
                    torch.nn.utils.clip_grad_norm_(
                        value_params,
                        self.max_grad_norm * 0.5  # 值函數使用更小的閾值
                    )
                self.scaler.step(self.optimizer)
                self.scaler.update()

                return loss.item()

        except Exception as e:
            logging.error(f"批次更新時發生錯誤: {str(e)}")
            return None

    def _cleanup_memory(self):
        """清理GPU記憶體"""
        if self.device.type == 'cuda':
            try:
                torch.cuda.empty_cache()
                gc.collect()
            except Exception as e:
                logging.error(f"清理記憶體時發生錯誤: {e}")

    def _filter_valid_actions(self, available_actions: set, selected_units=None) -> set:
        """過濾有效動作"""
        try:
            # 檢查選中的單位是否為建築
            has_building = False
            if selected_units:
                has_building = any(self._is_building(unit) for unit in selected_units)

            # 如果選中了建築，移除移動相關動作
            movement_actions = {
                actions.FUNCTIONS.Move_screen.id,
                actions.FUNCTIONS.Move_minimap.id,
                actions.FUNCTIONS.Patrol_screen.id,
                actions.FUNCTIONS.Attack_screen.id,
                actions.FUNCTIONS.Smart_screen.id
            }

            # 將 available_actions 轉換為 set
            if not isinstance(available_actions, set):
                if isinstance(available_actions, (list, tuple)):
                    available_actions = set(available_actions)
                else:
                    try:
                        available_actions = {available_actions}
                    except:
                        return {actions.FUNCTIONS.no_op.id}

            # 基本動作集合
            basic_actions = {
                actions.FUNCTIONS.no_op.id,
                actions.FUNCTIONS.select_point.id,
                actions.FUNCTIONS.select_rect.id,
                actions.FUNCTIONS.select_idle_worker.id,
                actions.FUNCTIONS.select_army.id,
            }

            # 檢查是否是有效的動作ID
            valid_actions = {aid for aid in available_actions
                             if hasattr(actions.FUNCTIONS[aid], 'name')}

            # 如果選中建築，移除移動相關動作
            if has_building:
                valid_actions = valid_actions - movement_actions

            # 根據遊戲階段添加額外的動作
            game_stage = self.step_count // 500
            stage_actions = self._get_stage_actions(game_stage, available_actions)

            # 合併基本動作和階段動作
            valid_actions = valid_actions.union(basic_actions).union(stage_actions)

            # 確保至少有 no_op
            if not valid_actions:
                return {actions.FUNCTIONS.no_op.id}

            return valid_actions

        except Exception as e:
            logging.error(f"過濾動作時發生錯誤: {str(e)}")
            return {actions.FUNCTIONS.no_op.id}

    def _get_stage_actions(self, game_stage: int, available_actions: set) -> set:
        """根據遊戲階段獲取可用動作"""
        if game_stage == 0:  # 早期階段
            stage_actions = {
                actions.FUNCTIONS.Train_SCV_quick.id,
                actions.FUNCTIONS.Build_SupplyDepot_screen.id,
                actions.FUNCTIONS.Harvest_Gather_screen.id,
                actions.FUNCTIONS.Harvest_Return_quick.id,
                actions.FUNCTIONS.Build_Refinery_screen.id,
                actions.FUNCTIONS.Build_Barracks_screen.id
            }
        elif game_stage == 1:  # 中期階段
            stage_actions = {
                actions.FUNCTIONS.Build_Factory_screen.id,
                actions.FUNCTIONS.Train_Marine_quick.id,
                actions.FUNCTIONS.Train_Marauder_quick.id,
                actions.FUNCTIONS.Build_Bunker_screen.id,
                actions.FUNCTIONS.Build_MissileTurret_screen.id,
                actions.FUNCTIONS.Build_EngineeringBay_screen.id
            }
        else:  # 後期階段
            stage_actions = {
                actions.FUNCTIONS.Build_Starport_screen.id,
                actions.FUNCTIONS.Train_SiegeTank_quick.id,
                actions.FUNCTIONS.Train_Thor_quick.id,
                actions.FUNCTIONS.Train_Medivac_quick.id,
                actions.FUNCTIONS.Attack_screen.id,
                actions.FUNCTIONS.Patrol_screen.id
            }
        return stage_actions.intersection(available_actions)
    def _verify_action(self, action_id: int, available_actions: set) -> int:
        """驗證動作是否可用，如果不可用則返回 no_op"""
        if action_id not in available_actions:
            logging.warning(f"動作 {action_id} 不可用，使用 no_op 替代")
            return actions.FUNCTIONS.no_op.id
        return action_id

    def adjust_hyperparameters(self, rewards: List[float]):
        """動態調整超參數"""
        try:
            avg_reward = np.mean(rewards) if rewards else 0

            # 根據獎勵調整探索率
            if avg_reward < 0:
                self.exploration_rate = min(0.9, self.exploration_rate * 1.1)
            else:
                self.exploration_rate = max(
                    self.min_exploration_rate,
                    self.exploration_rate * self.exploration_decay
                )
            # 調整預訓練知識的影響
            if avg_reward > 0:
                self.pretrained_knowledge_ratio *= 0.99  # 表現好時減少預訓練知識的影響
            else:
                self.pretrained_knowledge_ratio = min(0.9, self.pretrained_knowledge_ratio * 1.05)
            # 調整熵係數
            if len(self.entropy_history) > 100:
                avg_entropy = np.mean(list(self.entropy_history)[-100:])
                if avg_entropy < 0.1:
                    self.entropy_coef = min(0.05, self.entropy_coef * 1.2)
                elif avg_entropy > 0.5:
                    self.entropy_coef = max(0.01, self.entropy_coef * 0.8)

            # 調整批次大小
            if len(self.loss_history) > 100:
                loss_std = np.std(list(self.loss_history)[-100:])
                if loss_std > 1.0:  # 如果損失波動較大
                    self.current_batch_size = min(
                        self.batch_size_max,
                        int(self.current_batch_size * 1.2)
                    )
                elif loss_std < 0.1:  # 如果損失波動較小
                    self.current_batch_size = max(
                        self.batch_size_min,
                        int(self.current_batch_size * 0.8)
                    )

        except Exception as e:
            logging.error(f"調整超參數時發生錯誤: {str(e)}")

    def _get_agent_stats(self) -> Dict:
        """獲取代理內部統計信息"""
        return {
            'exploration_rate': self.exploration_rate,
            'batch_size': self.current_batch_size,
            'entropy_coef': self.entropy_coef,
            'memory_usage': len(self.memory.states) / self.memory.capacity,
            'pretrained_knowledge_ratio': self.pretrained_knowledge_ratio,
            'knowledge_update_steps': self.knowledge_update_steps
        }
