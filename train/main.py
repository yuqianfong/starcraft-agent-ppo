import sys, os

if 'DEBUG_SC2' not in os.environ:
    os.environ.update({
        'SDL_VIDEODRIVER': 'dummy',
        'SC2_HEADLESS': '1',
        'PYGAME_HIDE_SUPPORT_PROMPT': '1'
    })

import gc
import json
import time
import logging
import asyncio
import aiohttp
import aiofiles
import psutil
import yaml
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple, Union
from dataclasses import dataclass, field
import traceback
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from absl import app, flags

# 自訂模組引入
from train.environment import create_env
from train.configs import ModelConfig, EnvironmentConfig
from train.agents.ppo_agent import PPOAgent
from train.models import AlphaStarModel
from train.utils import setup_logging, TrainingLogger, EpisodeMetrics, GameMetrics
from train.data import SC2ReplayDataset, BattleNetScraper, ReplayAnalyzer
from train.pretrain import PretrainConfig, PreTrainer
from train.validation import PretrainValidator, PretrainValidationMetrics

# 設定命令列參數
FLAGS = flags.FLAGS
flags.DEFINE_string("config", None, "配置文件路徑")
flags.DEFINE_string("checkpoint", None, "檢查點文件路徑")
flags.DEFINE_boolean("pretrain", False, "是否執行預訓練")
flags.DEFINE_boolean("collect_only", False, "是否只收集數據不訓練")
flags.DEFINE_float("pretrain_transfer_ratio", 0.7, "預訓練知識遷移比例")
flags.DEFINE_boolean("freeze_pretrained", False, "是否凍結預訓練層")
flags.DEFINE_integer("validation_interval", 100, "預訓練驗證間隔")

@dataclass
class TrainingStats:
    """訓練統計資料"""
    episode_rewards: List[float] = field(default_factory=list)
    episode_lengths: List[int] = field(default_factory=list)
    win_rates: List[float] = field(default_factory=list)
    losses: List[float] = field(default_factory=list)
    learning_rates: List[float] = field(default_factory=list)
    memory_usage: List[float] = field(default_factory=list)
    processing_times: List[float] = field(default_factory=list)
    pretrain_metrics: List[PretrainValidationMetrics] = field(default_factory=list)


class ModelWrapper(nn.Module):
    """模型包裝器,用於處理預訓練和RL的整合"""

    def __init__(self, base_model: AlphaStarModel, pretrain_transfer_ratio: float = 0.7):
        super().__init__()
        self.base_model = base_model
        self.transfer_ratio = pretrain_transfer_ratio
        self.frozen_layers = []

    def freeze_pretrained_layers(self):
        """凍結預訓練層"""
        pretrain_layers = [
            self.base_model.scalar_encoder,
            self.base_model.entity_encoder,
            self.base_model.spatial_encoder
        ]
        for layer in pretrain_layers:
            for param in layer.parameters():
                param.requires_grad = False
            self.frozen_layers.append(layer)

    def unfreeze_all_layers(self):
        """解凍所有層"""
        for layer in self.frozen_layers:
            for param in layer.parameters():
                param.requires_grad = True
        self.frozen_layers = []

    def forward(self, *args, **kwargs):
        return self.base_model(*args, **kwargs)

    def transfer_pretrained_knowledge(self, pretrained_state_dict: Dict):
        """智能遷移預訓練知識"""
        current_state = self.base_model.state_dict()

        # 計算每層權重的重要性
        importance_scores = {}
        for name, param in current_state.items():
            if 'weight' in name:
                importance_scores[name] = torch.norm(param).item()

        # 根據重要性和遷移比例決定是否遷移
        for name, param in pretrained_state_dict.items():
            if name in current_state:
                if name in importance_scores:
                    importance = importance_scores[name]
                    # 重要性高的層保留更多原始權重
                    transfer_weight = min(self.transfer_ratio, 1 - importance)
                else:
                    transfer_weight = self.transfer_ratio

                current_state[name] = (
                        current_state[name] * (1 - transfer_weight) +
                        param * transfer_weight
                )

        self.base_model.load_state_dict(current_state)

    def initialize_from_supervised_knowledge(self, supervised_knowledge: Dict[str, Any]) -> None:
        """從監督學習數據初始化模型"""
        try:
            logging.info("開始從監督學習數據初始化模型...")

            # 建立並初始化各個編碼器的權重
            self._initialize_encoders(supervised_knowledge)

            # 初始化策略網路
            self._initialize_strategy_network(supervised_knowledge)

            # 初始化動作預測網路
            self._initialize_action_network(supervised_knowledge)

            # 初始化值函數網路
            self._initialize_value_network(supervised_knowledge)

            # 設定遷移學習參數
            self.transfer_ratio = max(0.3, self.transfer_ratio)  # 確保至少保留30%的預訓練知識

            logging.info("模型初始化完成")

        except Exception as e:
            logging.error(f"從監督學習數據初始化模型時發生錯誤: {str(e)}")
            raise

    def _initialize_encoders(self, supervised_knowledge: Dict[str, Any]) -> None:
        """初始化各個編碼器"""
        try:
            # 實體編碼器初始化
            if 'entity_embeddings' in supervised_knowledge:
                entity_data = torch.tensor([x['embedding'] for x in supervised_knowledge['entity_embeddings']])
                self.base_model.entity_encoder.load_state_dict(
                    self._compute_initial_weights(entity_data, self.base_model.entity_encoder)
                )

            # 空間特徵編碼器初始化
            if 'spatial_embeddings' in supervised_knowledge:
                spatial_data = torch.tensor([x['embedding'] for x in supervised_knowledge['spatial_embeddings']])
                self.base_model.spatial_encoder.load_state_dict(
                    self._compute_initial_weights(spatial_data, self.base_model.spatial_encoder)
                )

            # 動作編碼器初始化
            if 'action_embeddings' in supervised_knowledge:
                action_data = torch.tensor([x['embedding'] for x in supervised_knowledge['action_embeddings']])
                self.base_model.action_encoder.load_state_dict(
                    self._compute_initial_weights(action_data, self.base_model.action_encoder)
                )

        except Exception as e:
            logging.error(f"初始化編碼器時發生錯誤: {str(e)}")
            raise

    def _initialize_strategy_network(self, supervised_knowledge: Dict[str, Any]) -> None:
        """初始化策略網路"""
        try:
            if 'strategic_embeddings' in supervised_knowledge:
                device = next(self.base_model.parameters()).device

                # 轉換策略資料為張量
                strategy_data = {}
                for key in ['build_order_embedding', 'army_composition_embedding', 'tech_progression_embedding']:
                    data = [x[key] for x in supervised_knowledge['strategic_embeddings']]
                    strategy_data[key] = torch.tensor(data, dtype=torch.float32, device=device)

                # 計算並載入權重
                weights = self._compute_initial_weights(strategy_data, self.base_model.strategy_net)
                self.base_model.strategy_net.load_state_dict(weights)

                logging.info("策略網路初始化完成")

        except Exception as e:
            logging.error(f"初始化策略網路時發生錯誤: {str(e)}")
            raise

    def _initialize_action_network(self, supervised_knowledge: Dict[str, Any]) -> None:
        """初始化動作預測網路"""
        try:
            if 'state_action_pairs' in supervised_knowledge:
                device = next(self.base_model.parameters()).device

                # 將動作轉換為一般的密集張量
                actions = torch.tensor(
                    [x['action']['action_type'] for x in supervised_knowledge['state_action_pairs']],
                    dtype=torch.float32,
                    device=device
                ).reshape(-1, 1)  # 確保形狀正確

                # 計算動作的統計資訊
                mean = actions.mean()
                std = actions.std()

                # 初始化動作頭網路
                state_dict = {}
                for name, param in self.base_model.policy_head.named_parameters():
                    if 'weight' in name:
                        # 根據動作分布初始化權重
                        new_weight = torch.randn_like(param) * std + mean
                        state_dict[name] = new_weight
                    elif 'bias' in name:
                        # 使用平均值初始化偏置
                        state_dict[name] = torch.full_like(param, mean)

                # 載入初始化後的權重
                self.base_model.policy_head.load_state_dict(state_dict)

            logging.info("動作網路初始化完成")

        except Exception as e:
            logging.error(f"初始化動作預測網路時發生錯誤: {str(e)}")
            raise

    def _initialize_value_network(self, supervised_knowledge: Dict[str, Any]) -> None:
        """初始化值函數網路"""
        try:
            if 'reward_embeddings' in supervised_knowledge:
                rewards = torch.tensor([x['embedding'] for x in supervised_knowledge['reward_embeddings']])
                self.base_model.value_head.load_state_dict(
                    self._compute_initial_weights(rewards, self.base_model.value_head)
                )

        except Exception as e:
            logging.error(f"初始化值函數網路時發生錯誤: {str(e)}")
            raise

    def _compute_initial_weights(self, data: Union[Dict[str, torch.Tensor], torch.Tensor], network: nn.Module) -> Dict[
        str, torch.Tensor]:
        """計算初始權重"""
        try:
            device = next(network.parameters()).device

            # 處理輸入數據
            if isinstance(data, dict):
                # 如果是字典，將所有張量轉移到正確設備
                tensors = []
                for tensor in data.values():
                    if isinstance(tensor, torch.Tensor):
                        tensors.append(tensor.to(device))
                    else:
                        tensors.append(torch.tensor(tensor, device=device))

                # 計算統計資訊
                mean = torch.mean(torch.stack([t.mean() for t in tensors]))
                std = torch.std(torch.stack([t.std() for t in tensors]))
            else:
                # 如果是單個張量，直接處理
                if not isinstance(data, torch.Tensor):
                    data = torch.tensor(data, device=device)
                else:
                    data = data.to(device)
                mean = data.mean()
                std = data.std()

            # 初始化網路權重
            state_dict = {}
            for name, param in network.named_parameters():
                if 'weight' in name:
                    # 初始化權重
                    new_weight = torch.randn_like(param, device=device) * std + mean
                    state_dict[name] = new_weight
                elif 'bias' in name:
                    # 初始化偏置
                    state_dict[name] = torch.full_like(param, mean.item(), device=device)

            return state_dict

        except Exception as e:
            logging.error(f"計算初始權重時發生錯誤: {str(e)}")
            raise
    def get_strategic_embeddings(self) -> Dict[str, torch.Tensor]:
        """獲取策略嵌入"""
        try:
            embeddings = {}
            # 從策略網路獲取嵌入
            for name, module in self.base_model.strategy_net.named_modules():
                if isinstance(module, nn.Linear):
                    embeddings[f"{name}_weight"] = module.weight.data.clone()
                    embeddings[f"{name}_bias"] = module.bias.data.clone() if module.bias is not None else None
            return embeddings
        except Exception as e:
            logging.error(f"獲取策略嵌入時發生錯誤: {str(e)}")
            return {}
    def get_unit_embeddings(self) -> Dict[str, torch.Tensor]:
        """獲取單位嵌入"""
        try:
            embeddings = {}
            # 從實體編碼器獲取嵌入
            for name, module in self.base_model.entity_encoder.named_modules():
                if isinstance(module, nn.Linear):
                    embeddings[f"{name}_weight"] = module.weight.data.clone()
                    embeddings[f"{name}_bias"] = module.bias.data.clone() if module.bias is not None else None
            return embeddings
        except Exception as e:
            logging.error(f"獲取單位嵌入時發生錯誤: {str(e)}")
            return {}
    def get_all_embeddings(self) -> Dict[str, Dict[str, torch.Tensor]]:
        """獲取所有嵌入"""
        try:
            return {
                'strategic': self.get_strategic_embeddings(),
                'unit': self.get_unit_embeddings(),
                'action': self.get_action_embeddings(),
                'spatial': self.get_spatial_embeddings()
            }
        except Exception as e:
            logging.error(f"獲取所有嵌入時發生錯誤: {str(e)}")
            return {}
    def get_action_embeddings(self) -> Dict[str, torch.Tensor]:
        """獲取動作嵌入"""
        try:
            embeddings = {}
            for name, module in self.base_model.policy_head.named_modules():
                if isinstance(module, nn.Linear):
                    embeddings[f"{name}_weight"] = module.weight.data.clone()
                    embeddings[f"{name}_bias"] = module.bias.data.clone() if module.bias is not None else None
            return embeddings
        except Exception as e:
            logging.error(f"獲取動作嵌入時發生錯誤: {str(e)}")
            return {}
    def get_spatial_embeddings(self) -> Dict[str, torch.Tensor]:
        """獲取空間特徵嵌入"""
        try:
            embeddings = {}
            for name, module in self.base_model.spatial_encoder.named_modules():
                if isinstance(module, nn.Linear) or isinstance(module, nn.Conv2d):
                    embeddings[f"{name}_weight"] = module.weight.data.clone()
                    embeddings[f"{name}_bias"] = module.bias.data.clone() if module.bias is not None else None
            return embeddings
        except Exception as e:
            logging.error(f"獲取空間特徵嵌入時發生錯誤: {str(e)}")
            return {}
class TrainingManager:
    def __init__(self, config_path: Optional[str] = None):
        """初始化訓練管理器"""
        # 設置日誌
        setup_logging()

        # 載入配置
        self.model_config = ModelConfig()
        self.env_config = EnvironmentConfig()
        self.pretrain_config = PretrainConfig()

        if config_path:
            self._load_config(config_path)

        # 驗證配置
        self.env_config.validate()

        # 初始化組件
        self.env = None
        self.device = self._setup_device()
        self.scaler = GradScaler(enabled=(self.device.type == 'cuda'))
        self.logger = TrainingLogger()
        self.stats = TrainingStats()

        # 初始化模型和agent
        base_model = AlphaStarModel(self.model_config)
        self.model = ModelWrapper(
            base_model,
            pretrain_transfer_ratio=FLAGS.pretrain_transfer_ratio
        )
        self.model = self.model.to(self.device)
        self.agent = None

        # 設置目錄結構
        self._setup_directories()

        # 初始化分析器
        self.replay_analyzer = None

        # 添加驗證器
        self.validator = PretrainValidator(self.device)

        # 添加追蹤指標
        self.best_reward = 0.0
        self.best_episode = 0
        self.episode_rewards = []

        # 預訓練相關
        self.pretrain_validation_scores = []
        self.best_pretrain_score = float('-inf')
        self.supervised_knowledge = {
            'state_action_pairs': [],
            'build_order_sequences': [],
            'camera_movements': [],
            'strategic_embeddings': [],
            'unit_embeddings': [],
            'game_phase_data': {
                'early_game': [],
                'mid_game': [],
                'late_game': []
            }
        }

    def _setup_device(self) -> torch.device:
        """設置計算設備"""
        if torch.cuda.is_available():
            device = torch.device("cuda:0")
            torch.cuda.set_device(0)
            self._setup_cuda()
            logging.info(f"使用設備: {device}")
            logging.info(f"GPU型號: {torch.cuda.get_device_name(0)}")
            logging.info(f"GPU記憶體: {torch.cuda.get_device_properties(0).total_memory / 1024 ** 2:.0f}MB")
        else:
            device = torch.device("cpu")
            logging.info("使用CPU訓練")
        return device

    def _setup_cuda(self):
        """設置CUDA最佳化"""
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    def _setup_directories(self):
        """建立目錄結構"""
        self.log_dir = "training_logs"
        self.current_session = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_dir = os.path.join(self.log_dir, self.current_session)

        # 建立必要的目錄
        directories = [
            "episodes",
            "checkpoints",
            "summaries",
            "pretrain",
            "replay_analysis"
        ]

        for dir_name in directories:
            os.makedirs(os.path.join(self.session_dir, dir_name), exist_ok=True)

        self.analysis_dir = os.path.join(self.session_dir, "replay_analysis")

        logging.info(f"Created training directories in {self.session_dir}")

    async def initialize(self):
        """初始化訓練環境和代理"""
        try:
            # 初始化模型
            model = AlphaStarModel(self.model_config)
            model = model.to(self.device)

            # 初始化最佳化器
            optimizer = torch.optim.Adam(
                model.parameters(),
                lr=self.model_config.learning_rate,
                eps=1e-5
            )

            # 初始化代理
            self.agent = PPOAgent(
                model=model,
                optimizer=optimizer,
                device=self.device,
                model_config=self.model_config
            )

            # 初始化環境
            self.env = await self._create_env()

            logging.info("成功初始化環境和PPO代理")

        except Exception as e:
            logging.error(f"初始化錯誤: {str(e)}\n{traceback.format_exc()}")
            raise

    async def _create_env(self):
        """建立並配置環境"""
        try:
            env = create_env(self.env_config)
            # 驗證環境
            if not self._validate_env(env):
                raise ValueError("環境驗證失敗")
            return env
        except Exception as e:
            logging.error(f"建立環境時發生錯誤: {str(e)}")
            raise


    def _validate_env(self, env) -> bool:
        """驗證環境"""
        try:
            # 基本屬性驗證
            required_attrs = ['reset', 'step', 'close']
            if not all(hasattr(env, attr) for attr in required_attrs):
                return False

            # 驗證動作空間
            if not hasattr(env, 'action_spec'):
                return False

            # 驗證觀察空間
            if not hasattr(env, 'observation_spec'):
                return False

            return True
        except Exception:
            return False

    async def _validate_pretrain(self, trainer: PreTrainer, val_loader: DataLoader) -> PretrainValidationMetrics:
        """驗證預訓練效果"""
        try:
            # 使用驗證器進行驗證
            metrics = await self.validator.validate(self.model, val_loader)

            # 確保返回正確的指標對象
            if not isinstance(metrics, PretrainValidationMetrics):
                logging.error("驗證器返回了錯誤的指標類型")
                return PretrainValidationMetrics()

            return metrics

        except Exception as e:
            logging.error(f"預訓練驗證時發生錯誤: {str(e)}")
            return PretrainValidationMetrics()

    def _adjust_rl_hyperparameters(self, train_stats: Dict):
        """根據訓練結果調整RL超參數"""
        try:
            # 根據動作損失調整探索率
            if train_stats['action_loss'] < 0.5:
                self.model_config.exploration_rate *= 0.9
            else:
                self.model_config.exploration_rate = min(0.9, self.model_config.exploration_rate * 1.05)

            # 根據建造相關損失調整學習率
            build_loss = (train_stats['build_order_loss'] + train_stats['build_unit_loss']) / 2
            if build_loss < 0.3:
                self.model_config.learning_rate *= 1.1
            elif build_loss > 0.5:
                self.model_config.learning_rate *= 0.95

            # 根據值函數損失調整價值係數
            if train_stats['value_loss'] < 0.001:
                self.model_config.value_coef *= 1.1
            else:
                self.model_config.value_coef *= 0.95

            # 根據總體損失調整熵係數
            if train_stats['total_loss'] < 1.0:
                self.model_config.entropy_coef *= 0.95
            else:
                self.model_config.entropy_coef *= 1.05

            # 確保參數在合理範圍內
            self.model_config.exploration_rate = max(0.1, min(0.9, self.model_config.exploration_rate))
            self.model_config.learning_rate = max(1e-6, min(1e-3, self.model_config.learning_rate))
            self.model_config.value_coef = max(0.1, min(1.0, self.model_config.value_coef))
            self.model_config.entropy_coef = max(0.01, min(0.05, self.model_config.entropy_coef))

            logging.info(f"參數調整:\n"
                         f"探索率={self.model_config.exploration_rate:.3f}\n"
                         f"學習率={self.model_config.learning_rate:.6f}\n"
                         f"價值係數={self.model_config.value_coef:.3f}\n"
                         f"熵係數={self.model_config.entropy_coef:.3f}")

        except Exception as e:
            logging.error(f"調整超參數時發生錯誤: {str(e)}")

    def _setup_environment(self, use_display: bool = False):
        """設置環境變數"""
        if not use_display:
            # 關閉顯示模式
            os.environ['SDL_VIDEODRIVER'] = 'dummy'
            os.environ['SC2_HEADLESS'] = '1'
            if self.env:
                self.env._env.visualize = False
        else:
            # 開啟顯示模式
            if 'SDL_VIDEODRIVER' in os.environ:
                del os.environ['SDL_VIDEODRIVER']
            if 'SC2_HEADLESS' in os.environ:
                del os.environ['SC2_HEADLESS']
            if self.env:
                self.env._env.visualize = True

        # 更新環境設置
        if self.env:
            if hasattr(self.env, '_env'):
                self.env._env.window_size = (640, 480)
                self.env._env.window_location = (50, 50)

                # 根據模式設置其他參數
                if not use_display:
                    self.env._env.step_mul = 8  # 加快運行速度
                    self.env._env.realtime = False
                else:
                    self.env._env.step_mul = 1  # 正常速度
                    self.env._env.realtime = True

            logging.info(f"環境顯示模式已設置為: {'開啟' if use_display else '關閉'}")

    async def run_episode(self) -> Optional[EpisodeMetrics]:
        """運行一個訓練回合"""
        total_reward = 0
        step = 0
        episode_start_time = time.time()
        game_metrics = GameMetrics()
        prev_obs = None
        current_reward = 0
        action_history = []
        done = False

        try:
            # 環境重置
            timestep = await self.env.reset()
            if not timestep or not isinstance(timestep, (list, tuple)):
                raise ValueError("環境重置失敗")
            obs = timestep[0].observation

            while not done:
                step += 1
                # 處理觀察並選擇動作
                state = self._process_observation(obs)
                game_metrics.update(obs)

                # 檢查遊戲是否結束
                if timestep[0].last():
                    done = True
                    break

                # 選擇動作
                try:
                    with autocast(enabled=self.device.type == 'cuda'):
                        action = self.agent.select_action(
                            state,
                            obs['available_actions']
                        )
                    action_history.append(action.function)

                except Exception as e:
                    logging.error(f"選擇動作時發生錯誤: {str(e)}")
                    raise

                # 執行動作
                next_timestep = self.env.step([action])
                next_obs = next_timestep[0].observation
                current_reward = next_timestep[0].reward or 0

                # 計算獎勵
                reward = self.model_config.get_shaped_reward(
                    raw_reward=current_reward,
                    obs=next_obs,
                    prev_obs=obs
                )

                total_reward += reward
                prev_obs = obs
                timestep = next_timestep
                obs = next_obs

                if step % 100 == 0:
                    await self._monitor_resources()

            # 計算回合指標
            metrics = EpisodeMetrics(
                episode_id=len(self.logger.episodes) + 1,
                total_steps=step,
                total_reward=total_reward,
                win=current_reward > 0,
                avg_step_time=(time.time() - episode_start_time) / step,
                actions_taken=action_history,
                action_success_rate=self.agent.stats.get_stats_summary()['success_rates'],
                minerals_collected=game_metrics.resources['minerals'],
                vespene_collected=game_metrics.resources['vespene'],
                units_created=game_metrics.units['army'],
                units_lost=game_metrics.combat['units_lost'],
                structures_built=game_metrics.units['buildings'],
                gpu_metrics=await self._get_gpu_metrics(),
                game_metrics=game_metrics
            )

            return metrics

        except Exception as e:
            logging.error(f"回合執行錯誤: {str(e)}")
            return None

    async def _get_gpu_metrics(self) -> Dict:
        """獲取 GPU 指標"""
        try:
            if not torch.cuda.is_available():
                return {}

            # 基本 GPU 指標
            metrics = {
                'memory_allocated': torch.cuda.memory_allocated() / 1024 ** 2,
                'memory_cached': torch.cuda.memory_reserved() / 1024 ** 2,
                'max_memory_allocated': torch.cuda.max_memory_allocated() / 1024 ** 2
            }

            # 嘗試獲取更詳細的 GPU 指標
            try:
                import pynvml
                pynvml.nvmlInit()
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                info = pynvml.nvmlDeviceGetMemoryInfo(handle)

                # 添加額外的 GPU 指標
                metrics.update({
                    'total_memory': info.total / 1024 ** 2,
                    'used_memory': info.used / 1024 ** 2,
                    'free_memory': info.free / 1024 ** 2,
                    'device_utilization': pynvml.nvmlDeviceGetUtilizationRates(handle).gpu
                })
            except (ImportError, Exception) as e:
                logging.debug(f"無法獲取詳細 GPU 指標: {str(e)}")
                # 忽略錯誤，保持基本指標

            return metrics

        except Exception as e:
            logging.warning(f"獲取 GPU 指標時發生錯誤: {str(e)}")
            return {}

    def _process_observation(self, obs: dict) -> Dict[str, torch.Tensor]:
        """處理觀察數據"""
        try:
            # 處理標量特徵
            scalar_features = np.array(obs.get('player', [0] * 11), dtype=np.float32)
            scalar_tensor = torch.FloatTensor(scalar_features).unsqueeze(0).to(self.device)

            # 處理實體特徵
            entity_features = obs.get('feature_units', [])
            max_entities = 32
            entity_dim = 26
            entity_tensor = torch.zeros(1, max_entities, entity_dim).to(self.device)

            for i, unit in enumerate(entity_features[:max_entities]):
                if hasattr(unit, 'unit_type'):
                    entity_tensor[0, i] = torch.FloatTensor([
                                                                unit.unit_type / 100,
                                                                getattr(unit, 'alliance', 0) / 4,
                                                                getattr(unit, 'health', 0) / 100,
                                                                getattr(unit, 'shield', 0) / 100,
                                                                getattr(unit, 'energy', 0) / 100,
                                                                float(getattr(unit, 'is_selected', False))
                                                            ] + [0] * 20)

            # 處理空間特徵
            spatial_features = obs.get('feature_screen', np.zeros((27, 84, 84)))
            spatial_tensor = torch.FloatTensor(spatial_features).unsqueeze(0).to(self.device)

            return {
                'scalar': scalar_tensor,
                'entity': entity_tensor,
                'spatial': spatial_tensor
            }

        except Exception as e:
            logging.error(f"處理觀察數據時發生錯誤: {str(e)}")
            return {
                'scalar': torch.zeros(1, 11).to(self.device),
                'entity': torch.zeros(1, max_entities, entity_dim).to(self.device),
                'spatial': torch.zeros(1, 17, 84, 84).to(self.device)
            }

    async def _log_episode_info(self, episode_number: int, metrics: EpisodeMetrics):
        """記錄回合資訊"""
        try:
            # 更新統計資訊
            self.stats.episode_rewards.append(metrics.total_reward)
            self.stats.episode_lengths.append(metrics.total_steps)
            self.stats.win_rates.append(1.0 if metrics.win else 0.0)

            # 記錄到日誌
            logging.info(
                f"Episode {episode_number} - "
                f"Reward: {metrics.total_reward:.2f}, "
                f"Steps: {metrics.total_steps}, "
                f"Win: {metrics.win}, "
                f"Units Created: {metrics.units_created}, "
                f"Units Lost: {metrics.units_lost}"
            )

            # 更新最佳獎勵
            if metrics.total_reward > self.best_reward:
                self.best_reward = metrics.total_reward
                self.best_episode = episode_number
                logging.info(f"新的最佳獎勵: {self.best_reward:.2f}")

        except Exception as e:
            logging.error(f"記錄回合資訊時發生錯誤: {str(e)}")

    async def pretrain(self):
        """執行預訓練"""
        try:
            self._setup_environment(use_display=False)
            logging.info("開始預訓練流程...")

            # 檢查重播目錄
            replay_dir = Path(self.pretrain_config.replay_dir)
            replay_dir.mkdir(parents=True, exist_ok=True)

            # 收集和處理重播
            replay_count = await self._collect_replays()
            if replay_count == 0:
                raise ValueError("沒有可用的重播檔案")

            # 初始化預訓練器
            trainer = PreTrainer(
                model=self.model,
                config=self.pretrain_config,
                device=self.device
            )

            # 最佳損失追蹤
            best_loss = float('inf')
            best_state = None

            for epoch in range(self.pretrain_config.num_epochs):
                try:
                    # 訓練一個 epoch
                    train_stats = await trainer.train_epoch(self.train_loader)

                    # 檢查是否有改善
                    if train_stats['total_loss'] < best_loss:
                        best_loss = train_stats['total_loss']
                        best_state = self.model.state_dict()
                        await self._save_checkpoint(f'pretrain_best_epoch_{epoch + 1}')
                        logging.info(f"發現新的最佳模型，總損失: {best_loss:.4f}")

                    # 調整超參數
                    self._adjust_rl_hyperparameters(train_stats)

                    # 每10個epoch保存一次檢查點和統計資料
                    if (epoch + 1) % 10 == 0:
                        await self._save_checkpoint(f'pretrain_epoch_{epoch + 1}')
                        await self._save_pretrain_stats(trainer.get_stats())
                        await self._save_supervised_results(epoch + 1)

                    # 記錄訓練進度
                    if (epoch + 1) % 10 == 0:
                        logging.info(f"預訓練進度: {epoch + 1}/{total_epochs}, "
                                     f"當前損失: {train_stats['total_loss']:.4f}, "
                                     f"最佳損失: {best_loss:.4f}")

                except Exception as e:
                    logging.error(f"預訓練 epoch {epoch + 1} 發生錯誤: {str(e)}")
                    if epoch == total_epochs - 1:
                        break
                    continue

                except Exception as e:
                    logging.error(f"預訓練 epoch {epoch + 1} 發生錯誤: {str(e)}")
                    if epoch == self.pretrain_config.num_epochs - 1:
                        break
                    continue

            # 處理預訓練結果
            if best_state is not None:
                self.pretrained_state = best_state
                logging.info("使用最佳模型狀態進行知識遷移")
            else:
                self.pretrained_state = self.model.state_dict()
                logging.info("使用最終模型狀態進行知識遷移")

            if FLAGS.freeze_pretrained:
                self.model.freeze_pretrained_layers()
                logging.info("已凍結預訓練層")
            else:
                self.model.transfer_pretrained_knowledge(self.pretrained_state)
                logging.info("預訓練知識已遷移到強化學習模型")

            await self._save_pretrain_stats(trainer.get_stats())
            logging.info(f"預訓練完成，最佳損失: {best_loss:.4f}")

        except Exception as e:
            logging.error(f"預訓練過程中發生錯誤: {str(e)}\n{traceback.format_exc()}")
            raise

        finally:
            await self._cleanup_resources()

    async def _save_supervised_results(self, epoch: int):
        try:
            results = {
                'supervised_knowledge': self.supervised_knowledge,
                'model_embeddings': {
                    'strategic': self.model.get_strategic_embeddings(),
                    'unit': self.model.get_unit_embeddings()
                },
                'epoch': epoch,
                'timestamp': datetime.now().isoformat()
            }

            save_path = os.path.join(
                self.session_dir,
                f"supervised_results_epoch_{epoch}.pt"
            )
            torch.save(results, save_path)
            logging.info(f"已保存監督學習結果到 {save_path}")

        except Exception as e:
            logging.error(f"保存監督學習結果時發生錯誤: {str(e)}")

    async def train(self):
        """執行訓練循環"""
        self._setup_environment(use_display=True)
        consecutive_errors = 0
        max_consecutive_errors = 3
        error_cooldown = 5  # 錯誤後等待時間(秒)

        try:
            # 如果有預訓練結果，確保載入
            if hasattr(self, 'pretrained_state'):
                self.model.transfer_pretrained_knowledge(self.pretrained_state)
                logging.info("已載入預訓練知識")

            # 設置及創建環境
            try:
                self._setup_environment(use_display=True)
                if self.env is None:
                    self.env = create_env(self.env_config)
                if self.env is None:
                    raise ValueError("環境創建失敗")
            except Exception as env_error:
                logging.error(f"創建環境時發生錯誤: {str(env_error)}")
                raise

            logging.info("開始訓練...")
            await self._cleanup_resources()

            # 初始化統計資訊
            stats = {
                'total_games': 0,
                'wins': 0,
                'losses': 0,
                'win_rate': 0.0,
                'total_rewards': 0.0,
                'avg_reward': 0.0,
                'best_reward': float('-inf'),
                'start_time': datetime.now().isoformat(),
            }

            while True:  # 持續訓練直到手動中斷
                try:
                    # 檢查資源使用狀況
                    await self._monitor_resources()

                    stats['total_games'] += 1
                    logging.info(f"開始遊戲 {stats['total_games']}")
                    # 執行一場遊戲
                    metrics = await self.run_episode()

                    if metrics:
                        # 重置錯誤計數
                        consecutive_errors = 0

                        # 更新統計
                        if metrics.win:
                            stats['wins'] += 1
                        else:
                            stats['losses'] += 1

                        stats['win_rate'] = stats['wins'] / stats['total_games']
                        stats['total_rewards'] += metrics.total_reward
                        stats['avg_reward'] = stats['total_rewards'] / stats['total_games']
                        stats['best_reward'] = max(stats['best_reward'], metrics.total_reward)

                        # 自適應調整模型
                        await self._adapt_model_parameters(metrics)

                        # 記錄和保存回合資訊
                        await self._log_episode_info(stats['total_games'], metrics)
                        await self._save_episode_json(stats['total_games'], metrics)

                        # 定期輸出統計和保存進度
                        if stats['total_games'] % 10 == 0:
                            logging.info(
                                f"訓練統計 - "
                                f"總場數: {stats['total_games']}, "
                                f"勝率: {stats['win_rate']:.2%}, "
                                f"平均獎勵: {stats['avg_reward']:.2f}, "
                                f"最佳獎勵: {stats['best_reward']:.2f}"
                            )

                            # 驗證並調整預訓練知識遷移
                            await self._validate_and_adjust_transfer()

                            # 保存檢查點
                            await self._save_checkpoint(f"checkpoint_{stats['total_games']}")
                            await self._log_training_summary()
                            await self._cleanup_resources()

                    else:
                        consecutive_errors += 1
                        logging.warning(f"遊戲 {stats['total_games']} 執行失敗 (連續錯誤: {consecutive_errors})")

                        if consecutive_errors >= max_consecutive_errors:
                            logging.error(f"達到最大連續錯誤次數 ({max_consecutive_errors})，正在重新初始化訓練環境")
                            await self._reinitialize_training()
                            consecutive_errors = 0
                            await asyncio.sleep(error_cooldown)
                        else:
                            await asyncio.sleep(error_cooldown)

                    await asyncio.sleep(1)

                except KeyboardInterrupt:
                    logging.info(f"訓練被使用者中斷，最終統計：\n"
                                 f"總場數: {stats['total_games']}\n"
                                 f"勝率: {stats['win_rate']:.2%}\n"
                                 f"平均獎勵: {stats['avg_reward']:.2f}\n"
                                 f"最佳獎勵: {stats['best_reward']:.2f}")
                    await self._save_checkpoint("interrupted")
                    break

                except Exception as e:
                    logging.error(f"訓練過程發生錯誤: {str(e)}\n{traceback.format_exc()}")
                    consecutive_errors += 1

                    if consecutive_errors >= max_consecutive_errors:
                        logging.error("連續錯誤次數過多，正在保存狀態並重新初始化")
                        await self._save_checkpoint("error_recovery")
                        await self._reinitialize_training()
                        consecutive_errors = 0

                    await asyncio.sleep(error_cooldown)

        finally:
            # 保存最終統計
            try:
                stats['end_time'] = datetime.now().isoformat()
                stats_path = os.path.join(self.session_dir, "final_stats.json")
                with open(stats_path, 'w', encoding='utf-8') as f:
                    json.dump(stats, f, indent=2, ensure_ascii=False)
                logging.info("已保存最終統計資訊")

            except Exception as save_error:
                logging.error(f"保存最終統計時發生錯誤: {str(save_error)}")

            # 關閉環境
            if self.env:
                try:
                    self.env.close()
                    logging.info("已關閉訓練環境")
                except Exception as close_error:
                    logging.error(f"關閉環境時發生錯誤: {str(close_error)}")

            # 最終資源清理
            try:
                await self.cleanup()
                logging.info("已完成最終清理工作")
            except Exception as cleanup_error:
                logging.error(f"最終清理時發生錯誤: {str(cleanup_error)}")

    async def _collect_replays(self):
        """收集重播資料並提取監督學習知識"""
        try:
            logging.info("開始從 Battle.net 收集重播資料...")

            # 檢查存儲狀況
            replay_count, available_space = await self._check_replay_storage()

            # 如果重播數量不足
            if replay_count < self.pretrain_config.min_replay_count:
                # 初始化爬蟲
                scraper = BattleNetScraper(self.pretrain_config.battlenet_config)
                # 收集和分析
                await scraper.collect_and_analyze()

            # 分析重播並提取監督學習知識
            self.replay_analyzer = ReplayAnalyzer(self.pretrain_config.replay_dir)
            replay_analysis = await self.replay_analyzer.process_replays()

            if replay_count > 0:
                # 從重播中提取監督學習知識
                self.supervised_knowledge = {
                    'state_action_pairs': self.replay_analyzer.supervised_data['state_action_pairs'],
                    'build_order_sequences': self.replay_analyzer.supervised_data['build_order_sequences'],
                    'camera_movements': self.replay_analyzer.supervised_data['camera_movements'],
                    'strategic_embeddings': self.replay_analyzer.supervised_data['strategic_embeddings'],
                    'unit_embeddings': self.replay_analyzer.supervised_data['entity_embeddings'],
                    'game_phase_data': {
                        'early_game': self.replay_analyzer.game_phase_data['early_game'],
                        'mid_game': self.replay_analyzer.game_phase_data['mid_game'],
                        'late_game': self.replay_analyzer.game_phase_data['late_game']
                    }
                }

                # 使用監督學習知識初始化模型
                self.model.initialize_from_supervised_knowledge(self.supervised_knowledge)
                logging.info("已從重播提取監督學習知識並初始化模型")

            # 儲存分析結果和監督學習知識
            await self._save_analysis_results(replay_analysis)
            await self._save_supervised_results(0)  # 保存初始監督學習結果

            # 建立資料集
            await self._create_dataset_from_analysis(replay_analysis)

            return len(replay_analysis)

        except Exception as e:
            logging.error(f"收集重播失敗: {str(e)}")
            raise

    async def _check_replay_storage(self) -> Tuple[int, int]:
        """檢查重播存儲狀況"""
        try:
            replay_dir = Path(self.pretrain_config.replay_dir)
            replay_count = len(list(replay_dir.glob("*.SC2Replay")))

            import shutil
            total, used, free = shutil.disk_usage(str(replay_dir))
            available_space = free  # 可用空間(bytes)

            logging.info(f"當前重播數量: {replay_count}")
            logging.info(f"可用儲存空間: {available_space / 1024 ** 3:.2f}GB")

            return replay_count, available_space

        except Exception as e:
            logging.error(f"檢查存儲狀況時發生錯誤: {str(e)}")
            return 0, 1024 * 1024 * 1024 * 10

    async def _save_analysis_results(self, replay_analysis: List[Dict]):
        """保存分析結果"""
        try:
            results_path = os.path.join(self.analysis_dir, "analysis_results.json")
            async with aiofiles.open(results_path, 'w', encoding='utf-8') as f:
                await f.write(json.dumps(replay_analysis, indent=2, ensure_ascii=False))

            summary_path = os.path.join(self.analysis_dir, "analysis_summary.json")
            async with aiofiles.open(summary_path, 'w', encoding='utf-8') as f:
                summary = await self.replay_analyzer.get_analysis_summary()
                await f.write(json.dumps(summary, indent=2, ensure_ascii=False))

            await self._update_training_metrics(replay_analysis)

            logging.info(f"分析結果已保存到 {self.analysis_dir}")

        except Exception as e:
            logging.error(f"保存分析結果時發生錯誤: {str(e)}")
            raise

    async def _log_training_summary(self):
        """記錄訓練摘要"""
        try:
            # 創建摘要目錄
            summary_dir = os.path.join(self.session_dir, "summaries")
            os.makedirs(summary_dir, exist_ok=True)

            # 獲取當前時間戳
            timestamp = datetime.now().isoformat()

            # 準備摘要數據
            summary = {
                "timestamp": timestamp,
                "training_stats": {
                    "total_games": len(self.logger.episodes),
                    "wins": sum(1 for ep in self.logger.episodes if ep.win),
                    "losses": sum(1 for ep in self.logger.episodes if not ep.win),
                    "win_rate": sum(1 for ep in self.logger.episodes if ep.win) / max(len(self.logger.episodes), 1),
                    "avg_reward": np.mean(
                        [ep.total_reward for ep in self.logger.episodes]) if self.logger.episodes else 0,
                    "best_reward": max((ep.total_reward for ep in self.logger.episodes), default=float('-inf')),
                    "avg_episode_length": np.mean(
                        [ep.total_steps for ep in self.logger.episodes]) if self.logger.episodes else 0
                },
                "model_stats": {
                    "exploration_rate": self.model_config.exploration_rate,
                    "learning_rate": self.model_config.learning_rate,
                    "value_coef": self.model_config.value_coef,
                    "entropy_coef": self.model_config.entropy_coef
                },
                "performance_metrics": {
                    "avg_step_time": np.mean(
                        [ep.avg_step_time for ep in self.logger.episodes]) if self.logger.episodes else 0,
                    "memory_usage": {
                        "current": torch.cuda.memory_allocated() / 1024 ** 2 if torch.cuda.is_available() else 0,
                        "peak": torch.cuda.max_memory_allocated() / 1024 ** 2 if torch.cuda.is_available() else 0
                    }
                }
            }

            # 儲存摘要
            summary_path = os.path.join(summary_dir, f"training_summary_{timestamp}.json")

            async with aiofiles.open(summary_path, 'w', encoding='utf-8') as f:
                await f.write(json.dumps(summary, indent=2, ensure_ascii=False))

            logging.info(f"訓練摘要已保存至 {summary_path}")

        except Exception as e:
            logging.error(f"記錄訓練摘要時發生錯誤: {str(e)}")

    async def _update_training_metrics(self, replay_analysis: List[Dict]):
        """更新訓練指標"""
        try:
            if not replay_analysis:
                return

            # 獲取分析統計
            stats = (await self.replay_analyzer.get_analysis_summary())['stats']

            # 更新訓練指標
            if not hasattr(self.stats, 'replays'):
                self.stats.replays = {}

            self.stats.replays.update({
                'total_analyzed': stats['total_replays'],
                'successful_analysis': stats['successful_analysis'],
                'avg_game_length': stats.get('avg_game_length', 0),
                'maps_distribution': stats.get('maps_played', {}),
                'races_distribution': stats.get('races_distribution', {})
            })

            # 計算額外的指標
            if stats['total_replays'] > 0:
                success_rate = (stats['successful_analysis'] / stats['total_replays']) * 100
                self.stats.replays['success_rate'] = f"{success_rate:.2f}%"

            # 保存詳細指標
            metrics_path = os.path.join(self.session_dir, "training_metrics.json")
            async with aiofiles.open(metrics_path, 'w', encoding='utf-8') as f:
                # 轉換 numpy 數據類型為 Python 原生類型
                stats_dict = self._convert_numpy_types(vars(self.stats))
                await f.write(json.dumps(stats_dict, indent=2, ensure_ascii=False))

            logging.info(f"已更新訓練指標 - 成功分析 {stats['successful_analysis']} 個重播")

        except Exception as e:
            logging.error(f"更新訓練指標時發生錯誤: {str(e)}")

    def _convert_numpy_types(self, obj):
        """轉換 numpy 數據類型為 Python 原生類型"""
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.bool_):
            return bool(obj)
        elif isinstance(obj, dict):
            return {str(k): self._convert_numpy_types(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [self._convert_numpy_types(x) for x in obj]
        return obj

    async def _create_dataset_from_analysis(self, replay_analysis: List[Dict]):
        """從分析結果建立資料集"""
        try:
            dataset = await SC2ReplayDataset.create(
                self.pretrain_config.replay_dir,
                self.pretrain_config.cache_dir,
                num_workers=self.pretrain_config.num_workers
            )

            if len(dataset) == 0:
                raise ValueError("資料集為空")

            train_dataset, val_dataset = await dataset.split_train_val(
                self.pretrain_config.val_ratio
            )

            # 儲存資料集統計
            dataset_stats = {
                'total_samples': len(dataset),
                'train_samples': len(train_dataset),
                'val_samples': len(val_dataset),
                'dataset_stats': await dataset.get_statistics(),
                'analysis_summary': await self.replay_analyzer.get_analysis_summary()
            }

            # 儲存統計資訊
            stats_path = os.path.join(self.analysis_dir, "dataset_stats.json")
            async with aiofiles.open(stats_path, 'w', encoding='utf-8') as f:
                await f.write(json.dumps(dataset_stats, indent=2, ensure_ascii=False))

            logging.info(f"資料集建立完成，共 {len(dataset)} 個樣本")

            # 建立資料載入器
            self.train_loader, self.val_loader = await self._create_data_loaders(
                train_dataset,
                val_dataset
            )

        except Exception as e:
            logging.error(f"建立資料集時發生錯誤: {str(e)}")
            raise

    async def _save_checkpoint(self, name: str):
        """保存檢查點"""
        try:
            checkpoint_path = os.path.join(self.session_dir, "checkpoints", f"{name}.pt")

            checkpoint = {
                'epoch': len(self.logger.episodes),
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.agent.optimizer.state_dict() if self.agent else None,
                'best_reward': self.best_reward,
                'best_pretrain_score': self.best_pretrain_score,
                'pretrain_metrics': [m.to_dict() for m in self.stats.pretrain_metrics],
                'model_config': self.model_config,
                'env_config': self.env_config,
                'pretrain_config': self.pretrain_config,
                'stats': vars(self.stats),
                'timestamp': datetime.now().isoformat()
            }

            # 確保目錄存在
            os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

            # 保存檢查點
            torch.save(checkpoint, checkpoint_path)
            logging.info(f"保存檢查點到 {checkpoint_path}")

        except Exception as e:
            logging.error(f"保存檢查點失敗: {str(e)}")

    async def _save_pretrain_stats(self, trainer_stats: Dict):
        """保存預訓練統計資訊"""
        try:
            stats = {
                'training_progress': {
                    'total_epochs': len(trainer_stats['epoch_stats']) if 'epoch_stats' in trainer_stats else 0,
                    'best_loss': trainer_stats.get('best_loss', float('inf')),
                    'early_stopped': trainer_stats.get('early_stopped', False)
                },
                'loss_metrics': {
                    'action_loss': trainer_stats.get('action_loss', 0.0) or 0.0,
                    'value_loss': trainer_stats.get('value_loss', 0.0) or 0.0,
                    'build_order_loss': trainer_stats.get('build_order_loss', 0.0) or 0.0,
                    'build_unit_loss': trainer_stats.get('build_unit_loss', 0.0) or 0.0,
                    'resource_loss': trainer_stats.get('resource_loss', 0.0) or 0.0,
                    'exploration_loss': trainer_stats.get('exploration_loss', 0.0) or 0.0,
                    'combat_loss': trainer_stats.get('combat_loss', 0.0) or 0.0,
                    'tech_loss': trainer_stats.get('tech_loss', 0.0) or 0.0,
                    'economy_loss': trainer_stats.get('economy_loss', 0.0) or 0.0,
                    'army_comp_loss': trainer_stats.get('army_comp_loss', 0.0) or 0.0,
                    'total_loss': trainer_stats.get('total_loss', 0.0) or 0.0
                },
                'timestamp': datetime.now().isoformat()
            }

            # 確保所有數值都是有效的
            for category in stats['loss_metrics']:
                if np.isnan(stats['loss_metrics'][category]):
                    stats['loss_metrics'][category] = 0.0

            # 保存統計資訊
            stats_path = os.path.join(self.session_dir, "pretrain", "pretrain_stats.json")
            os.makedirs(os.path.dirname(stats_path), exist_ok=True)

            async with aiofiles.open(stats_path, 'w', encoding='utf-8') as f:
                await f.write(json.dumps(stats, indent=2, ensure_ascii=False))

            logging.info(f"預訓練統計資訊已保存到 {stats_path}")

        except Exception as e:
            logging.error(f"保存預訓練統計資訊時發生錯誤: {str(e)}")

    async def _create_data_loaders(
            self,
            train_dataset,
            val_dataset
    ) -> Tuple[DataLoader, DataLoader]:
        """建立資料載入器"""
        try:
            num_workers = min(
                self.pretrain_config.num_workers,
                os.cpu_count() or 1
            )

            train_loader = DataLoader(
                train_dataset,
                batch_size=self.pretrain_config.batch_size,
                shuffle=True,
                num_workers=num_workers,
                pin_memory=True,
                drop_last=True,
                collate_fn=SC2ReplayDataset.collate_fn
            )

            val_loader = DataLoader(
                val_dataset,
                batch_size=self.pretrain_config.batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=True,
                drop_last=False,
                collate_fn=SC2ReplayDataset.collate_fn
            )

            return train_loader, val_loader

        except Exception as e:
            logging.error(f"建立資料載入器時發生錯誤: {str(e)}")
            raise

    async def _monitor_resources(self):
        """監控資源使用情況"""
        try:
            cpu_percent = psutil.cpu_percent()
            memory = psutil.Process().memory_info()
            memory_percent = psutil.Process().memory_percent()

            # GPU 資源監控
            gpu_metrics = await self._get_gpu_metrics()

            self.stats.memory_usage.append({
                'cpu_percent': cpu_percent,
                'memory_rss': memory.rss / 1024 ** 2,
                'memory_percent': memory_percent,
                'gpu_metrics': gpu_metrics
            })

            if memory_percent > 80:
                await self._cleanup_resources()

        except Exception as e:
            logging.warning(f"監控資源時發生錯誤: {str(e)}")

    async def _reinitialize_training(self):
        """重新初始化訓練環境"""
        try:
            # 清理現有資源
            await self.cleanup()

            # 重新初始化
            await self.initialize()

            # 重新載入預訓練知識
            if hasattr(self, 'pretrained_state'):
                self.model.transfer_pretrained_knowledge(self.pretrained_state)
                logging.info("重新載入預訓練知識")

            logging.info("訓練環境已重新初始化")

        except Exception as e:
            logging.error(f"重新初始化失敗: {str(e)}")
            raise

    async def cleanup(self):
        """清理和關閉資源"""
        try:
            # 關閉環境
            if self.env:
                self.env.close()

            # 清理 GPU 記憶體
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # 觸發垃圾回收
            gc.collect()

            logging.info("資源清理完成")

        except Exception as e:
            logging.error(f"清理資源時發生錯誤: {str(e)}")

    async def _cleanup_resources(self):
        """清理資源"""
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
            logging.info("資源已清理")
        except Exception as e:
            logging.error(f"清理資源時發生錯誤: {str(e)}")

    async def _adapt_model_parameters(self, metrics):
        """根據指標調整模型參數"""
        try:
            if isinstance(metrics, PretrainValidationMetrics):
                # 預訓練階段的參數調整
                if metrics.strategic_score > 0.7:
                    self.model_config.exploration_rate *= 0.95
                elif metrics.strategic_score > 0.5:
                    self.model_config.exploration_rate *= 0.98
                else:
                    self.model_config.exploration_rate = min(0.9, self.model_config.exploration_rate * 1.1)

                if metrics.resource_efficiency > 0.7:
                    self.model_config.learning_rate *= 1.05
                elif metrics.resource_efficiency < 0.3:
                    self.model_config.learning_rate *= 0.95

                if metrics.combat_effectiveness > 0.6:
                    self.model_config.value_coef *= 1.05
                else:
                    self.model_config.value_coef *= 0.95

                if metrics.build_order_coherence > 0.7:
                    self.model_config.entropy_coef *= 0.95
                else:
                    self.model_config.entropy_coef *= 1.05

                logging.info(
                    f"預訓練參數調整:\n"
                    f"探索率={self.model_config.exploration_rate:.3f}\n"
                    f"學習率={self.model_config.learning_rate:.6f}\n"
                    f"價值係數={self.model_config.value_coef:.3f}\n"
                    f"熵係數={self.model_config.entropy_coef:.3f}"
                )

            elif isinstance(metrics, EpisodeMetrics):
                # 訓練階段的參數調整
                if metrics.win:
                    self.model_config.exploration_rate *= 0.995
                    self.model_config.learning_rate *= 1.05
                else:
                    self.model_config.exploration_rate = min(0.9, self.model_config.exploration_rate * 1.005)
                    self.model_config.learning_rate *= 0.995

                # 根據獎勵調整
                if metrics.total_reward > self.best_reward:
                    self.model_config.value_coef *= 1.01
                    self.model_config.entropy_coef *= 0.99
                else:
                    self.model_config.value_coef *= 0.99
                    self.model_config.entropy_coef *= 1.01

                # 根據單位表現調整
                if metrics.units_created > metrics.units_lost:
                    self.model_config.learning_rate *= 1.02
                else:
                    self.model_config.learning_rate *= 0.98

                logging.info(
                    f"訓練參數調整:\n"
                    f"探索率={self.model_config.exploration_rate:.3f}\n"
                    f"學習率={self.model_config.learning_rate:.6f}\n"
                    f"價值係數={self.model_config.value_coef:.3f}\n"
                    f"熵係數={self.model_config.entropy_coef:.3f}"
                )

        except Exception as e:
            logging.error(f"調整模型參數時發生錯誤: {str(e)}")

    async def _validate_and_adjust_transfer(self):
        """驗證並調整預訓練知識遷移"""
        try:
            # 計算最近的表現指標
            recent_episodes = self.logger.episodes[-10:]
            if not recent_episodes:
                return

            avg_reward = np.mean([ep.total_reward for ep in recent_episodes])
            win_rate = np.mean([1 if ep.win else 0 for ep in recent_episodes])

            # 根據表現調整遷移比例
            if win_rate < 0.3:  # 表現不佳時增加預訓練知識的影響
                self.model.transfer_ratio = min(0.9, self.model.transfer_ratio * 1.1)
            elif win_rate > 0.7:  # 表現良好時減少預訓練知識的影響
                self.model.transfer_ratio = max(0.3, self.model.transfer_ratio * 0.9)

            # 動態調整凍結層
            if FLAGS.freeze_pretrained:
                if avg_reward < self.best_reward * 0.8:  # 表現顯著下降時
                    self.model.unfreeze_all_layers()
                    logging.info("解凍所有預訓練層以提升適應性")
                elif avg_reward > self.best_reward:  # 達到新的最佳表現時
                    self.model.freeze_pretrained_layers()
                    logging.info("凍結預訓練層以保持穩定性")

        except Exception as e:
            logging.error(f"驗證和調整知識遷移時發生錯誤: {str(e)}")

    async def _save_episode_json(self, episode_number: int, metrics: EpisodeMetrics):
        """儲存回合資訊到JSON檔案"""
        try:
            # 準備儲存資料
            episode_data = {
                'episode_number': episode_number,
                'timestamp': datetime.now().isoformat(),
                'metrics': {
                    'total_reward': float(metrics.total_reward),
                    'total_steps': metrics.total_steps,
                    'win': metrics.win,
                    'units_created': metrics.units_created,
                    'units_lost': metrics.units_lost,
                    'structures_built': metrics.structures_built,
                    'minerals_collected': metrics.minerals_collected,
                    'vespene_collected': metrics.vespene_collected
                }
            }

            # 如果有 GPU 指標，也加入
            if metrics.gpu_metrics:
                episode_data['gpu_metrics'] = metrics.gpu_metrics

            # 確保目錄存在
            episodes_dir = os.path.join(self.session_dir, "episodes")
            os.makedirs(episodes_dir, exist_ok=True)

            # 儲存檔案
            file_path = os.path.join(episodes_dir, f"episode_{episode_number}.json")

            async with aiofiles.open(file_path, 'w', encoding='utf-8') as f:
                await f.write(json.dumps(episode_data, indent=2, ensure_ascii=False))

            logging.debug(f"已儲存回合 {episode_number} 的資訊到 {file_path}")

        except Exception as e:
            logging.error(f"儲存回合資訊時發生錯誤: {str(e)}")

    async def load_checkpoint(self, checkpoint_path: str) -> int:
        """載入檢查點"""
        try:
            logging.info(f"正在載入檢查點: {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location=self.device)

            # 載入模型權重
            self.model.load_state_dict(checkpoint['model_state_dict'])

            # 如果有優化器狀態,也載入
            if 'optimizer_state_dict' in checkpoint:
                self.agent.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

            # 如果有學習率調度器狀態,也載入
            if 'scheduler_state_dict' in checkpoint and self.agent.scheduler:
                self.agent.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

            # 載入其他統計資訊
            if 'stats' in checkpoint:
                self.stats = checkpoint['stats']

            start_episode = checkpoint.get('episode', 0)

            logging.info(f"成功載入檢查點,從 episode {start_episode} 開始")
            return start_episode

        except Exception as e:
            logging.error(f"載入檢查點時發生錯誤: {str(e)}")
            return 0

async def main(argv):
    try:
        # 建立訓練管理器
        if FLAGS.config:
            manager = TrainingManager(FLAGS.config)
        else:
            manager = TrainingManager()

        # 初始化
        await manager.initialize()

        # 載入檢查點
        start_episode = 0
        if FLAGS.checkpoint:
            start_episode = await manager.load_checkpoint(FLAGS.checkpoint)

        # 執行預訓練
        if FLAGS.pretrain:
            await manager.pretrain()

        # 執行訓練
        if not FLAGS.collect_only:
            await manager.train()

    except Exception as e:
        logging.error(f"致命錯誤: {str(e)}\n{traceback.format_exc()}")
        sys.exit(1)

if __name__ == "__main__":
    app.run(lambda argv: asyncio.run(main(argv)))