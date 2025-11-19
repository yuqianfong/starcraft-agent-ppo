import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Dict, Optional, Tuple
import logging
import os
import gc
import glob
import time
import json
import traceback
from tqdm import tqdm
import numpy as np
from datetime import datetime
from torch.cuda.amp import GradScaler, autocast
from .pretrain_config import PretrainConfig


# 在PreTrainer類前加入GameLossCalculator
class GameLossCalculator(nn.Module):
    def __init__(self, device: torch.device):
        super().__init__()
        self.device = device

        # 損失函數權重
        self.resource_weight = 0.05
        self.exploration_weight = 0.1
        self.combat_weight = 0.15
        self.tech_weight = 0.1
        self.economy_weight = 0.15
        self.army_comp_weight = 0.1

        # 定義各種損失函數
        self.mse_loss = nn.MSELoss(reduction='mean')
        self.bce_loss = nn.BCEWithLogitsLoss(reduction='mean')
    def _normalize_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        """標準化張量，避免極端值"""
        with torch.no_grad():
            mean = tensor.mean()
            std = tensor.std() + 1e-8
            normalized = (tensor - mean) / std
            # 裁剪極端值
            normalized = torch.clamp(normalized, -10, 10)
            return normalized
    def calculate_resource_loss(self, predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """計算資源收集損失"""
        # 基於收集速率和效率計算損失
        collection_rate_loss = self.mse_loss(
            predicted['collection_rate'],
            target['collection_rate']
        )

        # 計算資源平衡損失
        resource_balance_loss = self.mse_loss(
            predicted['resource_ratio'],
            target['resource_ratio']
        )

        # 工人分配效率損失
        worker_efficiency_loss = self.bce_loss(
            predicted['worker_allocation'],
            target['worker_allocation']
        )

        return (collection_rate_loss + resource_balance_loss + worker_efficiency_loss) / 3

    def calculate_exploration_loss(self, predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """計算地圖探索損失"""
        # 視野覆蓋損失
        vision_loss = self.mse_loss(
            predicted['vision_map'],
            target['vision_map']
        )

        # 斥候單位位置損失
        scout_position_loss = self.mse_loss(
            predicted['scout_positions'],
            target['scout_positions']
        )

        # 探索效率損失
        exploration_efficiency_loss = self.bce_loss(
            predicted['exploration_coverage'],
            target['exploration_coverage']
        )

        return (vision_loss + scout_position_loss + exploration_efficiency_loss) / 3

    def calculate_combat_loss(self, predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """計算戰鬥損失"""
        # 單位微操損失
        micro_loss = self.mse_loss(
            predicted['unit_commands'],
            target['unit_commands']
        )

        # 戰鬥效率損失
        efficiency_loss = self.mse_loss(
            predicted['combat_metrics'],
            target['combat_metrics']
        )

        # 單位定位損失
        positioning_loss = self.mse_loss(
            predicted['unit_positions'],
            target['unit_positions']
        )

        return (micro_loss + efficiency_loss + positioning_loss) / 3

    def calculate_tech_loss(self, predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """計算科技發展損失"""
        # 科技樹進程損失
        tech_tree_loss = self.bce_loss(
            predicted['tech_progress'],
            target['tech_progress']
        )

        # 升級時機損失
        upgrade_timing_loss = self.mse_loss(
            predicted['upgrade_timings'],
            target['upgrade_timings']
        )

        # 研發優先級損失
        research_priority_loss = self.mse_loss(
            predicted['research_priorities'],
            target['research_priorities']
        )

        return (tech_tree_loss + upgrade_timing_loss + research_priority_loss) / 3

    def calculate_economy_loss(self, predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """計算經濟發展損失"""
        # 基地擴張損失
        expansion_loss = self.mse_loss(
            predicted['expansion_timings'],
            target['expansion_timings']
        )

        # 生產設施佈局損失
        facility_loss = self.mse_loss(
            predicted['facility_placement'],
            target['facility_placement']
        )

        # 經濟效率損失
        economy_efficiency_loss = self.mse_loss(
            predicted['economy_metrics'],
            target['economy_metrics']
        )

        return (expansion_loss + facility_loss + economy_efficiency_loss) / 3

    def calculate_army_composition_loss(self, predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """計算部隊組成損失"""
        # 單位比例損失
        unit_ratio_loss = self.mse_loss(
            predicted['unit_ratios'],
            target['unit_ratios']
        )

        # 反制單位選擇損失
        counter_unit_loss = self.bce_loss(
            predicted['counter_choices'],
            target['counter_choices']
        )

        # 部隊強度平衡損失
        army_balance_loss = self.mse_loss(
            predicted['army_balance'],
            target['army_balance']
        )

        return (unit_ratio_loss + counter_unit_loss + army_balance_loss) / 3

    def forward(self, predicted_state: Dict[str, torch.Tensor],
                target_state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """計算所有遊戲相關損失"""
        # 計算各項損失
        resource_loss = self.calculate_resource_loss(
            predicted_state,
            target_state
        ) * self.resource_weight

        exploration_loss = self.calculate_exploration_loss(
            predicted_state,
            target_state
        ) * self.exploration_weight

        combat_loss = self.calculate_combat_loss(
            predicted_state,
            target_state
        ) * self.combat_weight

        tech_loss = self.calculate_tech_loss(
            predicted_state,
            target_state
        ) * self.tech_weight

        economy_loss = self.calculate_economy_loss(
            predicted_state,
            target_state
        ) * self.economy_weight

        army_comp_loss = self.calculate_army_composition_loss(
            predicted_state,
            target_state
        ) * self.army_comp_weight

        # 返回所有損失
        return {
            'resource_loss': resource_loss.item(),
            'exploration_loss': exploration_loss.item(),
            'combat_loss': combat_loss.item(),
            'tech_loss': tech_loss.item(),
            'economy_loss': economy_loss.item(),
            'army_comp_loss': army_comp_loss.item(),
            'total_game_loss': (
                    self.resource_weight * resource_loss +
                    self.exploration_weight * exploration_loss +
                    self.combat_weight * combat_loss +
                    self.tech_weight * tech_loss +
                    self.economy_weight * economy_loss +
                    self.army_comp_weight * army_comp_loss
            ) / 6
        }
class PreTrainer:
    def __init__(self, model: nn.Module, config: PretrainConfig, device: torch.device):
        """初始化預訓練器"""
        self.model = model
        self.config = config
        self.device = device

        # 建造順序和單位建造的概率
        self.bo_probability = config.bo_probability
        self.bu_probability = config.bu_probability

        # 添加檢查點相關設置
        self.checkpoint_dir = os.path.join('checkpoints', 'pretrain')
        self.best_checkpoint_path = os.path.join(self.checkpoint_dir, 'best_model.pt')
        self.epoch_checkpoint_dir = os.path.join(self.checkpoint_dir, 'epochs')
        os.makedirs(self.epoch_checkpoint_dir, exist_ok=True)

        # 設置損失函數 - 確保使用 float32
        self.action_criterion = nn.CrossEntropyLoss().to(device)
        self.value_criterion = nn.MSELoss().to(device)
        self.build_order_criterion = nn.BCEWithLogitsLoss().to(device)
        self.build_unit_criterion = nn.BCEWithLogitsLoss().to(device)

        # 自動混合精度設置
        self.use_amp = torch.cuda.is_available()
        self.scaler = GradScaler(
            enabled=self.use_amp,
            init_scale=2 ** 10,
            growth_factor=1.5,
            backoff_factor=0.5,
            growth_interval=2000
        )

        # 初始化追蹤器
        self.stats = {
            'train_losses': [],
            'val_losses': [],
            'action_losses': [],
            'build_order_losses': [],
            'build_unit_losses': [],
            'game_losses': [],
            'best_val_loss': float('inf'),
            'best_epoch': 0,
            'early_stopped': False
        }

        # 性能追蹤
        self.batch_times = []
        self.memory_usage = []

        self.best_val_loss = float('inf')
        self.patience_counter = 0

        # 添加遊戲損失計算器
        self.game_loss_calculator = GameLossCalculator(device)

        # 添加梯度監控
        self.grad_history = []
        self.grad_log_freq = 100

        # 更嚴格的梯度裁剪設置
        self.max_grad_norm = 0.5  # 降低梯度裁剪閾值
        self.per_param_clip = 0.001  # 每個參數的裁剪閾值

        # 優化器配置
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=1e-4,  # 降低學習率
            betas=(0.9, 0.98),
            eps=1e-8,
            weight_decay=0.01  # 增加L2正則化強度
        )

        # 添加梯度累積
        self.gradient_accumulation_steps = 8

        # 學習率調度器
        self.scheduler = torch.optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=30,
            gamma=0.5
        )

        # 使用配置中的係數
        self.game_loss_calculator.resource_weight = config.resource_loss_weight * 0.1
        self.game_loss_calculator.exploration_weight = config.exploration_loss_weight * 0.1
        self.game_loss_calculator.combat_weight = config.combat_loss_weight * 0.1
        self.game_loss_calculator.tech_weight = config.tech_loss_weight * 0.1
        self.game_loss_calculator.economy_weight = config.economy_loss_weight * 0.1
        self.game_loss_calculator.army_comp_weight = config.army_comp_loss_weight * 0.1

        # 正則化設置
        self.l1_lambda = config.l1_lambda
        self.dropout_rate = config.dropout_rate

        # 提前停止設置
        self.early_stop_patience = config.early_stop_patience
        self.min_loss_delta = config.min_loss_delta

        # 驗證設置
        self.validation_steps = config.validation_steps

        # 模型保存設置
        self.save_best_only = config.save_best_only
        self.save_frequency = config.save_freq
        self.max_checkpoints = config.max_checkpoints

        # 初始化訓練狀態
        self.current_epoch = 0
        self.global_step = 0
        self.best_model_path = None

        # 初始化日誌設置
        self.log_dir = os.path.join(self.checkpoint_dir, "logs")
        os.makedirs(self.log_dir, exist_ok=True)

        # 記錄初始化配置
        self._log_initialization()

        # 追蹤最佳模型
        self.best_loss = float('inf')
        self.best_epoch = -1

    def _log_initialization(self):
        """記錄初始化設置"""
        config_log = {
            'model_config': self.config.__dict__,
            'device': str(self.device),
            'optimizer_config': {
                'lr': self.config.learning_rate,
                'weight_decay': self.config.weight_decay
            },
            'training_setup': {
                'use_amp': self.use_amp,
                'dropout_rate': self.dropout_rate,
                'max_grad_norm': self.max_grad_norm
            }
        }

        log_path = os.path.join(self.log_dir, "initialization_config.json")
        with open(log_path, 'w', encoding='utf-8') as f:
            json.dump(config_log, f, indent=2, ensure_ascii=False)

        logging.info(f"預訓練器初始化完成。配置已保存至 {log_path}")

    def _monitor_gradients(self):
        """監控梯度狀態"""
        grad_norms = []
        for name, param in self.model.named_parameters():
            if param.grad is not None:
                grad_norm = param.grad.data.norm(2).item()
                grad_norms.append((name, grad_norm))  # 返回 tuple 列表

                # 進行裁剪
                if grad_norm > self.per_param_clip:
                    param.grad.data.mul_(self.per_param_clip / (grad_norm + 1e-6))

                if grad_norm > self.max_grad_norm:
                    logging.warning(f"梯度爆炸: {name} 的梯度範數為 {grad_norm:.4f}")

        return grad_norms
    def _check_loss_values(self, loss_dict: Dict[str, float]) -> bool:
        """檢查損失值是否合理"""
        for name, value in loss_dict.items():
            if isinstance(value, (float, int)):
                if np.isnan(value) or np.isinf(value) or abs(value) > 1e6:
                    logging.warning(f"{name} 損失值異常: {value}")
                    return False
        return True

    def _log_loss_details(self, loss_dict: Dict[str, float]):
        """詳細記錄損失值"""
        for name, value in loss_dict.items():
            if np.isnan(value) or np.isinf(value):
                logging.warning(f"{name} 損失值異常: {value}")
                # 追蹤導致問題的張量
                for param in self.model.parameters():
                    if torch.isnan(param).any():
                        logging.warning(f"發現 NaN 參數")
    # 初始化日誌設置
    def train_step(self, batch: Dict) -> Optional[Dict]:
        """執行一個訓練步驟"""
        try:
            self.model.train()
            self.optimizer.zero_grad()

            # 確保批次資料在正確的設備上
            batch_state = {
                key: value.to(self.device) for key, value in batch['state'].items()
            }

            # 使用自動混合精度
            with autocast(enabled=self.use_amp):
                # 前向傳播
                outputs = self.model(
                    batch_state['scalar'],
                    batch_state['entity'],
                    batch_state['spatial']
                )
                # 確保所有輸出都是 float32
                outputs = tuple(out.float() for out in outputs)

                # 計算損失
                losses = self._compute_losses(outputs, batch)
                if losses is None:
                    return None

                action_loss, value_loss, build_order_loss, build_unit_loss, game_loss = losses
                # 計算總損失並進行梯度累積
                total_loss = (
                         action_loss +
                         value_loss +
                         build_order_loss * self.config.bo_loss_weight +
                         build_unit_loss * self.config.bu_loss_weight +
                         game_loss
                 ) / self.gradient_accumulation_steps

            # 使用 scaler 進行反向傳播
            self.scaler.scale(total_loss).backward()

            # 只在累積足夠步數後更新
            should_step = (self.global_step + 1) % self.gradient_accumulation_steps == 0

            if should_step:
                # 梯度裁剪
                grad_norms = []
                for name, param in self.model.named_parameters():
                    if param.grad is not None:
                        grad_norm = param.grad.data.norm(2).item()
                        grad_norms.append((name, grad_norm))

                        # 參數級梯度裁剪
                        if grad_norm > self.per_param_clip:
                            param.grad.data.mul_(self.per_param_clip / (grad_norm + 1e-6))

                # 全局梯度裁剪
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.max_grad_norm
                )

                # 使用 scaler 更新優化器和調度器的順序調整
                self.optimizer.step()  # 先執行優化器步驟
                if self.scheduler:
                    self.scheduler.step()

                self.optimizer.zero_grad()

                # 記錄梯度歷史
                if len(grad_norms) > 0:
                    self.grad_history.append({
                        'step': self.global_step,
                        'grad_norms': dict(grad_norms)
                    })

                # 更新全局步數
            self.global_step += 1

            # 記錄性能指標
            self.batch_times.append(time.time())
            if torch.cuda.is_available():
                self.memory_usage.append(torch.cuda.memory_allocated() / 1024 ** 2)

            # 返回損失字典
            return {
                'total_loss': total_loss.item() * self.gradient_accumulation_steps,  # 還原真實損失值
                'action_loss': action_loss.item(),
                'value_loss': value_loss.item(),
                'build_order_loss': build_order_loss.item(),
                'build_unit_loss': build_unit_loss.item(),
                'game_loss': game_loss.item(),
                'resource_loss': self.stats.get('resource_loss', 0.0),
                'exploration_loss': self.stats.get('exploration_loss', 0.0),
                'combat_loss': self.stats.get('combat_loss', 0.0),
                'tech_loss': self.stats.get('tech_loss', 0.0),
                'economy_loss': self.stats.get('economy_loss', 0.0),
                'army_comp_loss': self.stats.get('army_comp_loss', 0.0),
                'learning_rate': self.optimizer.param_groups[0]['lr']
            }

        except Exception as e:
            logging.error(f"訓練步驟發生錯誤: {str(e)}\n{traceback.format_exc()}")
            return None

    async def train_epoch(self, train_loader: DataLoader) -> Dict:
        """訓練一個 epoch"""
        try:
            self.model.train()
            epoch_stats = {
                'action_loss': 0.0,
                'build_order_loss': 0.0,
                'build_unit_loss': 0.0,
                'value_loss': 0.0,
                'game_loss': 0.0,
                'resource_loss': 0.0,
                'exploration_loss': 0.0,
                'combat_loss': 0.0,
                'tech_loss': 0.0,
                'economy_loss': 0.0,
                'army_comp_loss': 0.0,
                'total_loss': 0.0
            }
            num_batches = 0

            current_epoch = len(self.stats['train_losses']) + 1
            pbar = tqdm(train_loader,
                        desc=f"Epoch {current_epoch}/{self.config.num_epochs}",
                        total=len(train_loader))

            # 訓練批次
            for batch_idx, batch in enumerate(pbar):
                loss_dict = self.train_step(batch)
                if loss_dict is not None:
                    for key in epoch_stats:
                        epoch_stats[key] += loss_dict[key]
                    num_batches += 1

                    pbar.set_postfix({
                        'loss': f"{loss_dict['total_loss']:.4f}",
                        'lr': f"{self.optimizer.param_groups[0]['lr']:.6f}"
                    })

            # 計算平均損失
            if num_batches > 0:
                for key in epoch_stats:
                    epoch_stats[key] /= num_batches

            # 儲存當前 epoch 的檢查點
            self._save_model(f"epoch_{current_epoch}.pt")

            # 檢查是否為最佳模型
            total_loss = epoch_stats['total_loss']
            if total_loss < self.best_loss:
                self.best_loss = total_loss
                self.best_epoch = current_epoch
                self._save_model(f"epoch_{current_epoch}.pt", is_best=True)
                logging.info(f"發現新的最佳模型! 損失: {self.best_loss:.4f}")

            # 更新學習率
            if self.scheduler is not None:
                self.scheduler.step()

            # 顯示訓練結果
            logging.info(f"\n=== Epoch {current_epoch} 訓練結果 ===")
            logging.info(f"基本損失:")
            logging.info(f"  - 動作損失: {epoch_stats['action_loss']:.4f}")
            logging.info(f"  - 值函數損失: {epoch_stats['value_loss']:.4f}")
            logging.info(f"  - 建造順序損失: {epoch_stats['build_order_loss']:.4f}")
            logging.info(f"  - 建造單位損失: {epoch_stats['build_unit_loss']:.4f}")

            logging.info(f"\n遊戲相關損失:")
            logging.info(f"  - 資源採集損失: {epoch_stats.get('resource_loss', 0.0):.4f}")
            logging.info(f"  - 探索損失: {epoch_stats.get('exploration_loss', 0.0):.4f}")
            logging.info(f"  - 戰鬥損失: {epoch_stats.get('combat_loss', 0.0):.4f}")
            logging.info(f"  - 科技發展損失: {epoch_stats.get('tech_loss', 0.0):.4f}")
            logging.info(f"  - 經濟發展損失: {epoch_stats.get('economy_loss', 0.0):.4f}")
            logging.info(f"  - 部隊組成損失: {epoch_stats.get('army_comp_loss', 0.0):.4f}")

            logging.info(f"\n總損失: {epoch_stats['total_loss']:.4f}")
            logging.info(f"當前學習率: {self.optimizer.param_groups[0]['lr']:.6f}\n")

            # 更新訓練統計
            self.stats['train_losses'].append(epoch_stats['total_loss'])
            self.stats['action_losses'].append(epoch_stats['action_loss'])
            self.stats['game_losses'].append(epoch_stats['game_loss'])


            return epoch_stats

        except Exception as e:
            logging.error(f"訓練 epoch 時發生錯誤: {str(e)}\n{traceback.format_exc()}")
            return {
                'total_loss': float('inf'),
                'action_loss': float('inf'),
                'value_loss': float('inf'),
                'build_order_loss': float('inf'),
                'build_unit_loss': float('inf')
            }

    def _log_gradient_stats(self):
        """記錄梯度統計資訊"""
        if not self.grad_history:
            return

        recent_grads = self.grad_history[-self.grad_log_freq:]
        grad_stats = {
            'mean': {},
            'max': {},
            'min': {}
        }

        # 修正:確保grad_norms是字典格式
        for grad_data in recent_grads:
            if isinstance(grad_data['grad_norms'], dict):
                for name, norm in grad_data['grad_norms'].items():
                    if name not in grad_stats['mean']:
                        grad_stats['mean'][name] = []
                    grad_stats['mean'][name].append(norm)
            else:
                # 如果是列表形式
                for name_norm_pair in grad_data['grad_norms']:
                    name, norm = name_norm_pair  # 這裡解包tuple
                    if name not in grad_stats['mean']:
                        grad_stats['mean'][name] = []
                    grad_stats['mean'][name].append(norm)

        # 計算統計值
        for name in grad_stats['mean'].keys():
            values = grad_stats['mean'][name]
            grad_stats['mean'][name] = float(np.mean(values))
            grad_stats['max'][name] = float(np.max(values))
            grad_stats['min'][name] = float(np.min(values))

        # 輸出統計資訊
        logging.info(f"\n=== 梯度統計 (步驟 {self.global_step}) ===")
        for name in grad_stats['mean'].keys():
            logging.info(f"{name}:")
            logging.info(f"  平均: {grad_stats['mean'][name]:.4f}")
            logging.info(f"  最大: {grad_stats['max'][name]:.4f}")
            logging.info(f"  最小: {grad_stats['min'][name]:.4f}")
    def _compute_losses(self, outputs: Tuple[torch.Tensor, ...], batch: Dict) -> Tuple[torch.Tensor, ...]:
        """計算各種損失"""
        try:
            # 解包模型輸出
            policy_output, value_output, build_order_output, build_unit_output = outputs

            # 確保所有輸入張量都是 float32 類型
            policy_output = policy_output.to(dtype=torch.float32)
            value_output = value_output.to(dtype=torch.float32)
            build_order_output = build_order_output.to(dtype=torch.float32)
            build_unit_output = build_unit_output.to(dtype=torch.float32)

            # 記錄維度和類型資訊
            logging.debug(f"Policy output - shape: {policy_output.shape}, dtype: {policy_output.dtype}")
            logging.debug(f"Value output - shape: {value_output.shape}, dtype: {value_output.dtype}")
            logging.debug(f"Build order output - shape: {build_order_output.shape}, dtype: {build_order_output.dtype}")
            logging.debug(f"Build unit output - shape: {build_unit_output.shape}, dtype: {build_unit_output.dtype}")

            # 處理動作目標
            action_target = batch['action']['action_type'].to(self.device).long()
            if len(action_target.shape) == 2:
                action_target = action_target.squeeze(1)
            logging.debug(f"Action target - shape: {action_target.shape}, dtype: {action_target.dtype}")

            # 計算動作損失
            action_loss = self.action_criterion(policy_output, action_target)

            # 計算值函數損失
            if value_output.shape[-1] != 1:
                value_output = value_output.mean(dim=-1, keepdim=True)
            value_target = torch.zeros_like(value_output, device=self.device)
            value_loss = self.value_criterion(value_output, value_target)

            # 計算建造順序損失
            build_order_loss = torch.tensor(0.0, device=self.device)
            if 'build_order' in batch:
                target = batch['build_order'].to(self.device).float()
                # 確保維度匹配
                if build_order_output.shape[-1] != target.shape[-1]:
                    build_order_output = build_order_output[:, :target.shape[-1]]
                build_order_loss = self.build_order_criterion(build_order_output, target)

            # 計算建造單位損失
            build_unit_loss = torch.tensor(0.0, device=self.device)
            if 'build_units' in batch:
                target = batch['build_units'].to(self.device).float()
                # 確保維度匹配
                if build_unit_output.shape[-1] != target.shape[-1]:
                    build_unit_output = build_unit_output[:, :target.shape[-1]]
                build_unit_loss = self.build_unit_criterion(build_unit_output, target)

            # 遊戲相關損失計算
            try:
                predicted_state = self._extract_predicted_state(outputs, batch)
                target_state = self._extract_target_state(batch)

                # 確保預測狀態和目標狀態都使用 float32
                predicted_state = {k: v.float() if isinstance(v, torch.Tensor) else v
                                   for k, v in predicted_state.items()}
                target_state = {k: v.float() if isinstance(v, torch.Tensor) else v
                                for k, v in target_state.items()}

                game_losses = self.game_loss_calculator(predicted_state, target_state)
                game_loss = game_losses['total_game_loss']
                if isinstance(game_loss, (int, float)):
                    game_loss = torch.tensor(game_loss, device=self.device, dtype=torch.float32)
                else:
                    game_loss = game_loss.clone().detach().to(device=self.device, dtype=torch.float32)

            except Exception as game_loss_error:
                logging.error(f"計算遊戲損失時發生錯誤: {str(game_loss_error)}")
                game_loss = torch.tensor(0.0, device=self.device, dtype=torch.float32)
                game_losses = {
                    'resource_loss': 0.0,
                    'exploration_loss': 0.0,
                    'combat_loss': 0.0,
                    'tech_loss': 0.0,
                    'economy_loss': 0.0,
                    'army_comp_loss': 0.0,
                    'total_game_loss': 0.0
                }

            # 更新統計資訊
            self.stats.update({
                'resource_loss': game_losses['resource_loss'],
                'exploration_loss': game_losses['exploration_loss'],
                'combat_loss': game_losses['combat_loss'],
                'tech_loss': game_losses['tech_loss'],
                'economy_loss': game_losses['economy_loss'],
                'army_comp_loss': game_losses['army_comp_loss']
            })

            # 確保所有損失都需要梯度
            if not action_loss.requires_grad:
                action_loss = action_loss.detach().requires_grad_(True)
            if not value_loss.requires_grad:
                value_loss = value_loss.detach().requires_grad_(True)
            if not build_order_loss.requires_grad:
                build_order_loss = build_order_loss.detach().requires_grad_(True)
            if not build_unit_loss.requires_grad:
                build_unit_loss = build_unit_loss.detach().requires_grad_(True)
            if not game_loss.requires_grad:
                game_loss = game_loss.detach().requires_grad_(True)

            return (
                action_loss,
                value_loss,
                build_order_loss,
                build_unit_loss,
                game_loss
            )

        except Exception as e:
            logging.error(f"計算損失時發生錯誤: {str(e)}\n{traceback.format_exc()}")
            return tuple(torch.tensor(0.0, device=self.device, dtype=torch.float32, requires_grad=True)
                         for _ in range(5))

    def _adjust_tensor_size(self, tensor: torch.Tensor, target_shape: torch.Size) -> torch.Tensor:
        """調整張量大小以匹配目標形狀"""
        if tensor.shape == target_shape:
            return tensor

        # 取得每個維度的最小值
        new_shape = [min(s1, s2) for s1, s2 in zip(tensor.shape, target_shape)]

        # 裁剪張量
        slices = tuple(slice(0, s) for s in new_shape)
        return tensor[slices]

    def _adjust_state_tensors(self, state: Dict[str, torch.Tensor], dtype: torch.dtype) -> Dict[str, torch.Tensor]:
        """調整狀態字典中所有張量的數據類型和維度"""
        adjusted_state = {}
        for key, tensor in state.items():
            if isinstance(tensor, torch.Tensor):
                # 調整數據類型
                tensor = tensor.to(dtype)

                # 處理維度不匹配的情況
                if tensor.dim() < 3:
                    tensor = tensor.unsqueeze(-1)

                # 確保空間維度為84x84
                if key in ['vision_map', 'facility_placement']:
                    tensor = F.interpolate(tensor.unsqueeze(0), size=(84, 84), mode='nearest').squeeze(0)

                adjusted_state[key] = tensor

        return adjusted_state

    def _extract_predicted_state(self, outputs: Tuple[torch.Tensor, ...], batch: Dict) -> Dict[str, torch.Tensor]:
        """從模型輸出提取預測狀態"""
        try:
            policy_output, value_output, build_order_output, build_unit_output = outputs

            # 記錄初始形狀
            logging.debug("Predicted State Input Shapes:")
            logging.debug(f"Policy output shape: {policy_output.shape}")
            logging.debug(f"Value output shape: {value_output.shape}")
            logging.debug(f"Build order output shape: {build_order_output.shape}")
            logging.debug(f"Build unit output shape: {build_unit_output.shape}")

            batch_size = policy_output.size(0)

            # 調整 policy_output 的維度以匹配目標 [32, 11]
            policy_features = policy_output[:, :11]  # 只取前11個特徵

            # 確保其他輸出的維度正確
            value_features = value_output.view(batch_size, -1)[:, :1]
            build_order_features = build_order_output.view(batch_size, -1)
            build_unit_features = build_unit_output.view(batch_size, -1)

            result = {
                'collection_rate': policy_features[:, :1],
                'resource_ratio': policy_features[:, 1:2],
                'worker_allocation': policy_features[:, 2:3],
                'vision_map': value_features[:, :1],
                'scout_positions': build_order_features[:, :2],
                'exploration_coverage': value_features[:, :1],
                'unit_commands': policy_features,  # [32, 11]
                'combat_metrics': build_order_features[:, :3],
                'unit_positions': build_order_features[:, :2],
                'tech_progress': policy_features[:, :1],
                'upgrade_timings': policy_features[:, 1:2],
                'research_priorities': policy_features[:, 2:3],
                'expansion_timings': policy_features[:, 3:4],
                'facility_placement': value_features[:, :1],
                'economy_metrics': policy_features[:, 4:5],
                'unit_ratios': policy_features[:, 5:6],
                'counter_choices': policy_features[:, 6:7],
                'army_balance': policy_features[:, 7:8]
            }

            # 記錄結果形狀
            logging.debug("Predicted State Output Shapes:")
            for key, value in result.items():
                logging.debug(f"{key}: {value.shape}")

            return result

        except Exception as e:
            logging.error(f"提取預測狀態時發生錯誤: {str(e)}")
            logging.error(f"Policy output shape: {policy_output.shape}")
            logging.error(f"Value output shape: {value_output.shape}")
            logging.error(f"Build order output shape: {build_order_output.shape}")
            logging.error(f"Build unit output shape: {build_unit_output.shape}")
            return {}

    def _extract_target_state(self, batch: Dict) -> Dict[str, torch.Tensor]:
        """從批次資料提取目標狀態"""
        try:
            scalar = batch['state']['scalar'].to(self.device)
            spatial = batch['state']['spatial'].to(self.device)
            entity = batch['state']['entity'].to(self.device)

            # 記錄初始形狀
            logging.debug("Target State Input Shapes:")
            logging.debug(f"Scalar tensor: {scalar.shape}")  # 預期 [32, 11]
            logging.debug(f"Spatial tensor: {spatial.shape}")  # 預期 [32, 27, 84, 84]
            logging.debug(f"Entity tensor: {entity.shape}")  # 預期 [32, 1, 26]

            batch_size = scalar.size(0)

            # 處理空間特徵
            spatial_features = spatial.view(batch_size, spatial.size(1), -1)
            logging.debug(f"Spatial features after first reshape: {spatial_features.shape}")
            spatial_features = spatial_features.mean(dim=-1)  # [32, 27]
            logging.debug(f"Spatial features after mean: {spatial_features.shape}")

            # 處理實體特徵 - 修正維度處理
            entity_features = entity.view(batch_size, -1)  # [32, 26]
            logging.debug(f"Entity features after reshape: {entity_features.shape}")

            result = {
                'collection_rate': scalar[:, :1],
                'resource_ratio': scalar[:, 1:2],
                'worker_allocation': scalar[:, 2:3],
                'vision_map': spatial_features[:, :1],
                'scout_positions': entity_features[:, :2],
                'exploration_coverage': spatial_features[:, :1],
                'unit_commands': scalar,  # [32, 11]
                'combat_metrics': entity_features[:, :3],
                'unit_positions': entity_features[:, :2],
                'tech_progress': scalar[:, :1],
                'upgrade_timings': scalar[:, 1:2],
                'research_priorities': scalar[:, 2:3],
                'expansion_timings': scalar[:, 3:4],
                'facility_placement': spatial_features[:, :1],
                'economy_metrics': scalar[:, 4:5],
                'unit_ratios': scalar[:, 5:6],
                'counter_choices': scalar[:, 6:7],
                'army_balance': scalar[:, 7:8]
            }

            # 記錄結果形狀
            logging.debug("Target State Output Shapes:")
            for key, value in result.items():
                logging.debug(f"{key}: {value.shape}")

            return result

        except Exception as e:
            logging.error(f"提取目標狀態時發生錯誤: \n{traceback.format_exc()}")
            logging.error("詳細的張量形狀:")
            logging.error(f"Scalar: {scalar.shape if scalar is not None else 'None'}")
            logging.error(f"Spatial: {spatial.shape if spatial is not None else 'None'}")
            logging.error(f"Entity: {entity.shape if entity is not None else 'None'}")
            return {}

    async def train(self, train_loader: DataLoader, val_loader: Optional[DataLoader] = None) -> Dict:
        """執行完整訓練過程"""
        try:
            logging.info("開始預訓練...")

            for epoch in range(self.config.num_epochs):
                self.current_epoch = epoch

                # 訓練階段
                epoch_stats = await self.train_epoch(train_loader)
                self.stats['train_losses'].append(epoch_stats['total_loss'])
                self.stats['game_losses'].append(epoch_stats['game_loss'])

                # 驗證階段
                if val_loader is not None:
                    val_loss = await self._validate(val_loader)
                    self.stats['val_losses'].append(val_loss)

                    # 檢查是否為最佳模型
                    if val_loss < self.best_val_loss:
                        self.best_val_loss = val_loss
                        self.stats['best_val_loss'] = val_loss
                        self.stats['best_epoch'] = epoch
                        self._save_model("best_model.pt", is_best=True)

                # 定期保存檢查點
                if (epoch + 1) % self.config.save_freq == 0:
                    self._save_model(f"checkpoint_epoch_{epoch + 1}.pt")

                # 清理記憶體
                await self._cleanup_resources()

            # 訓練完成後保存最終模型
            self._save_model("final_model.pt")

            # 保存最終統計
            await self.cleanup()

            return self.stats

        except Exception as e:
            logging.error(f"訓練過程發生錯誤: {str(e)}\n{traceback.format_exc()}")
            return self.stats
    async def _validate(self, val_loader: DataLoader) -> float:
        """執行驗證"""
        self.model.eval()
        total_loss = 0
        num_batches = 0

        with torch.no_grad():
            for batch in val_loader:
                loss_dict = self.train_step(batch)
                if loss_dict is not None:
                    total_loss += loss_dict['total_loss']
                    num_batches += 1

        return total_loss / max(num_batches, 1)

    def _save_model(self, filename: str, is_best: bool = False):
        """保存模型檢查點

        Args:
            filename: 檢查點檔案名稱
            is_best: 是否為最佳模型
        """
        try:
            # 創建檢查點目錄
            epochs_dir = os.path.join(self.checkpoint_dir, 'epochs')
            os.makedirs(epochs_dir, exist_ok=True)

            # 構建完整的儲存路徑
            if is_best:
                save_path = os.path.join(self.checkpoint_dir, 'best_model.pt')
            else:
                save_path = os.path.join(self.checkpoint_dir, 'epochs', filename)

            # 準備要保存的狀態
            model_state = {
                'epoch': len(self.stats['train_losses']),
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'scaler_state_dict': self.scaler.state_dict(),
                'scheduler_state_dict': self.scheduler.state_dict() if hasattr(self, 'scheduler') else None,
                'stats': self.stats,
                'config': self.config.__dict__,
                'game_loss_calculator_state': self.game_loss_calculator.state_dict(),
                'best_loss': self.stats.get('best_val_loss', float('inf')),
                'best_epoch': self.stats.get('best_epoch', -1),
                'game_metrics': {
                    'resource_loss': self.stats.get('resource_loss', 0.0),
                    'exploration_loss': self.stats.get('exploration_loss', 0.0),
                    'combat_loss': self.stats.get('combat_loss', 0.0),
                    'tech_loss': self.stats.get('tech_loss', 0.0),
                    'economy_loss': self.stats.get('economy_loss', 0.0),
                    'army_comp_loss': self.stats.get('army_comp_loss', 0.0)
                },
                'hyperparameters': {
                    'learning_rate': self.optimizer.param_groups[0]['lr'],
                    'batch_size': self.config.batch_size,
                    'dropout_rate': self.config.dropout_rate,
                    'weight_decay': self.config.weight_decay,
                    'grad_clip': self.max_grad_norm
                },
                'timestamp': datetime.now().isoformat()
            }

            # 保存檢查點
            torch.save(model_state, save_path)

            # 記錄日誌
            if is_best:
                logging.info(f"保存最佳模型至 {save_path}")
                logging.info(f"最佳損失: {model_state['best_loss']:.4f}, 回合: {model_state['best_epoch']}")
            else:
                logging.info(f"保存回合檢查點至 {save_path}")

            # 如果檢查點數量超過限制,清理最舊的檢查點
            if not is_best:
                self._cleanup_old_checkpoints(epochs_dir)

        except Exception as e:
            logging.error(f"保存模型時發生錯誤: {str(e)}")

    def _cleanup_old_checkpoints(self, checkpoints_dir: str):
        """清理舊的檢查點文件"""
        try:
            # 獲取所有檢查點文件
            checkpoints = glob.glob(os.path.join(checkpoints_dir, 'epoch_*.pt'))

            # 如果檢查點數量超過限制
            if len(checkpoints) > self.config.max_checkpoints:
                # 按修改時間排序
                checkpoints.sort(key=os.path.getmtime)

                # 刪除最舊的檢查點
                num_to_delete = len(checkpoints) - self.config.max_checkpoints
                for checkpoint in checkpoints[:num_to_delete]:
                    try:
                        os.remove(checkpoint)
                        logging.debug(f"刪除舊檢查點: {checkpoint}")
                    except Exception as e:
                        logging.warning(f"刪除檢查點 {checkpoint} 時發生錯誤: {str(e)}")

        except Exception as e:
            logging.error(f"清理舊檢查點時發生錯誤: {str(e)}")

    def load_model(self, checkpoint_path: str):
        """載入模型"""
        try:
            checkpoint = torch.load(checkpoint_path, map_location=self.device)

            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
            if 'game_loss_calculator_state' in checkpoint:
                self.game_loss_calculator.load_state_dict(checkpoint['game_loss_calculator_state'])

            self.stats = checkpoint.get('stats', self.stats)

            logging.info(f"已從 {checkpoint_path} 載入模型")
            return checkpoint.get('epoch', 0)

        except Exception as e:
            logging.error(f"載入模型時發生錯誤: {str(e)}")
            return 0

    def load_checkpoint(self, checkpoint_path: str):
        """載入檢查點"""
        try:
            checkpoint = torch.load(checkpoint_path, map_location=self.device)

            # 載入模型參數
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

            # 載入學習率調度器
            if self.scheduler and checkpoint['scheduler_state_dict']:
                self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

            # 載入追蹤指標
            self.stats = checkpoint['stats']
            self.best_loss = checkpoint['best_loss']
            self.best_epoch = checkpoint['best_epoch']

            logging.info(f"從 {checkpoint_path} 載入檢查點完成")
            logging.info(f"最佳損失: {self.best_loss:.4f}, 最佳回合: {self.best_epoch}")

            return checkpoint['epoch']

        except Exception as e:
            logging.error(f"載入檢查點時發生錯誤: {str(e)}")
            return 0

    def get_regularization_stats(self) -> Dict:
        """獲取正則化統計信息"""
        return {
            'l1_losses': self.stats.get('l1_losses', []),
            'l2_weight_decay': self.config.weight_decay,
            'dropout_rate': self.config.dropout_rate,
            'grad_clip': self.config.max_grad_norm
        }

    def get_stats(self) -> Dict:
        """獲取訓練統計資訊"""
        best_loss = min(self.stats['train_losses']) if self.stats['train_losses'] else float('inf')
        best_epoch = self.stats['train_losses'].index(best_loss) if self.stats['train_losses'] else 0

        return {
            'train_losses': self.stats['train_losses'],
            'val_losses': self.stats['val_losses'],
            'game_losses': self.stats['game_losses'],
            'best_val_loss': self.best_val_loss,
            'best_loss': best_loss,
            'best_epoch': best_epoch,
            'total_epochs': len(self.stats['train_losses']),
            'performance': {
                'avg_batch_time': float(np.mean(self.batch_times)),
                'peak_memory_usage': max(self.memory_usage) if self.memory_usage else 0.0
            },
            'regularization': self.get_regularization_stats(),
            'current_lr': self.optimizer.param_groups[0]['lr'],
            'early_stopped': self.patience_counter >= self.config.early_stop_patience
        }
    async def _cleanup_resources(self):
        """清理資源"""
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
        except Exception as e:
            logging.error(f"清理資源時發生錯誤: {str(e)}")

    async def cleanup(self):
        """清理和關閉資源"""
        try:
            # 保存最終訓練摘要
            summary_time = datetime.now().isoformat()

            final_summary = {
                "train_stats": self.stats,
                "regularization_stats": self.get_regularization_stats(),
                "performance": {
                    "avg_batch_time": float(np.mean(self.batch_times)),
                    "memory_usage": self.memory_usage
                },
                "game_stats": {
                    "avg_game_loss": float(np.mean(self.stats['game_losses'])) if self.stats['game_losses'] else 0.0
                },
                "timestamp": summary_time
            }
            # 確保目錄存在
            os.makedirs(os.path.join(self.checkpoint_dir, "summaries"), exist_ok=True)

            #保存摘要
            summary_path = os.path.join(
                self.checkpoint_dir,
                "summaries",
                f"training_summary_{summary_time}.json"
            )

            with open(summary_path, "w", encoding='utf-8') as f:
                json.dump(final_summary, f, indent=2, ensure_ascii=False)

            # 清理 GPU 記憶體
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # 觸發垃圾回收
            gc.collect()

            logging.info("資源清理完成")

        except Exception as e:
            logging.error(f"清理資源時發生錯誤: {str(e)}")

    async def _save_training_summary(self):
        """保存訓練總結"""
        try:
            summary_path = os.path.join(self.checkpoint_dir, "training_summary.json")

            # 獲取梯度統計
            grad_stats = {
                'history_length': len(self.grad_history),
                'max_grad_norm_violations': sum(
                    1 for g in self.grad_history
                    for name, norm in g['grad_norms']
                    if norm > self.config.max_grad_norm
                ),
            }

            # 計算最近100步的梯度統計
            if self.grad_history:
                recent = self.grad_history[-100:]
                grad_stats['recent_stats'] = {
                    'mean_grad_norm': float(np.mean([
                        norm for g in recent
                        for _, norm in g['grad_norms']
                    ])),
                    'max_grad_norm': float(np.max([
                        norm for g in recent
                        for _, norm in g['grad_norms']
                    ])),
                    'violation_rate': float(sum(
                        1 for g in recent
                        for _, norm in g['grad_norms']
                        if norm > self.config.max_grad_norm
                    ) / len(recent))
                }
            summary = {
                'train_stats': self.stats,
                'config': vars(self.config),
                'final_metrics': {
                    'best_val_loss': float(self.best_val_loss),
                    'best_epoch': self.stats['best_epoch'],
                    'total_epochs': len(self.stats['train_losses']),
                    'early_stopped': self.stats['early_stopped'],
                    'final_train_loss': float(self.stats['train_losses'][-1]),
                    'final_game_loss': float(self.stats['game_losses'][-1]) if self.stats['game_losses'] else 0.0
                },
                'regularization': self.get_regularization_stats(),
                'performance': {
                    'avg_batch_time': float(np.mean(self.batch_times)),
                    'peak_memory_usage': max(self.memory_usage) if self.memory_usage else 0.0
                },
                'gradient_stats': grad_stats,
                'timestamp': datetime.now().isoformat()
            }
            # 確保目錄存在
            os.makedirs(os.path.dirname(summary_path), exist_ok=True)

            with open(summary_path, 'w', encoding='utf-8') as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)

            logging.info(f"訓練總結已保存到 {summary_path}")

        except Exception as e:
            logging.error(f"保存訓練總結時發生錯誤: {str(e)}")

    def _get_recent_grad_stats(self, n_steps: int) -> Dict:
        """獲取最近N步的梯度統計"""
        if not self.grad_history:
            return {}

        recent = self.grad_history[-n_steps:]
        return {
            'mean_grad_norm': np.mean([
                norm for g in recent
                for _, norm in g['grad_norms']
            ]),
            'max_grad_norm': np.max([
                norm for g in recent
                for _, norm in g['grad_norms']
            ]),
            'violation_rate': sum(
                1 for g in recent
                for _, norm in g['grad_norms']
                if norm > self.config.max_grad_norm
            ) / n_steps
        }