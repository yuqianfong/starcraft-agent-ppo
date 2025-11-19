import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
from typing import Dict, Optional, Tuple


class BehavioralCloningLoss(nn.Module):
    """行為克隆損失

    結合多個子損失來模仿專家行為:
    1. 動作預測損失
    2. 實體選擇損失
    3. 延遲動作預測損失
    4. KL散度正則化
    """

    def __init__(self,
                 action_weight: float = 1.0,
                 entity_weight: float = 1.0,
                 delay_weight: float = 0.5,
                 kl_weight: float = 0.1,
                 temperature: float = 1.0):
        super().__init__()
        self.action_weight = action_weight
        self.entity_weight = entity_weight
        self.delay_weight = delay_weight
        self.kl_weight = kl_weight
        self.temperature = temperature

        # 基礎損失函數
        self.ce_loss = nn.CrossEntropyLoss()
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.mse_loss = nn.MSELoss()

    def forward(self,
                model_outputs: Dict[str, torch.Tensor],
                expert_data: Dict[str, torch.Tensor],
                mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """計算行為克隆損失

        Args:
            model_outputs: 模型輸出的字典
            expert_data: 專家數據字典
            mask: 可選的遮罩張量

        Returns:
            包含各種損失的字典
        """
        try:
            # 1. 動作預測損失
            action_loss = self._compute_action_loss(
                model_outputs['action_logits'],
                expert_data['actions']
            )

            # 2. 實體選擇損失
            entity_loss = self._compute_entity_selection_loss(
                model_outputs['pointer_logits'],
                expert_data['selected_entities'],
                mask
            )

            # 3. 延遲動作預測損失
            delay_loss = self._compute_delay_prediction_loss(
                model_outputs.get('delay_logits'),
                expert_data.get('action_delays')
            )

            # 4. KL散度損失
            kl_loss = self._compute_kl_divergence(
                model_outputs['action_logits'],
                expert_data['action_probabilities']
            )

            # 計算總損失
            total_loss = (
                    self.action_weight * action_loss +
                    self.entity_weight * entity_loss +
                    self.delay_weight * delay_loss +
                    self.kl_weight * kl_loss
            )

            return {
                'total_loss': total_loss,
                'action_loss': action_loss.item(),
                'entity_loss': entity_loss.item(),
                'delay_loss': delay_loss.item(),
                'kl_loss': kl_loss.item()
            }

        except Exception as e:
            logging.error(f"計算行為克隆損失時發生錯誤: {str(e)}")
            raise

    def _compute_action_loss(self,
                             predicted_actions: torch.Tensor,
                             expert_actions: torch.Tensor) -> torch.Tensor:
        """計算動作預測損失"""
        try:
            return self.ce_loss(
                predicted_actions / self.temperature,
                expert_actions
            )
        except Exception as e:
            logging.error(f"計算動作損失時發生錯誤: {str(e)}")
            raise

    def _compute_entity_selection_loss(self,
                                       predicted_entities: torch.Tensor,
                                       expert_entities: torch.Tensor,
                                       mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """計算實體選擇損失"""
        try:
            if mask is not None:
                predicted_entities = predicted_entities.masked_fill(mask.unsqueeze(1) == 0, -1e9)
            return self.ce_loss(predicted_entities, expert_entities)
        except Exception as e:
            logging.error(f"計算實體選擇損失時發生錯誤: {str(e)}")
            raise

    def _compute_delay_prediction_loss(self,
                                       predicted_delays: Optional[torch.Tensor],
                                       expert_delays: Optional[torch.Tensor]) -> torch.Tensor:
        """計算延遲預測損失"""
        try:
            if predicted_delays is None or expert_delays is None:
                return torch.tensor(0.0, device=predicted_delays.device if predicted_delays is not None else 'cpu')
            return self.mse_loss(predicted_delays, expert_delays)
        except Exception as e:
            logging.error(f"計算延遲預測損失時發生錯誤: {str(e)}")
            raise

    def _compute_kl_divergence(self,
                               predicted_logits: torch.Tensor,
                               expert_probs: torch.Tensor) -> torch.Tensor:
        """計算KL散度損失"""
        try:
            predicted_probs = F.softmax(predicted_logits / self.temperature, dim=-1)
            return F.kl_div(
                predicted_probs.log(),
                expert_probs,
                reduction='batchmean'
            )
        except Exception as e:
            logging.error(f"計算KL散度時發生錯誤: {str(e)}")
            raise


class HierarchicalBCLoss(nn.Module):
    """分層行為克隆損失

    處理高層策略和低層執行的損失
    """

    def __init__(self,
                 strategy_weight: float = 1.0,
                 execution_weight: float = 1.0):
        super().__init__()
        self.strategy_weight = strategy_weight
        self.execution_weight = execution_weight

        # 基本BC損失
        self.bc_loss = BehavioralCloningLoss()

        # 策略層損失
        self.strategy_loss = nn.MSELoss()

    def forward(self,
                model_outputs: Dict[str, torch.Tensor],
                expert_data: Dict[str, torch.Tensor],
                mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """計算分層損失"""
        try:
            # 基本BC損失
            bc_losses = self.bc_loss(model_outputs, expert_data, mask)

            # 策略層損失
            strategy_loss = self._compute_strategy_loss(
                model_outputs.get('strategy_logits'),
                expert_data.get('strategy_labels')
            )

            # 總損失
            total_loss = (
                    self.strategy_weight * strategy_loss +
                    self.execution_weight * bc_losses['total_loss']
            )

            return {
                **bc_losses,
                'strategy_loss': strategy_loss.item(),
                'total_hierarchical_loss': total_loss
            }

        except Exception as e:
            logging.error(f"計算分層行為克隆損失時發生錯誤: {str(e)}")
            raise

    def _compute_strategy_loss(self,
                               predicted_strategy: Optional[torch.Tensor],
                               expert_strategy: Optional[torch.Tensor]) -> torch.Tensor:
        """計算策略層損失"""
        try:
            if predicted_strategy is None or expert_strategy is None:
                return torch.tensor(0.0, device=predicted_strategy.device if predicted_strategy is not None else 'cpu')
            return self.strategy_loss(predicted_strategy, expert_strategy)
        except Exception as e:
            logging.error(f"計算策略損失時發生錯誤: {str(e)}")
            raise


class DaggerLoss(BehavioralCloningLoss):
    """DAgger (Dataset Aggregation) 損失函數

    擴展基本BC損失以支持在線專家標註
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.online_beta = 0.9  # 在線混合係數

    def forward(self,
                model_outputs: Dict[str, torch.Tensor],
                expert_data: Dict[str, torch.Tensor],
                online_expert_data: Optional[Dict[str, torch.Tensor]] = None,
                mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """計算DAgger損失"""
        try:
            # 基本BC損失
            bc_losses = super().forward(model_outputs, expert_data, mask)

            # 如果有在線專家數據
            if online_expert_data is not None:
                online_losses = super().forward(model_outputs, online_expert_data, mask)

                # 混合離線和在線損失
                total_loss = (
                        (1 - self.online_beta) * bc_losses['total_loss'] +
                        self.online_beta * online_losses['total_loss']
                )

                return {
                    **bc_losses,
                    'online_loss': online_losses['total_loss'].item(),
                    'total_dagger_loss': total_loss
                }

            return bc_losses

        except Exception as e:
            logging.error(f"計算DAgger損失時發生錯誤: {str(e)}")
            raise
