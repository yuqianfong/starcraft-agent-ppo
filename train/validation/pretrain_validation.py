import torch
import logging
import traceback
from datetime import datetime
from typing import Dict, Optional
from dataclasses import dataclass
import numpy as np
from pysc2.lib import actions, units
from pysc2.lib.units import Terran, Protoss, Zerg, Neutral
import torch.nn.functional as F
from datetime import datetime

@dataclass
class PretrainValidationMetrics:
    """預訓練驗證指標"""
    loss: float = 0.0
    strategic_score: float = 0.0  # 戰略評分
    resource_efficiency: float = 0.0  # 資源使用效率
    combat_effectiveness: float = 0.0  # 戰鬥效能評分
    build_order_coherence: float = 0.0  # 建造順序連貫性
    timestamp: str = ""

    def to_dict(self) -> Dict:
        return {
            'loss': self.loss,
            'strategic_score': self.strategic_score,
            'resource_efficiency': self.resource_efficiency,
            'combat_effectiveness': self.combat_effectiveness,
            'build_order_coherence': self.build_order_coherence,
            'timestamp': self.timestamp
        }


class GameStateEvaluator:
    """遊戲狀態評估器"""

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.spatial_channels = 27
    def _check_unit_type(self, unit_tensor: torch.Tensor, unit_id: int) -> torch.Tensor:
        """檢查單位類型"""
        return (unit_tensor == unit_id).float()

    def _check_unit_types(self, unit_tensor: torch.Tensor, unit_ids: list) -> torch.Tensor:
        """檢查多個單位類型"""
        mask = torch.zeros_like(unit_tensor, dtype=torch.bool)
        for unit_id in unit_ids:
            mask = mask | (unit_tensor == unit_id)
        return mask.float()

    def _tensor_to_item(self, tensor: torch.Tensor) -> float:
        """安全地轉換張量到標量"""
        try:
            if torch.is_tensor(tensor):
                return tensor.detach().cpu().item()
            return float(tensor)
        except:
            return 0.0

    def _safe_mean(self, tensor: torch.Tensor) -> float:
        """安全地計算平均值"""
        try:
            if torch.is_tensor(tensor):
                return tensor.mean().cpu().item()
            return float(tensor)
        except:
            return 0.0

    def evaluate_base_development(self, states: Dict, predicted_actions: torch.Tensor) -> float:
        """評估基地發展的合理性"""
        try:
            units = states['entity']
            time_factor = states.get('time', 0) / 1000.0

            command_centers = self._safe_mean(torch.sum(self._check_unit_type(units[:, :, 0], Terran.CommandCenter)))
            bunkers = self._safe_mean(torch.sum(self._check_unit_type(units[:, :, 0], Terran.Bunker)))
            missile_turrets = self._safe_mean(torch.sum(self._check_unit_type(units[:, :, 0], Terran.MissileTurret)))
            scvs = self._safe_mean(torch.sum(self._check_unit_type(units[:, :, 0], Terran.SCV)))

            score = 0.0

            # 評估基地數量
            if time_factor < 5:  # 前5分鐘
                score += 1.0 if command_centers == 1 else 0.5
            elif time_factor < 8:  # 5-8分鐘
                score += 1.0 if command_centers == 2 else 0.5
            else:
                score += min(command_centers / 3, 1.0)

            # 評估防禦設施
            defense_score = min((bunkers + missile_turrets) / (2 * max(command_centers, 1)), 1.0)
            score += defense_score

            # 評估工人數量
            ideal_workers = command_centers * 16
            worker_ratio = min(scvs / max(ideal_workers, 1), 1.0)
            score += worker_ratio

            return score / 3.0

        except Exception as e:
            logging.error(f"評估基地發展時發生錯誤: {str(e)}")
            return 0.0

    def evaluate_army_composition(self, states: Dict, predicted_actions: torch.Tensor) -> float:
        """評估軍隊組成的合理性"""
        try:
            units = states['entity']

            # 計算各種單位數量
            marines = self._tensor_to_item(torch.sum(self._check_unit_type(units[:, :, 0], Terran.Marine)))
            marauders = self._tensor_to_item(torch.sum(self._check_unit_type(units[:, :, 0], Terran.Marauder)))
            tanks = self._tensor_to_item(torch.sum(self._check_unit_type(units[:, :, 0], Terran.SiegeTank)))
            medivacs = self._tensor_to_item(torch.sum(self._check_unit_type(units[:, :, 0], Terran.Medivac)))

            total_army = marines + marauders + tanks + medivacs

            if total_army > 0:
                # 計算單位比例
                marine_ratio = marines / total_army
                marauder_ratio = marauders / total_army
                tank_ratio = tanks / total_army
                medivac_ratio = medivacs / total_army

                score = 0.0
                if marine_ratio > 0.4:  # 應該有足夠的海軍陸戰隊
                    score += 0.3
                if marauder_ratio > 0.2:  # 應該有足夠的掠奪者
                    score += 0.3
                if tank_ratio > 0.1:  # 應該有一些坦克
                    score += 0.2
                if medivac_ratio > 0.1:  # 應該有足夠的醫療艦
                    score += 0.2

                return score

            return 0.0

        except Exception as e:
            logging.error(f"評估軍隊組成時發生錯誤: {str(e)}")
            return 0.0

    def evaluate_resource_management(self, states: Dict, predicted_actions: torch.Tensor) -> float:
        """評估資源管理"""
        try:
            scalar = states['scalar']
            units = states['entity']

            minerals = self._tensor_to_item(scalar[:, 0].mean())
            vespene = self._tensor_to_item(scalar[:, 1].mean())
            supply_used = self._tensor_to_item(scalar[:, 2].mean())
            supply_total = max(self._tensor_to_item(scalar[:, 3].mean()), 1)

            score = 0.0

            # 評估資源積累
            if minerals < 1000:
                score += 0.3
            if vespene < 500:
                score += 0.2

            # 評估人口供給
            supply_ratio = supply_used / supply_total
            if 0.7 <= supply_ratio <= 0.9:
                score += 0.3

            # 評估採集效率
            refineries = self._tensor_to_item(torch.sum(self._check_unit_type(units[:, :, 0], Terran.Refinery)))
            scvs = self._tensor_to_item(torch.sum(self._check_unit_type(units[:, :, 0], Terran.SCV)))

            workers_per_refinery = 3
            ideal_gas_workers = refineries * workers_per_refinery

            if scvs >= ideal_gas_workers:
                score += 0.2

            return score

        except Exception as e:
            logging.error(f"評估資源管理時發生錯誤: {str(e)}")
            return 0.0
    def evaluate_combat_effectiveness(self, states: Dict, predicted_actions: torch.Tensor) -> float:
        """評估戰鬥效能"""
        try:
            attack_score = self._evaluate_attack_timing(states, predicted_actions)
            target_score = self._evaluate_target_selection(states, predicted_actions)
            micro_score = self._evaluate_unit_micro(states, predicted_actions)

            return (attack_score + target_score + micro_score) / 3.0

        except Exception as e:
            logging.error(f"評估戰鬥效能時發生錯誤: {str(e)}")
            return 0.0

    def _evaluate_attack_timing(self, states: Dict, predicted_actions: torch.Tensor) -> float:
        """評估攻擊時機"""
        try:
            units = states['entity']

            # 計算戰鬥單位數量
            combat_units = [
                Terran.Marine,
                Terran.Marauder,
                Terran.SiegeTank
            ]

            army_units = self._tensor_to_item(
                torch.sum(self._check_unit_types(units[:, :, 0], combat_units))
            )

            # 檢查是否有攻擊指令
            attack_commands = self._tensor_to_item(
                torch.sum((predicted_actions == actions.FUNCTIONS.Attack_screen.id).float())
            )

            score = 0.0

            # 評估進攻時機
            if army_units > 10 and attack_commands > 0:
                score += 0.5

            # 評估防守時機
            if army_units < 5 and attack_commands == 0:
                score += 0.5

            return score

        except Exception as e:
            logging.error(f"評估攻擊時機時發生錯誤: {str(e)}")
            return 0.0

    def _evaluate_target_selection(self, states: Dict, predicted_actions: torch.Tensor) -> float:
        """評估目標選擇"""
        try:
            units = states['entity']
            score = 0.0

            # 獲取敵方單位
            enemy_mask = (units[:, :, 1] == 4)  # alliance = 4 表示敵方
            enemy_units = units[enemy_mask]

            if len(enemy_units) > 0:
                # 檢查高價值目標
                high_value_targets = [
                    Terran.SiegeTank,
                    Terran.Medivac,
                    Protoss.Colossus,
                    Zerg.Ultralisk
                ]

                high_value_mask = self._check_unit_types(enemy_units[:, 0], high_value_targets)
                if self._tensor_to_item(high_value_mask.sum()) > 0:
                    target = predicted_actions.argmax(dim=1)
                    if self._tensor_to_item(high_value_mask[target]):
                        score += 0.6

            return score

        except Exception as e:
            logging.error(f"評估目標選擇時發生錯誤: {str(e)}")
            return 0.0

    def _evaluate_unit_micro(self, states: Dict, predicted_actions: torch.Tensor) -> float:
        """評估單位微操作"""
        try:
            units = states['entity']
            score = 0.0

            # 評估單位分散程度
            unit_positions = units[:, :, 5:7]  # x, y coordinates
            if len(unit_positions) > 1:
                distances = torch.cdist(unit_positions, unit_positions)
                avg_distance = self._tensor_to_item(distances.mean())

                if 2.0 <= avg_distance <= 5.0:
                    score += 0.3

            # 評估受傷單位的撤退
            health = units[:, :, 2]
            damaged_units = self._tensor_to_item((health < 0.5).sum())
            if damaged_units > 0:
                retreat_commands = self._tensor_to_item(
                    (predicted_actions == actions.FUNCTIONS.Move_screen.id).any()
                )
                if retreat_commands:
                    score += 0.3

            # 評估特殊單位的能力使用
            special_units = [Terran.SiegeTank, Terran.Medivac]
            special_unit_count = self._tensor_to_item(
                torch.sum(self._check_unit_types(units[:, :, 0], special_units))
            )

            if special_unit_count > 0:
                ability_actions = [
                    actions.FUNCTIONS.Morph_SiegeMode_quick.id,
                    actions.FUNCTIONS.Effect_Heal_unit.id
                ]

                ability_used = any(
                    self._tensor_to_item((predicted_actions == action_id).any())
                    for action_id in ability_actions
                )

                if ability_used:
                    score += 0.4

            return score

        except Exception as e:
            logging.error(f"評估單位微操作時發生錯誤: {str(e)}")
            return 0.0

class PretrainValidator:
    """預訓練驗證器"""

    def __init__(self, device: torch.device):
        self.device = device
        self.evaluator = GameStateEvaluator()

    async def validate(self, model: torch.nn.Module, val_loader: torch.utils.data.DataLoader) -> PretrainValidationMetrics:
        """執行預訓練驗證"""
        model.eval()
        total_loss = 0.0
        strategic_scores = []
        resource_scores = []
        combat_scores = []
        build_scores = []
        num_batches = 0

        try:
            with torch.no_grad():
                for batch_idx, batch in enumerate(val_loader):
                    try:
                        # 確保數據在正確的設備上
                        states = {
                            'scalar': batch['state']['scalar'].to(self.device),
                            'entity': batch['state']['entity'].to(self.device),
                            'spatial': batch['state']['spatial'].to(self.device)
                        }
                        actions = batch['action']['action_type'].to(self.device)

                        # 前向傳播
                        outputs = model(states['scalar'], states['entity'], states['spatial'])

                        # 計算損失
                        loss = self._compute_loss(outputs, actions)
                        total_loss += loss.item()
                        num_batches += 1

                        # 評估各種指標
                        strategic_score = (
                                  self.evaluator.evaluate_base_development(states, outputs[0]) +
                                  self.evaluator.evaluate_army_composition(states, outputs[0])
                          ) / 2.0
                        strategic_scores.append(strategic_score)

                        resource_score = self.evaluator.evaluate_resource_management(states, outputs[0])
                        resource_scores.append(resource_score)

                        combat_score = self.evaluator.evaluate_combat_effectiveness(states, outputs[0])
                        combat_scores.append(combat_score)

                        # 計算建造評分
                        build_score = 0.0
                        if 'build_order' in batch and 'build_units' in batch:
                            build_order = batch['build_order'].to(self.device)
                            build_units = batch['build_units'].to(self.device)

                            build_order_loss = F.mse_loss(outputs[2], build_order)
                            build_units_loss = F.mse_loss(outputs[3], build_units)

                            # 計算平均建造分數
                            build_score = 1.0 - (build_order_loss.item() + build_units_loss.item()) / 2

                        build_scores.append(build_score)

                    except Exception as batch_e:
                        logging.error(f"處理驗證批次 {batch_idx} 時發生錯誤: {str(batch_e)}")
                        continue

                # 計算平均分數
                metrics = PretrainValidationMetrics(
                    loss=total_loss / max(num_batches, 1),
                    strategic_score=np.mean(strategic_scores) if strategic_scores else 0.0,
                    resource_efficiency=np.mean(resource_scores) if resource_scores else 0.0,
                    combat_effectiveness=np.mean(combat_scores) if combat_scores else 0.0,
                    build_order_coherence=np.mean(build_scores) if build_scores else 0.0,
                    timestamp=datetime.now().isoformat()
                )

                return metrics

        except Exception as e:
            logging.error(f"驗證過程中發生錯誤: {str(e)}\n{traceback.format_exc()}")
            return PretrainValidationMetrics()

    def _compute_loss(self, outputs: torch.Tensor, actions: Dict[str, torch.Tensor]) -> torch.Tensor:
        """計算損失"""
        try:
            criterion = torch.nn.CrossEntropyLoss()
            return criterion(outputs[0], actions['action_type'].squeeze())
        except Exception as e:
            logging.error(f"計算損失時發生錯誤: {str(e)}")
            return torch.tensor(float('inf'), device=self.device)

    def get_metrics_summary(self, metrics: PretrainValidationMetrics) -> Dict:
        """獲取驗證指標摘要"""
        return {
            'timestamp': metrics.timestamp,
            'loss': float(metrics.loss),
            'scores': {
                'strategic': float(metrics.strategic_score),
                'resource': float(metrics.resource_efficiency),
                'combat': float(metrics.combat_effectiveness),
                'build_order': float(metrics.build_order_coherence)
            },
            'overall_score': float(
                (metrics.strategic_score +
                 metrics.resource_efficiency +
                 metrics.combat_effectiveness +
                 metrics.build_order_coherence) / 4.0
            )
        }