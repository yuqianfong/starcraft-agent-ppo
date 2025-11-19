# train/configs/model_config.py
from dataclasses import dataclass
import numpy as np
from pysc2.lib import units


@dataclass
class ModelConfig:
    # 基礎模型參數
    scalar_input_size: int = 11
    entity_input_size: int = 26
    spatial_input_channels: int = 27
    hidden_size: int = 512
    action_output_size: int = 1000
    max_entities: int = 32  # 最大單位數量
    delay_size: int = 16  # 延遲動作的數量

    # 改進的PPO參數
    clip_epsilon: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.02
    max_grad_norm: float = 1.0
    batch_size: int = 64
    n_epochs: int = 5
    gamma: float = 0.995
    gae_lambda: float = 0.97

    # 探索參數
    exploration_rate: float = 0.8
    exploration_decay: float = 0.9999
    min_exploration_rate: float = 0.15

    # 建造相關參數
    build_order_size: int = 50  # 建造順序的種類數量
    build_unit_size: int = 30  # 可建造單位的種類數量
    bo_probability: float = 0.8  # 建造順序的概率
    bu_probability: float = 0.5  # 建造單位的概率

    # 主要獎勵參數
    reward_scaling: float = 2.0
    success_reward: float = 10.0  # 勝利獎勵
    kill_reward: float = 5.0  # 擊殺獎勵
    damage_reward: float = 0.5  # 傷害獎勵

    # 經濟發展獎勵
    resource_reward: float = 0.5  # 提高資源獎勵
    worker_reward: float = 0.3  # 工人獎勵
    supply_reward: float = 0.4  # 人口供給獎勵
    army_reward: float = 0.4  # 軍隊獎勵
    building_reward: float = 0.3  # 建築獎勵

    # 探索獎勵
    exploration_reward: float = 0.4  # 探索獎勵
    enemy_discovery_reward: float = 0.5  # 發現敵人獎勵
    scout_survival_reward: float = 0.3  # 斥候存活獎勵
    base_discovery_reward: float = 1.0  # 發現敵方基地獎勵

    # 學習率設置
    learning_rate: float = 1e-4
    min_learning_rate: float = 1e-6
    lr_decay_steps: int = 1000
    lr_decay_rate: float = 0.95
    warmup_steps: int = 100

    # 添加 dropout 率
    dropout_rate: float = 0.1  # 添加這行
    attention_dropout: float = 0.1  # 注意力機制的 dropout 率
    residual_dropout: float = 0.1  # 殘差連接的 dropout 率
    layer_dropout: float = 0.1  # 層間 dropout 率

    # 添加 Transformer 相關參數
    num_attention_heads: int = 8  # 注意力頭數
    num_transformer_layers: int = 6  # Transformer 層數
    transformer_ff_dim: int = 2048  # 前饋網路維度
    attention_dropout: float = 0.1  # 注意力 dropout 率
    # 檢查點設置
    checkpoint_dir: str = "checkpoints"
    save_frequency: int = 1000
    keep_checkpoint_max: int = 5

    # 遊戲相關損失權重
    exploration_loss_weight: float = 0.3  # 探索損失權重
    resource_loss_weight: float = 0.4  # 資源採集損失權重
    combat_loss_weight: float = 0.3  # 戰鬥損失權重
    tech_loss_weight: float = 0.3  # 科技發展損失權重
    economy_loss_weight: float = 0.4  # 經濟發展損失權重
    army_comp_loss_weight: float = 0.3  # 部隊組成損失權重
    vision_loss_weight: float = 0.2  # 視野控制損失權重
    micro_loss_weight: float = 0.3  # 微操作損失權重
    macro_loss_weight: float = 0.4  # 宏觀策略損失權重

    # 訓練相關損失權重
    imitation_loss_weight: float = 0.5  # 模仿學習損失權重
    auxiliary_task_weight: float = 0.3  # 輔助任務損失權重
    diversity_loss_weight: float = 0.2  # 策略多樣性損失權重

    # 預訓練指標
    pretrain_knowledge_weight: float = 0.6  # 預訓練知識權重
    knowledge_distill_temp: float = 2.0  # 知識蒸餾溫度參數

    # 遊戲階段權重
    early_game_weight: float = 1.2  # 早期階段權重
    mid_game_weight: float = 1.0  # 中期階段權重
    late_game_weight: float = 0.8  # 後期階段權重

    # 單位管理權重
    unit_micro_weight: float = 0.4  # 單位微操作權重
    positioning_weight: float = 0.3  # 單位定位權重
    target_priority_weight: float = 0.4  # 目標優先級權重
    formation_weight: float = 0.3  # 部隊陣型權重

    # 資源管理權重
    mineral_management_weight: float = 0.4  # 礦物管理權重
    vespene_management_weight: float = 0.5  # 瓦斯管理權重
    worker_distribution_weight: float = 0.4  # 工人分配權重
    resource_spending_weight: float = 0.4  # 資源使用效率權重

    def get_shaped_reward(self, raw_reward: float, obs: dict, prev_obs: dict = None) -> float:
        """整合經濟發展、軍事行動和探索的獎勵函數"""
        shaped_reward = 0.0

        try:
            # 1. 勝利/失敗獎勵 (主要獎勵)
            if raw_reward > 0:  # 勝利
                shaped_reward += self.success_reward * 10
            elif raw_reward < 0:  # 失敗
                shaped_reward -= self.success_reward * 5

            if not isinstance(obs, dict) or not isinstance(prev_obs, dict):
                return shaped_reward

            # 2. 資源管理獎勵
            # 礦物收集
            minerals_gained = obs.get('minerals', 0) - prev_obs.get('minerals', 0)
            if minerals_gained > 0:
                shaped_reward += minerals_gained * self.resource_reward

            # 瓦斯收集
            vespene_gained = obs.get('vespene', 0) - prev_obs.get('vespene', 0)
            if vespene_gained > 0:
                shaped_reward += vespene_gained * self.resource_reward * 2.0

            # 工人數量
            feature_units = obs.get('feature_units', [])
            workers = sum(1 for unit in feature_units
                          if hasattr(unit, 'is_worker') and unit.is_worker)
            prev_workers = sum(1 for unit in prev_obs.get('feature_units', [])
                               if hasattr(unit, 'is_worker') and unit.is_worker)
            if workers > prev_workers:
                shaped_reward += (workers - prev_workers) * self.worker_reward

            # 人口供給
            current_supply = obs.get('player', []).get('food_cap', 0)
            prev_supply = prev_obs.get('player', []).get('food_cap', 0)
            if current_supply > prev_supply:
                shaped_reward += (current_supply - prev_supply) * self.supply_reward

            # 3. 戰鬥相關獎勵
            score_cumulative = obs.get('score_cumulative', {})
            prev_score_cumulative = prev_obs.get('score_cumulative', {})

            # 擊殺獎勵
            current_kills = score_cumulative.get('killed_value_units', 0)
            prev_kills = prev_score_cumulative.get('killed_value_units', 0)
            if current_kills > prev_kills:
                shaped_reward += (current_kills - prev_kills) * self.kill_reward

            # 傷害獎勵
            current_damage = score_cumulative.get('damaged_value_units', 0)
            prev_damage = prev_score_cumulative.get('damaged_value_units', 0)
            if current_damage > prev_damage:
                shaped_reward += (current_damage - prev_damage) * self.damage_reward

            # 4. 軍隊發展獎勵
            army_units = sum(1 for unit in feature_units
                             if hasattr(unit, 'is_worker') and not unit.is_worker and
                             hasattr(unit, 'is_building') and not unit.is_building)
            prev_army = sum(1 for unit in prev_obs.get('feature_units', [])
                            if hasattr(unit, 'is_worker') and not unit.is_worker and
                            hasattr(unit, 'is_building') and not unit.is_building)
            if army_units > prev_army:
                shaped_reward += (army_units - prev_army) * self.army_reward

            # 5. 建築獎勵
            buildings = sum(1 for unit in feature_units
                            if hasattr(unit, 'is_building') and unit.is_building)
            prev_buildings = sum(1 for unit in prev_obs.get('feature_units', [])
                                 if hasattr(unit, 'is_building') and unit.is_building)
            if buildings > prev_buildings:
                shaped_reward += (buildings - prev_buildings) * self.building_reward

            # 6. 探索相關獎勵
            # 計算視野範圍的變化
            current_vision = obs.get('feature_minimap', {}).get('visibility_map', [])
            prev_vision = prev_obs.get('feature_minimap', {}).get('visibility_map', [])

            if len(current_vision) > 0 and len(prev_vision) > 0:
                # 計算新探索的區域
                new_explored = np.sum(current_vision > prev_vision)
                if new_explored > 0:
                    shaped_reward += new_explored * self.exploration_reward

            # 發現敵方單位獎勵
            current_enemies = sum(1 for unit in obs.get('feature_units', [])
                                  if hasattr(unit, 'alliance') and unit.alliance == 2)
            prev_enemies = sum(1 for unit in prev_obs.get('feature_units', [])
                               if hasattr(unit, 'alliance') and unit.alliance == 2)

            if current_enemies > prev_enemies:
                shaped_reward += (current_enemies - prev_enemies) * self.enemy_discovery_reward

            # 斥候單位存活獎勵
            scouts = sum(1 for unit in obs.get('feature_units', [])
                         if hasattr(unit, 'unit_type') and unit.unit_type in [
                             units.Terran.SCV,  # 工人也可以作為斥候
                             units.Terran.Reaper,  # 死神是很好的斥候單位
                             units.Terran.Marine  # 海軍陸戰隊也可以作為早期斥候
                         ])

            # 如果斥候在敵方視野範圍內存活，給予額外獎勵
            enemy_area = obs.get('feature_minimap', {}).get('player_relative', []) == 4
            if np.any(enemy_area) and scouts > 0:
                shaped_reward += scouts * self.scout_survival_reward

            # 發現敵方基地獎勵
            enemy_buildings = sum(1 for unit in obs.get('feature_units', [])
                                  if hasattr(unit, 'alliance') and unit.alliance == 2 and
                                  hasattr(unit, 'is_building') and unit.is_building)
            if enemy_buildings > 0:
                shaped_reward += self.base_discovery_reward

            # 地圖覆蓋率獎勵
            if current_vision is not None:
                vision_percentage = np.mean(current_vision > 0)
                shaped_reward += vision_percentage * self.exploration_reward

        except Exception as e:
            pass

        return shaped_reward * self.reward_scaling

    def get_learning_rate(self, step: int) -> float:
        """自適應學習率"""
        if step < self.warmup_steps:
            return self.learning_rate * (step / self.warmup_steps)

        decay_steps = max(0, step - self.warmup_steps)
        decay_factor = self.lr_decay_rate ** (decay_steps / self.lr_decay_steps)

        return max(self.min_learning_rate,
                   self.learning_rate * decay_factor)