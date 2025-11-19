import numpy as np
import logging
from typing import Dict, Optional, List
from dataclasses import dataclass


@dataclass
class RewardConfig:
    """獎勵配置"""
    # 基礎獎勵權重
    win_reward: float = 10.0
    lose_reward: float = -10.0

    # 資源相關獎勵
    resource_collection_weight: float = 0.3
    worker_efficiency_weight: float = 0.2
    resource_balance_weight: float = 0.2

    # 軍事相關獎勵
    army_value_weight: float = 0.4
    army_kills_weight: float = 0.5
    army_losses_weight: float = -0.3
    positioning_weight: float = 0.2

    # 科技發展獎勵
    tech_progress_weight: float = 0.3
    upgrade_completion_weight: float = 0.4

    # 探索獎勵
    exploration_weight: float = 0.2
    scouting_weight: float = 0.3

    # 建築相關獎勵
    building_progress_weight: float = 0.2
    base_expansion_weight: float = 0.4


class RewardShaper:
    """獎勵塑造器"""

    def __init__(self, config: RewardConfig):
        self.config = config
        self._prev_observations = {}
        self._base_locations = set()
        self._tech_states = set()

    def compute_reward(self,
                       obs: Dict,
                       prev_obs: Optional[Dict] = None,
                       action_taken: Optional[Dict] = None) -> float:
        """計算獎勵"""
        try:
            total_reward = 0.0

            # 基礎獎勵
            total_reward += self._compute_base_reward(obs)

            # 資源獎勵
            if prev_obs:
                resource_reward = self._compute_resource_reward(obs, prev_obs)
                total_reward += resource_reward

            # 軍事獎勵
            military_reward = self._compute_military_reward(obs, prev_obs)
            total_reward += military_reward

            # 科技獎勵
            tech_reward = self._compute_tech_reward(obs)
            total_reward += tech_reward

            # 探索獎勵
            exploration_reward = self._compute_exploration_reward(obs, prev_obs)
            total_reward += exploration_reward

            # 建築獎勵
            building_reward = self._compute_building_reward(obs, prev_obs)
            total_reward += building_reward

            # 保存當前觀察
            self._prev_observations = obs.copy()

            return total_reward

        except Exception as e:
            logging.error(f"計算獎勵時發生錯誤: {str(e)}")
            return 0.0

    def _compute_base_reward(self, obs: Dict) -> float:
        """計算基礎獎勵"""
        try:
            # 勝利/失敗獎勵
            if 'game_result' in obs:
                if obs['game_result'] == 'victory':
                    return self.config.win_reward
                elif obs['game_result'] == 'defeat':
                    return self.config.lose_reward
            return 0.0
        except Exception as e:
            logging.error(f"計算基礎獎勵時發生錯誤: {str(e)}")
            return 0.0

    def _compute_resource_reward(self, obs: Dict, prev_obs: Dict) -> float:
        """計算資源獎勵"""
        try:
            reward = 0.0

            # 資源收集效率
            current_minerals = obs.get('minerals', 0)
            prev_minerals = prev_obs.get('minerals', 0)
            current_vespene = obs.get('vespene', 0)
            prev_vespene = prev_obs.get('vespene', 0)

            mineral_rate = (current_minerals - prev_minerals) * self.config.resource_collection_weight
            vespene_rate = (current_vespene - prev_vespene) * self.config.resource_collection_weight
            reward += (mineral_rate + vespene_rate)

            # 工人效率
            worker_count = obs.get('worker_count', 0)
            ideal_workers = obs.get('ideal_worker_count', worker_count)
            worker_efficiency = min(worker_count / max(ideal_workers, 1), 1.0)
            reward += worker_efficiency * self.config.worker_efficiency_weight

            # 資源平衡
            if current_minerals + current_vespene > 0:
                balance_ratio = min(current_minerals, current_vespene) / (current_minerals + current_vespene)
                reward += balance_ratio * self.config.resource_balance_weight

            return reward

        except Exception as e:
            logging.error(f"計算資源獎勵時發生錯誤: {str(e)}")
            return 0.0

    def _compute_military_reward(self, obs: Dict, prev_obs: Optional[Dict]) -> float:
        """計算軍事獎勵"""
        try:
            reward = 0.0

            # 軍隊價值
            army_value = obs.get('army_value', 0)
            prev_army_value = prev_obs.get('army_value', 0) if prev_obs else 0
            value_diff = army_value - prev_army_value
            reward += value_diff * self.config.army_value_weight

            # 擊殺和損失
            units_killed = obs.get('units_killed', 0)
            prev_killed = prev_obs.get('units_killed', 0) if prev_obs else 0
            units_lost = obs.get('units_lost', 0)
            prev_lost = prev_obs.get('units_lost', 0) if prev_obs else 0

            kill_reward = (units_killed - prev_killed) * self.config.army_kills_weight
            loss_penalty = (units_lost - prev_lost) * self.config.army_losses_weight
            reward += (kill_reward + loss_penalty)

            # 單位定位
            if 'unit_positions' in obs:
                positioning_score = self._evaluate_positioning(obs['unit_positions'])
                reward += positioning_score * self.config.positioning_weight

            return reward

        except Exception as e:
            logging.error(f"計算軍事獎勵時發生錯誤: {str(e)}")
            return 0.0

    def _compute_tech_reward(self, obs: Dict) -> float:
        """計算科技獎勵"""
        try:
            reward = 0.0

            # 科技樹進展
            current_tech = set(obs.get('completed_upgrades', []))
            new_tech = current_tech - self._tech_states
            if new_tech:
                reward += len(new_tech) * self.config.tech_progress_weight
                self._tech_states = current_tech

            # 升級完成獎勵
            for upgrade in obs.get('active_upgrades', []):
                if upgrade.get('progress', 0) >= 1.0:
                    reward += self.config.upgrade_completion_weight

            return reward

        except Exception as e:
            logging.error(f"計算科技獎勵時發生錯誤: {str(e)}")
            return 0.0

    def _compute_exploration_reward(self, obs: Dict, prev_obs: Optional[Dict]) -> float:
        """計算探索獎勵"""
        try:
            reward = 0.0

            # 地圖探索
            if 'visibility_map' in obs:
                current_visible = np.sum(obs['visibility_map'] > 0)
                if prev_obs and 'visibility_map' in prev_obs:
                    prev_visible = np.sum(prev_obs['visibility_map'] > 0)
                    exploration_diff = current_visible - prev_visible
                    reward += exploration_diff * self.config.exploration_weight

            # 斥候獎勵
            if 'scout_locations' in obs:
                scout_reward = self._evaluate_scouting(obs['scout_locations'])
                reward += scout_reward * self.config.scouting_weight

            return reward

        except Exception as e:
            logging.error(f"計算探索獎勵時發生錯誤: {str(e)}")
            return 0.0

    def _compute_building_reward(self, obs: Dict, prev_obs: Optional[Dict]) -> float:
        """計算建築獎勵"""
        try:
            reward = 0.0

            # 建築進度
            current_buildings = obs.get('buildings', {})
            for building_id, building in current_buildings.items():
                if building.get('build_progress', 0) >= 1.0:
                    reward += self.config.building_progress_weight

            # 基地擴張
            current_bases = set(obs.get('base_locations', []))
            new_bases = current_bases - self._base_locations
            if new_bases:
                reward += len(new_bases) * self.config.base_expansion_weight
                self._base_locations = current_bases

            return reward

        except Exception as e:
            logging.error(f"計算建築獎勵時發生錯誤: {str(e)}")
            return 0.0

    def _evaluate_positioning(self, unit_positions: List[tuple]) -> float:
        """評估單位定位"""
        try:
            # 計算單位分散度
            if not unit_positions:
                return 0.0

            positions = np.array(unit_positions)
            centroid = positions.mean(axis=0)
            distances = np.linalg.norm(positions - centroid, axis=1)
            spread = distances.mean()

            # 根據分散度給予獎勵
            return min(spread / 10.0, 1.0)  # 標準化到 [0,1]

        except Exception as e:
            logging.error(f"評估單位定位時發生錯誤: {str(e)}")
            return 0.0

    def _evaluate_scouting(self, scout_locations: List[tuple]) -> float:
        """評估斥候效果"""
        try:
            if not scout_locations:
                return 0.0

            # 計算斥候覆蓋範圍
            coverage = len(set(scout_locations))  # 去重後的位置數
            return min(coverage / 20.0, 1.0)  # 標準化到 [0,1]

        except Exception as e:
            logging.error(f"評估斥候效果時發生錯誤: {str(e)}")
            return 0.0