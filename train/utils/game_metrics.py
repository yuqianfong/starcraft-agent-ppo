import logging
from dataclasses import dataclass, field
from typing import Dict, Any, Optional
import numpy as np
from pysc2.lib import features, units


@dataclass
class GameMetrics:
    """遊戲指標追蹤"""
    # 基本指標
    resources: Dict[str, int] = field(default_factory=lambda: {
        "minerals": 0,
        "vespene": 0
    })

    # 單位相關
    units: Dict[str, int] = field(default_factory=lambda: {
        "workers": 0,
        "army": 0,
        "buildings": 0
    })

    # 戰鬥相關
    combat: Dict[str, int] = field(default_factory=lambda: {
        "units_killed": 0,
        "units_lost": 0,
        "damage_dealt": 0,
        "damage_taken": 0,
        "total_unit_value": 0
    })

    game_result: Optional[str] = None  # 新增這行

    def update_result(self, reward: float):
        """更新遊戲結果"""
        self.game_result = "Win" if reward > 0 else "Loss"

    def _safe_convert_array(self, arr) -> Optional[np.ndarray]:
        """安全地轉換numpy數組"""
        try:
            if isinstance(arr, np.ndarray):
                return arr
            return np.array(arr)
        except:
            return None

    def _safe_compare_unit_type(self, unit_type, target_type) -> bool:
        """安全地比較單位類型"""
        try:
            unit_type_arr = self._safe_convert_array(unit_type)
            if unit_type_arr is None:
                return False

            target_type_arr = self._safe_convert_array(target_type)
            if target_type_arr is None:
                return False

            return np.any(unit_type_arr == target_type_arr)
        except:
            return False

    def _is_unit_type(self, unit, target_type) -> bool:
        """檢查單位是否為指定類型"""
        try:
            if not hasattr(unit, 'unit_type'):
                return False
            return self._safe_compare_unit_type(unit.unit_type, target_type)
        except:
            return False

    def _is_worker(self, unit) -> bool:
        """判斷是否為工人單位"""
        return self._is_unit_type(unit, units.Terran.SCV)

    def _is_building(self, unit) -> bool:
        """判斷是否為建築"""
        building_types = {
            units.Terran.CommandCenter,
            units.Terran.SupplyDepot,
            units.Terran.Barracks,
            units.Terran.Factory,
            units.Terran.Starport,
            units.Terran.EngineeringBay,
            units.Terran.Armory,
            units.Terran.Bunker,
            units.Terran.MissileTurret,
            units.Terran.Refinery
        }

        if not hasattr(unit, 'unit_type'):
            return False

        return any(self._safe_compare_unit_type(unit.unit_type, building_type)
                   for building_type in building_types)

    def _safe_convert_to_int(self, value: Any) -> int:
        """安全地將值轉換為整數"""
        try:
            if isinstance(value, np.ndarray):
                if value.size == 0:
                    return 0
                value = value.item() if value.size == 1 else float(value.flat[0])
            return int(float(value))
        except:
            return 0

    def update(self, obs: dict):
        """根據觀察更新遊戲指標"""
        try:
            # 更新資源
            if "player" in obs:
                player_data = obs["player"]
                if isinstance(player_data, (list, tuple, np.ndarray)) and len(player_data) >= 3:
                    self.resources["minerals"] = self._safe_convert_to_int(player_data[1])
                    self.resources["vespene"] = self._safe_convert_to_int(player_data[2])

            # 更新單位數量
            if "feature_units" in obs:
                player_units = obs.get("feature_units", [])

                workers = sum(1 for unit in player_units if self._is_worker(unit))
                buildings = sum(1 for unit in player_units if self._is_building(unit))
                army = sum(1 for unit in player_units
                           if not self._is_worker(unit) and not self._is_building(unit))

                self.units["workers"] = workers
                self.units["buildings"] = buildings
                self.units["army"] = army

            # 更新戰鬥統計
            if "score_by_vital" in obs:
                score = obs.get("score_by_vital", [0] * 5)
                if len(score) >= 5:
                    self.combat["units_killed"] = self._safe_convert_to_int(score[1])
                    self.combat["units_lost"] = self._safe_convert_to_int(score[2])
                    self.combat["damage_dealt"] = self._safe_convert_to_int(score[3])
                    self.combat["damage_taken"] = self._safe_convert_to_int(score[4])

            # 更新總單位價值
            if "score_cumulative" in obs:
                score_cum = obs.get("score_cumulative", {})
                if hasattr(score_cum, 'total_value_units'):
                    self.combat["total_unit_value"] = self._safe_convert_to_int(
                        score_cum.total_value_units
                    )

        except Exception as e:
            logging.error(f"更新遊戲指標時發生錯誤: {str(e)}")

    def to_dict(self) -> Dict:
        """將指標轉換為字典格式"""
        return {
            "resources": self.resources.copy(),
            "units": self.units.copy(),
            "combat": self.combat.copy(),
            "game_result": self.game_result
        }

    def get_summary(self) -> Dict:
        """獲取摘要統計"""
        return {
            "total_resources": self.resources["minerals"] + self.resources["vespene"],
            "total_units": sum(self.units.values()),
            "combat_effectiveness": (
                self.combat["units_killed"] - self.combat["units_lost"]
                if self.combat["units_lost"] > 0
                else self.combat["units_killed"]
            ),
            "resource_collection_rate": {
                "minerals": self.resources["minerals"],
                "vespene": self.resources["vespene"]
            },
            "unit_composition": {
                "workers": self.units["workers"],
                "army": self.units["army"],
                "buildings": self.units["buildings"]
            },
            "combat_statistics": {
                "kills": self.combat["units_killed"],
                "losses": self.combat["units_lost"],
                "damage_ratio": (
                        self.combat["damage_dealt"] / max(1, self.combat["damage_taken"])
                )
            }
        }

    def reset(self):
        """重置所有指標"""
        self.resources = {
            "minerals": 0,
            "vespene": 0
        }
        self.units = {
            "workers": 0,
            "army": 0,
            "buildings": 0
        }
        self.combat = {
            "units_killed": 0,
            "units_lost": 0,
            "damage_dealt": 0,
            "damage_taken": 0,
            "total_unit_value": 0
        }