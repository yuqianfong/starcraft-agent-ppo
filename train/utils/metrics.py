"train/utils/metrics.py"
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import json
import os
from datetime import datetime
import numpy as np
import logging
import torch


def convert_numpy_types(obj):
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
        return {str(k): convert_numpy_types(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_numpy_types(x) for x in obj]
    return obj


@dataclass
class GameMetrics:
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
        "damage_taken": 0
    })

    def update(self, obs):
        """根據觀察更新遊戲指標"""
        try:
            # 更新資源
            self.resources["minerals"] = obs.get("minerals", 0)
            self.resources["vespene"] = obs.get("vespene", 0)

            # 更新單位數量
            player_units = obs.get("player_units", [])
            self.units["workers"] = sum(1 for unit in player_units if unit.get("is_worker", False))
            self.units["army"] = sum(
                1 for unit in player_units if not unit.get("is_worker", False) and not unit.get("is_building", False))
            self.units["buildings"] = sum(1 for unit in player_units if unit.get("is_building", False))

            # 更新戰鬥統計
            self.combat["units_killed"] = obs.get("score_cumulative", {}).get("killed_value_units", 0)
            self.combat["units_lost"] = obs.get("score_cumulative", {}).get("lost_value_units", 0)
            self.combat["damage_dealt"] = obs.get("score_by_category", {}).get("damage_dealt", 0)
            self.combat["damage_taken"] = obs.get("score_by_category", {}).get("damage_taken", 0)

        except Exception as e:
            logging.error(f"更新遊戲指標時發生錯誤: {str(e)}")

    def to_dict(self) -> Dict:
        """將指標轉換為字典格式"""
        return {
            "resources": self.resources,
            "units": self.units,
            "combat": self.combat
        }


@dataclass
class EpisodeMetrics:
    episode_id: int
    total_steps: int
    total_reward: float
    win: bool
    avg_step_time: float
    actions_taken: Dict[int, int]
    action_success_rate: Dict[int, float]
    minerals_collected: int
    vespene_collected: int
    units_created: int
    units_lost: int
    structures_built: int
    gpu_metrics: Dict = None
    game_metrics: Optional[GameMetrics] = None
    ppo_loss: Optional[float] = None
    memory_size: int = 0
    batch_size: int = 32
    action_distribution: Dict[int, int] = field(default_factory=dict)

    def to_dict(self):
        base_dict = {
            "episode_id": self.episode_id,
            "total_steps": self.total_steps,
            "total_reward": float(self.total_reward),
            "win": bool(self.win),
            "avg_step_time": float(self.avg_step_time),
            "actions_taken": convert_numpy_types(self.actions_taken),
            "action_success_rate": convert_numpy_types(self.action_success_rate),
            "minerals_collected": int(self.minerals_collected),
            "vespene_collected": int(self.vespene_collected),
            "units_created": int(self.units_created),
            "units_lost": int(self.units_lost),
            "structures_built": int(self.structures_built)
        }

        if self.gpu_metrics:
            base_dict["gpu_metrics"] = convert_numpy_types(self.gpu_metrics)

        if self.game_metrics:
            base_dict["game_metrics"] = convert_numpy_types(self.game_metrics.to_dict())

        if self.ppo_loss is not None:
            base_dict["ppo_loss"] = float(self.ppo_loss)

        return base_dict


class TrainingLogger:
    def __init__(self, log_dir: str = "training_logs"):
        """初始化訓練記錄器"""
        self.log_dir = log_dir
        self.current_session = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_dir = os.path.join(log_dir, self.current_session)
        self.episodes: List[EpisodeMetrics] = []
        self._setup_directories()

        self.performance_metrics = {
            "gpu_memory_usage": [],
            "step_times": [],
            "peak_memory_usage": 0.0,
            "average_step_time": 0.0
        }

    def _setup_directories(self):
        """創建必要的目錄結構"""
        os.makedirs(self.session_dir, exist_ok=True)
        os.makedirs(os.path.join(self.session_dir, "checkpoints"), exist_ok=True)
        os.makedirs(os.path.join(self.session_dir, "performance"), exist_ok=True)

    def log_episode(self, metrics: EpisodeMetrics):
        """記錄單個回合的指標"""
        self.episodes.append(metrics)
        self._save_episode(metrics)
        self._update_performance_metrics(metrics)

    def _update_performance_metrics(self, metrics: EpisodeMetrics):
        """更新性能指標"""
        if metrics.gpu_metrics:
            self.performance_metrics["gpu_memory_usage"].append(
                float(metrics.gpu_metrics.get("memory_allocated", 0))
            )
            self.performance_metrics["peak_memory_usage"] = float(max(
                self.performance_metrics["peak_memory_usage"],
                metrics.gpu_metrics.get("max_memory_allocated", 0)
            ))

        self.performance_metrics["step_times"].append(float(metrics.avg_step_time))
        self.performance_metrics["average_step_time"] = float(np.mean(
            self.performance_metrics["step_times"]
        ))

    def _save_episode(self, metrics: EpisodeMetrics):
        """保存回合數據到文件"""
        try:
            json_path = os.path.join(self.session_dir, f"episode_{metrics.episode_id}.json")
            data = convert_numpy_types(metrics.to_dict())
            with open(json_path, "w", encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)

            if metrics.episode_id % 10 == 0:
                self._save_performance_metrics()

        except Exception as e:
            logging.error(f"保存回合數據時發生錯誤: {str(e)}")

    def _save_performance_metrics(self):
        """保存性能指標"""
        try:
            metrics_path = os.path.join(
                self.session_dir,
                "performance",
                f"performance_metrics.json"
            )
            data = convert_numpy_types(self.performance_metrics)
            with open(metrics_path, "w", encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logging.error(f"保存性能指標時發生錯誤: {str(e)}")

    def save_summary(self):
        """保存訓練總結"""
        try:
            summary = self.get_summary()
            summary_path = os.path.join(self.session_dir, "training_summary.json")
            data = convert_numpy_types(summary)
            with open(summary_path, "w", encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logging.error(f"保存訓練總結時發生錯誤: {str(e)}")

    def get_summary(self) -> Dict:
        """獲取訓練總結"""
        if not self.episodes:
            return {}

        summary = {
            "total_episodes": len(self.episodes),
            "avg_reward": float(np.mean([ep.total_reward for ep in self.episodes])),
            "max_reward": float(max(ep.total_reward for ep in self.episodes)),
            "win_rate": float(np.mean([1 if ep.win else 0 for ep in self.episodes])),
            "avg_episode_length": float(np.mean([ep.total_steps for ep in self.episodes])),
            "performance_metrics": convert_numpy_types({
                "average_step_time": self.performance_metrics["average_step_time"],
                "peak_memory_usage": self.performance_metrics["peak_memory_usage"],
                "current_memory_usage": (
                    float(torch.cuda.memory_allocated() / 1024 ** 2)
                    if torch.cuda.is_available() else 0
                )
            })
        }

        return summary