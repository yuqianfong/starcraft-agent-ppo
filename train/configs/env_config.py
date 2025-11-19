# train/configs/env_config.py
from dataclasses import dataclass, field
from typing import Dict


@dataclass
class EnvironmentConfig:
    map_name: str = "Simple64"
    screen_size: int = 84
    minimap_size: int = 64
    step_mul: int = 8
    visualize: bool = True
    use_feature_units: bool = True
    camera_width: int = 128
    game_steps_per_episode: int = 0

    # 新增難度設置
    initial_difficulty: str = "very_easy"
    difficulty_schedule: Dict[int, str] = field(default_factory=lambda: {
        0: "very_easy",
        100: "easy",
        300: "medium",
        500: "medium_hard"
    })

    # 新增環境校驗參數
    validate_map: bool = True
    validate_race: bool = True
    timeout: int = 300
    max_reset_tries: int = 3

    # 新增自適應參數
    dynamic_step_mul: bool = True
    min_step_mul: int = 4
    max_step_mul: int = 16

    def get_current_difficulty(self, episode: int) -> str:
        """獲取當前難度"""
        current = self.initial_difficulty
        for ep_threshold, difficulty in sorted(self.difficulty_schedule.items()):
            if episode >= ep_threshold:
                current = difficulty
        return current

    def validate(self):
        """驗證配置參數"""
        if self.screen_size <= 0 or self.minimap_size <= 0:
            raise ValueError("螢幕和小地圖尺寸必須為正數")
        if self.step_mul < self.min_step_mul or self.step_mul > self.max_step_mul:
            raise ValueError(f"step_mul必須在{self.min_step_mul}到{self.max_step_mul}之間")
        if not isinstance(self.timeout, int) or self.timeout <= 0:
            raise ValueError("timeout必須是正整數")