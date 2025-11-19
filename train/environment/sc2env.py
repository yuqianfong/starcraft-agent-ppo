import os
import asyncio
from pysc2.env import sc2_env
from pysc2.lib import actions, features, units
from pysc2.env.environment import TimeStep
import logging
import numpy as np
from train.configs import EnvironmentConfig
import time

class AlphaStarEnv:
    def __init__(self, env, map_name):
        self._env = env
        self._base_location = None  # 將初始基地位置設為 None
        self.map_name = map_name
        self.max_retries = 3
        self.retry_delay = 5

    async def reset(self):
        """改進的重置函數"""
        try:
            timesteps = self._env.reset()
            if not timesteps or not isinstance(timesteps, (list, tuple)):
                raise ValueError("環境重置失敗")

            # 檢測基地位置
            obs = timesteps[0].observation
            self._set_base_location(obs)

            return timesteps
        except Exception as e:
            logging.error(f"環境重置錯誤: {str(e)}")
            raise

    def _set_base_location(self, obs):
        """改進的基地位置檢測"""
        try:
            # 使用 feature_minimap 而不是移動基地
            player_relative = obs['feature_minimap'][features.MINIMAP_FEATURES.player_relative.index]
            player_y, player_x = (player_relative == features.PlayerRelative.SELF).nonzero()

            if len(player_y) > 0 and len(player_x) > 0:
                # 只記錄位置，不進行移動
                base_x = int(np.median(player_x))
                base_y = int(np.median(player_y))
                self._base_location = [base_x, base_y]
            else:
                # 使用預設位置
                if self.map_name == 'Simple64':
                    self._base_location = [32, 32]
                else:
                    self._base_location = [42, 42]

        except Exception as e:
            logging.error(f"基地位置檢測失敗：{e}")
            self._base_location = [32, 32]  # 使用預設值

    def _process_observation(self, obs):
        """處理觀察數據，確保空間特徵有正確的通道數"""
        try:
            # 設定空間特徵通道數
            spatial_channels = 27  # 確保與其他地方一致

            # 初始化空間特徵陣列
            spatial_features = np.zeros((spatial_channels, 84, 84), dtype=np.float32)

            # 如果有特徵螢幕資料，進行處理
            if 'feature_screen' in obs:
                screen = obs['feature_screen']
                # 獲取所有可用的特徵
                features_list = [
                    'height_map', 'visibility', 'creep', 'power',
                    'player_id', 'player_relative', 'unit_type', 'selected',
                    'unit_hit_points', 'unit_hit_points_ratio', 'unit_energy',
                    'unit_energy_ratio', 'unit_shields', 'unit_shields_ratio',
                    'unit_density', 'unit_density_aa', 'effects',
                    'hallucinations', 'cloaked', 'blip', 'buffs',
                    'buff_duration', 'active', 'buildable', 'pathable',
                    'placeholder', 'active_build_progress'
                ]

                # 填充每個通道
                for i, feature_name in enumerate(features_list):
                    if i < len(screen):
                        spatial_features[i] = screen[i]

            # 更新觀察字典
            obs['feature_screen'] = spatial_features

            return obs

        except Exception as e:
            logging.error(f"處理觀察數據時發生錯誤: {str(e)}")
            return obs

    def step(self, actions):
        """執行動作"""
        timesteps = self._env.step(actions)
        # 將返回值轉換為 TimeStep 類型
        if isinstance(timesteps, (list, tuple)):
            timesteps = [TimeStep(
                step_type=ts.step_type,
                reward=ts.reward,
                discount=ts.discount,
                observation=ts.observation
            ) for ts in timesteps]
        return timesteps

    def close(self):
        """
        關閉環境
        """
        return self._env.close()

    def __getattr__(self, name):
        """
        代理調用環境的其他屬性
        """
        return getattr(self._env, name)


def create_env(config):
    """創建並配置 StarCraft II 環境"""
    if not isinstance(config, EnvironmentConfig):
        raise TypeError("config 必須是 EnvironmentConfig 類型")
    try:
        if config.screen_size <= 0 or config.minimap_size <= 0:
            raise ValueError("螢幕和小地圖尺寸必須為正數")

        # 直接讀取環境變數的值，如果是 '1' 則為 headless 模式
        headless = os.environ.get('SC2_HEADLESS') == '1'
        visualize = not headless

        interface = sc2_env.AgentInterfaceFormat(
            feature_dimensions=sc2_env.Dimensions(
                screen=(config.screen_size, config.screen_size),
                minimap=(config.minimap_size, config.minimap_size)
            ),
            use_feature_units=config.use_feature_units,
            action_space=actions.ActionSpace.FEATURES,
            camera_width_world_units=config.camera_width,
            raw_resolution=64
        )

        env = sc2_env.SC2Env(
            map_name=config.map_name,
            players=[
                sc2_env.Agent(sc2_env.Race.terran),
                sc2_env.Bot(sc2_env.Race.zerg, sc2_env.Difficulty.easy)
            ],
            agent_interface_format=interface,
            step_mul=config.step_mul,
            game_steps_per_episode=config.game_steps_per_episode,
            visualize=visualize,  # 使用環境變數來控制
            realtime=False,
            disable_fog=False
        )

        wrapped_env = AlphaStarEnv(env, map_name=config.map_name)
        logging.info(f"建立 SC2 環境 - 顯示模式: {'開啟' if visualize else '關閉'}")
        return wrapped_env

    except Exception as e:
        logging.error(f"環境創建失敗：{e}")
        raise


