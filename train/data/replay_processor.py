# data/replay_processor.py
import os
import gc
import json
import time
import logging
import asyncio
import numpy as np
import sc2reader
from typing import Dict, List, Tuple, Optional, Any
from pysc2.lib import actions, features, units
from datetime import datetime
import traceback


class ReplayProcessor:
    def __init__(self, num_workers: int = 4):
        """初始化重播處理器"""
        self.num_workers = num_workers
        self.setup_feature_configs()

        # 追蹤器
        self.known_abilities = set()
        self.known_unit_types = set()
        self.error_counts = {
            'file_errors': 0,
            'format_errors': 0,
            'validation_errors': 0,
            'processing_errors': 0
        }

        # 效能追蹤
        self.processing_times = []
        self.processed_files = 0
        self.successful_files = 0

        # 設定最小記憶體緩衝
        self.memory_buffer = 1024 * 1024 * 100  # 100MB

    def setup_feature_configs(self):
        """設置特徵配置"""
        # 標量特徵配置
        self.scalar_features = {
            'minerals': 0,
            'vespene': 1,
            'supply_used': 2,
            'supply_cap': 3,
            'worker_count': 4,
            'army_count': 5,
            'idle_worker_count': 6,
            'army_value': 7,
            'structures_value': 8,
            'tech_progress': 9,
            'time': 10
        }

        # 實體特徵配置
        self.entity_features = {
            'unit_type': 0,
            'alliance': 1,
            'health': 2,
            'shield': 3,
            'energy': 4,
            'x': 5,
            'y': 6,
            'is_selected': 7,
            'on_screen': 8,
            'order_length': 9,
            'weapon_cooldown': 10
        }

        # 空間特徵配置
        self.spatial_channels = 27

    async def process_replays(self) -> List[Dict]:
        """非同步處理所有重播檔案"""
        try:
            replay_files = await self._get_replay_files()
            if not replay_files:
                logging.warning("未找到重播檔案")
                return []

            tasks = []
            sem = asyncio.Semaphore(self.num_workers)

            for replay_file in replay_files:
                task = asyncio.create_task(
                    self._process_single_replay_async(replay_file, sem)
                )
                tasks.append(task)

            results = await asyncio.gather(*tasks, return_exceptions=True)

            # 處理結果
            processed_data = []
            for result in results:
                if isinstance(result, Exception):
                    logging.error(f"處理重播時發生錯誤: {str(result)}")
                    self.error_counts['processing_errors'] += 1
                elif result:
                    processed_data.extend(result)
                    self.successful_files += 1
                self.processed_files += 1

            return processed_data

        except Exception as e:
            logging.error(f"處理重播檔案時發生錯誤: {str(e)}\n{traceback.format_exc()}")
            return []

    async def _get_replay_files(self) -> List[str]:
        """獲取重播檔案列表"""
        try:
            replay_files = []
            for root, _, files in os.walk(self.replay_dir):
                for file in files:
                    if file.endswith('.SC2Replay'):
                        path = os.path.join(root, file)
                        if await self._validate_file_basic(path):
                            replay_files.append(path)

            logging.info(f"找到 {len(replay_files)} 個有效的重播檔案")
            return replay_files

        except Exception as e:
            logging.error(f"獲取重播檔案列表時發生錯誤: {str(e)}")
            return []

    async def _validate_file_basic(self, file_path: str) -> bool:
        """基本檔案驗證"""
        try:
            # 檢查檔案是否存在
            if not os.path.exists(file_path):
                return False

            # 檢查檔案大小
            file_size = os.path.getsize(file_path)
            if file_size < 100 or file_size > 10 * 1024 * 1024:  # 100B ~ 10MB
                return False

            # 檢查檔案權限
            if not os.access(file_path, os.R_OK):
                return False

            # 檢查可用記憶體
            if psutil.virtual_memory().available < self.memory_buffer:
                logging.warning("可用記憶體不足,等待記憶體釋放")
                await asyncio.sleep(1)

            return True

        except Exception as e:
            self.error_counts['file_errors'] += 1
            logging.error(f"驗證檔案 {file_path} 時發生錯誤: {str(e)}")
            return False

    async def _process_single_replay_async(self, replay_path: str, sem: asyncio.Semaphore) -> Optional[List[Dict]]:
        """非同步處理單個重播檔案"""
        start_time = time.time()

        async with sem:
            try:
                # 載入重播
                replay = await self._load_replay(replay_path)
                if not replay:
                    return None

                # 驗證重播
                if not await self._validate_replay(replay):
                    return None

                # 提取資料
                data = await self._extract_replay_data(replay)
                if not data:
                    return None

                # 驗證提取的資料
                data = [d for d in data if self._validate_extracted_data(d)]

                # 記錄處理時間
                processing_time = time.time() - start_time
                self.processing_times.append(processing_time)

                return data

            except Exception as e:
                self.error_counts['processing_errors'] += 1
                logging.error(f"處理重播 {replay_path} 時發生錯誤: {str(e)}\n{traceback.format_exc()}")
                return None

    async def _load_replay(self, replay_path: str) -> Optional[Any]:
        """載入重播檔案"""
        try:
            # 使用 executor 來非同步執行同步的 sc2reader
            loop = asyncio.get_event_loop()
            replay = await loop.run_in_executor(
                None,
                lambda: sc2reader.load_replay(
                    replay_path,
                    load_level=2,  # 較低的載入級別以提高效能
                    load_map=False,
                    load_tracker_events=False
                )
            )
            return replay

        except sc2reader.exceptions.MPQError as e:
            self.error_counts['format_errors'] += 1
            logging.error(f"重播檔案格式錯誤: {str(e)}")
            return None
        except sc2reader.exceptions.ReadError as e:
            self.error_counts['format_errors'] += 1
            logging.error(f"讀取重播檔案失敗: {str(e)}")
            return None
        except Exception as e:
            self.error_counts['processing_errors'] += 1
            logging.error(f"載入重播時發生未預期錯誤: {str(e)}")
            return None

    async def _validate_replay(self, replay) -> bool:
        """驗證重播資料"""
        try:
            # 基本屬性驗證
            required_attrs = [
                'players',
                'game_events',
                'game_length',
                'release_string',
                'versions'
            ]

            if not all(hasattr(replay, attr) for attr in required_attrs):
                self.error_counts['validation_errors'] += 1
                return False

            # 玩家數量驗證
            if len(replay.players) != 2:
                return False

            # 遊戲時長驗證 (至少3分鐘)
            if replay.game_length.total_seconds() < 180:
                return False

            # 玩家資訊驗證
            for player in replay.players:
                if not all(hasattr(player, attr) for attr in [
                    'play_race',
                    'result',
                    'pid',
                    'is_human',
                    'name'
                ]):
                    return False

                # 檢查玩家種族
                if player.play_race not in ['Terran', 'Protoss', 'Zerg']:
                    return False

            # 遊戲事件驗證
            if not replay.game_events or len(replay.game_events) < 100:
                return False

            return True

        except Exception as e:
            self.error_counts['validation_errors'] += 1
            logging.error(f"驗證重播時發生錯誤: {str(e)}")
            return False

    async def _extract_replay_data(self, replay) -> Optional[List[Dict]]:
        """提取重播資料"""
        try:
            # 獲取獲勝玩家
            winner = next((p for p in replay.players if p.result == "Win"), None)
            if not winner:
                return None

            extracted_data = []
            current_state = None

            # 處理每個遊戲事件
            for event in replay.game_events:
                try:
                    # 跳過非獲勝玩家的事件
                    if not hasattr(event, 'player') or event.player != winner:
                        continue

                    # 提取狀態
                    new_state = await self._extract_state(event)
                    if new_state:
                        current_state = new_state

                    # 提取動作
                    action = await self._extract_action(event)
                    if action and current_state:
                        data = {
                            'state': current_state,
                            'action': action,
                            'timestamp': event.frame,
                            'player_id': event.player.pid,
                            'game_id': replay.filehash
                        }

                        if self._validate_extracted_data(data):
                            extracted_data.append(data)

                except Exception as e:
                    logging.warning(f"處理事件時發生錯誤: {str(e)}")
                    continue

            return extracted_data

        except Exception as e:
            logging.error(f"提取重播資料時發生錯誤: {str(e)}")
            return None

    async def _extract_state(self, event) -> Optional[Dict]:
        """從事件中提取狀態"""
        try:
            if not hasattr(event, 'game_state'):
                return None

            state = event.game_state

            # 提取標量特徵
            scalar_features = await self._extract_scalar_features(state)

            # 提取實體特徵
            entity_features = await self._extract_entity_features(state)

            # 提取空間特徵
            spatial_features = await self._extract_spatial_features(state)

            return {
                'scalar': scalar_features,
                'entity': entity_features,
                'spatial': spatial_features
            }

        except Exception as e:
            logging.warning(f"提取狀態時發生錯誤: {str(e)}")
            return None

    async def _extract_scalar_features(self, state) -> np.ndarray:
        """提取標量特徵"""
        try:
            features = np.zeros(len(self.scalar_features), dtype=np.float32)

            # 基本資源
            features[self.scalar_features['minerals']] = getattr(state, 'minerals', 0)
            features[self.scalar_features['vespene']] = getattr(state, 'vespene', 0)

            # 人口相關
            features[self.scalar_features['supply_used']] = getattr(state, 'supply_used', 0)
            features[self.scalar_features['supply_cap']] = getattr(state, 'supply_cap', 0)

            # 單位數量
            features[self.scalar_features['worker_count']] = await self._count_workers(state)
            features[self.scalar_features['army_count']] = await self._count_army(state)
            features[self.scalar_features['idle_worker_count']] = await self._count_idle_workers(state)

            # 軍事價值
            features[self.scalar_features['army_value']] = getattr(state, 'army_value', 0)
            features[self.scalar_features['structures_value']] = getattr(state, 'structures_value', 0)

            # 其他
            features[self.scalar_features['tech_progress']] = await self._calculate_tech_progress(state)
            features[self.scalar_features['time']] = getattr(state, 'game_loop', 0) / 16  # 轉換為秒

            return features

        except Exception as e:
            logging.warning(f"提取標量特徵時發生錯誤: {str(e)}")
            return np.zeros(len(self.scalar_features), dtype=np.float32)

    async def _extract_entity_features(self, state) -> np.ndarray:
        """提取實體特徵"""
        try:
            # 獲取所有單位
            units = getattr(state, 'units', [])

            # 創建特徵矩陣
            features = np.zeros((min(len(units), self.max_entities),
                                 len(self.entity_features)), dtype=np.float32)

            for i, unit in enumerate(units[:self.max_entities]):
                try:
                    # 單位類型
                    features[i, self.entity_features['unit_type']] = unit.type_id

                    # 陣營
                    features[i, self.entity_features['alliance']] = \
                        1 if unit.owner == state.player else 0

                    # 生命值等屬性
                    features[i, self.entity_features['health']] = \
                        unit.health / unit.health_max if unit.health_max > 0 else 0
                    features[i, self.entity_features['shield']] = \
                        unit.shield / unit.shield_max if unit.shield_max > 0 else 0
                    features[i, self.entity_features['energy']] = \
                        unit.energy / 200 if hasattr(unit, 'energy') else 0

                    # 位置
                    features[i, self.entity_features['x']] = unit.position[0] / 256
                    features[i, self.entity_features['y']] = unit.position[1] / 256

                    # 狀態
                    features[i, self.entity_features['is_selected']] = \
                        1 if unit.is_selected else 0
                    features[i, self.entity_features['on_screen']] = \
                        1 if self._is_on_screen(unit.position) else 0

                    # 指令與冷卻
                    features[i, self.entity_features['order_length']] = \
                        len(unit.orders) if hasattr(unit, 'orders') else 0
                    features[i, self.entity_features['weapon_cooldown']] = \
                        unit.weapon_cooldown / 100 if hasattr(unit, 'weapon_cooldown') else 0

                except Exception as e:
                    logging.warning(f"處理單位 {i} 特徵時發生錯誤: {str(e)}")
                    continue

                return features

        except Exception as e:
                logging.error(f"提取實體特徵時發生錯誤: {str(e)}")
                return np.zeros((1, len(self.entity_features)), dtype=np.float32)

    async def _extract_spatial_features(self, event) -> np.ndarray:
        """提取空間特徵"""
        try:
            # 初始化特徵張量
            features = np.zeros((self.spatial_channels, 84, 84), dtype=np.float32)

            # 檢查並轉換原始特徵
            if hasattr(event, 'feature_screen'):
                # 創建一個映射字典，定義所有27個通道
                feature_map = {
                    0: 'height_map',  # 地形高度
                    1: 'visibility',  # 可見度
                    2: 'creep',  # 蟲族蠕變
                    3: 'power',  # 神族能量場
                    4: 'player_id',  # 玩家ID
                    5: 'player_relative',  # 相對玩家位置
                    6: 'unit_type',  # 單位類型
                    7: 'selected',  # 選中狀態
                    8: 'unit_hit_points',  # 單位生命值
                    9: 'unit_hit_points_ratio',  # 單位生命值比例
                    10: 'unit_energy',  # 單位能量
                    11: 'unit_energy_ratio',  # 單位能量比例
                    12: 'unit_shields',  # 單位護盾
                    13: 'unit_shields_ratio',  # 單位護盾比例
                    14: 'unit_density',  # 單位密度
                    15: 'unit_density_aa',  # 防空單位密度
                    16: 'effects',  # 特效
                    # 添加額外的通道到27
                    17: 'hallucinations',
                    18: 'cloaked',
                    19: 'blip',
                    20: 'buffs',
                    21: 'buff_duration',
                    22: 'active',
                    23: 'buildable',
                    24: 'pathable',
                    25: 'placeholder',
                    26: 'active_build_progress'
                }

                # 依序填充每個通道
                screen = event.feature_screen
                for i, feature_name in feature_map.items():
                    if hasattr(screen, feature_name):
                        try:
                            features[i] = getattr(screen, feature_name)
                        except:
                            # 如果獲取失敗，保持為0
                            continue

                # 標準化特徵
                features = (features - np.mean(features)) / (np.std(features) + 1e-8)

            return features

        except Exception as e:
            logging.error(f"提取空間特徵時發生錯誤: {str(e)}")
            return np.zeros((self.spatial_channels, 84, 84), dtype=np.float32)
    async def _extract_action(self, event) -> Optional[Dict]:
        """提取動作資訊"""
        try:
            if not hasattr(event, 'name') or not event.name:
                return None

            # 將事件名稱映射到 pysc2 動作 ID
            action_id = self._map_event_to_action_id(event.name)
            if action_id is None:
                return None

            action_data = {
                'action_type': action_id,
                'target_location': None,
                'target_unit': None,
                'queue': False
            }

            # 提取目標位置
            if hasattr(event, 'location'):
                x, y = event.location
                action_data['target_location'] = np.array([x / 256.0, y / 256.0], dtype=np.float32)

            # 提取目標單位
            if hasattr(event, 'target') and event.target:
                action_data['target_unit'] = event.target.id

            # 提取排隊狀態
            if hasattr(event, 'queued'):
                action_data['queue'] = bool(event.queued)

            return action_data

        except Exception as e:
            logging.warning(f"提取動作時發生錯誤: {str(e)}")
            return None

    def _validate_extracted_data(self, data: Dict) -> bool:
        """驗證提取的資料"""
        try:
            # 檢查必要欄位
            required_fields = ['state', 'action', 'timestamp', 'player_id', 'game_id']
            if not all(field in data for field in required_fields):
                return False

            # 驗證狀態
            state = data['state']
            if not isinstance(state, dict) or \
                    not all(key in state for key in ['scalar', 'entity', 'spatial']):
                return False

            # 驗證動作
            action = data['action']
            if not isinstance(action, dict) or \
                    not all(key in action for key in ['action_type', 'target_location', 'target_unit', 'queue']):
                return False

            # 驗證數值範圍
            if not 0 <= data['timestamp'] <= 1000000:  # 合理的遊戲時間範圍
                return False

            return True

        except Exception as e:
            logging.warning(f"驗證資料時發生錯誤: {str(e)}")
            return False

    async def _count_workers(self, state) -> int:
        """計算工人數量"""
        try:
            return sum(1 for unit in state.units if getattr(unit, 'is_worker', False))
        except Exception:
            return 0

    async def _count_army(self, state) -> int:
        """計算軍隊數量"""
        try:
            return sum(1 for unit in state.units
                       if not getattr(unit, 'is_worker', False) and
                       not getattr(unit, 'is_building', False))
        except Exception:
            return 0

    async def _count_idle_workers(self, state) -> int:
        """計算閒置工人數量"""
        try:
            return sum(1 for unit in state.units
                       if getattr(unit, 'is_worker', False) and
                       not getattr(unit, 'orders', []))
        except Exception:
            return 0

    async def _calculate_tech_progress(self, state) -> float:
        """計算科技進度"""
        try:
            # 簡單的科技進度計算,可以根據需求擴充
            tech_count = sum(1 for unit in state.units
                             if getattr(unit, 'is_building', False) and
                             'TECH' in unit.name.upper())
            return min(tech_count / 10.0, 1.0)  # 標準化到 0-1 範圍
        except Exception:
            return 0.0

    def _is_on_screen(self, position: Tuple[float, float]) -> bool:
        """檢查位置是否在畫面內"""
        try:
            x, y = position
            return 0 <= x <= 256 and 0 <= y <= 256
        except Exception:
            return False

    async def _create_unit_density_map(self, state) -> np.ndarray:
        """創建單位密度圖"""
        try:
            density_map = np.zeros((84, 84), dtype=np.float32)
            for unit in state.units:
                if not getattr(unit, 'is_building', False):
                    x = int(unit.position[0] / 256 * 84)
                    y = int(unit.position[1] / 256 * 84)
                    if 0 <= x < 84 and 0 <= y < 84:
                        density_map[x, y] += 1
            return density_map
        except Exception:
            return np.zeros((84, 84), dtype=np.float32)

    async def _create_building_density_map(self, state) -> np.ndarray:
        """創建建築密度圖"""
        try:
            density_map = np.zeros((84, 84), dtype=np.float32)
            for unit in state.units:
                if getattr(unit, 'is_building', False):
                    x = int(unit.position[0] / 256 * 84)
                    y = int(unit.position[1] / 256 * 84)
                    if 0 <= x < 84 and 0 <= y < 84:
                        density_map[x, y] += 1
            return density_map
        except Exception:
            return np.zeros((84, 84), dtype=np.float32)

    async def _create_resource_map(self, state) -> np.ndarray:
        """創建資源位置圖"""
        try:
            resource_map = np.zeros((84, 84), dtype=np.float32)
            for unit in state.units:
                if getattr(unit, 'is_mineral', False) or getattr(unit, 'is_vespene', False):
                    x = int(unit.position[0] / 256 * 84)
                    y = int(unit.position[1] / 256 * 84)
                    if 0 <= x < 84 and 0 <= y < 84:
                        resource_map[x, y] = 1
            return resource_map
        except Exception:
            return np.zeros((84, 84), dtype=np.float32)

    def get_processing_stats(self) -> Dict:
        """獲取處理統計資訊"""
        return {
            'total_files': self.processed_files,
            'successful_files': self.successful_files,
            'error_counts': self.error_counts,
            'avg_processing_time': np.mean(self.processing_times) if self.processing_times else 0,
            'memory_usage': psutil.Process().memory_info().rss / 1024 / 1024  # MB
        }

    def cleanup(self):
        """清理資源"""
        # 清理記憶體
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()