import os
import torch
import gc
import json
import aiofiles
import asyncio
import logging
import pickle
from torch.utils.data import Dataset
import numpy as np
from typing import List, Dict, Optional, Any, Tuple
from datetime import datetime
from tqdm import tqdm
import sc2reader
from sc2reader.engine.events import *
from pysc2.lib import actions
from .replay_processor import ReplayProcessor


class SC2ReplayDataset(Dataset):
    @classmethod
    async def create(cls, replay_dir: str, cache_dir: str, num_workers: int = 4):
        dataset = cls(replay_dir, cache_dir, num_workers)
        await dataset.initialize()
        return dataset

    def __init__(self, replay_dir: str, cache_dir: str = "replay_cache", max_cache_size: int = 10000,
                 num_workers: int = 4):
        self.replay_dir = replay_dir
        self.cache_dir = cache_dir
        self.max_cache_size = max_cache_size
        self.num_workers = num_workers

        os.makedirs(cache_dir, exist_ok=True)

        # 初始化大小參數
        self.scalar_size = 11
        self.entity_input_size = 26
        self.max_entities = 32  # 最大實體數量
        self.spatial_channels = 27
        self.spatial_size = 84  # 空間特徵大小

        self.data = []
        self.stats = {'processed': 0, 'failed': 0, 'cached': 0}

    async def initialize(self):
        try:
            self.data = await self._load_or_process_data()
            if not self.data:
                self.data = await self._process_replays()
            if not self.data:
                raise ValueError("無法處理任何重播檔案")
        except Exception as e:
            logging.error(f"初始化資料集時發生錯誤: {str(e)}")
            raise

    async def _load_or_process_data(self) -> List[Dict]:
        """加載緩存數據或處理新數據"""
        cache_file = os.path.join(self.cache_dir, "processed_replays.pkl")
        if os.path.exists(cache_file):
            try:
                with open(cache_file, 'rb') as f:
                    data = pickle.load(f)
                logging.info(f"從緩存加載了 {len(data)} 條數據")
                return data
            except Exception as e:
                logging.error(f"加載緩存失敗: {str(e)}")
        return await self._process_replays()

    async def _process_replays(self) -> List[Dict]:
        logging.info("開始處理重播檔案...")

        replay_files = []
        for root, _, files in os.walk(self.replay_dir):
            for file in files:
                if file.endswith('.SC2Replay'):
                    replay_files.append(os.path.join(root, file))

        logging.info(f"找到 {len(replay_files)} 個重播檔案")

        processed_data = []

        with tqdm(total=len(replay_files[:self.max_cache_size]), desc="處理重播") as pbar:
            tasks = [self._process_single_replay(f) for f in replay_files[:self.max_cache_size]]
            for task in asyncio.as_completed(tasks):
                try:
                    result = await task
                    if result:
                        processed_data.extend(result)
                        self.stats['processed'] += 1
                    else:
                        self.stats['failed'] += 1
                except Exception as e:
                    self.stats['failed'] += 1
                    logging.error(f"處理重播時發生錯誤: {str(e)}")
                pbar.update(1)

        await self._save_to_cache(processed_data)
        return processed_data

    async def _process_single_replay(self, replay_path: str) -> Optional[List[Dict]]:
        try:
            logging.info(f"處理重播: {replay_path}")

            replay = await self._load_replay(replay_path)
            if not replay:
                return None

            if not await self._validate_replay(replay):
                logging.warning(f"重播驗證失敗: {replay_path}")
                return None

            game_data = await self._extract_game_data(replay)
            if not game_data:
                logging.warning(f"無法提取遊戲數據: {replay_path}")
                return None

            logging.info(f"成功處理重播: {replay_path}")
            return game_data

        except Exception as e:
            logging.error(f"處理重播 {replay_path} 失敗: {str(e)}")
            return None

    def _process_spatial_features(self, obs: dict) -> torch.Tensor:
        """處理空間特徵"""
        try:
            spatial_features = obs.get('feature_screen', [])
            if not isinstance(spatial_features, (list, np.ndarray)) or len(spatial_features) == 0:
                return torch.zeros((self.spatial_channels, 84, 84), device=self.device)

            # 創建27通道的特徵陣列
            features = np.zeros((self.spatial_channels, 84, 84), dtype=np.float32)

            # 填充可用的特徵
            available_features = min(len(spatial_features), self.spatial_channels)
            features[:available_features] = spatial_features[:available_features]

            # 標準化
            features = (features - np.mean(features)) / (np.std(features) + 1e-8)

            return torch.tensor(features, dtype=torch.float32, device=self.device)

        except Exception as e:
            logging.error(f"處理空間特徵時發生錯誤: {str(e)}")
            return torch.zeros((self.spatial_channels, 84, 84), device=self.device)
    async def _load_replay(self, replay_path: str) -> Optional[Any]:
        try:
            loop = asyncio.get_event_loop()
            replay = await loop.run_in_executor(
                None,
                lambda: sc2reader.load_replay(
                    replay_path,
                    load_level=4,
                    load_map=True,
                    load_tracker_events=True
                )
            )
            return replay
        except Exception as e:
            logging.error(f"載入重播失敗 {replay_path}: {str(e)}")
            return None

    async def _validate_replay(self, replay) -> bool:
        """驗證重播是否有效"""
        try:
            return (hasattr(replay, 'players') and
                    len(replay.players) == 2 and
                    hasattr(replay, 'game_events') and
                    hasattr(replay, 'game_length') and
                    replay.game_length.total_seconds() >= 180)
        except Exception as e:
            logging.error(f"驗證重播時發生錯誤: {str(e)}")
            return False

    async def _extract_game_data(self, replay) -> List[Dict]:
        """提取遊戲數據"""
        try:
            game_data = []
            winner = next((p for p in replay.players if p.result == "Win"), None)
            if not winner:
                return []

            # 記錄建築和單位的時序
            build_orders = []
            trained_units = []

            # 跟蹤遊戲狀態
            minerals = 0
            vespene = 0
            supply_used = 0
            supply_cap = 0

            for event in replay.events:
                if not hasattr(event, 'player') or event.player != winner:
                    continue

                try:
                    # 更新資源
                    if isinstance(event, PlayerStatsEvent):
                        minerals = event.minerals_current
                        vespene = event.vespene_current
                        supply_used = event.supply_used
                        supply_cap = event.supply_cap

                    # 處理建造事件
                    elif isinstance(event, UnitBornEvent):
                        if getattr(event, 'unit', None):
                            unit_data = {
                                'name': event.unit_type_name,
                                'frame': event.frame,
                                'unit_type': event.unit.type_id
                            }
                            if event.unit.is_building:
                                build_orders.append(unit_data)
                            else:
                                trained_units.append(unit_data)

                    # 提取主要動作
                    action = await self._process_action(event)
                    if not action:
                        continue

                    # 建立狀態資料
                    state = {
                        'scalar': np.array([
                            minerals / 1000.0,  # 標準化資源
                            vespene / 1000.0,
                            supply_used / 200.0,
                            supply_cap / 200.0,
                            event.frame / 10000.0,  # 遊戲時間
                            len(build_orders) / 50.0,  # 建築數量
                            len(trained_units) / 100.0,  # 單位數量
                            float(winner.play_race == 'Terran'),  # 種族
                            float(winner.play_race == 'Protoss'),
                            float(winner.play_race == 'Zerg'),
                            1.0  # 偏差項
                        ], dtype=np.float32),
                        'entity': await self._extract_entity_features(event),
                        'spatial': await self._extract_spatial_features(event)
                    }

                    game_data.append({
                        'state': state,
                        'action': action,
                        'timestamp': event.frame,
                        'build_order': build_orders.copy(),
                        'trained_units': trained_units.copy()
                    })

                except Exception as e:
                    logging.debug(f"處理事件時發生錯誤: {str(e)}")
                    continue

            return game_data

        except Exception as e:
            logging.error(f"提取遊戲數據時發生錯誤: {str(e)}")
            return []

    async def _process_game_state(self, event) -> Optional[Dict]:
        """處理遊戲狀態"""
        try:
            return {
                'scalar': await self._extract_scalar_features(event),
                'entity': await self._extract_entity_features(event),
                'spatial': await self._extract_spatial_features(event)
            }
        except:
            return None

    async def _process_action(self, event) -> Optional[Dict]:
        """處理動作"""
        try:
            return {
                'action_type': await self._get_action_type(event),
                'target_location': await self._get_target_location(event),
                'target_unit': await self._get_target_unit(event)
            }
        except:
            return None

    async def _extract_scalar_features(self, event) -> np.ndarray:
        try:
            features = np.zeros(self.scalar_size, dtype=np.float32)
            if hasattr(event, 'game_state'):
                state = event.game_state
                if hasattr(state, 'common'):
                    features[0] = getattr(state.common, 'minerals', 0)
                    features[1] = getattr(state.common, 'vespene', 0)
                    features[2] = getattr(state.common, 'food_used', 0)
                    features[3] = getattr(state.common, 'food_cap', 0)
            return features
        except Exception as e:
            logging.error(f"提取標量特徵時發生錯誤: {str(e)}")
            return np.zeros(self.scalar_size)

    async def _extract_entity_features(self, event) -> np.ndarray:
        """提取實體特徵"""
        try:
            features = np.zeros((self.max_entities, self.entity_input_size), dtype=np.float32)

            if hasattr(event, 'units'):
                for i, unit in enumerate(event.units[:self.max_entities]):
                    # 基本單位資訊
                    features[i, 0] = unit.type_id / 1000.0
                    features[i, 1] = float(unit.alliance == 1)  # 是否為己方單位

                    # 生命值/護盾/能量
                    max_health = max(unit.health_max, 1)
                    features[i, 2] = unit.health / max_health
                    features[i, 3] = getattr(unit, 'shield', 0) / max(getattr(unit, 'shield_max', 1), 1)
                    features[i, 4] = getattr(unit, 'energy', 0) / 200.0

                    # 位置資訊
                    features[i, 5] = unit.position[0] / 256.0
                    features[i, 6] = unit.position[1] / 256.0

                    # 單位狀態
                    features[i, 7] = float(unit.is_selected)
                    features[i, 8] = float(unit.is_in_combat)
                    features[i, 9] = float(unit.is_idle)
                    features[i, 10] = float(unit.is_moving)

                    # 攻擊相關
                    features[i, 11] = getattr(unit, 'weapon_cooldown', 0) / 100.0
                    features[i, 12] = getattr(unit, 'attack_upgrade_level', 0) / 3.0
                    features[i, 13] = getattr(unit, 'armor_upgrade_level', 0) / 3.0

                    # 建築/工人特徵
                    features[i, 14] = float(unit.is_building)
                    features[i, 15] = float(unit.is_worker)

                    # 其他狀態
                    features[i, 16:] = 0  # 預留擴展空間

            return features

        except Exception as e:
            logging.error(f"提取實體特徵時發生錯誤: {str(e)}")
            return np.zeros((self.max_entities, self.entity_input_size))

    async def _extract_spatial_features(self, event) -> np.ndarray:
        """提取空間特徵"""
        try:
            features = np.zeros((self.spatial_channels, self.spatial_size, self.spatial_size), dtype=np.float32)

            if hasattr(event, 'feature_screen'):
                # 高度圖
                features[0] = getattr(event.feature_screen, 'height_map', np.zeros((84, 84)))

                # 可見度
                features[1] = getattr(event.feature_screen, 'visibility_map', np.zeros((84, 84)))

                # 單位密度圖
                if hasattr(event, 'units'):
                    unit_positions = np.zeros((84, 84))
                    for unit in event.units:
                        x = int(unit.position[0] * 84 / 256)
                        y = int(unit.position[1] * 84 / 256)
                        if 0 <= x < 84 and 0 <= y < 84:
                            unit_positions[x, y] += 1
                    features[2] = unit_positions

                # 遊戲特徵
                features[3] = getattr(event.feature_screen, 'player_relative', np.zeros((84, 84)))
                features[4] = getattr(event.feature_screen, 'unit_type', np.zeros((84, 84)))
                features[5] = getattr(event.feature_screen, 'selected', np.zeros((84, 84)))

            # 標準化
            features = (features - np.mean(features)) / (np.std(features) + 1e-8)

            return features

        except Exception as e:
            logging.error(f"提取空間特徵時發生錯誤: {str(e)}")
            return np.zeros((self.spatial_channels, self.spatial_size, self.spatial_size))

    async def _get_action_type(self, event) -> int:
        """獲取動作類型ID"""
        try:
            if not hasattr(event, 'name'):
                return 0

            # 將事件名稱映射到動作ID
            action_name = event.name

            # 查找對應的動作ID
            for func in actions.FUNCTIONS:
                if func.name == action_name:
                    return func.id

            # 如果找不到對應的動作ID，返回no_op的ID
            return actions.FUNCTIONS.no_op.id

        except Exception as e:
            logging.error(f"獲取動作類型時發生錯誤: {str(e)}")
            return 0

    async def _get_target_location(self, event) -> np.ndarray:
        """獲取目標位置"""
        try:
            if hasattr(event, 'location'):
                return np.array(event.location)
            return np.zeros(2)
        except Exception as e:
            logging.error(f"獲取目標位置時發生錯誤: {str(e)}")
            return np.zeros(2)

    async def _get_target_unit(self, event) -> int:
        """獲取目標單位ID"""
        try:
            if hasattr(event, 'target') and event.target:
                return event.target.id
            return -1
        except Exception as e:
            logging.error(f"獲取目標單位時發生錯誤: {str(e)}")
            return -1

    async def _save_to_cache(self, data: List[Dict]):
        """將處理後的資料保存到緩存"""
        try:
            cache_file = os.path.join(self.cache_dir, "processed_replays.pkl")
            os.makedirs(self.cache_dir, exist_ok=True)
            with open(cache_file, 'wb') as f:
                pickle.dump(data, f)
            self.stats['cached'] = len(data)
        except Exception as e:
            logging.error(f"保存緩存時發生錯誤: {str(e)}")

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """獲取單筆訓練資料"""
        try:
            item = self.data[idx]

            build_order_data = item.get('build_order', [])
            trained_units_data = item.get('trained_units', [])
            # 處理狀態資料
            state = {
                'scalar': torch.FloatTensor(item['state']['scalar']),
                'entity': torch.FloatTensor(item['state']['entity']),
                'spatial': torch.FloatTensor(item['state']['spatial'])
            }

            # 處理動作資料
            action = {
                'action_type': torch.LongTensor([item['action']['action_type']]),
                'target_location': torch.FloatTensor(item['action']['target_location']),
                'target_unit': torch.LongTensor([item['action']['target_unit']])
            }

            # 處理建造順序
            build_order = self._extract_build_order(build_order_data)
            build_units = self._extract_build_units(trained_units_data)

            return {
                'state': state,
                'action': action,
                'build_order': torch.FloatTensor(build_order),
                'build_units': torch.FloatTensor(build_units)
            }

        except Exception as e:
            logging.error(f"獲取資料時發生錯誤 (索引 {idx}): {str(e)}")
            # 返回預設值
            return {
                'state': {
                    'scalar': torch.zeros(self.scalar_size),
                    'entity': torch.zeros(1, self.entity_input_size),
                    'spatial': torch.zeros(self.spatial_channels, 84, 84)
                },
                'action': {
                    'action_type': torch.zeros(1, dtype=torch.long),
                    'target_location': torch.zeros(2),
                    'target_unit': torch.zeros(1, dtype=torch.long)
                },
                'build_order': torch.zeros(50),
                'build_units': torch.zeros(30)
            }

    def inspect_data_format(self, idx: int = 0):
        """檢查資料格式"""
        try:
            item = self.data[idx]
            print("\n=== 資料結構分析 ===")
            self._print_structure(item)

        except Exception as e:
            print(f"檢查資料格式時發生錯誤: {str(e)}")

    def _print_structure(self, obj, level=0, prefix=''):
        """遞迴打印資料結構"""
        indent = '  ' * level
        if isinstance(obj, dict):
            print(f"{indent}{prefix}Dict:")
            for key, value in obj.items():
                self._print_structure(value, level + 1, f"{key}: ")
        elif isinstance(obj, (list, tuple)):
            print(f"{indent}{prefix}List/Tuple (長度: {len(obj)}):")
            if len(obj) > 0:
                self._print_structure(obj[0], level + 1, "第一個元素: ")
        elif isinstance(obj, np.ndarray):
            print(f"{indent}{prefix}Numpy Array - 形狀: {obj.shape}, 類型: {obj.dtype}")
        elif isinstance(obj, torch.Tensor):
            print(f"{indent}{prefix}Torch Tensor - 形狀: {obj.shape}, 類型: {obj.dtype}")
        else:
            print(f"{indent}{prefix}值: {type(obj)}")

    def _extract_build_order(self, build_orders: List[Dict]) -> np.ndarray:
        """提取建造順序特徵"""
        try:
            # 初始化建築特徵向量
            feature = np.zeros(50, dtype=np.float32)

            # 定義建築類型到索引的映射
            building_type_map = {
                'CommandCenter': 0,
                'OrbitalCommand': 1,
                'PlanetaryFortress': 2,
                'SupplyDepot': 3,
                'Refinery': 4,
                'Barracks': 5,
                'BarracksReactor': 6,
                'BarracksTechLab': 7,
                'EngineeringBay': 8,
                'Bunker': 9,
                'MissileTurret': 10,
                'SensorTower': 11,
                'Factory': 12,
                'FactoryReactor': 13,
                'FactoryTechLab': 14,
                'Starport': 15,
                'StarportReactor': 16,
                'StarportTechLab': 17,
                'Armory': 18,
                'FusionCore': 19,
                'GhostAcademy': 20,
            }

            # 記錄每種建築的數量
            for order in build_orders:
                building_name = order.get('name', '')
                # 移除 'Build_' 前綴和 '_screen' 後綴
                building_name = building_name.replace('Build_', '').replace('_screen', '')

                if building_name in building_type_map:
                    index = building_type_map[building_name]
                    if index < 50:  # 確保不超過向量大小
                        feature[index] += 1

            # 標準化
            if np.sum(feature) > 0:
                feature = feature / np.sum(feature)

            return feature

        except Exception as e:
            logging.error(f"提取建造順序特徵時發生錯誤: {str(e)}")
            return np.zeros(50, dtype=np.float32)

    def _extract_build_units(self, trained_units: List[Dict]) -> np.ndarray:
        """提取單位建造特徵"""
        try:
            # 初始化單位特徵向量
            feature = np.zeros(30, dtype=np.float32)

            # 定義單位類型到索引的映射
            unit_type_map = {
                'SCV': 0,
                'MULE': 1,

                # 步兵單位
                'Marine': 2,
                'Marauder': 3,
                'Reaper': 4,
                'Ghost': 5,

                # 工廠單位
                'Hellion': 6,
                'Hellbat': 7,
                'WidowMine': 8,
                'SiegeTank': 9,
                'Cyclone': 10,
                'Thor': 11,

                # 空中單位
                'Viking': 12,
                'VikingFighter': 13,
                'VikingAssault': 14,
                'Medivac': 15,
                'Liberator': 16,
                'Raven': 17,
                'Banshee': 18,
                'Battlecruiser': 19,

                # 特殊單位
                'AutoTurret': 20,
                'PointDefenseDrone': 21,
            }

            # 記錄每種單位的數量
            for unit in trained_units:
                unit_name = unit.get('name', '')
                # 移除 'Train_' 前綴
                unit_name = unit_name.replace('Train_', '').replace('_quick', '')

                if unit_name in unit_type_map:
                    index = unit_type_map[unit_name]
                    if index < 30:  # 確保不超過向量大小
                        feature[index] += 1

            # 標準化
            total_units = np.sum(feature)
            if total_units > 0:
                feature = feature / total_units

            # 添加一些統計特徵
            if len(trained_units) > 0:
                # 在最後幾個位置存儲一些額外的統計資訊
                feature[-3] = len(trained_units) / 100.0  # 總單位數量
                feature[-2] = len(set(u.get('name', '') for u in trained_units)) / 10.0  # 單位種類數
                feature[-1] = len([u for u in trained_units if 'SCV' not in u.get('name', '')]) / len(
                    trained_units)  # 非工人比例

            return feature

        except Exception as e:
            logging.error(f"提取單位建造特徵時發生錯誤: {str(e)}")
            return np.zeros(30, dtype=np.float32)

    @classmethod
    def collate_fn(cls, batch):
        """改進的批次處理函數"""
        try:
            # 過濾掉 None 值
            valid_batch = [item for item in batch if item is not None]
            if not valid_batch:
                logging.error("批次中沒有有效資料")
                return None

            # 處理狀態特徵
            scalar_features = torch.stack([item['state']['scalar'] for item in valid_batch])
            spatial_features = torch.stack([item['state']['spatial'] for item in valid_batch])

            # 確保空間特徵是27通道
            if spatial_features.size(1) != 27:
                new_spatial = torch.zeros(
                    spatial_features.size(0),
                    27,
                    84,
                    84
                )
                channels = min(spatial_features.size(1), 27)
                new_spatial[:, :channels] = spatial_features[:, :channels]
                spatial_features = new_spatial

            # 處理實體特徵，保持一致的大小
            max_entities = max(item['state']['entity'].size(0) for item in valid_batch)
            entity_size = valid_batch[0]['state']['entity'].size(-1)
            entity_features = torch.zeros(len(valid_batch), max_entities, entity_size)
            for i, item in enumerate(valid_batch):
                n_entities = item['state']['entity'].size(0)
                entity_features[i, :n_entities] = item['state']['entity']

            # 處理動作
            action_types = torch.cat([item['action']['action_type'] for item in valid_batch])
            target_units = torch.cat([item['action']['target_unit'] for item in valid_batch])

            # 確保 target_location 的維度一致
            target_locations = torch.stack([
                item['action']['target_location'] if item['action']['target_location'].size(0) == 2
                else torch.zeros(2) for item in valid_batch
            ])

            # 處理建造順序和單位建造
            build_orders = torch.stack([item['build_order'] for item in valid_batch])
            build_units = torch.stack([item['build_units'] for item in valid_batch])

            return {
                'state': {
                    'scalar': scalar_features,
                    'entity': entity_features,
                    'spatial': spatial_features
                },
                'action': {
                    'action_type': action_types,
                    'target_location': target_locations,
                    'target_unit': target_units
                },
                'build_order': build_orders,
                'build_units': build_units
            }

        except Exception as e:
            logging.error(f"批次處理時發生錯誤: {str(e)}")
            raise

    async def split_train_val(self, val_ratio: float = 0.1) -> Tuple['SC2ReplayDataset', 'SC2ReplayDataset']:
        """分割訓練集和驗證集"""
        val_size = int(len(self.data) * val_ratio)
        train_size = len(self.data) - val_size

        indices = torch.randperm(len(self.data))

        train_dataset = type(self)(self.replay_dir, self.cache_dir)
        train_dataset.data = [self.data[i] for i in indices[:train_size]]

        val_dataset = type(self)(self.replay_dir, self.cache_dir)
        val_dataset.data = [self.data[i] for i in indices[train_size:]]

        return train_dataset, val_dataset

    async def get_statistics(self) -> Dict:
        """獲取資料集統計信息"""
        return {
            'total_samples': len(self.data),
            'action_distribution': await self._get_action_distribution(),
            'avg_entities_per_state': await self._get_avg_entities(),
            'creation_time': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }

    async def _get_action_distribution(self) -> Dict:
        action_dist = {}
        for item in self.data:
            action = item['action']['action_type']
            action_dist[action] = action_dist.get(action, 0) + 1
        return action_dist

    async def _get_avg_entities(self) -> float:
        if not self.data:
            return 0
        total = sum(len(item['state']['entity']) for item in self.data)
        return total / len(self.data)