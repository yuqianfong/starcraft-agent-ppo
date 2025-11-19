# train/data/replay_analyzer.py

from tqdm import tqdm
import sc2reader
import numpy as np
from typing import Dict, List, Optional
import logging
import asyncio
from pysc2.lib import actions, features, units
from datetime import datetime
import os
import json


class ReplayAnalyzer:
    def __init__(self, replay_dir: str):
        """初始化重播分析器"""
        self.replay_dir = replay_dir
        self.stats = {
            'total_replays': 0,
            'successful_analysis': 0,
            'failed_analysis': 0,
            'total_games': 0,
            'avg_game_length': 0,
            'races_distribution': {},
            'maps_played': {},
            'processed_data_points': 0  # 追蹤處理的資料點數量
        }

        self.supervised_data = {
            'state_action_pairs': [],
            'build_order_sequences': [],
            'game_outcomes': [],
            'player_metadata': [],
            'camera_movements': [],
            'strategic_embeddings': [],
            'entity_embeddings': [],
            'spatial_embeddings': [],
            'action_embeddings': [],
            'reward_embeddings': [],
        }
        self.game_phase_data = {
            'early_game': [],  # 早期遊戲階段數據
            'mid_game': [],  # 中期遊戲階段數據
            'late_game': []  # 後期遊戲階段數據
        }
    async def _get_replay_files(self) -> List[str]:
        """獲取所有重播檔案路徑"""
        replay_files = []
        try:
            # 遍歷目錄獲取所有重播檔案
            for root, _, files in os.walk(self.replay_dir):
                for file in files:
                    if file.endswith('.SC2Replay'):
                        replay_files.append(os.path.join(root, file))

            logging.info(f"找到 {len(replay_files)} 個重播檔案")
            return replay_files
        except Exception as e:
            logging.error(f"獲取重播檔案列表時發生錯誤: {str(e)}")
            return []

    async def process_replays(self) -> List[Dict]:
        """處理目錄下的所有重播檔案"""
        replay_data = []
        replay_files = await self._get_replay_files()

        logging.info(f"開始分析 {len(replay_files)} 個重播檔案")
        self.stats['total_replays'] = len(replay_files)
        total_duration = 0

        # 創建任務列表
        tasks = [self._analyze_replay(f) for f in replay_files]

        # 使用 asyncio.gather 來並行處理
        with tqdm(total=len(tasks), desc="分析重播檔案") as pbar:
            results = []
            for task in asyncio.as_completed(tasks):
                result = await task
                results.append(result)
                pbar.update(1)

        # 處理結果
        for data in results:
            try:
                if isinstance(data, Exception):
                    logging.error(f"處理重播檔案時發生錯誤: {str(data)}")
                    self.stats['failed_analysis'] += 1
                    continue

                if data:
                    replay_data.append(data)
                    self.stats['successful_analysis'] += 1
                    total_duration += data['duration_seconds']
                    await self._update_stats(data)

            except Exception as e:
                logging.error(f"處理重播檔案時發生錯誤: {str(e)}")
                self.stats['failed_analysis'] += 1

        if self.stats['successful_analysis'] > 0:
            self.stats['avg_game_length'] = total_duration / self.stats['successful_analysis']

        return replay_data

    def _determine_game_phase(self, frame: int, game_length: int) -> str:
        """確定遊戲階段"""
        try:
            game_progress = frame / game_length

            if game_progress < 0.25:  # 前25%為早期
                return 'early_game'
            elif game_progress < 0.65:  # 25%-65%為中期
                return 'late_game'
            else:  # 65%以後為後期
                return 'mid_game'

        except Exception as e:
            logging.error(f"確定遊戲階段時發生錯誤: {str(e)}")
            return 'early_game'  # 預設返回早期

    def _analyze_game_phase(self, event, game_length: int) -> None:
        """分析遊戲階段特徵"""
        try:
            phase = self._determine_game_phase(event.frame, game_length)
            phase_data = {
                'frame': event.frame,
                'minerals': getattr(event, 'minerals', 0),
                'vespene': getattr(event, 'vespene', 0),
                'supply_used': getattr(event, 'supply_used', 0),
                'supply_total': getattr(event, 'supply_total', 0),
                'army_count': getattr(event, 'army_count', 0),
                'worker_count': getattr(event, 'worker_count', 0),
                'buildings': [],
                'units_in_progress': [],
                'upgrades_in_progress': []
            }

            # 收集建築資訊
            if hasattr(event, 'units'):
                for unit in event.units:
                    if getattr(unit, 'is_building', False):
                        phase_data['buildings'].append({
                            'type': unit.type_name,
                            'progress': getattr(unit, 'build_progress', 1.0)
                        })

            # 收集正在建造的單位
            if hasattr(event, 'units_in_progress'):
                for unit in event.units_in_progress:
                    phase_data['units_in_progress'].append({
                        'type': unit.type_name,
                        'progress': getattr(unit, 'build_progress', 0.0)
                    })

            # 收集正在研發的科技
            if hasattr(event, 'upgrades_in_progress'):
                for upgrade in event.upgrades_in_progress:
                    phase_data['upgrades_in_progress'].append({
                        'type': upgrade.name,
                        'progress': getattr(upgrade, 'progress', 0.0)
                    })

            # 儲存到對應的遊戲階段
            self.game_phase_data[phase].append(phase_data)

        except Exception as e:
            logging.error(f"分析遊戲階段時發生錯誤: {str(e)}")
    async def _analyze_replay(self, replay_path: str) -> Optional[Dict]:
        """基本重播分析"""
        if not self._validate_replay_file(replay_path):
            return None

        try:
            loop = asyncio.get_event_loop()
            replay = await loop.run_in_executor(None, lambda: sc2reader.load_replay(
                replay_path,
                load_level=2,
                load_map=False,
                load_tracker_events=False
            ))

            # 基本資料收集
            data = {
                'filename': os.path.basename(replay_path),
                'map_name': replay.map_name,
                'game_length': str(replay.game_length),
                'duration_seconds': replay.game_length.total_seconds(),
                'players': [],
                'winner': None,
                'game_type': replay.type,
                'date_played': replay.date.isoformat(),
                'game_events': len(replay.events),
                'game_fps': getattr(replay, 'game_fps', 0),
                'build': getattr(replay, 'build', 0)
            }

            # 獲取勝利玩家
            winner = None
            for player in replay.players:
                player_data = {
                    'name': player.name,
                    'race': player.play_race,
                    'result': player.result,
                    'apm': getattr(player, 'avg_apm', 0),
                    'team': getattr(player, 'team_id', 0),
                    'is_human': getattr(player, 'is_human', True),
                    'color': getattr(player.color, 'hex', '000000') if hasattr(player, 'color') else '000000',
                    'pid': getattr(player, 'pid', 0)
                }
                data['players'].append(player_data)

                if player.result == "Win":
                    data['winner'] = player.name
                    winner = player

                    # 添加玩家元資料
                    self.supervised_data['player_metadata'].append({
                        'player_name': player.name,
                        'race': player.play_race,
                        'apm': getattr(player, 'avg_apm', 0),
                        'game_id': replay.filehash if hasattr(replay, 'filehash') else None
                    })

            # 收集狀態-動作對和各種嵌入
            current_state = None
            build_order = []

            for event in replay.events:
                try:
                    if not hasattr(event, 'player') or event.player != winner:
                        continue

                    # 1. 提取狀態和動作
                    new_state = await self._extract_game_state(event)
                    if new_state:
                        current_state = new_state

                    action = await self._extract_action(event)
                    if action and current_state:
                        # 儲存狀態-動作對
                        self.supervised_data['state_action_pairs'].append({
                            'state': current_state,
                            'action': action,
                            'frame': event.frame,
                            'game_id': data['filename']
                        })

                        # 2. 提取動作嵌入
                        action_embedding = self._extract_action_embedding(action)
                        self.supervised_data['action_embeddings'].append({
                            'game_id': data['filename'],
                            'frame': event.frame,
                            'embedding': action_embedding,
                            'action_type': action.get('name')
                        })

                    # 3. 提取實體嵌入
                    if hasattr(event, 'unit'):
                        entity_embedding = self._extract_entity_embedding(event)
                        self.supervised_data['entity_embeddings'].append({
                            'game_id': data['filename'],
                            'frame': event.frame,
                            'unit_id': event.unit.id if hasattr(event.unit, 'id') else None,
                            'embedding': entity_embedding,
                            'unit_type': event.unit_type_name if hasattr(event, 'unit_type_name') else None
                        })

                    # 4. 提取空間特徵嵌入
                    spatial_embedding = self._extract_spatial_embedding(event)
                    self.supervised_data['spatial_embeddings'].append({
                        'game_id': data['filename'],
                        'frame': event.frame,
                        'embedding': spatial_embedding
                    })

                    # 5. 提取獎勵嵌入
                    reward_embedding = self._extract_reward_embedding(current_state if current_state else {})
                    self.supervised_data['reward_embeddings'].append({
                        'game_id': data['filename'],
                        'frame': event.frame,
                        'embedding': reward_embedding
                    })

                    # 6. 收集建造順序
                    if hasattr(event, 'unit') and hasattr(event.unit, 'is_building'):
                        build_order.append({
                            'name': event.unit_type_name,
                            'frame': event.frame
                        })

                    # 7. 提取鏡頭移動
                    camera_event = await self._extract_camera_movement(event)
                    if camera_event:
                        self.supervised_data['camera_movements'].append({
                            'game_id': data['filename'],
                            'frame': event.frame,
                            'movement': camera_event
                        })
                    # 8. 遊戲階段分析
                    self._analyze_game_phase(event, data['duration_seconds'])

                except Exception as e:
                    logging.warning(f"處理事件時發生錯誤: {str(e)}")
                    continue

            # 8. 儲存建造順序序列
            if build_order:
                self.supervised_data['build_order_sequences'].append({
                    'game_id': data['filename'],
                    'build_sequence': build_order
                })

            # 9. 儲存遊戲結果
            self.supervised_data['game_outcomes'].append({
                'game_id': data['filename'],
                'winner_race': winner.play_race if winner else None,
                'game_length': data['duration_seconds'],
                'map_name': data['map_name']
            })

            # 10. 提取策略嵌入
            strategic_embedding = {
                'game_id': data['filename'],
                'build_order_embedding': self._extract_build_order_embedding(build_order),
                'army_composition_embedding': self._extract_army_composition_embedding(replay),
                'tech_progression_embedding': self._extract_tech_progression_embedding(replay)
            }
            self.supervised_data['strategic_embeddings'].append(strategic_embedding)

            # 添加事件分析摘要
            data['events_summary'] = await self._analyze_events(replay.events)

            return data

        except Exception as e:
            logging.error(f"解析重播 {replay_path} 時發生錯誤: {str(e)}")
            return None

    async def _analyze_events(self, events) -> Dict:
        """分析遊戲事件"""
        try:
            summary = {
                'total_events': len(events),
                'event_types': {},
                'building_events': 0,
                'combat_events': 0,
                'resource_events': 0
            }

            for event in events:
                try:
                    event_type = type(event).__name__
                    summary['event_types'][event_type] = summary['event_types'].get(event_type, 0) + 1

                    if hasattr(event, 'name'):
                        if 'Build' in event.name:
                            summary['building_events'] += 1
                        elif any(x in event.name for x in ['Attack', 'Combat', 'Kill']):
                            summary['combat_events'] += 1
                        elif any(x in event.name for x in ['Resource', 'Harvest']):
                            summary['resource_events'] += 1

                except AttributeError:
                    continue

            return summary

        except Exception as e:
            logging.warning(f"分析事件時發生錯誤: {str(e)}")
            return {
                'total_events': 0,
                'event_types': {},
                'building_events': 0,
                'combat_events': 0,
                'resource_events': 0
            }

    async def _extract_game_state(self, event) -> Optional[Dict]:
        """提取遊戲狀態"""
        try:
            if not hasattr(event, 'game_state'):
                return None

            state = event.game_state
            return {
                'resources': {
                    'minerals': getattr(state, 'minerals', 0),
                    'vespene': getattr(state, 'vespene', 0)
                },
                'supply': {
                    'used': getattr(state, 'supply_used', 0),
                    'total': getattr(state, 'supply_cap', 0)
                },
                'units': await self._extract_unit_data(state),
                'visible_map': getattr(state, 'visibility_map', None),
                'frame': event.frame
            }
        except Exception as e:
            logging.warning(f"提取遊戲狀態時發生錯誤: {str(e)}")
            return None

    def _extract_build_order_embedding(self, build_order: List) -> np.ndarray:
        """提取建造順序嵌入"""
        try:
            # 定義建築類型
            building_types = {
                'CommandCenter': 0,
                'SupplyDepot': 1,
                'Barracks': 2,
                'Factory': 3,
                'Starport': 4,
                'EngineeringBay': 5,
                'Armory': 6,
                'FusionCore': 7,
                'GhostAcademy': 8,
                'Bunker': 9,
                'MissileTurret': 10,
                'Refinery': 11
            }

            max_buildings = 50  # 最大建築數量
            embedding_dim = len(building_types) + 3  # 類型 + 時間 + x座標 + y座標

            embedding = np.zeros((max_buildings, embedding_dim))

            for i, building in enumerate(build_order[:max_buildings]):
                # 建築類型 one-hot
                building_type = building['name']
                if building_type in building_types:
                    embedding[i, building_types[building_type]] = 1

                # 完成時間 (normalize to [0,1])
                embedding[i, -3] = building['frame'] / 100000

                # 相對位置座標
                if 'position' in building:
                    x, y = building['position']
                    embedding[i, -2] = x / 256  # normalize to [0,1]
                    embedding[i, -1] = y / 256

            return embedding

        except Exception as e:
            logging.error(f"提取建造順序嵌入時發生錯誤: {str(e)}")
            return np.zeros((max_buildings, embedding_dim))

    def _extract_army_composition_embedding(self, replay) -> np.ndarray:
        """提取軍隊組成嵌入 """
        try:
            unit_types = {
                'Marine': 0,
                'Marauder': 1,
                'Reaper': 2,
                'Ghost': 3,
                'Hellion': 4,
                'SiegeTank': 5,
                'Thor': 6,
                'Viking': 7,
                'Medivac': 8,
                'Raven': 9,
                'Banshee': 10,
                'Battlecruiser': 11
            }

            embedding_dim = len(unit_types) * 3  # 數量 + 類型分布 + 價值分布
            embedding = np.zeros(embedding_dim)

            unit_counts = {}
            unit_values = {
                'Marine': 50,
                'Marauder': 100,
                'Reaper': 50,
                'Ghost': 150,
                'Hellion': 100,
                'SiegeTank': 150,
                'Thor': 300,
                'Viking': 150,
                'Medivac': 100,
                'Raven': 200,
                'Banshee': 150,
                'Battlecruiser': 400
            }

            # 計算單位數量
            total_units = 0
            total_value = 0
            for event in replay.events:
                if hasattr(event, 'unit') and not event.unit.is_building:
                    unit_type = event.unit_type_name
                    if unit_type in unit_types:
                        idx = unit_types[unit_type]
                        unit_counts[unit_type] = unit_counts.get(unit_type, 0) + 1
                        total_units += 1
                        total_value += unit_values.get(unit_type, 0)

            # 填充嵌入向量
            for unit_type, idx in unit_types.items():
                count = unit_counts.get(unit_type, 0)
                # 數量
                embedding[idx] = count
                # 類型分布
                embedding[idx + len(unit_types)] = count / max(total_units, 1)
                # 價值分布
                embedding[idx + 2 * len(unit_types)] = (count * unit_values.get(unit_type, 0)) / max(total_value, 1)

            return embedding

        except Exception as e:
            logging.error(f"提取軍隊組成嵌入時發生錯誤: {str(e)}")
            return np.zeros(embedding_dim)

    def _extract_spatial_embedding(self, event) -> np.ndarray:
        """提取空間特徵嵌入"""
        try:
            embedding_dim = 84 * 84  # 地圖大小
            feature_channels = 27  # 特徵通道數

            if not hasattr(event, 'feature_screen'):
                return np.zeros((feature_channels, 84, 84))

            screen_features = event.feature_screen
            spatial_embedding = np.zeros((feature_channels, 84, 84))

            # 高度圖
            if hasattr(screen_features, 'height_map'):
                spatial_embedding[0] = screen_features.height_map

            # 可見度
            if hasattr(screen_features, 'visibility_map'):
                spatial_embedding[1] = screen_features.visibility_map

            # 其他特徵...
            # 單位密度、資源位置等

            return spatial_embedding

        except Exception as e:
            logging.error(f"提取空間特徵嵌入時發生錯誤: {str(e)}")
            return np.zeros((feature_channels, 84, 84))

    def _extract_action_embedding(self, action) -> np.ndarray:
        """提取動作嵌入"""
        try:
            embedding_dim = 256  # 動作嵌入維度
            action_embedding = np.zeros(embedding_dim)

            if not action:
                return action_embedding

            # 動作類型 one-hot 編碼
            if hasattr(action, 'function'):
                action_embedding[action.function] = 1

            # 動作參數
            if hasattr(action, 'arguments'):
                for i, arg in enumerate(action.arguments):
                    start_idx = i * 32
                    if arg is not None:
                        action_embedding[start_idx:start_idx + 32] = arg

            return action_embedding

        except Exception as e:
            logging.error(f"提取動作嵌入時發生錯誤: {str(e)}")
            return np.zeros(embedding_dim)
    def _extract_reward_embedding(self, game_state) -> np.ndarray:
        """提取獎勵嵌入"""
        try:
            embedding_dim = 64  # 獎勵嵌入維度
            reward_embedding = np.zeros(embedding_dim)

            # 資源獎勵
            if hasattr(game_state, 'resources_collected'):
                reward_embedding[0] = game_state.resources_collected / 1000

            # 軍事獎勵
            if hasattr(game_state, 'units_killed'):
                reward_embedding[1] = game_state.units_killed / 100

            # 其他獎勵指標...

            return reward_embedding

        except Exception as e:
            logging.error(f"提取獎勵嵌入時發生錯誤: {str(e)}")
            return np.zeros(embedding_dim)
    def _extract_tech_progression_embedding(self, replay) -> np.ndarray:
        """提取科技進展嵌入"""
        try:
            tech_types = {
                # 兵營科技
                'StimPack': 0,
                'CombatShield': 1,
                'ConcussiveShells': 2,

                # 工程站升級
                'TerranInfantryWeaponsLevel1': 3,
                'TerranInfantryWeaponsLevel2': 4,
                'TerranInfantryWeaponsLevel3': 5,
                'TerranInfantryArmorLevel1': 6,
                'TerranInfantryArmorLevel2': 7,
                'TerranInfantryArmorLevel3': 8,

                # 兵工廠科技
                'InfernalPreigniter': 9,
                'DrillClaws': 10,

                # 星港科技
                'CloakingField': 11,
                'HyperflightRotors': 12,
            }

            embedding_dim = len(tech_types) * 2  # 完成時間 + 分支選擇
            embedding = np.zeros(embedding_dim)

            tech_completion = {}

            for event in replay.events:
                if hasattr(event, 'upgrade_type_name'):
                    tech_name = event.upgrade_type_name
                    if tech_name in tech_types:
                        idx = tech_types[tech_name]
                        # 記錄完成時間
                        tech_completion[tech_name] = event.frame

                        # 完成時間 normalize 到 [0,1]
                        embedding[idx] = event.frame / 100000
                        # 分支選擇 (1表示已研發)
                        embedding[idx + len(tech_types)] = 1

            # 計算科技樹分支的相依性
            for tech_name, completion_time in tech_completion.items():
                if tech_name.endswith('Level2') and tech_name.replace('2', '1') in tech_completion:
                    idx = tech_types[tech_name]
                    # 標記為進階科技路線
                    embedding[idx + len(tech_types)] = 2

                if tech_name.endswith('Level3') and tech_name.replace('3', '2') in tech_completion:
                    idx = tech_types[tech_name]
                    # 標記為完整科技路線
                    embedding[idx + len(tech_types)] = 3

            return embedding

        except Exception as e:
            logging.error(f"提取科技進展嵌入時發生錯誤: {str(e)}")
            return np.zeros(embedding_dim)
    async def _extract_camera_movement(self, event) -> Optional[Dict]:
        """提取鏡頭移動資訊"""
        try:
            if not hasattr(event, 'name') or not hasattr(event, 'frame'):
                return None

            # 檢查是否為鏡頭相關事件
            camera_event = None
            if hasattr(event, 'camera_position'):
                camera_event = {
                    'frame': event.frame,
                    'type': 'move',
                    'position': event.camera_position
                }
            elif hasattr(event, 'camera_distance'):
                camera_event = {
                    'frame': event.frame,
                    'type': 'zoom',
                    'distance': event.camera_distance
                }

            return camera_event

        except Exception as e:
            logging.warning(f"提取鏡頭移動資訊時發生錯誤: {str(e)}")
            return None
    async def _extract_unit_data(self, state) -> List[Dict]:
        """提取單位資料"""
        try:
            units_data = []
            for unit in getattr(state, 'units', []):
                unit_data = {
                    'unit_type': unit.unit_type,
                    'alliance': unit.alliance,
                    'health': unit.health,
                    'shield': getattr(unit, 'shield', 0),
                    'energy': getattr(unit, 'energy', 0),
                    'x': unit.position[0],
                    'y': unit.position[1],
                    'is_selected': getattr(unit, 'is_selected', False)
                }
                units_data.append(unit_data)
            return units_data
        except Exception as e:
            logging.warning(f"提取單位資料時發生錯誤: {str(e)}")
            return []

    def _extract_entity_embedding(self, event) -> np.ndarray:
        """提取實體嵌入向量

        根據 AlphaStar 論文，實體嵌入包含：
        - 單位屬性（生命值、護盾、能量等）
        - 位置資訊
        - 狀態標記（被選中、正在建造等）
        - 單位類型資訊
        """
        try:
            # 基本屬性維度定義
            embedding_dim = 32  # AlphaStar 使用的嵌入維度

            # 初始化嵌入向量
            embedding = np.zeros(embedding_dim)

            if not hasattr(event, 'unit'):
                return embedding

            unit = event.unit

            # 1. 基本屬性 [0-5]
            if hasattr(unit, 'health_ratio'):
                embedding[0] = unit.health_ratio
            if hasattr(unit, 'shield_ratio'):
                embedding[1] = unit.shield_ratio
            if hasattr(unit, 'energy_ratio'):
                embedding[2] = unit.energy_ratio
            if hasattr(unit, 'health_max'):
                embedding[3] = min(unit.health_max / 1000, 1.0)  # 標準化
            if hasattr(unit, 'shield_max'):
                embedding[4] = min(unit.shield_max / 1000, 1.0)
            if hasattr(unit, 'energy_max'):
                embedding[5] = min(unit.energy_max / 200, 1.0)

            # 2. 位置資訊 [6-9]
            if hasattr(unit, 'position'):
                pos = unit.position
                embedding[6] = pos[0] / 256  # x 座標標準化
                embedding[7] = pos[1] / 256  # y 座標標準化
            if hasattr(unit, 'heading'):
                embedding[8] = unit.heading / 360  # 朝向角度標準化
            if hasattr(unit, 'radius'):
                embedding[9] = min(unit.radius / 10, 1.0)

            # 3. 狀態標記 [10-15]
            if hasattr(unit, 'build_progress'):
                embedding[10] = unit.build_progress
            embedding[11] = float(getattr(unit, 'is_selected', False))
            embedding[12] = float(getattr(unit, 'is_blip', False))
            embedding[13] = float(getattr(unit, 'is_powered', True))
            embedding[14] = float(getattr(unit, 'is_active', True))
            embedding[15] = float(getattr(unit, 'is_flying', False))

            # 4. 戰鬥相關屬性 [16-20]
            if hasattr(unit, 'weapon_cooldown'):
                embedding[16] = unit.weapon_cooldown / 100
            if hasattr(unit, 'attack_upgrade_level'):
                embedding[17] = unit.attack_upgrade_level / 3
            if hasattr(unit, 'armor_upgrade_level'):
                embedding[18] = unit.armor_upgrade_level / 3
            if hasattr(unit, 'shield_upgrade_level'):
                embedding[19] = unit.shield_upgrade_level / 3
            embedding[20] = float(getattr(unit, 'is_attacking', False))

            # 5. 資源相關 [21-25]
            if hasattr(unit, 'mineral_contents'):
                embedding[21] = min(unit.mineral_contents / 1800, 1.0)
            if hasattr(unit, 'vespene_contents'):
                embedding[22] = min(unit.vespene_contents / 2500, 1.0)
            if hasattr(unit, 'assigned_harvesters'):
                embedding[23] = unit.assigned_harvesters / 16
            if hasattr(unit, 'ideal_harvesters'):
                embedding[24] = unit.ideal_harvesters / 16
            embedding[25] = float(getattr(unit, 'is_gathering', False))

            # 6. 單位類型 one-hot 編碼 [26-31]
            unit_type_categories = {
                'worker': 26,
                'army': 27,
                'building': 28,
                'resource': 29,
                'addon': 30,
                'other': 31
            }

            # 設置單位類型
            if getattr(unit, 'is_worker', False):
                embedding[unit_type_categories['worker']] = 1
            elif getattr(unit, 'is_army', False):
                embedding[unit_type_categories['army']] = 1
            elif getattr(unit, 'is_building', False):
                embedding[unit_type_categories['building']] = 1
            elif getattr(unit, 'is_resource', False):
                embedding[unit_type_categories['resource']] = 1
            elif getattr(unit, 'is_addon', False):
                embedding[unit_type_categories['addon']] = 1
            else:
                embedding[unit_type_categories['other']] = 1

            return embedding

        except Exception as e:
            logging.error(f"提取實體嵌入時發生錯誤: {str(e)}")
            return np.zeros(embedding_dim)
    async def _extract_action(self, event) -> Optional[Dict]:
        """提取動作資料"""
        try:
            if not hasattr(event, 'name'):
                return None

            action = {
                'name': event.name,
                'frame': event.frame
            }

            if hasattr(event, 'location'):
                action['location'] = event.location
            if hasattr(event, 'target'):
                action['target'] = {
                    'unit_id': event.target.id if event.target else None
                }

            return action
        except Exception as e:
            logging.warning(f"提取動作資料時發生錯誤: {str(e)}")
            return None

    def get_supervised_dataset(self) -> Dict:
        """獲取處理後的監督學習資料集"""
        return {
            'state_action_pairs': self.supervised_data['state_action_pairs'],
            'build_order_sequences': self.supervised_data['build_order_sequences'],
            'game_outcomes': self.supervised_data['game_outcomes'],
            'player_metadata': self.supervised_data['player_metadata'],
            'camera_movements': self.supervised_data['camera_movements'],
            'strategic_embeddings': self.supervised_data['strategic_embeddings'],
            'entity_embeddings': self.supervised_data['entity_embeddings'],
            'spatial_embeddings': self.supervised_data['spatial_embeddings'],
            'action_embeddings': self.supervised_data['action_embeddings'],
            'reward_embeddings': self.supervised_data['reward_embeddings'],
            'dataset_stats': {
                'total_samples': len(self.supervised_data['state_action_pairs']),
                'total_games': len(self.supervised_data['game_outcomes']),
                'unique_players': len(set(p['player_name'] for p in self.supervised_data['player_metadata'])),
                'total_build_orders': len(self.supervised_data['build_order_sequences']),
                'total_camera_events': sum(len(cm['movements']) for cm in self.supervised_data['camera_movements']),
                'total_strategic_embeddings': len(self.supervised_data['strategic_embeddings']),
                'total_entity_embeddings': len(self.supervised_data['entity_embeddings']),
                'total_spatial_embeddings': len(self.supervised_data['spatial_embeddings']),
                'total_action_embeddings': len(self.supervised_data['action_embeddings']),
                'total_reward_embeddings': len(self.supervised_data['reward_embeddings'])
            }
        }
    async def _update_stats(self, replay_data: Dict):
        """更新統計資料"""
        map_name = replay_data['map_name']
        self.stats['maps_played'][map_name] = self.stats['maps_played'].get(map_name, 0) + 1

        for player in replay_data['players']:
            race = player['race']
            self.stats['races_distribution'][race] = self.stats['races_distribution'].get(race, 0) + 1

    async def get_analysis_summary(self) -> Dict:
        """獲取分析摘要"""
        return {
            'stats': self.stats,
            'analysis_time': datetime.now().isoformat(),
            'success_rate': (self.stats['successful_analysis'] /
                           max(self.stats['total_replays'], 1)) * 100
        }

    def _validate_replay_file(self, replay_path: str) -> bool:
        """驗證重播檔案"""
        try:
            if not os.path.exists(replay_path):
                return False
            if os.path.getsize(replay_path) < 100:
                return False
            return True
        except Exception:
            return False

    async def get_stats(self) -> Dict:
        """獲取當前統計資訊"""
        return {
            'total_replays': self.stats['total_replays'],
            'successful_analysis': self.stats['successful_analysis'],
            'failed_analysis': self.stats['failed_analysis'],
            'success_rate': f"{(self.stats['successful_analysis'] / max(self.stats['total_replays'], 1)) * 100:.2f}%"
        }
    async def save_results(self, output_dir: str):
        """保存分析結果"""
        os.makedirs(output_dir, exist_ok=True)

        summary_path = os.path.join(output_dir, 'analysis_summary.json')
        async with aiofiles.open(summary_path, 'w', encoding='utf-8') as f:
            summary = await self.get_analysis_summary()
            await f.write(json.dumps(summary, indent=2, ensure_ascii=False))

        logging.info(f"分析結果已保存到 {output_dir}")