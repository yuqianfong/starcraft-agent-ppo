import numpy as np
import torch
from typing import Dict, List, Optional
import logging
from dataclasses import dataclass
import matplotlib.pyplot as plt


@dataclass
class EvaluationMetrics:
    """評估指標"""
    win_rate: float
    apm: float
    resource_collection_rate: float
    strategic_diversity: float
    micro_effectiveness: float
    macro_effectiveness: float


class PerformanceEvaluator:
    """評估代理表現"""

    def __init__(self):
        self.metrics_history = []

    def evaluate_episode(self,
                         episode_data: Dict,
                         agent_actions: List,
                         game_result: Dict) -> EvaluationMetrics:
        """評估單局遊戲"""
        try:
            # 計算APM
            apm = len(agent_actions) / (game_result['game_duration'] / 60)

            # 計算資源收集率
            resource_rate = self._calculate_resource_rate(episode_data)

            # 計算策略多樣性
            strategic_diversity = self._calculate_strategic_diversity(agent_actions)

            # 計算微操作效能
            micro_effectiveness = self._evaluate_micro(episode_data)

            # 計算宏觀操作效能
            macro_effectiveness = self._evaluate_macro(episode_data)

            metrics = EvaluationMetrics(
                win_rate=float(game_result['victory']),
                apm=apm,
                resource_collection_rate=resource_rate,
                strategic_diversity=strategic_diversity,
                micro_effectiveness=micro_effectiveness,
                macro_effectiveness=macro_effectiveness
            )

            self.metrics_history.append(metrics)
            return metrics

        except Exception as e:
            logging.error(f"評估episode時發生錯誤: {str(e)}")
            return None

    def _calculate_resource_rate(self, episode_data: Dict) -> float:
        """計算資源收集率"""
        minerals = episode_data.get('minerals_collected', 0)
        vespene = episode_data.get('vespene_collected', 0)
        game_time = episode_data.get('game_duration', 1) / 60  # 轉換為分鐘

        return (minerals + vespene) / game_time

    def _calculate_strategic_diversity(self, actions: List) -> float:
        """計算策略多樣性"""
        action_types = [a['type'] for a in actions]
        unique_actions = len(set(action_types))
        return unique_actions / len(actions)

    def _evaluate_micro(self, episode_data: Dict) -> float:
        """評估微操作效能"""
        damage_dealt = episode_data.get('damage_dealt', 0)
        damage_taken = episode_data.get('damage_taken', 1)  # 避免除以0
        units_lost = episode_data.get('units_lost', 0)
        total_units = episode_data.get('total_units', 1)  # 避免除以0

        damage_ratio = damage_dealt / damage_taken
        survival_ratio = 1 - (units_lost / total_units)

        return (damage_ratio + survival_ratio) / 2

    def _evaluate_macro(self, episode_data: Dict) -> float:
        """評估宏觀操作效能"""
        resources_floating = episode_data.get('resources_floating', 0)
        supply_blocked = episode_data.get('supply_blocked_time', 0)
        worker_efficiency = episode_data.get('worker_efficiency', 0)
        production_efficiency = episode_data.get('production_efficiency', 0)

        # 計算宏觀分數
        resource_score = 1.0 - min(resources_floating / 1000.0, 1.0)
        supply_score = 1.0 - min(supply_blocked / 60.0, 1.0)  # 轉換為分鐘

        return (resource_score + supply_score + worker_efficiency + production_efficiency) / 4.0

    def generate_performance_report(self) -> Dict:
        """生成性能報告"""
        if not self.metrics_history:
            return {}

        recent_metrics = self.metrics_history[-20:]  # 最近20局

        return {
            'overall_win_rate': np.mean([m.win_rate for m in self.metrics_history]),
            'recent_win_rate': np.mean([m.win_rate for m in recent_metrics]),
            'avg_apm': np.mean([m.apm for m in self.metrics_history]),
            'avg_resource_rate': np.mean([m.resource_collection_rate for m in self.metrics_history]),
            'strategic_diversity': np.mean([m.strategic_diversity for m in self.metrics_history]),
            'micro_effectiveness': np.mean([m.micro_effectiveness for m in self.metrics_history]),
            'macro_effectiveness': np.mean([m.macro_effectiveness for m in self.metrics_history])
        }


class BehaviorAnalyzer:
    """分析代理行為"""

    def __init__(self):
        self.action_patterns = {}
        self.build_orders = []
        self.tech_paths = []

    def analyze_game(self,
                     game_data: Dict,
                     agent_actions: List,
                     attention_maps: Optional[Dict] = None) -> Dict:
        """分析遊戲行為"""
        results = {}

        # 分析動作模式
        results['action_patterns'] = self._analyze_action_patterns(agent_actions)

        # 分析建造順序
        results['build_analysis'] = self._analyze_build_order(game_data)

        # 分析科技發展
        results['tech_analysis'] = self._analyze_tech_path(game_data)

        # 分析注意力機制
        if attention_maps:
            results['attention_analysis'] = self._analyze_attention(attention_maps)

        return results

    def _analyze_action_patterns(self, actions: List) -> Dict:
        """分析動作模式"""
        patterns = {}

        # 動作序列分析
        action_sequences = self._extract_action_sequences(actions)

        # 識別常見模式
        common_patterns = self._identify_common_patterns(action_sequences)

        # 計算動作轉換概率
        transition_matrix = self._calculate_transition_matrix(actions)

        return {
            'common_patterns': common_patterns,
            'transition_matrix': transition_matrix,
            'action_diversity': len(set(a['type'] for a in actions)) / len(actions)
        }

    def _analyze_build_order(self, game_data: Dict) -> Dict:
        """分析建造順序"""
        build_events = game_data.get('build_events', [])
        build_timings = [(event['type'], event['time']) for event in build_events]

        # 保存建造順序
        self.build_orders.append(build_timings)

        # 分析建造時序
        timing_analysis = self._analyze_build_timings(build_timings)

        # 識別建造模式
        build_patterns = self._identify_build_patterns(build_timings)

        return {
            'timing_analysis': timing_analysis,
            'build_patterns': build_patterns,
            'build_flexibility': self._calculate_build_flexibility()
        }

    def _analyze_tech_path(self, game_data: Dict) -> Dict:
        """分析科技發展路線"""
        tech_events = game_data.get('tech_events', [])
        tech_path = [(event['type'], event['time']) for event in tech_events]

        # 保存科技路線
        self.tech_paths.append(tech_path)

        return {
            'tech_timing': self._analyze_tech_timing(tech_path),
            'tech_choices': self._analyze_tech_choices(tech_path),
            'tech_adaptation': self._calculate_tech_adaptation()
        }

    def _analyze_attention(self, attention_maps: Dict) -> Dict:
        """分析注意力機制"""
        return {
            'spatial_attention': self._analyze_spatial_attention(
                attention_maps.get('spatial', None)
            ),
            'entity_attention': self._analyze_entity_attention(
                attention_maps.get('entity', None)
            )
        }

    def _extract_action_sequences(self, actions: List, window_size: int = 3) -> List:
        """提取動作序列"""
        sequences = []
        for i in range(len(actions) - window_size + 1):
            sequence = tuple(a['type'] for a in actions[i:i + window_size])
            sequences.append(sequence)
        return sequences

    def _identify_common_patterns(self, sequences: List) -> Dict:
        """識別常見模式"""
        pattern_counts = {}
        for seq in sequences:
            pattern_counts[seq] = pattern_counts.get(seq, 0) + 1

        # 返回最常見的模式
        return dict(sorted(
            pattern_counts.items(),
            key=lambda x: x[1],
            reverse=True
        )[:10])

    def _calculate_transition_matrix(self, actions: List) -> np.ndarray:
        """計算動作轉換矩陣"""
        action_types = list(set(a['type'] for a in actions))
        n = len(action_types)
        type_to_idx = {t: i for i, t in enumerate(action_types)}

        matrix = np.zeros((n, n))

        for i in range(len(actions) - 1):
            curr_type = actions[i]['type']
            next_type = actions[i + 1]['type']
            curr_idx = type_to_idx[curr_type]
            next_idx = type_to_idx[next_type]
            matrix[curr_idx][next_idx] += 1

        # 正規化
        row_sums = matrix.sum(axis=1, keepdims=True)
        matrix = np.divide(matrix, row_sums, where=row_sums != 0)

        return matrix

    def _analyze_build_timings(self, build_timings: List) -> Dict:
        """分析建造時序"""
        timings_by_type = {}
        for build_type, time in build_timings:
            if build_type not in timings_by_type:
                timings_by_type[build_type] = []
            timings_by_type[build_type].append(time)

        # 計算平均建造時間
        avg_timings = {
            build_type: np.mean(times)
            for build_type, times in timings_by_type.items()
        }

        return {
            'average_timings': avg_timings,
            'timing_variance': {
                build_type: np.std(times)
                for build_type, times in timings_by_type.items()
            }
        }

    def _identify_build_patterns(self, build_timings: List) -> List:
        """識別建造模式"""
        build_sequence = [b_type for b_type, _ in build_timings]

        patterns = []
        current_pattern = []

        for build_type in build_sequence:
            current_pattern.append(build_type)
            if len(current_pattern) >= 3:
                patterns.append(tuple(current_pattern[-3:]))

        return patterns

    def _calculate_build_flexibility(self) -> float:
        """計算建造靈活性"""
        if len(self.build_orders) < 2:
            return 0.0

        # 計算不同建造順序的比例
        unique_orders = len(set(tuple(order) for order in self.build_orders))
        return unique_orders / len(self.build_orders)

    def visualize_attention(self, attention_maps: Dict, save_path: Optional[str] = None):
        """視覺化注意力分布"""
        if not attention_maps:
            return

        plt.figure(figsize=(15, 5))

        # 空間注意力
        if 'spatial' in attention_maps:
            plt.subplot(131)
            plt.imshow(attention_maps['spatial'])
            plt.title('Spatial Attention')
            plt.colorbar()

        # 實體注意力
        if 'entity' in attention_maps:
            plt.subplot(132)
            plt.imshow(attention_maps['entity'])
            plt.title('Entity Attention')
            plt.colorbar()

        if save_path:
            plt.savefig(save_path)
        plt.close()
