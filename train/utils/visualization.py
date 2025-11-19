import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple
import logging
from matplotlib.animation import FuncAnimation


class ActionVisualizer:
    """動作可視化"""

    def __init__(self, save_dir: str = "visualizations/actions"):
        self.save_dir = save_dir
        Path(save_dir).mkdir(parents=True, exist_ok=True)

    def visualize_action_distribution(self,
                                      actions: List[Dict],
                                      save_path: Optional[str] = None):
        """視覺化動作分布"""
        action_types = [a['type'] for a in actions]
        action_counts = {}
        for action in action_types:
            action_counts[action] = action_counts.get(action, 0) + 1

        plt.figure(figsize=(12, 6))
        plt.bar(action_counts.keys(), action_counts.values())
        plt.title('Action Distribution')
        plt.xlabel('Action Types')
        plt.ylabel('Count')
        plt.xticks(rotation=45)

        if save_path:
            plt.savefig(save_path)
        plt.close()

    def create_action_heatmap(self,
                              action_locations: List[Tuple[int, int]],
                              map_size: Tuple[int, int] = (84, 84),
                              save_path: Optional[str] = None):
        """創建動作熱力圖"""
        heatmap = np.zeros(map_size)
        for x, y in action_locations:
            heatmap[x, y] += 1

        plt.figure(figsize=(10, 10))
        sns.heatmap(heatmap, cmap='YlOrRd')
        plt.title('Action Locations Heatmap')

        if save_path:
            plt.savefig(save_path)
        plt.close()


class AttentionVisualizer:
    """注意力機制可視化"""

    def __init__(self):
        self.attention_history = []

    def visualize_attention(self,
                            attention_maps: Dict[str, torch.Tensor],
                            save_path: Optional[str] = None):
        """視覺化注意力分布"""
        fig = plt.figure(figsize=(15, 5))

        # 空間注意力
        if 'spatial_attention' in attention_maps:
            ax1 = fig.add_subplot(131)
            im1 = ax1.imshow(attention_maps['spatial_attention'].cpu().numpy())
            ax1.set_title('Spatial Attention')
            plt.colorbar(im1, ax=ax1)

        # 實體注意力
        if 'entity_attention' in attention_maps:
            ax2 = fig.add_subplot(132)
            im2 = ax2.imshow(attention_maps['entity_attention'].cpu().numpy())
            ax2.set_title('Entity Attention')
            plt.colorbar(im2, ax=ax2)

        # 時序注意力
        if 'temporal_attention' in attention_maps:
            ax3 = fig.add_subplot(133)
            im3 = ax3.imshow(attention_maps['temporal_attention'].cpu().numpy())
            ax3.set_title('Temporal Attention')
            plt.colorbar(im3, ax=ax3)

        if save_path:
            plt.savefig(save_path)
        plt.close()

    def create_attention_animation(self,
                                   attention_sequence: List[Dict[str, torch.Tensor]],
                                   save_path: str):
        """創建注意力動畫"""
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        def update(frame):
            attention = attention_sequence[frame]

            for ax in axes:
                ax.clear()

            if 'spatial_attention' in attention:
                im1 = axes[0].imshow(attention['spatial_attention'].cpu().numpy())
                axes[0].set_title('Spatial Attention')

            if 'entity_attention' in attention:
                im2 = axes[1].imshow(attention['entity_attention'].cpu().numpy())
                axes[1].set_title('Entity Attention')

            if 'temporal_attention' in attention:
                im3 = axes[2].imshow(attention['temporal_attention'].cpu().numpy())
                axes[2].set_title('Temporal Attention')

            return axes

        anim = FuncAnimation(
            fig,
            update,
            frames=len(attention_sequence),
            interval=200
        )

        anim.save(save_path)
        plt.close()


class RewardVisualizer:
    """獎勵可視化"""

    def __init__(self):
        self.reward_history = []

    def add_rewards(self, rewards: Dict[str, float]):
        """添加獎勵數據"""
        self.reward_history.append(rewards)

    def plot_reward_components(self, save_path: Optional[str] = None):
        """繪制獎勵組成"""
        if not self.reward_history:
            return

        rewards_by_type = {}
        for rewards in self.reward_history:
            for reward_type, value in rewards.items():
                if reward_type not in rewards_by_type:
                    rewards_by_type[reward_type] = []
                rewards_by_type[reward_type].append(value)

        plt.figure(figsize=(12, 6))
        for reward_type, values in rewards_by_type.items():
            plt.plot(values, label=reward_type)

        plt.title('Reward Components Over Time')
        plt.xlabel('Step')
        plt.ylabel('Reward Value')
        plt.legend()

        if save_path:
            plt.savefig(save_path)
        plt.close()

    def create_reward_distribution(self, save_path: Optional[str] = None):
        """創建獎勵分布圖"""
        if not self.reward_history:
            return

        plt.figure(figsize=(12, 6))
        reward_types = list(self.reward_history[0].keys())

        for reward_type in reward_types:
            values = [r[reward_type] for r in self.reward_history]
            sns.kdeplot(values, label=reward_type)

        plt.title('Reward Distribution')
        plt.xlabel('Reward Value')
        plt.ylabel('Density')
        plt.legend()

        if save_path:
            plt.savefig(save_path)
        plt.close()
