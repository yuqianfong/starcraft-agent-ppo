import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple
import logging
import numpy as np
from collections import deque


class EpisodicMemory(nn.Module):
    """情景記憶系統"""

    def __init__(self,
                 memory_size: int,
                 feature_dim: int,
                 hidden_dim: int = 256):
        super().__init__()

        self.memory_size = memory_size
        self.feature_dim = feature_dim

        # 記憶編碼器
        self.encoder = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, feature_dim)
        )

        # 記憶查詢網路
        self.query_net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, feature_dim)
        )

        # 記憶讀取注意力
        self.attention = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=4,
            dropout=0.1
        )

        # 記憶整合網路
        self.integration_net = nn.Sequential(
            nn.Linear(feature_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, feature_dim)
        )

        # 記憶更新門控
        self.update_gate = nn.Sequential(
            nn.Linear(feature_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, feature_dim),
            nn.Sigmoid()
        )

        # 初始化記憶
        self.memory = torch.zeros(memory_size, feature_dim)
        self.memory_mask = torch.zeros(memory_size, dtype=torch.bool)
        self.next_memory_index = 0

        # 重要性權重
        self.importance_scores = torch.zeros(memory_size)

        # 時序資訊
        self.temporal_positions = torch.zeros(memory_size, dtype=torch.long)
        self.current_timestep = 0

    def write(self, features: torch.Tensor, importance: Optional[torch.Tensor] = None):
        """寫入記憶

        Args:
            features: 要寫入的特徵 [batch_size, feature_dim]
            importance: 可選的重要性分數 [batch_size]
        """
        # 編碼特徵
        encoded = self.encoder(features)

        # 寫入記憶
        batch_size = encoded.size(0)
        for i in range(batch_size):
            # 更新記憶
            self.memory[self.next_memory_index] = encoded[i]
            self.memory_mask[self.next_memory_index] = True

            # 更新重要性分數
            if importance is not None:
                self.importance_scores[self.next_memory_index] = importance[i]
            else:
                self.importance_scores[self.next_memory_index] = 1.0

            # 更新時序資訊
            self.temporal_positions[self.next_memory_index] = self.current_timestep
            self.current_timestep += 1

            # 更新寫入位置
            self.next_memory_index = (self.next_memory_index + 1) % self.memory_size

    def read(self, query: torch.Tensor) -> torch.Tensor:
        """讀取記憶

        Args:
            query: 查詢向量 [batch_size, feature_dim]

        Returns:
            記憶讀取結果 [batch_size, feature_dim]
        """
        # 生成查詢
        query_vec = self.query_net(query)

        # 只使用有效記憶
        valid_indices = self.memory_mask.nonzero().squeeze(1)
        if len(valid_indices) == 0:
            return query

        valid_memory = self.memory[valid_indices]
        valid_importance = self.importance_scores[valid_indices]
        valid_positions = self.temporal_positions[valid_indices]

        # 加入位置編碼
        position_encoding = self._get_position_encoding(valid_positions)
        memory_with_pos = valid_memory + position_encoding

        # 注意力讀取
        memory_output, attention_weights = self.attention(
            query=query_vec.unsqueeze(0),
            key=memory_with_pos.unsqueeze(0),
            value=memory_with_pos.unsqueeze(0),
            key_padding_mask=None,
            need_weights=True
        )

        # 根據重要性加權
        weighted_attention = attention_weights * valid_importance.unsqueeze(0)
        normalized_weights = weighted_attention / (weighted_attention.sum(dim=-1, keepdim=True) + 1e-8)
        memory_output = torch.bmm(normalized_weights, valid_memory.unsqueeze(0))

        # 整合查詢和記憶
        combined = torch.cat([query, memory_output.squeeze(0)], dim=-1)
        update_gate = self.update_gate(combined)
        integrated = self.integration_net(combined)

        # 根據更新門控整合
        output = update_gate * integrated + (1 - update_gate) * query

        return output

    def _get_position_encoding(self, positions: torch.Tensor) -> torch.Tensor:
        """產生位置編碼

        Args:
            positions: 位置索引 [sequence_length]

        Returns:
            位置編碼 [sequence_length, feature_dim]
        """
        # 使用正弦和餘弦函數產生位置編碼
        dim = self.feature_dim
        pe = torch.zeros(len(positions), dim)
        div_term = torch.exp(torch.arange(0, dim, 2).float() * (-np.log(10000.0) / dim))

        pe[:, 0::2] = torch.sin(positions.unsqueeze(1) * div_term)
        pe[:, 1::2] = torch.cos(positions.unsqueeze(1) * div_term[:pe.size(1) // 2])

        return pe

    def clear(self):
        """清除記憶"""
        self.memory.zero_()
        self.memory_mask.zero_()
        self.importance_scores.zero_()
        self.temporal_positions.zero_()
        self.next_memory_index = 0
        self.current_timestep = 0

    def get_memory_usage(self) -> float:
        """取得記憶使用率"""
        return float(self.memory_mask.sum().item() / self.memory_size)

    def prune_memory(self, keep_ratio: float = 0.5):
        """根據重要性修剪記憶

        Args:
            keep_ratio: 要保留的記憶比例
        """
        if self.get_memory_usage() < 0.9:  # 記憶使用率未達90%就不修剪
            return

        valid_indices = self.memory_mask.nonzero().squeeze(1)
        if len(valid_indices) == 0:
            return

        # 根據重要性排序
        valid_importance = self.importance_scores[valid_indices]
        sorted_indices = torch.argsort(valid_importance, descending=True)

        # 計算要保留的數量
        keep_num = int(len(valid_indices) * keep_ratio)
        keep_indices = valid_indices[sorted_indices[:keep_num]]

        # 更新記憶遮罩
        new_mask = torch.zeros_like(self.memory_mask)
        new_mask[keep_indices] = True
        self.memory_mask = new_mask

        # 重組剩餘記憶
        self.next_memory_index = keep_num
