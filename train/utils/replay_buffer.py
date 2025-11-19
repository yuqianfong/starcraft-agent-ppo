import numpy as np
import torch
import logging
from typing import Dict, List, Optional, Tuple, Union
from collections import deque
import random


class PrioritizedReplayBuffer:
    """優先級經驗回放緩衝區

    使用 SumTree 數據結構實現高效的優先級採樣。
    包含重要性採樣和優先級更新機制。
    """

    def __init__(self,
                 capacity: int,
                 alpha: float = 0.6,
                 beta: float = 0.4,
                 beta_increment: float = 0.001,
                 epsilon: float = 1e-6):
        """初始化

        Args:
            capacity: 緩衝區容量
            alpha: 優先級誇大指數
            beta: 初始重要性採樣指數
            beta_increment: beta增長率
            epsilon: 避免優先級為0
        """
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta
        self.beta_increment = beta_increment
        self.epsilon = epsilon

        # 初始化SumTree
        self.tree_capacity = 1
        while self.tree_capacity < capacity:
            self.tree_capacity *= 2

        self.sum_tree = np.zeros(2 * self.tree_capacity - 1)  # 優先級樹
        self.data = np.zeros(self.tree_capacity, dtype=object)  # 數據存儲
        self.size = 0  # 當前大小
        self.next_idx = 0  # 下一個寫入位置
        self.max_priority = 1.0  # 最大優先級

        # 性能監控
        self.insertion_times = deque(maxlen=100)
        self.sampling_times = deque(maxlen=100)

    def add(self, experience: Dict[str, Union[torch.Tensor, np.ndarray]], priority: Optional[float] = None) -> None:
        """添加新經驗

        Args:
            experience: 經驗數據字典
            priority: 可選的優先級值
        """
        try:
            # 使用最大優先級作為新經驗的優先級
            if priority is None:
                priority = self.max_priority

            # 獲取樹中的索引
            tree_idx = self.next_idx + self.tree_capacity - 1

            # 存儲數據
            self.data[self.next_idx] = experience
            self.update_priority(tree_idx, priority)

            # 更新索引
            self.next_idx = (self.next_idx + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)

        except Exception as e:
            logging.error(f"添加經驗時發生錯誤: {str(e)}")
            raise

    def update_priority(self, tree_idx: int, priority: float) -> None:
        """更新優先級值

        Args:
            tree_idx: 樹中的索引
            priority: 新的優先級值
        """
        try:
            # 計算優先級變化
            change = priority ** self.alpha - self.sum_tree[tree_idx]

            # 更新樹
            self.sum_tree[tree_idx] = priority ** self.alpha
            self._propagate_changes(tree_idx, change)

            # 更新最大優先級
            self.max_priority = max(self.max_priority, priority)

        except Exception as e:
            logging.error(f"更新優先級時發生錯誤: {str(e)}")
            raise

    def _propagate_changes(self, tree_idx: int, change: float) -> None:
        """向上傳播優先級變化"""
        parent = (tree_idx - 1) // 2

        while parent >= 0:
            self.sum_tree[parent] += change
            parent = (parent - 1) // 2

    def _get_priority(self, value: float) -> Tuple[int, float, int]:
        """根據值獲取優先級"""
        try:
            parent = 0
            while True:
                left = 2 * parent + 1
                right = left + 1

                if left >= len(self.sum_tree):
                    leaf_idx = parent
                    break

                if value <= self.sum_tree[left]:
                    parent = left
                else:
                    value -= self.sum_tree[left]
                    parent = right

            data_idx = leaf_idx - self.tree_capacity + 1
            return leaf_idx, self.sum_tree[leaf_idx], data_idx

        except Exception as e:
            logging.error(f"獲取優先級時發生錯誤: {str(e)}")
            raise

    def sample(self, batch_size: int) -> Tuple[List[Dict], np.ndarray, np.ndarray]:
        """採樣批次數據

        Args:
            batch_size: 批次大小

        Returns:
            experiences: 經驗列表
            indices: 樹索引
            weights: 重要性權重
        """
        try:
            # 檢查緩衝區大小
            if self.size < batch_size:
                raise ValueError(f"緩衝區大小({self.size})小於批次大小({batch_size})")

            # 準備返回的數據
            experiences = []
            indices = np.zeros(batch_size, dtype=np.int32)
            priorities = np.zeros(batch_size, dtype=np.float32)

            # 執行採樣
            segment = self.sum_tree[0] / batch_size
            self.beta = min(1.0, self.beta + self.beta_increment)

            for i in range(batch_size):
                value = random.uniform(segment * i, segment * (i + 1))
                leaf_idx, priority, data_idx = self._get_priority(value)

                indices[i] = leaf_idx
                priorities[i] = priority
                experiences.append(self.data[data_idx])

            # 計算重要性權重
            sampling_probabilities = priorities / self.sum_tree[0]
            weights = (self.size * sampling_probabilities) ** -self.beta
            weights = weights / weights.max()

            return experiences, indices, weights

        except Exception as e:
            logging.error(f"採樣數據時發生錯誤: {str(e)}")
            raise

    def update_batch_priorities(self, tree_indices: np.ndarray, priorities: np.ndarray) -> None:
        """批次更新優先級

        Args:
            tree_indices: 樹索引數組
            priorities: 新優先級數組
        """
        try:
            for idx, priority in zip(tree_indices, priorities):
                priority = float(priority) + self.epsilon  # 避免優先級為0
                self.update_priority(idx, priority)
                self.max_priority = max(self.max_priority, priority)

        except Exception as e:
            logging.error(f"批次更新優先級時發生錯誤: {str(e)}")
            raise

    def get_statistics(self) -> Dict:
        """獲取緩衝區統計信息"""
        return {
            'size': self.size,
            'capacity': self.capacity,
            'max_priority': self.max_priority,
            'beta': self.beta,
            'avg_insertion_time': np.mean(self.insertion_times) if self.insertion_times else 0,
            'avg_sampling_time': np.mean(self.sampling_times) if self.sampling_times else 0
        }

    def __len__(self) -> int:
        return self.size
