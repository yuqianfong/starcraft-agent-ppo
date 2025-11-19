from collections import deque
from typing import Dict, List
import numpy as np

class ActionStats:
    def __init__(self, window_size: int = 100):
        self.action_counts = {}
        self.successful_actions = {}
        self.failed_actions = {}
        self.recent_actions = deque(maxlen=window_size)

    def record_action(self, action_id: int, success: bool):
        self.action_counts[action_id] = self.action_counts.get(action_id, 0) + 1
        if success:
            self.successful_actions[action_id] = self.successful_actions.get(action_id, 0) + 1
        else:
            self.failed_actions[action_id] = self.failed_actions.get(action_id, 0) + 1
        self.recent_actions.append((action_id, success))

    def get_success_rate(self, action_id: int) -> float:
        total = self.action_counts.get(action_id, 0)
        if total == 0:
            return 0.0
        return self.successful_actions.get(action_id, 0) / total

    def get_stats_summary(self) -> Dict:
        return {
            "total_actions": sum(self.action_counts.values()),
            "unique_actions": len(self.action_counts),
            "most_common": sorted(self.action_counts.items(), key=lambda x: x[1], reverse=True)[:5],
            "success_rates": {
                action: self.get_success_rate(action)
                for action in self.action_counts.keys()
            }
        }