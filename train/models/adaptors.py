import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple
import logging


class DomainAdaptor(nn.Module):
    """處理不同地圖的域適應"""

    def __init__(self,
                 feature_dim: int,
                 num_domains: int,
                 hidden_dim: int = 256):
        super().__init__()

        self.feature_dim = feature_dim
        self.num_domains = num_domains

        # 域特定編碼器
        self.domain_encoders = nn.ModuleList([
            nn.Sequential(
                nn.Linear(feature_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, feature_dim)
            )
            for _ in range(num_domains)
        ])

        # 域分類器
        self.domain_classifier = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_domains)
        )

        # 域混合器
        self.domain_mixer = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=4,
            dropout=0.1
        )

    def forward(self, features: torch.Tensor, domain_id: int) -> torch.Tensor:
        """前向傳播"""
        # 域特定特徵
        domain_features = self.domain_encoders[domain_id](features)

        # 域對抗訓練
        domain_logits = self.domain_classifier(features.detach())

        # 特徵混合
        mixed_features, _ = self.domain_mixer(
            domain_features.unsqueeze(0),
            domain_features.unsqueeze(0),
            domain_features.unsqueeze(0)
        )

        return mixed_features.squeeze(0), domain_logits


class RaceAdaptor(nn.Module):
    """處理不同種族的適應"""

    def __init__(self,
                 state_dim: int,
                 num_races: int = 3,
                 hidden_dim: int = 256):
        super().__init__()

        # 種族特定編碼器
        self.race_encoders = nn.ModuleList([
            nn.Sequential(
                nn.Linear(state_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, state_dim)
            )
            for _ in range(num_races)
        ])

        # 種族特定解碼器
        self.race_decoders = nn.ModuleList([
            nn.Sequential(
                nn.Linear(state_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, state_dim)
            )
            for _ in range(num_races)
        ])

        # 通用特徵提取器
        self.shared_encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, state_dim)
        )

        # 注意力機制
        self.cross_race_attention = nn.MultiheadAttention(
            embed_dim=state_dim,
            num_heads=4,
            dropout=0.1
        )

    def forward(self,
                state: torch.Tensor,
                race_id: int,
                opponent_race_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """前向傳播"""
        # 種族特定編碼
        race_encoded = self.race_encoders[race_id](state)
        opponent_encoded = self.race_encoders[opponent_race_id](state)

        # 通用特徵
        shared_features = self.shared_encoder(state)

        # 跨種族注意力
        cross_race_features, attention_weights = self.cross_race_attention(
            race_encoded.unsqueeze(0),
            opponent_encoded.unsqueeze(0),
            opponent_encoded.unsqueeze(0)
        )

        # 種族特定解碼
        race_output = self.race_decoders[race_id](
            cross_race_features.squeeze(0) + shared_features
        )

        return race_output, attention_weights


class AdaptiveController:
    """適應性控制器"""

    def __init__(self,
                 domain_adaptor: DomainAdaptor,
                 race_adaptor: RaceAdaptor):
        self.domain_adaptor = domain_adaptor
        self.race_adaptor = race_adaptor

    def adapt_state(self,
                    state: torch.Tensor,
                    domain_id: int,
                    race_id: int,
                    opponent_race_id: int) -> torch.Tensor:
        """狀態適應"""
        # 域適應
        domain_adapted, _ = self.domain_adaptor(state, domain_id)

        # 種族適應
        race_adapted, _ = self.race_adaptor(
            domain_adapted,
            race_id,
            opponent_race_id
        )

        return race_adapted

    def get_adaptation_info(self) -> Dict:
        """獲取適應信息"""
        return {
            'domain_adaptation_weights': self.domain_adaptor.state_dict(),
            'race_adaptation_weights': self.race_adaptor.state_dict()
        }
