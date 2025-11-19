import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple
import logging


class StrategyNetwork(nn.Module):
    """高層策略網路"""

    def __init__(self,
                 input_dim: int,
                 hidden_dim: int,
                 output_dim: int,
                 num_layers: int = 2):
        super().__init__()

        self.input_layer = nn.Linear(input_dim, hidden_dim)
        self.layers = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim)
            for _ in range(num_layers - 1)
        ])
        self.output_layer = nn.Linear(hidden_dim, output_dim)

        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向傳播"""
        x = self.activation(self.input_layer(x))
        x = self.dropout(x)

        for layer in self.layers:
            x = self.activation(layer(x))
            x = self.dropout(x)

        return self.output_layer(x)


class BuildOrderPredictor(nn.Module):
    """建造順序預測"""

    def __init__(self,
                 state_dim: int,
                 hidden_dim: int,
                 num_build_options: int):
        super().__init__()

        self.encoder = nn.LSTM(
            input_size=state_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.1
        )

        self.decoder = nn.LSTMCell(
            input_size=hidden_dim,
            hidden_size=hidden_dim
        )

        self.output_layer = nn.Linear(hidden_dim, num_build_options)

    def forward(self,
                states: torch.Tensor,
                build_history: Optional[torch.Tensor] = None) -> torch.Tensor:
        """前向傳播"""
        encoded, (h_n, c_n) = self.encoder(states)

        if build_history is None:
            return self.output_layer(encoded[:, -1])

        # 解碼建造順序
        outputs = []
        h_t, c_t = h_n[-1], c_n[-1]

        for t in range(build_history.size(1)):
            h_t, c_t = self.decoder(encoded[:, t], (h_t, c_t))
            output = self.output_layer(h_t)
            outputs.append(output)

        return torch.stack(outputs, dim=1)


class TechnologyPredictor(nn.Module):
    """科技樹預測"""

    def __init__(self,
                 state_dim: int,
                 hidden_dim: int,
                 num_tech_nodes: int):
        super().__init__()

        self.tech_encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.tech_predictor = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_tech_nodes)
        )

        self.dependency_predictor = nn.Bilinear(
            hidden_dim,
            hidden_dim,
            1
        )

    def forward(self,
                state: torch.Tensor,
                tech_tree: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """前向傳播"""
        # 編碼當前狀態
        state_encoding = self.tech_encoder(state)

        # 編碼科技樹
        tech_encoding = self.tech_encoder(tech_tree)

        # 預測下一個科技
        combined = torch.cat([
            state_encoding,
            tech_encoding.mean(dim=1)
        ], dim=1)

        next_tech = self.tech_predictor(combined)

        # 預測科技依賴關係
        dependencies = []
        for i in range(tech_tree.size(1)):
            dep = self.dependency_predictor(
                state_encoding,
                tech_encoding[:, i]
            )
            dependencies.append(dep)

        dependencies = torch.cat(dependencies, dim=1)

        return next_tech, dependencies
