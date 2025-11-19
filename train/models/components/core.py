import torch
import torch.nn as nn
import logging
from typing import Dict, Optional, Tuple

from .transformer import TransformerBlock
from .pointer import PointerNetwork


class AlphaStarCore(nn.Module):
    """AlphaStar 核心網路架構

    整合了 Transformer 和 Pointer Network 的完整模型架構，
    用於處理複雜的星際爭霸2狀態和動作。
    """

    def __init__(self,
                 d_model: int = 512,
                 num_heads: int = 8,
                 num_layers: int = 6,
                 d_ff: int = 2048,
                 entity_dim: int = 256,
                 spatial_dim: int = 256,
                 max_entities: int = 512,
                 dropout: float = 0.1):
        super().__init__()

        self.d_model = d_model
        self.max_entities = max_entities

        # 輸入處理層
        self.entity_embedding = nn.Linear(entity_dim, d_model)
        self.spatial_embedding = nn.Linear(spatial_dim, d_model)
        self.input_norm = nn.LayerNorm(d_model)

        # Transformer 編碼器
        self.transformer = TransformerBlock(
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_layers,
            d_ff=d_ff,
            dropout=dropout
        )

        # LSTM 層用於時序處理
        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=2,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        # Pointer Network 用於實體選擇
        self.pointer_net = PointerNetwork(
            input_dim=d_model,
            hidden_dim=d_model,
            num_layers=1,
            dropout=dropout
        )

        # 輸出層
        self.action_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model)
        )

        self.dropout = nn.Dropout(dropout)
        self._reset_parameters()

    def _reset_parameters(self):
        """初始化模型參數"""
        for name, param in self.named_parameters():
            if 'weight' in name:
                nn.init.orthogonal_(param, gain=1)
            elif 'bias' in name:
                nn.init.zeros_(param)

    def forward(self,
                entity_states: torch.Tensor,
                spatial_states: torch.Tensor,
                entity_mask: Optional[torch.Tensor] = None,
                hidden_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
                ) -> Dict[str, torch.Tensor]:
        """前向傳播

        Args:
            entity_states: 實體狀態 [batch_size, num_entities, entity_dim]
            spatial_states: 空間狀態 [batch_size, spatial_dim]
            entity_mask: 實體遮罩 [batch_size, num_entities]
            hidden_state: LSTM隱藏狀態 (h_0, c_0)

        Returns:
            包含各種輸出的字典：
            - encoded_state: 編碼後的狀態
            - entity_embeddings: 實體嵌入
            - pointer_logits: 指針網路輸出
            - action_logits: 動作邏輯
            - hidden_state: 更新的隱藏狀態
        """
        try:
            batch_size = entity_states.size(0)

            # 實體嵌入
            entity_embeddings = self.entity_embedding(entity_states)
            entity_embeddings = self.input_norm(entity_embeddings)

            # 空間特徵嵌入
            spatial_embeddings = self.spatial_embedding(spatial_states)
            spatial_embeddings = spatial_embeddings.unsqueeze(1)  # 添加序列維度

            # 合併實體和空間特徵
            combined_features = torch.cat([entity_embeddings, spatial_embeddings], dim=1)

            # Transformer 處理
            transformer_out = self.transformer(combined_features)

            # LSTM 處理時序資訊
            if hidden_state is None:
                hidden_state = self._init_hidden(batch_size, transformer_out.device)

            lstm_out, new_hidden = self.lstm(transformer_out, hidden_state)

            # Pointer Network 處理實體選擇
            pointer_logits, attention_info = self.pointer_net(
                encoder_inputs=entity_embeddings,
                decoder_inputs=lstm_out,
                encoder_mask=entity_mask
            )

            # 產生動作邏輯
            global_state = torch.cat([
                lstm_out[:, -1],  # 使用LSTM的最後輸出
                attention_info['encoder_outputs'].mean(dim=1)  # 全局上下文
            ], dim=-1)

            action_logits = self.action_head(global_state)

            return {
                'encoded_state': transformer_out,
                'entity_embeddings': entity_embeddings,
                'pointer_logits': pointer_logits,
                'action_logits': action_logits,
                'attention_info': attention_info,
                'hidden_state': new_hidden
            }

        except Exception as e:
            logging.error(f"AlphaStar Core 前向傳播錯誤: {str(e)}")
            raise

    def _init_hidden(self, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """初始化LSTM隱藏狀態"""
        h_0 = torch.zeros(2, batch_size, self.d_model, device=device)
        c_0 = torch.zeros(2, batch_size, self.d_model, device=device)
        return (h_0, c_0)

    def get_attention_maps(self, outputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """獲取注意力圖，用於可視化和分析

        Args:
            outputs: forward方法的輸出

        Returns:
            包含各種注意力圖的字典
        """
        try:
            return {
                'transformer_attention': outputs['attention_info']['attention_weights'],
                'pointer_attention': outputs.get('pointer_logits', None)
            }
        except Exception as e:
            logging.error(f"獲取注意力圖時發生錯誤: {str(e)}")
            return {}

    def get_entity_importance(self, outputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        """計算實體重要性分數

        Args:
            outputs: forward方法的輸出

        Returns:
            實體重要性分數 [batch_size, num_entities]
        """
        try:
            attention_weights = outputs['attention_info']['attention_weights']
            return attention_weights.mean(dim=1)  # 平均跨時間步的注意力
        except Exception as e:
            logging.error(f"計算實體重要性時發生錯誤: {str(e)}")
            return torch.tensor(0.0)
