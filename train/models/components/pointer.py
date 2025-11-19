import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
from typing import Optional, Tuple, Dict


class PointerNetwork(nn.Module):
    """指針網路，用於選擇實體

    根據 AlphaStar 論文，使用 Pointer Network 處理實體選擇問題。
    包含編碼器-解碼器結構和注意力機制。
    """

    def __init__(self,
                 input_dim: int,
                 hidden_dim: int,
                 num_layers: int = 1,
                 dropout: float = 0.1):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        # 編碼器 LSTM
        self.encoder = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        # 解碼器 LSTM
        self.decoder = nn.LSTMCell(
            input_size=hidden_dim,
            hidden_size=hidden_dim
        )

        # 注意力層
        self.attention = nn.Linear(hidden_dim * 2, hidden_dim)
        self.v = nn.Linear(hidden_dim, 1, bias=False)

        # Dropout
        self.dropout = nn.Dropout(dropout)

        self._reset_parameters()

    def _reset_parameters(self):
        """初始化參數"""
        for name, param in self.named_parameters():
            if 'weight' in name:
                nn.init.orthogonal_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)

    def forward(self,
                encoder_inputs: torch.Tensor,
                decoder_inputs: Optional[torch.Tensor] = None,
                encoder_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """前向傳播

        Args:
            encoder_inputs: 實體特徵序列 [batch_size, num_entities, input_dim]
            decoder_inputs: 解碼器輸入 [batch_size, num_steps, hidden_dim]
            encoder_mask: 實體遮罩 [batch_size, num_entities]

        Returns:
            pointer_logits: 指針分數 [batch_size, num_steps, num_entities]
            attention_info: 注意力相關資訊
        """
        try:
            batch_size = encoder_inputs.size(0)
            num_entities = encoder_inputs.size(1)

            # 編碼
            encoder_outputs, (hidden, cell) = self.encode(encoder_inputs)

            # 如果沒有提供解碼器輸入，使用編碼器最後隱藏狀態
            if decoder_inputs is None:
                decoder_inputs = hidden[-1].unsqueeze(1)

            num_steps = decoder_inputs.size(1)
            pointer_logits = []
            attention_weights_list = []

            # 逐步解碼
            for step in range(num_steps):
                decoder_input = decoder_inputs[:, step]

                # 解碼一步
                hidden, cell, attention_weights = self.decode_step(
                    decoder_input,
                    encoder_outputs,
                    hidden[-1],
                    cell[-1],
                    encoder_mask
                )

                # 保存結果
                pointer_logits.append(attention_weights)
                attention_weights_list.append(attention_weights)

            # 堆疊所有步驟的結果
            pointer_logits = torch.stack(pointer_logits, dim=1)
            attention_weights = torch.stack(attention_weights_list, dim=1)

            attention_info = {
                'attention_weights': attention_weights,
                'encoder_outputs': encoder_outputs,
                'final_hidden': hidden,
                'final_cell': cell
            }

            return pointer_logits, attention_info

        except Exception as e:
            logging.error(f"Pointer Network 前向傳播錯誤: {str(e)}")
            raise

    def encode(self, inputs: torch.Tensor) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """編碼實體序列

        Args:
            inputs: 輸入序列 [batch_size, num_entities, input_dim]

        Returns:
            encoder_outputs: 編碼器輸出 [batch_size, num_entities, hidden_dim]
            (hidden, cell): LSTM 最終狀態
        """
        try:
            return self.encoder(self.dropout(inputs))
        except Exception as e:
            logging.error(f"編碼過程發生錯誤: {str(e)}")
            raise

    def decode_step(self,
                    decoder_input: torch.Tensor,
                    encoder_outputs: torch.Tensor,
                    hidden: torch.Tensor,
                    cell: torch.Tensor,
                    mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """單步解碼

        Args:
            decoder_input: 解碼器輸入 [batch_size, hidden_dim]
            encoder_outputs: 編碼器輸出 [batch_size, num_entities, hidden_dim]
            hidden: 隱藏狀態 [batch_size, hidden_dim]
            cell: 單元狀態 [batch_size, hidden_dim]
            mask: 遮罩 [batch_size, num_entities]

        Returns:
            hidden: 更新的隱藏狀態
            cell: 更新的單元狀態
            attention_weights: 注意力權重
        """
        try:
            # 更新 LSTM 狀態
            hidden, cell = self.decoder(decoder_input, (hidden, cell))

            # 計算注意力分數
            hidden_expanded = hidden.unsqueeze(1).repeat(1, encoder_outputs.size(1), 1)
            attention_input = torch.cat((encoder_outputs, hidden_expanded), dim=2)
            attention_hidden = torch.tanh(self.attention(attention_input))
            attention_scores = self.v(attention_hidden).squeeze(-1)

            # 應用遮罩（如果有）
            if mask is not None:
                attention_scores = attention_scores.masked_fill(mask == 0, -1e9)

            # 計算注意力權重
            attention_weights = F.softmax(attention_scores, dim=1)
            attention_weights = self.dropout(attention_weights)

            return hidden, cell, attention_weights

        except Exception as e:
            logging.error(f"解碼步驟發生錯誤: {str(e)}")
            raise

    def get_attention_map(self, attention_weights: torch.Tensor) -> torch.Tensor:
        """獲取注意力圖，用於可視化

        Args:
            attention_weights: 注意力權重 [batch_size, num_steps, num_entities]

        Returns:
            注意力熱力圖
        """
        try:
            return attention_weights.detach().cpu()
        except Exception as e:
            logging.error(f"獲取注意力圖發生錯誤: {str(e)}")
            raise
