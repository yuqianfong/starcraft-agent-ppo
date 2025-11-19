import torch
import torch.nn as nn
import math
from typing import Optional, Tuple
import logging


class PositionalEncoding(nn.Module):
    """位置編碼層"""

    def __init__(self, d_model: int, max_seq_length: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # 建立位置編碼矩陣
        pe = torch.zeros(max_seq_length, d_model)
        position = torch.arange(0, max_seq_length, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        # 計算 sin 和 cos 位置編碼
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)

        # 註冊為緩衝區,不會被視為模型參數
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向傳播

        Args:
            x: 輸入張量 [seq_len, batch_size, feature_dim]

        Returns:
            加入位置編碼的張量 [seq_len, batch_size, feature_dim]
        """
        try:
            x = x + self.pe[:x.size(0), :]
            return self.dropout(x)
        except Exception as e:
            logging.error(f"位置編碼前向傳播錯誤: {str(e)}")
            raise


class MultiHeadAttention(nn.Module):
    """多頭注意力機制"""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model 必須能被 num_heads 整除"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # 線性變換層
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)
        self.scale = torch.sqrt(torch.FloatTensor([self.d_k]))

    def forward(
            self,
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """前向傳播

        Args:
            query: 查詢張量 [batch_size, query_len, d_model]
            key: 鍵張量 [batch_size, key_len, d_model]
            value: 值張量 [batch_size, value_len, d_model]
            mask: 遮罩張量 [batch_size, query_len, key_len]

        Returns:
            注意力輸出和注意力權重
        """
        try:
            batch_size = query.shape[0]

            # 線性變換並分離多頭
            Q = self.W_q(query).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
            K = self.W_k(key).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
            V = self.W_v(value).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

            # 計算注意力分數
            scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale.to(query.device)

            # 應用遮罩(如果有)
            if mask is not None:
                mask = mask.unsqueeze(1).repeat(1, self.num_heads, 1, 1)
                scores = scores.masked_fill(mask == 0, -1e9)

            # 注意力權重
            attn_weights = torch.softmax(scores, dim=-1)
            attn_weights = self.dropout(attn_weights)

            # 注意力輸出
            context = torch.matmul(attn_weights, V)
            context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
            output = self.W_o(context)

            return output, attn_weights

        except Exception as e:
            logging.error(f"多頭注意力前向傳播錯誤: {str(e)}")
            raise


class TransformerEncoderLayer(nn.Module):
    """Transformer編碼器層"""

    def __init__(self, d_model: int, num_heads: int, d_ff: int = 2048, dropout: float = 0.1):
        super().__init__()

        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)

        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """前向傳播

        Args:
            x: 輸入張量 [batch_size, seq_len, d_model]
            mask: 遮罩張量 [batch_size, seq_len, seq_len]

        Returns:
            處理後的張量 [batch_size, seq_len, d_model]
        """
        try:
            # 自注意力
            attn_output, _ = self.self_attn(x, x, x, mask)
            x = self.norm1(x + self.dropout(attn_output))

            # 前饋網路
            ff_output = self.feed_forward(x)
            x = self.norm2(x + self.dropout(ff_output))

            return x

        except Exception as e:
            logging.error(f"Transformer編碼器層前向傳播錯誤: {str(e)}")
            raise


class TransformerEncoder(nn.Module):
    """Transformer編碼器"""

    def __init__(self,
                 d_model: int,
                 num_heads: int,
                 num_layers: int,
                 d_ff: int = 2048,
                 dropout: float = 0.1,
                 max_seq_length: int = 512):
        super().__init__()

        self.pos_encoder = PositionalEncoding(d_model, max_seq_length, dropout)
        self.layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])

        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, src: torch.Tensor, src_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """前向傳播

        Args:
            src: 輸入序列 [batch_size, seq_len, d_model]
            src_mask: 源序列遮罩 [batch_size, seq_len, seq_len]

        Returns:
            編碼後的序列 [batch_size, seq_len, d_model]
        """
        try:
            # 加入位置編碼
            x = self.pos_encoder(src)

            # 通過所有編碼層
            for layer in self.layers:
                x = layer(x, src_mask)

            return self.norm(x)

        except Exception as e:
            logging.error(f"Transformer編碼器前向傳播錯誤: {str(e)}")
            raise


class TransformerBlock(nn.Module):
    """完整的Transformer區塊"""

    def __init__(self,
                 d_model: int = 512,
                 num_heads: int = 8,
                 num_layers: int = 6,
                 d_ff: int = 2048,
                 dropout: float = 0.1,
                 max_seq_length: int = 512):
        super().__init__()

        self.encoder = TransformerEncoder(
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_layers,
            d_ff=d_ff,
            dropout=dropout,
            max_seq_length=max_seq_length
        )

        self.d_model = d_model
        self._reset_parameters()

    def _reset_parameters(self):
        """重置參數初始化"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, src: torch.Tensor, src_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """前向傳播

        Args:
            src: 輸入序列 [batch_size, seq_len, d_model]
            src_mask: 源序列遮罩 [batch_size, seq_len, seq_len]

        Returns:
            處理後的序列 [batch_size, seq_len, d_model]
        """
        try:
            # 確保輸入維度正確
            if src.size(-1) != self.d_model:
                raise ValueError(f"輸入特徵維度 {src.size(-1)} 與模型維度 {self.d_model} 不匹配")

            return self.encoder(src, src_mask)

        except Exception as e:
            logging.error(f"Transformer區塊前向傳播錯誤: {str(e)}")
            raise
