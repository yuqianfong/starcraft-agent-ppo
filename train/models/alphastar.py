import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
from .encoders import ScalarEncoder, EntityEncoder, SpatialEncoder
from ..configs import ModelConfig
from typing import Dict
from .components.transformer import TransformerBlock
class AlphaStarModel(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()

        # 基礎設定
        self._setup_memory_tracking()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.max_entities = config.max_entities
        hidden_size = config.hidden_size

        # 初始化編碼器 (全部輸出維度統一為 hidden_size)
        self.scalar_encoder = ScalarEncoder(config.scalar_input_size, hidden_size)
        self.entity_encoder = EntityEncoder(config.entity_input_size, hidden_size)
        self.spatial_encoder = SpatialEncoder(config.spatial_input_channels, hidden_size)

        # 投影層 (輸入和輸出維度都是 hidden_size)
        self.scalar_proj = nn.Linear(hidden_size, hidden_size)
        self.entity_proj = nn.Linear(hidden_size, hidden_size)
        self.spatial_proj = nn.Linear(hidden_size, hidden_size)

        # 標準化層
        self.scalar_norm = nn.LayerNorm(11)
        self.entity_norm = nn.LayerNorm(832)
        self.norm = nn.LayerNorm(hidden_size)

        # Transformer 核心
        self.transformer = TransformerBlock(
            d_model=hidden_size,
            num_heads=config.num_attention_heads,
            num_layers=6,
            d_ff=hidden_size * 4,
            dropout=config.dropout_rate
        )

        # 特徵提取器
        self.feature_extractor = nn.Sequential(
            nn.Linear(hidden_size * 3, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.Dropout(config.dropout_rate)
        )

        # 核心 LSTM
        self.core = nn.LSTM(hidden_size, hidden_size, batch_first=True)

        # 預測頭 - 所有頭使用相同的 hidden_size
        self.policy_head = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(config.dropout_rate),
            nn.Linear(hidden_size, config.action_output_size),
            nn.LogSoftmax(dim=-1)
        )

        self.value_head = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(config.dropout_rate),
            nn.Linear(hidden_size, 1)
        )

        self.build_order_head = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(config.dropout_rate),
            nn.Linear(hidden_size, config.build_order_size)
        )

        self.build_unit_head = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(config.dropout_rate),
            nn.Linear(hidden_size, config.build_unit_size)
        )

        # 額外的預測頭
        self.delay_head = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, config.delay_size)
        )

        self.unit_selection_head = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, self.max_entities)
        )

        # 策略網路
        self.strategy_net = nn.ModuleDict({
            'build_order': nn.Sequential(
                nn.Linear(hidden_size * 2, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, config.build_order_size)
            ),
            'army_composition': nn.Sequential(
                nn.Linear(hidden_size * 2, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, hidden_size // 2)
            ),
            'tech_tree': nn.Sequential(
                nn.Linear(hidden_size * 2, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, hidden_size // 2)
            )
        })

        # Dropout
        self.dropout = nn.Dropout(config.dropout_rate)

        # 初始化權重
        self._init_weights()

        # 移至目標設備
        self.to(self.device)

        # 記錄總參數量
        self.total_params = sum(p.numel() for p in self.parameters())
        logging.info(f"模型總參數量: {self.total_params:,}")

    def _init_weights(self):
        """初始化網路權重"""
        for name, param in self.named_parameters():
            if 'weight' in name:
                if 'norm' in name:
                    # 對於 LayerNorm，使用默認初始化
                    nn.init.ones_(param)
                else:
                    # 使用正交初始化方法
                    nn.init.orthogonal_(param, gain=1.0)
            elif 'bias' in name:
                nn.init.zeros_(param)

            # 為 transformer 層特別處理
            if 'transformer' in name:
                if 'weight' in name:
                    # transformer 權重使用較小的初始值
                    nn.init.normal_(param, mean=0.0, std=0.02)
                elif 'bias' in name:
                    nn.init.zeros_(param)
    def _setup_memory_tracking(self):
        """設置記憶體追蹤"""
        if torch.cuda.is_available():
            self.memory_stats = {
                'current': 0,
                'peak': 0
            }
            self.register_forward_hook(self._memory_hook)

    def _memory_hook(self, module, input, output):
        """記憶體使用鉤子"""
        if torch.cuda.is_available():
            self.memory_stats['current'] = torch.cuda.memory_allocated()
            self.memory_stats['peak'] = torch.cuda.max_memory_allocated()

    @torch.cuda.amp.autocast()
    def forward(self, scalar_input, entity_input, spatial_input):
        """前向傳播"""
        try:
            # 確保輸入在正確的設備上
            scalar_input = scalar_input.to(self.device)
            entity_input = entity_input.to(self.device)
            spatial_input = spatial_input.to(self.device)

            # 獲取批次大小和特徵維度
            batch_size = scalar_input.size(0)
            hidden_size = self.transformer.d_model

            # 編碼處理
            scalar_enc = self.scalar_encoder(scalar_input)  # [batch_size, hidden_size]
            spatial_enc = self.spatial_encoder(spatial_input)  # [batch_size, hidden_size]

            # 處理實體特徵
            entity_enc = self.entity_encoder(entity_input)  # [batch_size, num_entities, hidden_size]
            entity_enc = entity_enc.view(batch_size, -1, hidden_size)  # 確保維度正確
            entity_enc = torch.mean(entity_enc, dim=1)  # [batch_size, hidden_size]

            # 特徵標準化
            scalar_enc = F.normalize(scalar_enc, dim=-1)
            entity_enc = F.normalize(entity_enc, dim=-1)
            spatial_enc = F.normalize(spatial_enc, dim=-1)

            # 特徵投影
            scalar_features = self.scalar_proj(scalar_enc)  # [batch_size, hidden_size]
            entity_features = self.entity_proj(entity_enc)  # [batch_size, hidden_size]
            spatial_features = self.spatial_proj(spatial_enc)  # [batch_size, hidden_size]

            # 拼接特徵並通過特徵提取器
            combined = torch.cat([scalar_features, entity_features, spatial_features],
                                 dim=1)  # [batch_size, hidden_size*3]
            combined = self.feature_extractor(combined)  # [batch_size, hidden_size]
            combined = F.normalize(combined, dim=-1)
            lstm_input = combined.unsqueeze(1)  # [batch_size, 1, hidden_size]

            # 初始化 LSTM 隱藏狀態
            h0 = torch.zeros(1, batch_size, hidden_size).to(self.device)
            c0 = torch.zeros(1, batch_size, hidden_size).to(self.device)

            # LSTM 處理
            core_output, (_, _) = self.core(lstm_input, (h0, c0))  # [batch_size, 1, hidden_size]
            core_output = self.norm(core_output.squeeze(1))  # [batch_size, hidden_size]
            core_output = F.relu(core_output)
            core_output = self.dropout(core_output)

            # Transformer 處理
            transformer_output = self.transformer(lstm_input)  # [batch_size, 1, hidden_size]
            transformer_output = transformer_output.squeeze(1)  # [batch_size, hidden_size]

            # 合併 LSTM 和 Transformer 的特徵
            final_features = torch.cat([core_output, transformer_output], dim=-1)  # [batch_size, hidden_size*2]
            final_features = self.dropout(final_features)

            # 輸出預測
            policy_output = self.policy_head(final_features)
            value_output = self.value_head(final_features)
            build_order_output = self.build_order_head(final_features)
            build_unit_output = self.build_unit_head(final_features)

            # 標準化輸出
            policy_output = F.log_softmax(policy_output, dim=-1)
            value_output = torch.tanh(value_output)
            build_order_output = torch.sigmoid(build_order_output)
            build_unit_output = torch.sigmoid(build_unit_output)

            return (
                policy_output,
                value_output.squeeze(-1),
                build_order_output,
                build_unit_output
            )

        except Exception as e:
            logging.error(f"AlphaStar 模型前向傳播錯誤: {str(e)}")
            raise
    def predict_delay(self, state: Dict[str, torch.Tensor]) -> torch.Tensor:
        try:
            # 獲取輸入
            scalar_input = state['scalar'].to(self.device)
            entity_input = state['entity'].to(self.device)
            spatial_input = state['spatial'].to(self.device)

            # 使用編碼器處理輸入
            scalar_enc = self.scalar_encoder(scalar_input)
            entity_enc = self.entity_encoder(entity_input)
            spatial_enc = self.spatial_encoder(spatial_input)

            # 確保所有特徵具有相同的維度
            scalar_enc = self.scalar_proj(scalar_enc)
            entity_enc = self.entity_proj(entity_enc)
            spatial_enc = self.spatial_proj(spatial_enc)

            # 合併特徵
            combined = torch.cat([scalar_enc, entity_enc, spatial_enc], dim=1)
            combined = self.feature_extractor(combined)
            
            # 通過 LSTM 處理
            combined = combined.unsqueeze(1)  # [batch_size, 1, hidden_size]
            core_output, _ = self.core(combined)
            
            # 重要：確保維度正確
            core_output = core_output.squeeze(1)  # 移除時序維度 [batch_size, hidden_size]
            
            # 複製特徵以匹配其他頭部的輸入格式
            final_features = torch.cat([core_output, core_output], dim=-1)  # [batch_size, hidden_size*2]
            
            # 預測延遲
            delay_logits = self.delay_head(final_features)
            
            return delay_logits

        except Exception as e:
            logging.error(f"combined shape: {combined.shape}")
            logging.error(f"預測延遲時發生錯誤: {str(e)}")
            batch_size = state['scalar'].size(0) if 'scalar' in state else 1
            return torch.ones((batch_size, 16), device=self.device) / 16

    def predict_unit_selection(self, state: Dict[str, torch.Tensor], action: int) -> torch.Tensor:
        """預測單位選擇"""
        try:
            # 編碼處理
            scalar_enc = self.scalar_encoder(state['scalar'])
            entity_enc = self.entity_encoder(state['entity'])
            spatial_enc = self.spatial_encoder(state['spatial'])

            batch_size = scalar_enc.size(0)

            # 使用投影層將特徵映射到���確的維度
            scalar_enc = self.scalar_proj(scalar_enc.view(batch_size, -1))  # [batch_size, hidden_size]
            entity_enc = self.entity_proj(entity_enc.view(batch_size, -1))  # [batch_size, hidden_size]
            spatial_enc = self.spatial_proj(spatial_enc.view(batch_size, -1))  # [batch_size, hidden_size]

            # 合併特徵並確保維度正確
            combined = torch.cat([scalar_enc, entity_enc, spatial_enc], dim=1)  # [batch_size, hidden_size*3]
            
            # 使用額外的投影層調整維度
            intermediate_proj = nn.Linear(combined.size(1), 1024).to(self.device)
            combined = intermediate_proj(combined)  # [batch_size, 1024]

            # 生成單位選擇機率
            unit_logits = self.unit_selection_head(combined)  # [batch_size, num_units]

            # 套用 softmax 來獲得機率分布
            unit_probs = torch.nn.functional.softmax(unit_logits, dim=-1)

            return unit_probs

        except Exception as e:
            logging.error(f"預測單位選擇時發生錯誤: {str(e)}")
            batch_size = state['scalar'].size(0) if 'scalar' in state else 1
            return torch.zeros((batch_size, self.max_entities), device=self.device)

    def get_strategic_embeddings(self):
        """獲取策略嵌入"""
        return self.scalar_encoder.state_dict()

    def get_entity_embeddings(self):
        """獲取實體嵌入"""
        return self.entity_encoder.state_dict()

    def get_spatial_embeddings(self):
        """獲取空間嵌入"""
        return self.spatial_encoder.state_dict()

    def get_policy_weights(self):
        """獲取策略網路權重"""
        return self.policy_head.state_dict()

    def get_value_weights(self):
        """獲取值函數網路權重"""
        return self.value_head.state_dict()

    def get_build_order_weights(self):
        """獲取建造順序網路權重"""
        return self.build_order_head.state_dict()