# train/configs/pretrain_config.py

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class PretrainConfig:
    # 基礎模型參數
    scalar_input_size: int = 11
    entity_input_size: int = 26
    spatial_input_channels: int = 27
    hidden_size: int = 512
    action_output_size: int = 1000

    # Battle.net 相關配置
    battlenet_config: Dict = field(default_factory=lambda: {
        'client_id': 'dbefd70cbe434b73851466b1653cbe83',
        'client_secret': '6W5EBLNBJXX1vM92381OAoawEMrdSI0y',
        'replay_dir': 'replays',
        'download_dir': 'download',
        'sc2_version': '4.10.0'
    })

    # 資料集相關配置
    replay_dir: str = "replays"
    cache_dir: str = "replay_cache"
    num_workers: int = 4
    batch_size: int = 32
    val_ratio: float = 0.1

    # 訓練相關配置
    num_epochs: int = 600
    learning_rate: float = 1e-4
    warmup_steps: int = 2000
    grad_clip: float = 1.0

    # 正則化參數
    weight_decay: float = 1e-4  # L2 正則化係數
    l1_lambda: float = 1e-5  # L1 正則化係數
    dropout_rate: float = 0.1  # Dropout 比例
    layer_dropout: float = 0.05  # 層間 Dropout 比例
    feature_dropout: float = 0.1  # 特徵 Dropout 比例
    attention_dropout: float = 0.1  # 注意力機制 Dropout 比例

    # 學習率調度相關
    lr_scheduler_type: str = "cosine"  # ["one_cycle", "cosine", "linear"]
    lr_decay_rate: float = 0.95  # 學習率衰減率
    lr_decay_steps: int = 1000  # 學習率衰減步數
    lr_warmup_type: str = "linear"  # ["linear", "cosine"]

    # 批次正規化參數
    use_batch_norm: bool = True
    batch_norm_momentum: float = 0.1
    batch_norm_eps: float = 1e-5

    # 損失權重
    action_loss_weight: float = 1.0
    location_loss_weight: float = 0.5
    unit_loss_weight: float = 0.3
    value_loss_weight: float = 0.5

    # 架構設置
    use_layer_norm: bool = True
    use_residual: bool = True
    use_skip_connections: bool = True
    activation_fn: str = "gelu"  # ["relu", "gelu", "swish"]

    # 注意力機制設置
    num_attention_heads: int = 8
    attention_dropout_rate: float = 0.1
    use_scaled_attention: bool = True

    # 優化器設置
    optimizer_type: str = "adamw"  # ["adam", "adamw", "radam"]
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    weight_decay_exclude_bias: bool = True
    gradient_checkpointing: bool = False

    # 損失函數設置
    loss_label_smoothing: float = 0.1
    focal_loss_gamma: float = 2.0
    use_focal_loss: bool = False
    # 建造相關概率
    bo_probability: float = 0.8  # 建造順序概率
    bu_probability: float = 0.5  # 建造單位概率

    # 遊戲相關損失權重
    resource_loss_weight: float = 0.1
    exploration_loss_weight: float = 0.3
    combat_loss_weight: float = 0.2
    tech_loss_weight: float = 0.3
    economy_loss_weight: float = 0.4
    army_comp_loss_weight: float = 0.3

    # 建造相關損失相關係數
    value_coef: float = 0.5        # 值函數損失係數
    bo_loss_weight: float = 0.5    # 建造順序損失權重
    bu_loss_weight: float = 0.3    # 建造單位損失權重
    entropy_coef: float = 0.01     # 熵損失係數

    # 建造相關大小
    build_order_size: int = 50  # 建造順序向量大小
    build_unit_size: int = 30  # 建造單位向量大小
    # 訓練控制
    save_freq: int = 5
    log_freq: int = 100
    eval_freq: int = 1000
    early_stop_patience: int = 5
    min_loss_delta: float = 1e-4
    max_epochs_no_improve: int = 10
    validation_steps: int = 100

    # 記憶體管理
    gradient_accumulation_steps: int = 1
    amp_enabled: bool = True  # 自動混合精度
    fp16_opt_level: str = "O1"

    # 梯度裁剪相關配置
    max_grad_norm: float = 0.5
    policy_grad_norm: float = 0.35  # 策略網路梯度裁剪閾值
    value_grad_norm: float = 0.25  # 值函數梯度裁剪閾值
    encoder_grad_norm: float = 0.25  # 編碼器梯度裁剪閾值

    # 重播收集設置
    min_replay_count: int = 100
    auto_collect: bool = True
    max_replays_per_player: int = 1000
    min_replay_duration: int = 180  # 最小重播時長(秒)
    resource_features: int = 8
    tech_features: int = 8
    economy_features: int = 8
    unit_features: int = 8

    # 資料增強設置
    use_augmentation: bool = True
    augmentation_methods: List[str] = field(default_factory=lambda: [
        "random_crop",
        "horizontal_flip",
        "vertical_flip",
        "rotation"
    ])
    augmentation_prob: float = 0.5

    # 模型保存設置
    save_best_only: bool = False
    save_last_only: bool = False
    checkpoint_dir: str = "checkpoints"
    max_checkpoints: int = 5
    save_optimizer_state: bool = True


    def __post_init__(self):
        """初始化後的驗證"""
        self._validate_config()

    def _validate_config(self):
        """驗證配置參數"""
        assert 0 <= self.dropout_rate <= 1
        assert 0 <= self.layer_dropout <= 1
        assert 0 <= self.feature_dropout <= 1
        assert self.learning_rate > 0
        assert self.batch_size > 0
        assert self.num_epochs > 0
        assert self.warmup_steps >= 0
        assert self.grad_clip >= 0

    def get_optimizer_params(self) -> Dict:
        """獲取優化器參數"""
        return {
            "lr": self.learning_rate,
            "weight_decay": self.weight_decay,
            "betas": (self.adam_beta1, self.adam_beta2),
            "eps": self.adam_epsilon
        }

    def get_scheduler_params(self) -> Dict:
        """獲取學習率調度器參數"""
        return {
            "warmup_steps": self.warmup_steps,
            "decay_rate": self.lr_decay_rate,
            "decay_steps": self.lr_decay_steps,
        }

    def get_regularization_params(self) -> Dict:
        """獲取正則化參數"""
        return {
            "dropout": self.dropout_rate,
            "layer_dropout": self.layer_dropout,
            "l1_lambda": self.l1_lambda,
            "weight_decay": self.weight_decay,
            "max_grad_norm": self.max_grad_norm
        }