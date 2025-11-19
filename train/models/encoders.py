import torch
import torch.nn as nn
import torch.nn.functional as F
import logging

class BaseEncoder(nn.Module):
    def __init__(self):
        super(BaseEncoder, self).__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def to_device(self, x):
        return x.to(self.device) if isinstance(x, torch.Tensor) else x

class ScalarEncoder(BaseEncoder):
    def __init__(self, input_size: int, hidden_size: int):
        super(ScalarEncoder, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.norm = nn.LayerNorm(hidden_size)
        self.to(self.device)

    @torch.amp.autocast(device_type='cuda', enabled=torch.cuda.is_available())
    def forward(self, x):
        x = self.to_device(x)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return self.norm(x)

class EntityEncoder(BaseEncoder):
    def __init__(self, input_size: int, hidden_size: int):
        super(EntityEncoder, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.norm = nn.LayerNorm(hidden_size)
        self.attention = nn.MultiheadAttention(hidden_size, num_heads=8, batch_first=True)
        self.to(self.device)

    @torch.amp.autocast(device_type='cuda', enabled=torch.cuda.is_available())
    def forward(self, x):
        x = self.to_device(x)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        x = self.norm(x)
        attn_output, _ = self.attention(x, x, x)
        return torch.mean(attn_output, dim=1)

class SpatialEncoder(BaseEncoder):
    def __init__(self, input_channels: int, hidden_size: int):
        super(SpatialEncoder, self).__init__()
        self.conv1 = nn.Conv2d(input_channels, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(128, hidden_size, kernel_size=3, padding=1)
        self.norm = nn.BatchNorm2d(hidden_size)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.to(self.device)

    @torch.amp.autocast(device_type='cuda', enabled=torch.cuda.is_available())
    def forward(self, x):
        x = self.to_device(x)
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.conv3(x)
        x = self.norm(x)
        x = self.pool(x)
        return x.squeeze(-1).squeeze(-1)


class ResidualEntityEncoder(BaseEncoder):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.input_proj = nn.Linear(input_size, hidden_size)
        self.fc1 = nn.Linear(hidden_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.attention = nn.MultiheadAttention(hidden_size, num_heads=8)
        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)

    def forward(self, x):
        identity = self.input_proj(x)

        # 第一個殘差塊
        out = self.fc1(x)
        out = F.relu(out)
        out = self.fc2(out)
        out = self.norm1(out + identity)

        # 注意力殘差塊
        attn_out, _ = self.attention(out, out, out)
        out = self.norm2(attn_out + out)

        return out