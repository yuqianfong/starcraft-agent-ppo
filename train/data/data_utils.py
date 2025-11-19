# data/data_utils.py
import torch
import numpy as np
from typing import Dict, List, Tuple
import logging


def process_replay_batch(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """處理一批重播數據"""
    try:
        # 提取批次中的狀態和動作
        states = [item['state'] for item in batch]
        actions = [item['action'] for item in batch]

        # 處理狀態
        processed_states = {
            'scalar': _process_scalar_features(states),
            'entity': _process_entity_features(states),
            'spatial': _process_spatial_features(states)
        }

        # 處理動作
        processed_actions = {
            'action_type': _process_action_types(actions),
            'target_location': _process_target_locations(actions),
            'target_unit': _process_target_units(actions)
        }

        return {
            'state': processed_states,
            'action': processed_actions
        }

    except Exception as e:
        logging.error(f"處理數據批次時發生錯誤: {str(e)}")
        raise


def _process_scalar_features(states: List[Dict]) -> torch.Tensor:
    """處理標量特徵"""
    try:
        scalar_features = [state['scalar'] for state in states]
        return torch.FloatTensor(np.stack(scalar_features))
    except Exception as e:
        logging.error(f"處理標量特徵時發生錯誤: {str(e)}")
        raise


def _process_entity_features(states: List[Dict]) -> torch.Tensor:
    """處理實體特徵"""
    try:
        # 找到最大實體數量
        max_entities = max(state['entity'].shape[0] for state in states)

        # 填充每個狀態的實體特徵
        batch_size = len(states)
        entity_dim = states[0]['entity'].shape[1]
        padded_entities = np.zeros((batch_size, max_entities, entity_dim))

        for i, state in enumerate(states):
            n_entities = state['entity'].shape[0]
            padded_entities[i, :n_entities] = state['entity']

        return torch.FloatTensor(padded_entities)
    except Exception as e:
        logging.error(f"處理實體特徵時發生錯誤: {str(e)}")
        raise


def _process_spatial_features(states: List[Dict]) -> torch.Tensor:
    """處理空間特徵"""
    try:
        spatial_features = [state['spatial'] for state in states]
        return torch.FloatTensor(np.stack(spatial_features))
    except Exception as e:
        logging.error(f"處理空間特徵時發生錯誤: {str(e)}")
        raise


def _process_action_types(actions: List[Dict]) -> torch.Tensor:
    """處理動作類型"""
    try:
        action_types = [action['action_type'] for action in actions]
        return torch.LongTensor(action_types)
    except Exception as e:
        logging.error(f"處理動作類型時發生錯誤: {str(e)}")
        raise


def _process_target_locations(actions: List[Dict]) -> torch.Tensor:
    """處理目標位置"""
    try:
        # 篩選有目標位置的動作
        locations = []
        for action in actions:
            loc = action.get('target_location')
            if loc is not None:
                locations.append(loc)
            else:
                locations.append(np.zeros(2))  # 使用零向量表示無目標位置

        return torch.FloatTensor(np.stack(locations))
    except Exception as e:
        logging.error(f"處理目標位置時發生錯誤: {str(e)}")
        raise


def _process_target_units(actions: List[Dict]) -> torch.Tensor:
    """處理目標單位"""
    try:
        units = []
        for action in actions:
            unit = action.get('target_unit')
            units.append(unit if unit is not None else -1)  # 使用-1表示無目標單位

        return torch.LongTensor(units)
    except Exception as e:
        logging.error(f"處理目標單位時發生錯誤: {str(e)}")
        raise


def normalize_features(features: np.ndarray) -> np.ndarray:
    """標準化特徵"""
    mean = np.mean(features, axis=0)
    std = np.std(features, axis=0)
    return (features - mean) / (std + 1e-8)


def augment_spatial_features(features: np.ndarray) -> np.ndarray:
    """增強空間特徵"""
    # 實現特徵增強邏輯，例如旋轉、翻轉等
    return features