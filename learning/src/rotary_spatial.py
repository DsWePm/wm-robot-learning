"""为视觉格子的自注意力 Q/K 实现横纵轴 2D RoPE，保留非视觉令牌与文本交叉注意力。"""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def rotate_spatial_2d(values: Tensor, positions: Tensor, theta: float) -> Tensor:
    """旋转[B,头,令牌,头宽]的横纵通道；[令牌,2]中(-1,-1)表示不旋转的非视觉令牌。"""
    if values.ndim != 4 or values.size(-1) % 4:
        raise ValueError("2D RoPE 要求四维注意力张量，且每头宽度能被4整除。")
    if positions.shape != (values.size(-2), 2) or positions.device != values.device:
        raise ValueError("每个注意力令牌必须有同设备的二维空间坐标。")
    if theta is None or not math.isfinite(theta) or theta <= 0:
        raise ValueError("2D RoPE 频率底数必须先明确配置为正有限数。")
    half = values.size(-1) // 2
    frequency = theta ** (-torch.arange(0, half, 2, device=values.device, dtype=torch.float32) / half)
    spatial = (positions >= 0).all(dim=-1)
    coordinates = positions.clamp_min(0).float()
    rotated_axes = []
    for axis, part in enumerate(values.split(half, dim=-1)):
        angle = coordinates[:, axis, None] * frequency[None]
        cosine, sine = angle.cos()[None, None], angle.sin()[None, None]
        pairs = part.float().reshape(*part.shape[:-1], half // 2, 2)
        first, second = pairs.unbind(dim=-1)
        rotated = torch.stack((first * cosine - second * sine, first * sine + second * cosine), dim=-1)
        rotated_axes.append(rotated.flatten(-2))
    result = torch.cat(rotated_axes, dim=-1).to(values.dtype)
    return torch.where(spatial[None, None, :, None], result, values)


class SpatialRoPEDecoderLayer(nn.TransformerDecoderLayer):
    """复用 PyTorch 解码层的权重布局，只在视觉自注意力的 Q/K 上应用二维旋转。"""

    def __init__(self, *, rope_theta: float, **settings):
        """构造与原层同名的注意力、归一化和前馈参数，要求 batch_first 与前置归一化。"""
        super().__init__(**settings)
        if not self.norm_first or not self.self_attn.batch_first:
            raise ValueError("当前空间旋转层只支持项目既有的 batch_first、norm_first 布局。")
        if self.self_attn.head_dim % 4:
            raise ValueError("每个注意力头的宽度必须能被4整除。")
        if rope_theta is None or not math.isfinite(rope_theta) or rope_theta <= 0:
            raise ValueError("先确认并配置 RoPE 的频率底数，再构造新模型。")
        self.rope_theta = float(rope_theta)

    def spatial_attention(self, sequence, positions, attention_mask, padding_mask):
        """投影 Q/K/V、旋转视觉 Q/K，再以原掩码执行缩放点积注意力；V 不旋转。"""
        batch, length, width = sequence.shape
        attention = self.self_attn
        projected = F.linear(sequence, attention.in_proj_weight, attention.in_proj_bias)
        query, key, value = [part.reshape(batch, length, attention.num_heads, attention.head_dim).transpose(1, 2)
                             for part in projected.chunk(3, dim=-1)]
        query = rotate_spatial_2d(query, positions, self.rope_theta)
        key = rotate_spatial_2d(key, positions, self.rope_theta)
        mask = None
        if attention_mask is not None:
            if attention_mask.ndim == 2:
                if attention_mask.shape != (length, length):
                    raise ValueError("二维注意力掩码必须对应完整令牌序列。")
                mask = attention_mask[None, None]
            elif attention_mask.shape == (batch * attention.num_heads, length, length):
                mask = attention_mask.reshape(batch, attention.num_heads, length, length)
            else:
                raise ValueError("注意力掩码必须是[L,L]或[B×头,L,L]。")
            if mask.dtype == torch.bool:
                mask = torch.zeros(mask.shape, dtype=query.dtype, device=query.device).masked_fill(mask, -torch.inf)
            else:
                mask = mask.to(device=query.device, dtype=query.dtype)
        if padding_mask is not None:
            if padding_mask.shape != (batch, length) or padding_mask.dtype != torch.bool:
                raise ValueError("补齐掩码必须为[B,L]布尔值，True表示禁止读取。")
            padding = torch.zeros((batch, 1, 1, length), dtype=query.dtype, device=query.device)
            padding = padding.masked_fill(padding_mask[:, None, None], -torch.inf)
            mask = padding if mask is None else mask + padding
        attended = F.scaled_dot_product_attention(
            query, key, value, attn_mask=mask,
            dropout_p=attention.dropout if self.training else 0.0,
        )
        attended = attended.transpose(1, 2).reshape(batch, length, width)
        return self.dropout1(F.linear(attended, attention.out_proj.weight, attention.out_proj.bias))

    def forward(self, tgt, memory, *, spatial_positions, tgt_mask=None,
                tgt_key_padding_mask=None, memory_key_padding_mask=None):
        """依次执行空间自注意力、原有文本交叉注意力与前馈层，保留原残差和丢弃率。"""
        result = tgt + self.spatial_attention(self.norm1(tgt), spatial_positions, tgt_mask, tgt_key_padding_mask)
        result = result + self._mha_block(self.norm2(result), memory, None, memory_key_padding_mask, False)
        return result + self._ff_block(self.norm3(result))
