"""用本地冻结文本编码器生成指令词向量、有效词掩码及策略所需的汇总向量。"""

from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import torch
import yaml
from torch import Tensor


LEARNING = Path(__file__).resolve().parents[1]
LAB = LEARNING.parent / "wm-robot-lab"


class InstructionFeatures(NamedTuple):
    """冻结文本词向量及有效词掩码，供世界模型与策略共用。"""
    tokens: Tensor
    mask: Tensor

    def policy_vector(self) -> Tensor:
        """对有效词向量取掩码均值，返回每条指令一个策略条件向量。"""
        valid = self.mask.unsqueeze(-1)
        return self.tokens.masked_fill(~valid, 0).sum(dim=1) / valid.sum(dim=1)


@lru_cache(maxsize=1)
def _load_encoder(snapshot: Path):
    """从本地模型快照加载分词器与冻结编码器，复用缓存以避免重复初始化。"""
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    encoder = AutoModel.from_pretrained(snapshot, local_files_only=True).eval()
    encoder.requires_grad_(False)
    return tokenizer, encoder


@torch.no_grad()
def encode_instructions(texts: Sequence[str] | str) -> InstructionFeatures:
    """把任务文字编码为词向量和有效词掩码；只使用项目现有的本地模型权重。"""
    texts = [texts] if isinstance(texts, str) else list(texts)
    if not texts or any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("Provide at least one non-empty task instruction.")

    assets = yaml.safe_load((LEARNING / "configs/assets.yaml").read_text(encoding="utf-8"))
    snapshot = LAB / assets["text_encoder"]["local_snapshot"]
    tokenizer, encoder = _load_encoder(snapshot)
    encoded = tokenizer(texts, padding=True, truncation=False, return_tensors="pt")
    if encoded["input_ids"].shape[1] > encoder.config.max_position_embeddings:
        raise ValueError("A task instruction exceeds the configured text encoder's context length.")

    mask = encoded["attention_mask"].bool()
    tokens = encoder(**encoded).last_hidden_state.float()
    return InstructionFeatures(tokens.masked_fill(~mask.unsqueeze(-1), 0), mask)
