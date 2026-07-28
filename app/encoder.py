"""Chinese-CLIP 编码器 —— 将图片和文本转为向量

核心流程：
1. 加载 Chinese-CLIP 预训练模型（默认 ViT-B-16）
2. 图片 → 图片编码器 → 512 维向量
3. 文本 → 文本编码器 → 512 维向量
4. 向量归一化后用于相似度计算
"""

import numpy as np
import torch
from PIL import Image
from typing import List, Optional
import cn_clip.clip as clip
from cn_clip.clip import load_from_name

from app.config import CLIP_MODEL, DEVICE

# 全局缓存的模型实例，避免重复加载
_model = None
_preprocess = None


def _get_model():
    """懒加载 Chinese-CLIP 模型（单例）"""
    global _model, _preprocess
    if _model is None:
        print(f"加载模型 {CLIP_MODEL}...（首次较慢，约 1-2 分钟）")
        _model, _preprocess = load_from_name(
            CLIP_MODEL,
            device=DEVICE,
            download_root="./data/models",
        )
        _model.eval()
        print("模型加载完成")
    return _model, _preprocess


def encode_image(image_path: str) -> Optional[np.ndarray]:
    """
    将图片编码为特征向量。
    返回 512 维 numpy 数组（L2 归一化后）。
    """
    try:
        model, preprocess = _get_model()
        img = Image.open(image_path).convert("RGB")
        img_tensor = preprocess(img).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            features = model.encode_image(img_tensor)

        # L2 归一化（方便后续用内积代替余弦相似度）
        features = features / features.norm(dim=-1, keepdim=True)
        return features.cpu().numpy().flatten()

    except Exception as e:
        print(f"编码失败 {image_path}: {e}")
        return None


def encode_text(text: str) -> Optional[np.ndarray]:
    """
    将中文文本编码为特征向量。
    返回 512 维 numpy 数组（L2 归一化后）。
    """
    try:
        model, _ = _get_model()
        tokens = clip.tokenize([text]).to(DEVICE)

        with torch.no_grad():
            features = model.encode_text(tokens)

        features = features / features.norm(dim=-1, keepdim=True)
        return features.cpu().numpy().flatten()

    except Exception as e:
        print(f"编码失败 '{text}': {e}")
        return None


def batch_encode_images(paths: List[str], batch_size: int = 16) -> tuple:
    """
    批量编码图片。返回 (vectors, valid_paths)。
    vectors: (N, 512) numpy 数组
    valid_paths: 成功编码的图片路径列表
    """
    model, preprocess = _get_model()
    vectors = []
    valid_paths = []

    for i in range(0, len(paths), batch_size):
        batch = paths[i:i + batch_size]
        imgs = []

        for p in batch:
            try:
                img = Image.open(p).convert("RGB")
                imgs.append(preprocess(img).unsqueeze(0))
                valid_paths.append(p)
            except Exception as e:
                print(f"跳过 {p}: {e}")
                continue

        if not imgs:
            continue

        img_tensor = torch.cat(imgs).to(DEVICE)
        with torch.no_grad():
            features = model.encode_image(img_tensor)
            features = features / features.norm(dim=-1, keepdim=True)
        vectors.append(features.cpu().numpy())

    if vectors:
        return np.concatenate(vectors, axis=0), valid_paths
    return np.array([]), []
