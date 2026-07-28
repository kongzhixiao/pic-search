"""FAISS 索引构建 + 以文搜图引擎

流程：
1. 扫描图片目录 → 批量编码 → 构建 FAISS 向量索引
2. 用户输入中文描述 → 文本编码 → FAISS 搜索 → 返回相似图片
"""

import os
import pickle
import numpy as np
import faiss
from pathlib import Path
from typing import List, Tuple

from app.config import IMAGE_DIR, INDEX_DIR, TOP_K
from app.encoder import encode_text, batch_encode_images

# 索引文件名
INDEX_FILE = "image_index.faiss"
META_FILE = "image_meta.pkl"


def _scan_images() -> List[str]:
    """扫描图片目录，返回所有图片路径"""
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif"}
    paths = []
    for root, _, files in os.walk(IMAGE_DIR):
        for f in files:
            if Path(f).suffix.lower() in exts:
                paths.append(os.path.join(root, f))
    return sorted(paths)


def build_index(progress_callback=None) -> Tuple[int, float]:
    """
    构建/重建 FAISS 索引。
    返回 (图片数量, 耗时秒数)
    progress_callback 可选：接受 (current, total) 用于进度展示
    """
    import time
    start = time.time()

    paths = _scan_images()
    if not paths:
        raise ValueError(f"图片目录为空：{IMAGE_DIR}")

    # 批量编码
    vectors, valid_paths = batch_encode_images(paths)
    if len(vectors) == 0:
        raise RuntimeError("没有成功编码任何图片")

    dim = vectors.shape[1]

    # 构建 FAISS 索引（内积搜索，等价于余弦相似度）
    index = faiss.IndexFlatIP(dim)  # Inner Product
    index.add(vectors.astype(np.float32))

    # 保存索引 + 元数据
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_DIR / INDEX_FILE))
    with open(INDEX_DIR / META_FILE, "wb") as f:
        pickle.dump({
            "paths": valid_paths,
            "dim": dim,
            "count": len(valid_paths),
            "model": "Chinese-CLIP ViT-B-16",
        }, f)

    elapsed = time.time() - start
    print(f"索引构建完成：{len(valid_paths)} 张图片，{elapsed:.1f}s")
    return len(valid_paths), elapsed


def _load_index():
    """加载 FAISS 索引和元数据"""
    index_path = INDEX_DIR / INDEX_FILE
    meta_path = INDEX_DIR / META_FILE

    if not index_path.exists() or not meta_path.exists():
        return None, None

    index = faiss.read_index(str(index_path))
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)

    return index, meta


def search(query: str, top_k: int = None) -> List[dict]:
    """
    以文搜图。
    返回 [{"path": str, "score": float}, ...] 按相似度降序
    """
    if top_k is None:
        top_k = TOP_K

    # 编码查询
    query_vec = encode_text(query)
    if query_vec is None:
        return []

    # 加载索引
    index, meta = _load_index()
    if index is None:
        return []

    # FAISS 搜索
    query_vec = query_vec.reshape(1, -1).astype(np.float32)
    scores, indices = index.search(query_vec, min(top_k, meta["count"]))

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0 or idx >= len(meta["paths"]):
            continue
        results.append({
            "path": meta["paths"][idx],
            "score": float(score),
            "percent": round(float(score) * 100, 1),
        })

    return results


def get_index_info() -> dict:
    """获取索引状态"""
    _, meta = _load_index()
    if meta is None:
        return {"built": False, "count": 0}
    return {
        "built": True,
        "count": meta["count"],
        "dim": meta["dim"],
        "model": meta.get("model", "unknown"),
    }
