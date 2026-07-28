"""配置"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).parent.parent

# 模型
CLIP_MODEL = os.getenv("CLIP_MODEL", "ViT-B-16")
DEVICE = os.getenv("DEVICE", "cpu")

# 路径
IMAGE_DIR = Path(os.getenv("IMAGE_DIR", str(PROJECT_ROOT / "data" / "images")))
INDEX_DIR = Path(os.getenv("INDEX_DIR", str(PROJECT_ROOT / "data" / "index")))

# 搜索
TOP_K = int(os.getenv("TOP_K", "10"))

# 确保目录存在
IMAGE_DIR.mkdir(parents=True, exist_ok=True)
INDEX_DIR.mkdir(parents=True, exist_ok=True)
