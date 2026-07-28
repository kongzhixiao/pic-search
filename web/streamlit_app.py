"""PicSearch 前端 —— 以文搜图"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import os
from PIL import Image

from app.config import IMAGE_DIR
from app.searcher import search, build_index, get_index_info

st.set_page_config(
    page_title="PicSearch - 以文搜图",
    page_icon="🔍",
    layout="wide",
)

st.markdown("""
<style>
    .result-card {
        background: #f8f9fa; border-radius: 10px; padding: 0.5rem;
        text-align: center; margin-bottom: 0.5rem;
    }
    .result-card img {
        border-radius: 6px; max-height: 200px;
        width: 100%; object-fit: cover;
    }
    .score-badge {
        position: absolute; top: 8px; right: 8px;
        background: #1a73e8; color: white;
        padding: 2px 8px; border-radius: 12px;
        font-size: 0.8rem;
    }
    .no-index {
        text-align: center; padding: 3rem;
    }
</style>
""", unsafe_allow_html=True)


# ===== Sidebar =====
with st.sidebar:
    st.markdown("## 🔍 PicSearch")
    st.caption("用中文描述找图片")
    st.markdown("---")

    info = get_index_info()
    if info["built"]:
        st.success(f"📊 已索引 {info['count']} 张图片")
    else:
        st.warning("⚠️ 尚未建立索引")

    st.markdown("---")
    st.markdown("### 📁 图片管理")

    # 上传图片
    uploaded = st.file_uploader(
        "上传图片到库",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        accept_multiple_files=True,
    )
    if uploaded:
        saved = 0
        for f in uploaded:
            save_path = IMAGE_DIR / f.name
            # 避免覆盖，重名加序号
            if save_path.exists():
                stem, ext = os.path.splitext(f.name)
                for i in range(1, 100):
                    new_name = f"{stem}_{i}{ext}"
                    save_path = IMAGE_DIR / new_name
                    if not save_path.exists():
                        break
            with open(save_path, "wb") as fout:
                fout.write(f.getvalue())
            saved += 1
        if saved:
            st.success(f"✅ 已保存 {saved} 张图片")

    # 查看图片库
    with st.expander("📷 查看图片库"):
        imgs = list(IMAGE_DIR.glob("*"))
        img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif"}
        imgs = [i for i in imgs if i.suffix.lower() in img_exts]
        if imgs:
            st.caption(f"共 {len(imgs)} 张")
            for img_path in imgs[:20]:
                st.caption(img_path.name)
            if len(imgs) > 20:
                st.caption(f"...还有 {len(imgs) - 20} 张")
        else:
            st.caption("图片库为空")

    # 重建索引
    st.markdown("---")
    if st.button("🔄 重建索引", use_container_width=True):
        with st.spinner("正在编码图片..."):
            try:
                count, elapsed = build_index()
                st.success(f"✅ 索引 {count} 张图片，耗时 {elapsed:.1f}s")
                st.rerun()
            except Exception as e:
                st.error(f"构建失败：{e}")


# ===== Main =====
st.title("🔍 PicSearch 以文搜图")
st.caption("用中文描述你想找的图片，AI 从图片库中匹配最相似的结果")

# 搜索框
col1, col2 = st.columns([4, 1])
with col1:
    query = st.text_input(
        "输入中文描述",
        placeholder="例如：一只橘猫趴在窗台上晒太阳 / 夕阳下的海滩 / 城市夜景",
        label_visibility="collapsed",
    )
with col2:
    search_btn = st.button("🔍 搜索", use_container_width=True, type="primary")

# 搜索结果
if search_btn and query.strip():
    info = get_index_info()
    if not info["built"]:
        st.warning("请先在侧边栏「重建索引」")
    else:
        with st.spinner(f"正在搜索：{query}"):
            results = search(query.strip())

        if not results:
            st.info("未找到匹配的图片，试试换个描述方式？")
        else:
            st.success(f"找到 {len(results)} 个结果")

            cols = st.columns(min(len(results), 5))
            for i, r in enumerate(results):
                col_idx = i % 5
                with cols[col_idx]:
                    try:
                        img = Image.open(r["path"])
                        st.image(img, use_container_width=True)
                        st.caption(f"匹配度 {r['percent']}%")
                    except Exception:
                        st.caption(f"无法加载：{Path(r['path']).name}")

# 首次使用提示
if not get_index_info()["built"]:
    st.markdown("---")
    st.info("""
    ### 👋 首次使用？
    
    1. **上传图片**：在左侧上传你的图片文件
    2. **重建索引**：点击「🔄 重建索引」按钮
    3. **开始搜索**：输���中文描述，点击搜索
    
    索引只需构建一次，之后直接搜索即可。
    """)
