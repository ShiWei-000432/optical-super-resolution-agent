"""
Streamlit UI 组件 — 侧边栏配置、工作流控制、布局管理。
"""

import streamlit as st
from src.config import MAX_ITERATIONS, FRC_THRESHOLD, SIM_IMAGE_SIZE


def setup_page():
    """配置 Streamlit 页面。"""
    st.set_page_config(
        page_title="光学超分辨成像 Multi-Agent 系统",
        page_icon="🔬",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # 自定义 CSS
    st.markdown("""
    <style>
    .main-header {
        background: linear-gradient(135deg, #0a1628 0%, #1a2a4a 100%);
        padding: 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        text-align: center;
    }
    .main-header h1 {
        color: #4fc3f7;
        font-size: 2rem;
        margin-bottom: 0.5rem;
    }
    .main-header p {
        color: #90a4ae;
        font-size: 1rem;
    }
    .agent-flow {
        display: flex;
        justify-content: center;
        align-items: center;
        gap: 12px;
        padding: 1rem 0;
        flex-wrap: wrap;
    }
    .agent-box {
        background: linear-gradient(135deg, #1e3a5f 0%, #2a5298 100%);
        color: white;
        padding: 12px 20px;
        border-radius: 10px;
        font-weight: 600;
        font-size: 14px;
        text-align: center;
        min-width: 120px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.3);
    }
    .agent-arrow {
        color: #4fc3f7;
        font-size: 20px;
        font-weight: bold;
    }
    .status-container {
        padding: 1rem;
        border-radius: 8px;
        background: #f8fafc;
        margin: 0.5rem 0;
    }
    /* 暗色模式适配 */
    @media (prefers-color-scheme: dark) {
        .status-container {
            background: #1e293b;
        }
    }
    </style>
    """, unsafe_allow_html=True)


def render_header():
    """渲染页面标题和 Agent 流程示意。"""
    st.markdown("""
    <div class="main-header">
        <h1>🔬 光学超分辨成像全链路科研辅助 Agent</h1>
        <p>Multi-Agent 闭环协作 · 打破学科壁垒 · 智能优化重建</p>
    </div>
    """, unsafe_allow_html=True)

    # Agent 流程图
    st.markdown("""
    <div class="agent-flow">
        <div class="agent-box">🧠 Agent A<br><small>实验设计大脑</small></div>
        <span class="agent-arrow">→</span>
        <div class="agent-box">💻 Agent B<br><small>算法工程专家</small></div>
        <span class="agent-arrow">→</span>
        <div class="agent-box">📊 Agent C<br><small>质量评估反馈</small></div>
        <span class="agent-arrow" style="font-size:14px;">⟲ 闭环迭代</span>
    </div>
    """, unsafe_allow_html=True)


def render_sidebar() -> dict:
    """渲染侧边栏配置面板，返回用户配置。"""
    with st.sidebar:
        st.markdown("## ⚙️ 系统配置")

        st.divider()
        st.markdown("### 🔑 API 设置")
        api_key = st.text_input(
            "DeepSeek API Key",
            type="password",
            value="",
            placeholder="留空使用模拟模式",
            help="设置 DeepSeek API Key 以启用真实 LLM 推理。留空将使用模拟数据运行 Demo。",
        )

        st.divider()
        st.markdown("### 🎛️ 工作流参数")
        max_iter = st.slider(
            "最大迭代次数",
            min_value=1, max_value=5, value=MAX_ITERATIONS,
            help="Agent B ↔ C 的最大循环轮数",
        )
        frc_threshold = st.slider(
            "FRC 达标阈值",
            min_value=0.5, max_value=0.95, value=FRC_THRESHOLD, step=0.05,
            help="FRC 分数达到此值后停止迭代",
        )

        st.divider()
        st.markdown("### 🎯 预设研究目标")
        preset = st.selectbox(
            "快速加载预设",
            options=[
                "自定义输入...",
                "对固定细胞的微管蛋白进行超分辨成像，需要低毒性探针方案",
                "活细胞线粒体膜蛋白的动态 SMLM 成像",
                "高密度标记的核孔复合物超分辨重建",
                "神经突触后致密区 (PSD) 蛋白质纳米级定位",
            ],
            index=0,
        )

        st.divider()
        st.markdown("### 📖 关于本系统")
        st.markdown("""
        <small>
        本系统演示 Multi-Agent 协作在光学超分辨成像中的应用：
        <br><br>
        • <b>Agent A</b>: 文献推演 + 实验参数优化
        <br>
        • <b>Agent B</b>: 自动代码生成 + 图像重建
        <br>
        • <b>Agent C</b>: FRC 评估 + 伪影分析 + 反馈
        <br><br>
        使用模拟数据驱动演示闭环优化过程。
        </small>
        """, unsafe_allow_html=True)

    return {
        "api_key": api_key,
        "max_iter": max_iter,
        "frc_threshold": frc_threshold,
        "preset": preset,
    }


def render_input_section(preset: str) -> str:
    """渲染用户输入区域，返回研究目标文本。"""
    st.markdown("## 🎯 研究目标")

    default_goal = preset if preset != "自定义输入..." else ""

    col1, col2 = st.columns([4, 1])
    with col1:
        user_goal = st.text_area(
            "请输入您的超分辨成像研究目标",
            value=default_goal,
            placeholder="例如：对固定细胞的微管蛋白进行超分辨成像，需要低毒性探针方案",
            height=80,
            label_visibility="collapsed",
        )
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        submitted = st.button("🚀 启动分析", type="primary", use_container_width=True)

    return user_goal if submitted else None
