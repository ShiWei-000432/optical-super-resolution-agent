"""
光学超分辨成像全链路科研辅助 Agent — Streamlit 主入口

启动方式:
    streamlit run app.py
"""

import sys
import os
import time

# 确保 src 目录在 Python 路径中
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
from src.state import AgentWorkflowState
from src.workflow.graph import build_workflow
from src.ui.components import setup_page, render_header, render_sidebar, render_input_section
from src.ui.renderer import (
    render_phase_badge,
    render_agent_card,
    render_image_from_base64,
    render_frc_chart,
    render_iteration_progress,
    render_summary_report,
    render_experiment_plan,
    render_reconstruction_code,
    render_artifact_report,
)

# ── 页面初始化 ────────────────────────────────────────────

setup_page()
render_header()

# ── 侧边栏配置 ────────────────────────────────────────────

sidebar_config = render_sidebar()

# 将 API Key 写入环境变量
if sidebar_config["api_key"]:
    os.environ["DEEPSEEK_API_KEY"] = sidebar_config["api_key"]

# 运行时参数
MAX_ITER = sidebar_config["max_iter"]
FRC_THRESHOLD = sidebar_config["frc_threshold"]

# ── 用户输入区域 ──────────────────────────────────────────

user_goal = render_input_section(sidebar_config["preset"])

# ── 初始状态初始化 ────────────────────────────────────────

if "workflow_history" not in st.session_state:
    st.session_state.workflow_history = []
if "final_state" not in st.session_state:
    st.session_state.final_state = None
if "is_running" not in st.session_state:
    st.session_state.is_running = False

# ── 工作流执行 ────────────────────────────────────────────

if user_goal and not st.session_state.is_running:
    st.session_state.is_running = True
    st.session_state.workflow_history = []
    st.session_state.final_state = None

    # 创建显示区域
    st.divider()
    st.markdown("## 🔄 工作流实时状态")

    status_container = st.container()
    progress_placeholder = st.empty()
    detail_col1, detail_col2 = st.columns([1, 1])

    phase_display = st.empty()
    iteration_display = st.empty()

    with status_container:
        st.info("🚀 启动 Multi-Agent 工作流...")

    # 构建初始状态
    initial_state: AgentWorkflowState = {
        "messages": [],
        "user_goal": user_goal,
        "experiment_plan": "",
        "reconstruction_code": "",
        "reconstructed_image": "",
        "frc_score": 0.0,
        "frc_curve_x": [],
        "frc_curve_y": [],
        "artifact_report": "",
        "optimization_suggestions": "",
        "iteration": 0,
        "workflow_phase": "starting",
        "final_summary": "",
    }

    # 构建工作流图
    graph = build_workflow()

    # 使用 stream 逐节点获取状态更新
    history = []
    try:
        for step_output in graph.stream(initial_state):
            history.append(step_output)
            st.session_state.workflow_history.append(step_output)

            # 提取当前阶段信息
            for node_name, node_state in step_output.items():
                phase = node_state.get("workflow_phase", "starting")
                iteration = node_state.get("iteration", 0)
                frc = node_state.get("frc_score", 0.0)

                # 更新阶段徽章
                with phase_display:
                    st.markdown(
                        render_phase_badge(phase),
                        unsafe_allow_html=True,
                    )

                # 更新迭代进度
                if phase in ("assessing", "iterating", "coding"):
                    with iteration_display:
                        render_iteration_progress(iteration, MAX_ITER, frc, FRC_THRESHOLD)

                # 逐步展示 Agent 输出
                if node_name == "agent_a":
                    with detail_col1:
                        render_agent_card(
                            "Agent A — 实验方案",
                            "🧠",
                            node_state.get("experiment_plan", "")[:600] + "...",
                            expanded=True,
                            color="#1f77b4",
                        )
                elif node_name == "agent_b":
                    with detail_col2:
                        render_agent_card(
                            "Agent B — 重建代码",
                            "💻",
                            f"已生成 {len(node_state.get('reconstruction_code', ''))} 字符重建代码\n\n"
                            f"超分辨图像已重建完成",
                            expanded=False,
                            color="#ff7f0e",
                        )
                elif node_name == "agent_c":
                    with detail_col1:
                        frc_val = node_state.get("frc_score", 0)
                        render_agent_card(
                            f"Agent C — 质量评估 (FRC={frc_val:.3f})",
                            "📊",
                            node_state.get("artifact_report", "")[:400] + "...",
                            expanded=False,
                            color="#9467bd",
                        )
                elif node_name == "finalize":
                    with status_container:
                        st.success(f"✅ 全链路分析完成！最终 FRC = {frc:.4f}")

    except Exception as e:
        st.error(f"工作流执行异常: {e}")
        import traceback
        with st.expander("🔧 错误详情"):
            st.code(traceback.format_exc())

    # 获取最终状态
    if history:
        last_step = history[-1]
        final_node_name = list(last_step.keys())[-1]
        st.session_state.final_state = last_step[final_node_name]

    st.session_state.is_running = False
    st.rerun()

# ── 结果展示 ──────────────────────────────────────────────

if st.session_state.final_state and not st.session_state.is_running:
    final = st.session_state.final_state
    workflow_phase = final.get("workflow_phase", "")

    if workflow_phase == "done":
        st.divider()
        st.markdown("## 📊 分析结果")

        # 最终 FRC 和迭代指标
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("最终 FRC 分数", f"{final.get('frc_score', 0):.4f}")
        with col2:
            st.metric("总迭代次数", final.get("iteration", 0))
        with col3:
            frc_val = final.get("frc_score", 0)
            passed = "✅ 达标" if frc_val >= FRC_THRESHOLD else "⚠️ 未达标"
            st.metric("达标状态", passed)
        with col4:
            st.metric("重建代码", f"{len(final.get('reconstruction_code', ''))} 字符")

        st.divider()

        # 主内容区：左侧图像 + FRC，右侧详情
        main_col1, main_col2 = st.columns([1, 1])

        with main_col1:
            st.markdown("### 🔬 超分辨重建图像")
            image_b64 = final.get("reconstructed_image", "")
            if image_b64:
                render_image_from_base64(image_b64)

            st.markdown("### 📈 FRC 分辨率曲线")
            frc_x = final.get("frc_curve_x", [])
            frc_y = final.get("frc_curve_y", [])
            if frc_x and frc_y:
                render_frc_chart(frc_x, frc_y, FRC_THRESHOLD)

        with main_col2:
            st.markdown("### 📋 详细报告")
            render_experiment_plan(final.get("experiment_plan", ""))
            render_reconstruction_code(final.get("reconstruction_code", ""))
            render_artifact_report(final.get("artifact_report", ""))

            # 优化建议
            suggestions = final.get("optimization_suggestions", "")
            if suggestions:
                with st.expander("💡 优化建议详情", expanded=True):
                    st.markdown(suggestions)

        # 底部汇总报告
        st.divider()
        render_summary_report(final.get("final_summary", ""))

        # 工作流历史时间线
        st.divider()
        st.markdown("### ⏱️ 工作流执行时间线")
        timeline_data = []
        for step_idx, step in enumerate(st.session_state.workflow_history):
            for node_name, node_state in step.items():
                phase = node_state.get("workflow_phase", "")
                emoji_map = {
                    "thinking": "🧠", "coding": "💻", "assessing": "📊",
                    "iterating": "🔄", "done": "✅", "starting": "🚀",
                }
                emoji = emoji_map.get(phase, "⚙️")
                frc_str = ""
                if "frc_score" in node_state and node_state["frc_score"] > 0:
                    frc_str = f" — FRC: {node_state['frc_score']:.3f}"
                timeline_data.append(
                    f"{emoji} **{node_name}** → `{phase}`{frc_str}"
                )

        for item in timeline_data:
            st.markdown(f"- {item}")

else:
    # 初次访问时显示欢迎信息
    st.divider()
    st.markdown("""
    ## 👋 欢迎使用光学超分辨成像 Multi-Agent 系统

    本系统通过三个专业 AI Agent 的闭环协作，辅助您完成超分辨成像实验的全链路设计：

    1. **🧠 Agent A (实验设计大脑)** — 结合文献检索推演最优探针、缓冲液与采集参数
    2. **💻 Agent B (算法工程专家)** — 自动生成 SMLM 图像重建代码
    3. **📊 Agent C (质量评估反馈)** — 计算 FRC 分辨率并持续反馈优化

    ### 🚀 快速开始
    1. 在左侧边栏选择预设研究目标，或自定义输入
    2. 点击 **"启动分析"** 按钮
    3. 观察 Agent 之间的实时协作过程
    4. 查看最终的超分辨重建图像和 FRC 分析结果

    > 💡 **提示**: 无需配置 API Key 即可运行 — 系统内置仿真数据驱动的 Demo 模式。
    """)
