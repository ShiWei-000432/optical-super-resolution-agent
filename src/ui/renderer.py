"""
Streamlit UI 渲染器 — 实时状态展示、图像渲染、FRC 曲线绘制。
"""

import base64
import io
import time
from typing import Optional

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt


# ── 状态显示映射 ──────────────────────────────────────────

PHASE_CONFIG = {
    "starting":   ("🚀", "系统启动中...", "grey"),
    "thinking":   ("🧠", "Agent A 正在进行实验方案推演...", "blue"),
    "coding":     ("💻", "Agent B 正在生成重建代码...", "orange"),
    "assessing":  ("📊", "Agent C 正在评估重建质量...", "purple"),
    "iterating":  ("🔄", "闭环优化迭代中...", "red"),
    "done":        ("✅", "全链路分析完成", "green"),
}


def render_phase_badge(phase: str) -> str:
    """根据工作流阶段返回状态徽章 HTML。"""
    emoji, label, color = PHASE_CONFIG.get(phase, ("❓", "未知", "grey"))
    return f"""
    <div style="
        display: inline-flex; align-items: center; gap: 8px;
        padding: 8px 16px; border-radius: 20px;
        background: {color}20; border: 1px solid {color}40;
        font-size: 14px; font-weight: 500;
    ">
        <span style="font-size: 18px;">{emoji}</span>
        <span style="color: {color};">{label}</span>
    </div>
    """


def render_agent_card(
    agent_name: str,
    icon: str,
    content: str,
    expanded: bool = False,
    color: str = "#1f77b4",
):
    """渲染单个 Agent 的信息卡片。"""
    with st.expander(f"{icon} {agent_name}", expanded=expanded):
        st.markdown(
            f'<div style="border-left: 3px solid {color}; padding-left: 12px;">'
            f"{content}"
            f"</div>",
            unsafe_allow_html=True,
        )


def render_image_from_base64(b64_string: str, caption: str = "SMLM 超分辨重建图像"):
    """将 base64 编码的图像渲染为 Streamlit image。"""
    if not b64_string:
        st.warning("暂无图像数据")
        return
    try:
        image_bytes = base64.b64decode(b64_string)
        st.image(image_bytes, caption=caption, use_container_width=True)
    except Exception as e:
        st.error(f"图像渲染失败: {e}")


def render_frc_chart(freq: list, frc: list, threshold: float = 0.75, frc_cutoff: float = 1.0/7.0):
    """绘制 FRC 曲线图。"""
    if not freq or not frc:
        st.warning("暂无 FRC 数据")
        return

    fig, ax = plt.subplots(figsize=(7, 4))

    # FRC 曲线
    ax.plot(freq, frc, "b-", linewidth=2, label="FRC 曲线")
    ax.axhline(y=frc_cutoff, color="red", linestyle="--", linewidth=1.5,
               label=f"1/7 阈值 ({frc_cutoff:.3f})")

    # 找到交点
    frc_arr = np.array(frc)
    below = np.where(frc_arr < frc_cutoff)[0]
    if len(below) > 0:
        resolution_idx = below[0]
        if resolution_idx < len(freq):
            ax.axvline(x=freq[resolution_idx], color="green", linestyle="--",
                       linewidth=1.5, alpha=0.7)
            ax.annotate(
                f"分辨率: {freq[resolution_idx]:.3f}",
                xy=(freq[resolution_idx], frc_cutoff),
                xytext=(freq[resolution_idx] + 0.08, frc_cutoff + 0.15),
                arrowprops=dict(arrowstyle="->", color="green"),
                fontsize=10, color="green",
            )

    ax.set_xlabel("空间频率 (归一化)", fontsize=11)
    ax.set_ylabel("FRC 相关系数", fontsize=11)
    ax.set_title("傅里叶环相关 (FRC) 分析", fontsize=13, fontweight="bold")
    ax.set_ylim(-0.1, 1.1)
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.3)

    st.pyplot(fig)
    plt.close(fig)


def render_iteration_progress(iteration: int, max_iter: int, frc_score: float, threshold: float):
    """渲染迭代进度条。"""
    progress = min(iteration / max_iter, 1.0)
    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        st.progress(progress, text=f"迭代进度: {iteration}/{max_iter}")
    with col2:
        st.metric("当前 FRC", f"{frc_score:.4f}")
    with col3:
        delta = frc_score - threshold
        st.metric("FRC 阈值", f"{threshold}", delta=f"{delta:+.4f}" if delta != 0 else None)


def render_summary_report(summary: str):
    """渲染最终汇总报告。"""
    if not summary:
        return
    with st.container(border=True):
        st.markdown(summary)


def render_experiment_plan(plan: str):
    """渲染实验方案。"""
    if not plan:
        return
    with st.expander("🧪 查看实验方案详情", expanded=False):
        st.markdown(plan)


def render_reconstruction_code(code: str):
    """渲染重建代码。"""
    if not code:
        return
    with st.expander("💻 查看重建代码", expanded=False):
        st.code(code, language="python")


def render_artifact_report(report: str):
    """渲染伪影分析报告。"""
    if not report:
        return
    with st.expander("🔍 查看伪影分析报告", expanded=False):
        st.markdown(report)
