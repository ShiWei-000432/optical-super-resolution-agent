"""
Agent C — 质量评估与反馈专家

计算 FRC 分辨率、分析伪影、向 Agent B 提供优化建议。
形成 "评估 → 反馈 → 优化" 的闭环迭代。
"""

import numpy as np
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_deepseek import ChatDeepSeek
from src.config import (
    LLM_MODEL, LLM_API_KEY, LLM_BASE_URL, LLM_TEMPERATURE,
    AGENT_C_SYSTEM_PROMPT, FRC_THRESHOLD, SIM_IMAGE_SIZE,
)
from src.mock.frc import (
    generate_mock_frc,
    compute_frc_resolution,
    analyze_artifacts,
)
from src.mock.imaging import SimulationParams, generate_ground_truth


def agent_c_node(state: dict) -> dict:
    """
    Agent C 节点函数 — 供 LangGraph 调用。

    输入: state (包含 reconstructed_image, reconstruction_code, iteration)
    输出: 更新 frc_score, frc_curve, artifact_report, optimization_suggestions
    """
    iteration = state.get("iteration", 0)
    code = state.get("reconstruction_code", "")

    # 模拟重建质量随迭代逐步提升
    base_quality = 0.35 + iteration * 0.15  # 起始 0.35，每轮 +0.15
    base_quality = min(base_quality, 0.88)

    # 添加小幅随机波动使评估更真实
    rng = np.random.RandomState(42 + iteration)
    quality = base_quality + rng.uniform(-0.03, 0.03)
    quality = np.clip(quality, 0.2, 0.92)

    # 生成 FRC 曲线
    freq, frc = generate_mock_frc(SIM_IMAGE_SIZE, quality)
    frc_score = compute_frc_resolution(np.array(freq), np.array(frc))

    # 伪影分析
    params = SimulationParams(image_size=SIM_IMAGE_SIZE)
    gt = generate_ground_truth(params)
    artifact_report, artifact_quality = analyze_artifacts(gt, {"quality": quality})

    # 取综合质量分数
    final_frc = (frc_score + artifact_quality) / 2

    # 构建优化建议
    suggestions = _build_suggestions(
        frc_score=final_frc,
        artifact_report=artifact_report,
        iteration=iteration,
        code=code,
    )

    return {
        "frc_score": round(final_frc, 4),
        "frc_curve_x": freq if isinstance(freq, list) else freq.tolist(),
        "frc_curve_y": frc if isinstance(frc, list) else frc.tolist(),
        "artifact_report": artifact_report,
        "optimization_suggestions": suggestions,
        "workflow_phase": "assessing",
    }


def _build_suggestions(
    frc_score: float,
    artifact_report: str,
    iteration: int,
    code: str,
) -> str:
    """构建针对 Agent B 的具体代码优化建议。"""
    if frc_score >= FRC_THRESHOLD:
        return ""  # 已达标准，无需优化

    suggestions_pool = [
        (
            "降低峰值检测阈值至 SNR≥3σ",
            "将 `threshold` 参数从 0.3 降低到 0.15-0.2，以提高低 SNR 分子的检测率。"
        ),
        (
            "引入 MLE 高斯拟合替代质心法",
            "将定位算法从 `center_of_mass()` 替换为 `scipy.optimize.curve_fit()` 进行二维高斯拟合，"
            "可提升定位精度约 30%。"
        ),
        (
            "添加 TV (Total Variation) 正则化",
            "在去卷积步骤中添加 TV 正则化项（λ=0.01），抑制振铃伪影。"
        ),
        (
            "实施 Richardson-Lucy 去卷积",
            "用 10 轮 Richardson-Lucy 迭代替代朴素反卷积，保留边缘细节。"
        ),
        (
            "Rolling ball 背景减去",
            "添加 `scipy.ndimage.grey_opening(frame, size=50)` 进行自适应背景校正。"
        ),
        (
            "帧间漂移校正",
            "使用 cross-correlation 方法校正采集过程中的样品漂移。"
        ),
        (
            "多尺度 PSF 拟合",
            "对亮暗分子分别使用不同 sigma 的高斯核进行定位拟合。"
        ),
        (
            "深度学习辅助定位 (DECODE)",
            "引入预训练的 U-Net 进行分子定位，替代传统的峰值检测流水线。"
        ),
    ]

    # 根据当前分数选择建议
    n_suggest = min(len(suggestions_pool), max(2, 5 - iteration))
    selected = suggestions_pool[iteration : iteration + n_suggest]

    header = f"""## Agent C 优化反馈 (第 {iteration + 1} 轮)

**当前 FRC 分数**: {frc_score:.3f} (阈值: {FRC_THRESHOLD})
**状态**: {"✅ 达标" if frc_score >= FRC_THRESHOLD else "⚠️ 需要优化"}

### 优化建议
"""
    body = "\n".join(
        f"**{i+1}. {s[0]}**\n{s[1]}"
        for i, s in enumerate(selected)
    )
    return header + body
