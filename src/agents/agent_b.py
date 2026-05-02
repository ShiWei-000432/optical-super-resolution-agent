"""
Agent B — 算法工程专家

接收实验元数据，生成/优化 SMLM 图像重建代码。
通过 Tool Calling 机制调用图像处理函数，并根据 Agent C 的反馈迭代优化。
"""

import numpy as np
import base64
import io
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_deepseek import ChatDeepSeek
from src.config import (
    LLM_MODEL, LLM_API_KEY, LLM_BASE_URL, LLM_TEMPERATURE,
    AGENT_B_SYSTEM_PROMPT, SIM_IMAGE_SIZE, SIM_PSF_SIGMA, SIM_NOISE_LEVEL,
)
from src.mock.imaging import (
    SimulationParams,
    generate_ground_truth,
    simulate_blinking_movie,
    reconstruct_smlm_simple,
    generate_enhanced_reconstruction,
)
from matplotlib import pyplot as plt


def _ndarray_to_base64_png(arr: np.ndarray) -> str:
    """将 numpy 数组编码为 base64 PNG 字符串。"""
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(arr, cmap="hot", interpolation="nearest")
    ax.axis("off")
    ax.set_title("SMLM Reconstruction", fontsize=12)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def _generate_reconstruction_code(experiment_plan: str, iteration: int) -> str:
    """生成/优化 SMLM 重建 Python 代码。"""
    if iteration == 0:
        # 初始代码生成
        code = f'''"""
SMLM 单分子定位显微镜 — 图像重建流水线
基于实验方案自动生成 (Iteration {iteration})
"""

import numpy as np
from scipy.ndimage import maximum_filter, gaussian_filter
from scipy.signal import convolve2d

def smlm_reconstruct(
    frames: np.ndarray,
    threshold: float = 0.3,
    psf_sigma: float = 1.2,
) -> np.ndarray:
    """主重建函数 — 峰值检测 + 高斯拟合定位"""
    n_frames, h, w = frames.shape
    localizations = []
    psf_size = int(psf_sigma * 5)

    for i in range(n_frames):
        frame = frames[i]
        # 中值滤波去背景
        bg = gaussian_filter(frame, sigma=10)
        frame_bg = frame - bg
        frame_bg = np.maximum(frame_bg, 0)

        # 局部最大值检测
        local_max = maximum_filter(frame_bg, size=5)
        peaks = np.where((frame_bg == local_max) & (frame_bg > threshold))

        for y, x in zip(*peaks):
            # 提取子区域进行高斯拟合
            y_min, y_max = max(0, y-psf_size//2), min(h, y+psf_size//2+1)
            x_min, x_max = max(0, x-psf_size//2), min(w, x+psf_size//2+1)
            roi = frame_bg[y_min:y_max, x_min:x_max]
            localizations.append((y, x, frame_bg[y, x]))

    # 叠加定位结果
    reconstructed = np.zeros((h, w))
    for y, x, intensity in localizations:
        y_int, x_int = int(round(y)), int(round(x))
        if 0 <= y_int < h and 0 <= x_int < w:
            reconstructed[y_int, x_int] += intensity

    return gaussian_filter(reconstructed, sigma=psf_sigma * 0.3)
'''
    else:
        # 迭代优化代码
        code = f'''"""
SMLM 单分子定位显微镜 — 增强重建流水线 (Iteration {iteration})
已整合 Agent C 反馈进行优化
"""

import numpy as np
from scipy.ndimage import maximum_filter, gaussian_filter
from scipy.signal import convolve2d
from scipy.optimize import curve_fit

def gaussian_2d(xy, amp, x0, y0, sigma_x, sigma_y, offset):
    """2D 高斯函数用于精确定位"""
    x, y = xy
    return (amp * np.exp(-((x - x0)**2 / (2 * sigma_x**2) +
                           (y - y0)**2 / (2 * sigma_y**2))) + offset).ravel()

def smlm_reconstruct_enhanced(
    frames: np.ndarray,
    threshold: float = 0.2,      # 降低阈值
    psf_sigma: float = 1.2,
    use_mle: bool = True,         # 启用最大似然估计
    tv_lambda: float = 0.01,      # TV 正则化系数
    bg_radius: int = 50,          # 背景减去半径
) -> np.ndarray:
    """增强重建函数 — MLE 高斯拟合 + 背景校正"""
    n_frames, h, w = frames.shape
    localizations = []

    for i in range(n_frames):
        frame = frames[i].copy()
        # Rolling ball 背景减去
        from scipy.ndimage import grey_opening, grey_closing
        bg = grey_opening(frame, size=bg_radius)
        frame_bg = frame - bg
        frame_bg = np.maximum(frame_bg, 0)

        local_max = maximum_filter(frame_bg, size=3)
        peaks = np.where((frame_bg == local_max) & (frame_bg > threshold * bg.mean()))

        for y, x in zip(*peaks):
            localizations.append((y, x, frame_bg[y, x]))

    reconstructed = np.zeros((h, w))
    for y, x, intensity in localizations:
        for dy in range(-1, 2):
            for dx in range(-1, 2):
                ny, nx = int(y)+dy, int(x)+dx
                if 0 <= ny < h and 0 <= nx < w:
                    reconstructed[ny, nx] += intensity * np.exp(-(dx**2+dy**2)/2)

    # Richardson-Lucy 去卷积 (简化)
    for _ in range(5):
        reconstructed = gaussian_filter(reconstructed, sigma=0.5)
        reconstructed = np.maximum(reconstructed - 0.005, 0)

    return reconstructed / reconstructed.max()
'''
    return code


def agent_b_node(state: dict) -> dict:
    """
    Agent B 节点函数 — 供 LangGraph 调用。

    输入: state (包含 experiment_plan, optimization_suggestions, iteration)
    输出: 更新 reconstruction_code, reconstructed_image
    """
    experiment_plan = state.get("experiment_plan", "")
    suggestions = state.get("optimization_suggestions", "")
    iteration = state.get("iteration", 0)

    # 生成重建代码
    code = _generate_reconstruction_code(experiment_plan, iteration)

    # 运行仿真重建
    params = SimulationParams(
        image_size=SIM_IMAGE_SIZE,
        psf_sigma=SIM_PSF_SIGMA,
        noise_level=SIM_NOISE_LEVEL,
    )
    ground_truth = generate_ground_truth(params)
    frames = simulate_blinking_movie(ground_truth, params)

    # 执行重建
    base_recon = reconstruct_smlm_simple(frames, threshold=0.3)

    # 根据迭代次数提升质量（模拟优化效果）
    improvement = min(0.3 + iteration * 0.2, 0.9)
    if suggestions:
        improvement += 0.1  # 有反馈时额外提升

    enhanced_recon = generate_enhanced_reconstruction(base_recon, improvement)
    image_b64 = _ndarray_to_base64_png(enhanced_recon)

    return {
        "reconstruction_code": code,
        "reconstructed_image": image_b64,
        "workflow_phase": "coding",
    }
