"""
模拟超分辨成像数据生成 — 仿真 PSF、荧光闪烁序列、SMLM 重建。

生成逼真的合成数据用于 Demo 演示。在真实系统中这些数据来自
显微镜 EMCCD/sCMOS 相机原始采集。
"""

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import convolve2d
from dataclasses import dataclass
from typing import Tuple


@dataclass
class SimulationParams:
    """仿真参数"""
    image_size: int = 256
    psf_sigma: float = 1.2
    noise_level: float = 0.05
    molecule_count: int = 500
    blink_frames: int = 100


def generate_psf(size: int = 15, sigma: float = 1.2) -> np.ndarray:
    """生成二维高斯 PSF（点扩散函数）。"""
    x = np.arange(size) - size // 2
    y = np.arange(size) - size // 2
    xx, yy = np.meshgrid(x, y)
    psf = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    return psf / psf.sum()


def generate_ground_truth(params: SimulationParams) -> np.ndarray:
    """
    生成模拟的微管/细胞骨架结构作为 ground truth。

    使用正弦曲线 + 随机线条模拟细胞骨架网络。
    """
    size = params.image_size
    image = np.zeros((size, size), dtype=np.float32)

    # 模拟微管网络：多条曲线
    rng = np.random.RandomState(42)
    for _ in range(8):
        x0, y0 = rng.randint(20, size - 20), rng.randint(20, size - 20)
        angle = rng.uniform(0, 2 * np.pi)
        length = rng.randint(80, 200)
        curvature = rng.uniform(-0.02, 0.02)

        for t in range(length):
            x = int(x0 + t * np.cos(angle) + curvature * t * np.sin(angle))
            y = int(y0 + t * np.sin(angle) - curvature * t * np.cos(angle))
            if 0 <= x < size and 0 <= y < size:
                # 微管直径约 25nm，这里用几个像素表示
                for dx in range(-2, 3):
                    for dy in range(-2, 3):
                        nx, ny = x + dx, y + dy
                        if 0 <= nx < size and 0 <= ny < size:
                            dist = np.sqrt(dx**2 + dy**2)
                            image[nx, ny] += np.exp(-dist**2 / 2)

    # 添加一些散点（模拟囊泡/受体簇）
    for _ in range(20):
        cx, cy = rng.randint(10, size - 10), rng.randint(10, size - 10)
        for dx in range(-3, 4):
            for dy in range(-3, 4):
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < size and 0 <= ny < size:
                    image[nx, ny] += np.exp(-(dx**2 + dy**2) / 4)

    return image / image.max()


def simulate_blinking_movie(
    ground_truth: np.ndarray,
    params: SimulationParams,
    seed: int = 42,
) -> np.ndarray:
    """
    模拟单分子荧光闪烁时间序列。

    返回 shape = (frames, height, width) 的模拟采集栈。
    """
    rng = np.random.RandomState(seed)
    size = params.image_size
    psf = generate_psf(sigma=params.psf_sigma)
    psf_size = psf.shape[0]

    # 从 ground truth 采样分子位置
    active_pixels = np.where(ground_truth > 0.1)
    n_active = len(active_pixels[0])

    frames = np.zeros((params.blink_frames, size, size), dtype=np.float32)

    # 每个分子随机在某一帧闪烁
    for i in range(min(params.molecule_count, n_active)):
        idx = rng.randint(0, n_active)
        mx, my = active_pixels[0][idx], active_pixels[1][idx]
        frame_idx = rng.randint(0, params.blink_frames)

        # 将 PSF 放置在分子位置
        hw = psf_size // 2
        x_start = mx - hw
        y_start = my - hw

        for dx in range(psf_size):
            for dy in range(psf_size):
                fx, fy = x_start + dx, y_start + dy
                if 0 <= fx < size and 0 <= fy < size:
                    frames[frame_idx, fx, fy] += psf[dx, dy] * rng.uniform(0.5, 1.5)

    # 添加背景噪声
    frames += rng.normal(0, params.noise_level, frames.shape)
    frames = np.maximum(frames, 0)

    return frames


def reconstruct_smlm_simple(
    frames: np.ndarray,
    threshold: float = 0.3,
) -> np.ndarray:
    """
    简化的 SMLM 重建：对闪烁栈进行峰值检测并叠加。

    真实 SMLM 重建使用高斯拟合定位（如 ThunderSTORM），这里用
    简单的阈值峰值检测来模拟重建过程。
    """
    n_frames, h, w = frames.shape
    reconstructed = np.zeros((h, w), dtype=np.float32)

    psf = generate_psf(sigma=1.2)
    psf_hw = psf.shape[0] // 2

    for f in range(n_frames):
        frame = frames[f]
        # 局部最大值检测
        from scipy.ndimage import maximum_filter

        local_max = maximum_filter(frame, size=5)
        peaks = (frame == local_max) & (frame > threshold)

        for px, py in zip(*np.where(peaks)):
            for dx in range(-psf_hw, psf_hw + 1):
                for dy in range(-psf_hw, psf_hw + 1):
                    nx, ny = px + dx, py + dy
                    if 0 <= nx < h and 0 <= ny < w:
                        reconstructed[nx, ny] += psf[dx + psf_hw, dy + psf_hw] * frame[px, py]

    return reconstructed / (reconstructed.max() + 1e-8)


def generate_enhanced_reconstruction(
    base_recon: np.ndarray,
    improvement_factor: float,
) -> np.ndarray:
    """
    模拟算法优化后的增强重建 — 通过去卷积锐化图像。

    improvement_factor: 0.0 = 无改进, 1.0 = 完全还原 ground truth
    """
    from scipy.ndimage import gaussian_filter

    sigma = 1.5 * (1.0 - improvement_factor)
    enhanced = gaussian_filter(base_recon, sigma=0.5)

    # 模拟去卷积累积效应：用更小的 PSF 反卷积
    for _ in range(int(improvement_factor * 5)):
        enhanced = gaussian_filter(enhanced, sigma=0.3)
        enhanced = np.maximum(enhanced - 0.01, 0)
        enhanced = enhanced / (enhanced.max() + 1e-8)

    # 混合原始与增强
    alpha = improvement_factor
    result = (1 - alpha) * base_recon + alpha * enhanced
    return result / (result.max() + 1e-8)
