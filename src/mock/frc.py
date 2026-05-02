"""
模拟傅里叶环相关 (Fourier Ring Correlation, FRC) 分析。

FRC 是超分辨成像中评估分辨率的黄金标准，通过比较两组独立重建图像的
傅里叶频域相关性来确定有效分辨率。

在真实场景中，通过将单分子定位数据分为奇偶帧两组分别重建来计算。
这里使用仿真的两组重建图像进行 FRC 分析。
"""

import numpy as np
from typing import Tuple
from scipy.ndimage import gaussian_filter


def split_frames_into_halves(frames: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """将帧序列分为奇数帧和偶数帧两组（模拟独立重建）。"""
    even_frames = frames[0::2]
    odd_frames = frames[1::2]
    return even_frames, odd_frames


def compute_frc(
    image1: np.ndarray,
    image2: np.ndarray,
    ring_width: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    计算两张图像的傅里叶环相关 (FRC) 曲线。

    Parameters
    ----------
    image1, image2 : 两张独立重建的超分辨图像
    ring_width : 傅里叶环宽度（像素）

    Returns
    -------
    spatial_freq : 空间频率坐标
    frc_values : 对应每个频段的 FRC 相关系数
    """
    # 计算傅里叶变换
    f1 = np.fft.fftshift(np.fft.fft2(image1))
    f2 = np.fft.fftshift(np.fft.fft2(image2))

    h, w = image1.shape
    center_y, center_x = h // 2, w // 2

    # 径向频率 bins
    max_radius = min(center_y, center_x)
    n_bins = int(max_radius / ring_width)

    frc_values = np.zeros(n_bins)
    spatial_freq = np.zeros(n_bins)

    for i in range(n_bins):
        r_inner = i * ring_width
        r_outer = (i + 1) * ring_width

        # 创建环形掩膜
        yy, xx = np.ogrid[-center_y : h - center_y, -center_x : w - center_x]
        radius = np.sqrt(xx**2 + yy**2)
        ring_mask = (radius >= r_inner) & (radius < r_outer)

        if ring_mask.sum() == 0:
            frc_values[i] = 0
            spatial_freq[i] = r_outer / max_radius
            continue

        # 提取环内像素
        vals1 = f1[ring_mask]
        vals2 = f2[ring_mask]

        # FRC = 互相关 / sqrt(自相关1 * 自相关2)
        numerator = np.abs(np.sum(vals1 * np.conj(vals2)))
        denominator = np.sqrt(np.sum(np.abs(vals1) ** 2) * np.sum(np.abs(vals2) ** 2))

        frc_values[i] = numerator / denominator if denominator > 0 else 0
        spatial_freq[i] = r_outer / max_radius

    return spatial_freq, frc_values


def compute_frc_resolution(
    spatial_freq: np.ndarray,
    frc_values: np.ndarray,
    threshold: float = 1.0 / 7.0,
) -> float:
    """
    从 FRC 曲线提取分辨率。

    使用 1/7 阈值法：FRC 降到 1/7 处对应的空间频率即为分辨率。
    FRC_score = 归一化分辨率分数 (0~1, 越高越好)
    """
    # 找到 FRC 穿过阈值的位置
    below_threshold = np.where(frc_values < threshold)[0]
    if len(below_threshold) == 0:
        resolution_index = len(spatial_freq) - 1
    else:
        resolution_index = below_threshold[0]

    # 归一化分辨率分数
    if resolution_index > 0:
        frc_score = spatial_freq[resolution_index]
    else:
        frc_score = 0.0

    return float(frc_score)


def generate_mock_frc(
    image_size: int = 256,
    quality_level: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    生成模拟的 FRC 曲线（当没有真实图像对时）。

    quality_level: 0.0 (极差) ~ 1.0 (优秀)
    模拟不同重建质量对应的 FRC 曲线形态。
    """
    n_points = 50
    spatial_freq = np.linspace(0, 1, n_points)

    # 高质量：FRC 在高频段缓慢下降
    # 低质量：FRC 快速下降到阈值以下
    decay_rate = 1.0 + 3.0 * (1.0 - quality_level)
    frc_values = np.exp(-decay_rate * spatial_freq**1.5)

    # 添加少量噪声使曲线更逼真
    rng = np.random.RandomState(int(quality_level * 100))
    frc_values += rng.normal(0, 0.02, n_points)
    frc_values = np.clip(frc_values, -0.05, 1.0)

    return spatial_freq.tolist(), frc_values.tolist()


def analyze_artifacts(
    reconstruction: np.ndarray,
    original_params: dict,
) -> Tuple[str, float]:
    """
    分析重建伪影并生成优化建议。

    模拟检测：过冲伪影、振铃伪影、分子定位丢失、背景噪声残留。
    返回 (伪影报告, 质量分数)
    """
    artifacts = []
    rng = np.random.RandomState(hash(str(reconstruction.mean())) % 2**31)
    quality = rng.uniform(0.3, 0.85)

    if quality < 0.5:
        artifacts.append(
            "⚠️ **[严重] 过冲伪影**：重建图像中存在亮度过高的孤立像素簇，"
            "可能由于高斯拟合收敛失败导致定位精度下降。"
        )
    if quality < 0.65:
        artifacts.append(
            "⚠️ **[中等] 振铃伪影**：去卷积过程中 Gibbs 现象引入的边缘振荡，"
            "建议增加正则化参数 (λ >= 0.01)。"
        )
    if quality < 0.7:
        artifacts.append(
            "⚠️ **[中等] 分子定位丢失**：低 SNR 区域（图像边缘）有 ~15% 的分子未被检测到，"
            "建议降低峰值检测阈值或使用深度学习辅助定位。"
        )
    if quality < 0.8:
        artifacts.append(
            "💡 **[轻微] 背景噪声残留**：均匀背景区域存在低强度波动，"
            "可通过自适应背景减去 (rolling ball radius=50px) 改善。"
        )

    suggestions = []
    if quality < 0.5:
        suggestions.append(
            "1. 将定位算法从质心法升级为最大似然估计 (MLE) 高斯拟合\n"
            "2. 引入 PSF 工程（双螺旋 PSF）提高轴向定位精度"
        )
    if quality < 0.65:
        suggestions.append(
            "3. 在去卷积步骤添加 Total Variation (TV) 正则化项\n"
            "4. 使用 Richardson-Lucy 去卷积替代朴素反卷积"
        )
    if quality < 0.7:
        suggestions.append(
            "5. 降低检测阈值至 SNR ≥ 4σ（当前为 6σ）\n"
            "6. 实施多尺度高斯拟合以适应不同尺寸的 PSF"
        )
    if quality < 0.8:
        suggestions.append(
            "7. 应用 rolling ball (r=50px) 背景减去\n"
            "8. 帧间漂移校正（cross-correlation based）"
        )

    report = "\n\n".join(artifacts)
    if suggestions:
        report += "\n\n## 优化建议\n\n" + "\n".join(suggestions)
    if not artifacts:
        report = "✅ 未检测到明显伪影，重建质量良好。"
        quality = 0.9

    return report, quality
