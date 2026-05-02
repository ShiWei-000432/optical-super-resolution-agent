"""
光学超分辨成像全链路科研辅助 Agent — 全局配置
"""

import os

# ── LLM 配置 ──────────────────────────────────────────────
LLM_MODEL = "deepseek-chat"
LLM_API_KEY = os.getenv("DEEPSEEK_API_KEY", "your-deepseek-api-key")
LLM_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
LLM_TEMPERATURE = 0.1  # 科研场景需要低温度以保证推理稳定性

# ── 工作流控制 ────────────────────────────────────────────
MAX_ITERATIONS = 3        # Agent B ↔ C 最大迭代轮数
FRC_THRESHOLD = 0.75      # FRC 分辨率达标阈值（越高越好）

# ── 模拟数据配置 ─────────────────────────────────────────
SIM_IMAGE_SIZE = 256      # 模拟超分辨图像尺寸 (像素)
SIM_PSF_SIGMA = 1.2       # 模拟点扩散函数 sigma
SIM_NOISE_LEVEL = 0.05    # 模拟噪声水平

# ── Agent 角色描述 ────────────────────────────────────────
AGENT_A_SYSTEM_PROMPT = """你是一位光学超分辨成像领域的实验设计专家（Agent A）。

你的职责：
1. 根据用户的科研目标，结合文献知识推演最合适的荧光探针
2. 设计最优缓冲液配方
3. 确定硬件采集参数（激光功率、曝光时间、帧数等）

输出格式：结构化的实验方案，包含：
- 推荐探针及理由
- 缓冲液配方
- 采集参数列表"""

AGENT_B_SYSTEM_PROMPT = """你是一位计算成像算法专家（Agent B）。

你的职责：
1. 根据实验元数据，生成单分子定位显微镜（SMLM）图像重建代码
2. 实现稀疏去噪、分子定位、超分辨图像重建算法
3. 根据 Agent C 的反馈优化代码

输出格式：包含完整注释的 Python 图像重建函数"""

AGENT_C_SYSTEM_PROMPT = """你是一位超分辨成像质量评估专家（Agent C）。

你的职责：
1. 计算傅里叶环相关（FRC）分辨率
2. 分析重建伪影（过冲、振铃、分子丢失等）
3. 向 Agent B 提供具体的代码优化建议

输出格式：结构化的评估报告，包含：
- FRC 分辨率数值与曲线
- 伪影类型与严重程度
- 针对性的优化建议"""
