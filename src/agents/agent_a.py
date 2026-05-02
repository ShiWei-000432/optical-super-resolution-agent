"""
Agent A — 实验设计大脑

结合 RAG 文献检索推演最优实验方案：
- 筛选低毒性荧光探针
- 设计缓冲液配方
- 确定硬件采集参数
"""

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_deepseek import ChatDeepSeek
from src.config import (
    LLM_MODEL, LLM_API_KEY, LLM_BASE_URL, LLM_TEMPERATURE,
    AGENT_A_SYSTEM_PROMPT,
)
from src.mock.literature import (
    PROBE_DATABASE,
    BUFFER_RECIPES,
    ACQUISITION_TEMPLATES,
)


def _build_rag_context(user_goal: str) -> str:
    """构建模拟 RAG 检索上下文 — 从知识库中检索相关文献。"""
    # 关键词匹配简化版 RAG
    keywords = user_goal.lower()

    # 筛选相关探针
    relevant_probes = []
    for probe in PROBE_DATABASE:
        if any(kw in keywords for kw in ["微管", "microtubule", "膜蛋白", "活细胞", "固定细胞"]):
            relevant_probes.append(probe)
    if not relevant_probes:
        relevant_probes = PROBE_DATABASE[:2]  # 默认推荐前两个

    # 选择缓冲液
    if "活细胞" in keywords or "live" in keywords:
        buffer = BUFFER_RECIPES["PALM_buffer"]
        template = ACQUISITION_TEMPLATES["live_cell"]
    elif "高密度" in keywords or "dense" in keywords:
        buffer = BUFFER_RECIPES["GODCAT"]
        template = ACQUISITION_TEMPLATES["high_density"]
    else:
        buffer = BUFFER_RECIPES["PBS_MEA"]
        template = ACQUISITION_TEMPLATES["standard_SMLM"]

    context = f"""
## 文献检索结果

### 推荐探针
{chr(10).join(f'- **{p["name"]}** ({p["type"]}): 光稳定性={p["photostability"]}, 毒性={p["cytotoxicity"]}, 光子预算={p["photon_budget"]}' for p in relevant_probes)}

### 推荐缓冲液
**{buffer['name']}**
{chr(10).join(f'- {c}' for c in buffer['components'])}
> {buffer['notes']}

### 推荐采集参数
- 激光功率: {template['laser_power_mW']} mW
- 曝光时间: {template['exposure_time_ms']} ms
- 总帧数: {template['total_frames']}
- 像素尺寸: {template['pixel_size_nm']} nm
- 物镜: {template['objective']}
- 激活光: {template['activation_laser']}
- 激发光: {template['excitation_laser']}
> {template['notes']}
"""
    return context


def agent_a_node(state: dict) -> dict:
    """
    Agent A 节点函数 — 供 LangGraph 调用。

    输入: state (包含 user_goal)
    输出: 更新 experiment_plan, workflow_phase
    """
    user_goal = state.get("user_goal", "")

    # 首先尝试使用 LLM 推理
    if LLM_API_KEY and LLM_API_KEY != "your-deepseek-api-key":
        try:
            llm = ChatDeepSeek(
                model=LLM_MODEL,
                api_key=LLM_API_KEY,
                api_base=LLM_BASE_URL,
                temperature=LLM_TEMPERATURE,
            )
            rag_context = _build_rag_context(user_goal)
            messages = [
                SystemMessage(content=AGENT_A_SYSTEM_PROMPT),
                HumanMessage(content=f"""
## 用户科研目标
{user_goal}

## 知识库检索结果
{rag_context}

请基于以上信息，输出结构化的实验方案。"""),
            ]
            response = llm.invoke(messages)
            experiment_plan = response.content
        except Exception:
            experiment_plan = _build_mock_plan(user_goal)
    else:
        experiment_plan = _build_mock_plan(user_goal)

    return {
        "experiment_plan": experiment_plan,
        "workflow_phase": "thinking",
    }


def _build_mock_plan(user_goal: str) -> str:
    """生成模拟实验方案（无需 LLM API）。"""
    rag = _build_rag_context(user_goal)
    plan = f"""# 🧪 超分辨成像实验方案

## 📋 研究目标
{user_goal}

{rag}

## 🔬 实验推荐流程

### Step 1: 探针孵育
- 选择 **Alexa Fluor 647** 或 **CF660R** 进行免疫荧光标记
- 一抗浓度: 1:200 (in PBS), 4°C 过夜
- 二抗浓度: 1:500 (in PBS), 室温 2h

### Step 2: 缓冲液置换
- 成像前用 PBS+MEA 闪烁缓冲液洗涤 3 次
- 加入 GODCAT 氧清除系统以延长光稳定性

### Step 3: 图像采集
- 使用 TIRF 照明模式减少背景荧光
- 调节 405nm 激活光使每帧激活 ~1 molecule/μm²
- 采集 20,000 帧，帧间隔 30ms

### Step 4: 预期结果
- 空间分辨率: ~20-25 nm (基于 FRC 1/7 阈值)
- 定位精度: ~10 nm (基于光子预算)
- 采集时间: ~10 分钟

---
*方案基于模拟文献检索与知识库推演生成（MVP Demo）*
"""
    return plan
