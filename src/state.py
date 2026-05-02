"""
LangGraph 共享状态定义 — AgentWorkflowState

该状态在 Agent A → B → C → B 的闭环中流转，
每个节点可以读取和更新状态字段。
"""

from typing import Annotated, TypedDict
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage


class AgentWorkflowState(TypedDict):
    """
    LangGraph 工作流的全局共享状态。

    字段说明：
    - messages:          LangGraph 消息历史（自动累积）
    - user_goal:         用户输入的科研目标
    - experiment_plan:   Agent A 输出的实验方案
    - reconstruction_code: Agent B 生成/优化后的重建代码
    - reconstructed_image: 重建后的超分辨图像 (base64 编码的 PNG)
    - frc_score:         Agent C 计算的 FRC 分辨率分数
    - frc_curve:         FRC 曲线数据 (frequency, correlation)
    - artifact_report:   Agent C 的伪影分析报告
    - iteration:         当前 B↔C 迭代轮次
    - workflow_phase:    当前阶段标识 (thinking/coding/assessing/iterating/done)
    - final_summary:     最终汇总报告
    """
    messages: Annotated[list[BaseMessage], add_messages]
    user_goal: str
    experiment_plan: str
    reconstruction_code: str
    reconstructed_image: str       # base64 PNG
    frc_score: float
    frc_curve_x: list[float]       # 空间频率坐标
    frc_curve_y: list[float]       # FRC 相关系数
    artifact_report: str
    optimization_suggestions: str   # C → B 的反馈
    iteration: int
    workflow_phase: str
    final_summary: str
