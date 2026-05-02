"""
LangGraph 工作流图 — 编排 Agent A → B → C → B 闭环协作。

工作流：
1. Agent A: 实验方案设计
2. Agent B: 代码生成与图像重建
3. Agent C: 质量评估 (FRC + 伪影分析)
4. 条件循环: FRC < 阈值 → 回到 Agent B 优化 (最多 MAX_ITERATIONS 轮)
5. 汇总最终结果
"""

import logging
from typing import Literal

from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage

from src.state import AgentWorkflowState
from src.config import MAX_ITERATIONS, FRC_THRESHOLD
from src.agents.agent_a import agent_a_node
from src.agents.agent_b import agent_b_node
from src.agents.agent_c import agent_c_node

logger = logging.getLogger(__name__)


# ── 工作流节点 ────────────────────────────────────────────

def start_node(state: AgentWorkflowState) -> dict:
    """初始化工作流。"""
    goal = state.get("user_goal", "")
    logger.info(f"🚀 工作流启动: 用户目标 = {goal}")
    return {
        "messages": [HumanMessage(content=goal)],
        "iteration": 0,
        "workflow_phase": "starting",
    }


def agent_a_wrapper(state: AgentWorkflowState) -> dict:
    """Agent A 包装器 — 实验方案设计。"""
    logger.info("🧪 [Agent A] 开始实验方案设计...")
    result = agent_a_node(dict(state))
    logger.info("✅ [Agent A] 实验方案生成完毕")
    return {
        **result,
        "messages": [AIMessage(content=f"[Agent A] 实验方案:\n{result['experiment_plan'][:200]}...")],
    }


def agent_b_wrapper(state: AgentWorkflowState) -> dict:
    """Agent B 包装器 — 代码生成与图像重建。"""
    iteration = state.get("iteration", 0)
    suggestions = state.get("optimization_suggestions", "")
    if suggestions:
        logger.info(f"🔧 [Agent B] 第 {iteration + 1} 轮优化重建 (收到 Agent C 反馈)...")
    else:
        logger.info("💻 [Agent B] 初始代码生成与重建...")

    result = agent_b_node(dict(state))
    logger.info("✅ [Agent B] 重建完成")
    return {
        **result,
        "messages": [AIMessage(content=f"[Agent B] 重建代码已生成 ({len(result.get('reconstruction_code', ''))} 字符)")],
    }


def agent_c_wrapper(state: AgentWorkflowState) -> dict:
    """Agent C 包装器 — 质量评估与反馈。"""
    logger.info("📊 [Agent C] 开始质量评估 (FRC + 伪影分析)...")
    result = agent_c_node(dict(state))
    frc = result.get("frc_score", 0)
    logger.info(f"📊 [Agent C] 评估完成: FRC = {frc:.3f} (阈值 = {FRC_THRESHOLD})")
    return {
        **result,
        "messages": [AIMessage(content=f"[Agent C] FRC={frc:.3f} | {'达标 ✅' if frc >= FRC_THRESHOLD else '需优化 ⚠️'}")],
    }


def increment_iteration(state: AgentWorkflowState) -> dict:
    """迭代计数器 + 1。"""
    current = state.get("iteration", 0)
    return {"iteration": current + 1}


def finalize(state: AgentWorkflowState) -> dict:
    """汇总最终结果。"""
    frc = state.get("frc_score", 0)
    plan = state.get("experiment_plan", "")
    report = state.get("artifact_report", "")
    iterations = state.get("iteration", 0)

    summary = f"""# 🔬 光学超分辨成像全链路分析报告

## 实验方案
{plan[:500]}...

## 重建结果
- **最终 FRC 分数**: {frc:.4f}
- **总迭代次数**: {iterations}
- **达标状态**: {"✅ 达标" if frc >= FRC_THRESHOLD else "⚠️ 未达标"}

## 质量评估
{report[:300]}...

---
*报告由 Multi-Agent 系统自动生成 (Agent A·B·C 协作)*
"""
    logger.info(f"🏁 工作流完成: 最终 FRC = {frc:.4f}, 迭代 {iterations} 轮")
    return {
        "final_summary": summary,
        "workflow_phase": "done",
        "messages": [AIMessage(content=f"[System] 全链路分析完成。最终 FRC = {frc:.4f}")],
    }


# ── 条件路由 ──────────────────────────────────────────────

def should_continue_iterating(state: AgentWorkflowState) -> Literal["iterate", "finish"]:
    """
    决定是否继续 B → C 循环。

    条件：
    - FRC >= 阈值 → 结束循环
    - 迭代次数 >= MAX_ITERATIONS → 结束循环
    - 否则 → 继续迭代
    """
    frc_score = state.get("frc_score", 0)
    iteration = state.get("iteration", 0)

    if frc_score >= FRC_THRESHOLD:
        logger.info(f"✅ FRC 达标 ({frc_score:.3f} >= {FRC_THRESHOLD})，结束迭代")
        return "finish"
    if iteration >= MAX_ITERATIONS:
        logger.info(f"⏰ 已达最大迭代次数 ({iteration}/{MAX_ITERATIONS})，结束迭代")
        return "finish"

    logger.info(f"🔄 继续优化 (FRC={frc_score:.3f} < {FRC_THRESHOLD}, iter={iteration}/{MAX_ITERATIONS})")
    return "iterate"


# ── 构建工作流图 ──────────────────────────────────────────

def build_workflow() -> StateGraph:
    """
    构建并编译 LangGraph 工作流。

    图结构:
        START → Agent A → Agent B → Agent C → (判断)
                      ↑                          │
                      └──── 继续迭代 ←───────────┘
                                │
                          达标/超限 → FINALIZE → END
    """
    workflow = StateGraph(AgentWorkflowState)

    # 添加节点
    workflow.add_node("agent_a", agent_a_wrapper)
    workflow.add_node("agent_b", agent_b_wrapper)
    workflow.add_node("agent_c", agent_c_wrapper)
    workflow.add_node("increment", increment_iteration)
    workflow.add_node("finalize", finalize)

    # 设置入口
    workflow.set_entry_point("agent_a")

    # Agent A → Agent B
    workflow.add_edge("agent_a", "agent_b")

    # Agent B → Agent C
    workflow.add_edge("agent_b", "agent_c")

    # Agent C → 条件判断
    workflow.add_conditional_edges(
        "agent_c",
        should_continue_iterating,
        {
            "iterate": "increment",
            "finish": "finalize",
        }
    )

    # increment → Agent B (循环)
    workflow.add_edge("increment", "agent_b")

    # finalize → END
    workflow.add_edge("finalize", END)

    return workflow.compile()


# ── 运行入口 (测试用) ─────────────────────────────────────

def run_workflow(user_goal: str, **kwargs) -> dict:
    """运行完整的 Agent 工作流。"""
    graph = build_workflow()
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
    # 覆盖初始化
    initial_state.update(kwargs)

    result = graph.invoke(initial_state)
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    print("=" * 60)
    print("🔬 光学超分辨成像 Multi-Agent 系统 — 闭环验证")
    print("=" * 60)

    goal = "对固定细胞的微管蛋白进行超分辨成像，需要低毒性探针方案"
    print(f"\n📋 用户目标: {goal}\n")

    result = run_workflow(goal)

    print("\n" + "=" * 60)
    print("📊 工作流执行完毕")
    print(f"  - 最终 FRC:     {result['frc_score']:.4f}")
    print(f"  - 迭代次数:     {result['iteration']}")
    print(f"  - 工作流阶段:   {result['workflow_phase']}")
    print(f"  - 实验方案长度: {len(result['experiment_plan'])} 字符")
    print(f"  - 重建代码长度: {len(result['reconstruction_code'])} 字符")
    print(f"  - 图像已生成:   {'✅' if result['reconstructed_image'] else '❌'}")
    print(f"  - FRC 曲线点数: {len(result['frc_curve_x'])}")
    print("=" * 60)
