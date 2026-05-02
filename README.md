# 🔬 光学超分辨成像全链路科研辅助 Agent

[![Python 3.13+](https://img.shields.io/badge/Python-3.13+-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.57+-red.svg)](https://streamlit.io/)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.1+-green.svg)](https://langchain.com/langgraph)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

面向光学超分辨成像领域的 Multi-Agent 全链路科研辅助系统。通过三个专业 AI Agent 的闭环协作，打破光学硬件、化学探针与图像重建算法之间的学科壁垒，解决跨学科"知识孤岛"和图像重建"黑盒"痛点。

## 🎯 系统架构

```
用户输入研究目标
       │
       ▼
┌─────────────────┐
│  🧠 Agent A     │  文献推演 → 筛选低毒性探针
│  实验设计大脑     │  → 输出缓冲液配方 + 采集参数
└────────┬────────┘
         ▼
┌─────────────────┐
│  💻 Agent B     │  接收元数据 → 生成 SMLM 重建代码
│  算法工程专家     │◄──────────────────────┐
└────────┬────────┘                        │
         ▼                                  │
┌─────────────────┐                        │
│  📊 Agent C     │  FRC 分辨率评估         │
│  质量评估反馈     │  → 伪影分析 → 优化建议 ─┘
└────────┬────────┘
         ▼
    最终分析报告
```

### Agent 职责

| Agent | 角色 | 核心能力 |
|-------|------|---------|
| **Agent A** | 实验设计大脑 | RAG 文献检索、探针推演、缓冲液设计、采集参数优化 |
| **Agent B** | 算法工程专家 | Tool Calling 自动代码生成、SMLM 图像重建、迭代优化 |
| **Agent C** | 质量评估反馈 | FRC 分辨率计算、伪影检测、向 Agent B 反馈优化建议 |

### 闭环迭代机制

Agent C 评估重建质量 → FRC 分数 < 阈值 → 反馈优化建议 → Agent B 修改代码 → 重新评估 → 循环直到达标或达到最大迭代次数（默认 3 轮）。

## 🚀 快速开始

### 环境要求

- Python 3.10+
- pip

### 安装

```bash
# 1. 克隆仓库
git clone https://github.com/YOUR_USERNAME/optical-super-resolution-agent.git
cd optical-super-resolution-agent

# 2. 创建虚拟环境
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. 安装依赖
pip install -r requirements.txt
```

### 运行

```bash
# 启动 Streamlit Web 界面
streamlit run app.py
```

浏览器访问 `http://localhost:8501`。

> 💡 **无需 API Key 即可运行** — 系统内置仿真数据驱动的 Demo 模式。  
> 如需真实 LLM 推理，在侧边栏输入 DeepSeek API Key。

### 快速体验

1. 在左侧边栏选择一个预设研究目标
2. 点击 "启动分析" 按钮
3. 观察三个 Agent 的实时协作过程
4. 查看超分辨重建图像和 FRC 分析报告

## 📂 项目结构

```
optical-super-resolution-agent/
├── app.py                    # Streamlit 主入口
├── requirements.txt          # Python 依赖
├── README.md                 # 项目说明
├── .gitignore
├── src/
│   ├── config.py             # 全局配置 & Agent System Prompts
│   ├── state.py              # LangGraph 共享状态定义
│   ├── agents/
│   │   ├── agent_a.py        # Agent A: 实验设计大脑
│   │   ├── agent_b.py        # Agent B: 算法工程专家
│   │   └── agent_c.py        # Agent C: 质量评估与反馈
│   ├── workflow/
│   │   └── graph.py          # LangGraph 工作流编排
│   ├── mock/
│   │   ├── literature.py     # 模拟文献/探针/缓冲液知识库
│   │   ├── imaging.py        # PSF 仿真 & SMLM 重建模拟
│   │   └── frc.py            # FRC 分辨率计算 & 伪影分析
│   └── ui/
│       ├── components.py     # Streamlit UI 组件
│       └── renderer.py       # 状态渲染 & 图表绘制
```

## 🛠 技术栈

| 层面 | 技术 | 说明 |
|------|------|------|
| Multi-Agent 框架 | **LangGraph** | 显式状态图，原生 streaming |
| LLM 后端 | **DeepSeek API** | 长链推理，低成本 |
| 前端 | **Streamlit** | 数据科学 Demo 友好 |
| 科学计算 | **NumPy, SciPy, scikit-image** | 仿真数据生成 |
| 可视化 | **Matplotlib** | FRC 曲线 & 超分辨图像 |

## 📄 License

MIT License — 详见 [LICENSE](LICENSE) 文件。

---

*Built with LangGraph + Streamlit + DeepSeek*
