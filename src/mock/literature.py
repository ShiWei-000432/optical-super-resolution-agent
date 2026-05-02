"""
模拟文献检索与知识库 — 用于 Agent A 的 RAG 推演。

在真实场景中，这里会连接向量数据库（如 Chroma/Pinecone）进行文献检索。
当前 MVP 使用预设的结构化知识库来演示 Agent A 的推理能力。
"""

from dataclasses import dataclass, field

# ── 模拟探针数据库 ────────────────────────────────────────
PROBE_DATABASE = [
    {
        "name": "Alexa Fluor 647",
        "type": "有机染料",
        "excitation_nm": 650,
        "emission_nm": 665,
        "photostability": "中等",
        "cytotoxicity": "低",
        "suitable_buffer": "PBS + 50mM MEA (巯基乙胺)",
        "blinking_mechanism": "硫醇诱导闪烁",
        "duty_cycle": 0.001,
        "photon_budget": 5000,
        "references": ["Dempsey et al., JACS 2011", "van de Linde et al., Nat. Protoc. 2011"],
    },
    {
        "name": "CF660R",
        "type": "有机染料",
        "excitation_nm": 660,
        "emission_nm": 680,
        "photostability": "高",
        "cytotoxicity": "极低",
        "suitable_buffer": "PBS + 100mM MEA + GODCAT 氧清除系统",
        "blinking_mechanism": "硫醇诱导闪烁 + 氧清除",
        "duty_cycle": 0.0005,
        "photon_budget": 8000,
        "references": ["Lehmann et al., Angew. Chem. 2015", "Dertinger et al., Opt. Express 2019"],
    },
    {
        "name": "mEos3.2",
        "type": "光激活荧光蛋白",
        "excitation_nm": 507,
        "emission_nm": 516,
        "photostability": "低",
        "cytotoxicity": "无（基因编码）",
        "suitable_buffer": "PBS pH 7.4 + 5% Glycerol",
        "blinking_mechanism": "光控异构化",
        "duty_cycle": 0.0001,
        "photon_budget": 1200,
        "references": ["Zhang et al., Nat. Methods 2012", "Betzig et al., Science 2006"],
    },
    {
        "name": "PA-JF549",
        "type": "笼锁染料",
        "excitation_nm": 549,
        "emission_nm": 571,
        "photostability": "极高",
        "cytotoxicity": "低",
        "suitable_buffer": "PBS + 25mM Na2SO3 + 405nm 激活光",
        "blinking_mechanism": "光笼锁/激活",
        "duty_cycle": 0.0002,
        "photon_budget": 15000,
        "references": ["Grimm et al., Nat. Methods 2015", "Lavis et al., ACS Chem. Biol. 2020"],
    },
]

# ── 模拟缓冲液配方库 ──────────────────────────────────────
BUFFER_RECIPES = {
    "PBS_MEA": {
        "name": "PBS + MEA 闪烁缓冲液",
        "components": [
            "1× PBS (pH 7.4)",
            "50-100 mM MEA (β-巯基乙胺)",
            "过滤除菌 (0.22μm)",
        ],
        "notes": "适用于大多数有机染料（Alexa Fluor 647, CF660R 等）的硫醇诱导闪烁",
    },
    "GODCAT": {
        "name": "GODCAT 氧清除系统",
        "components": [
            "1× PBS (pH 7.4)",
            "10% (w/v) 葡萄糖",
            "0.5 mg/mL 葡萄糖氧化酶 (GOD)",
            "40 μg/mL 过氧化氢酶 (CAT)",
            "1 mM Trolox (抗氧化剂)",
        ],
        "notes": "显著延长染料光稳定性，降低光漂白，适合长时间采集",
    },
    "PALM_buffer": {
        "name": "PALM 成像缓冲液",
        "components": [
            "1× PBS (pH 7.4)",
            "5% (v/v) 甘油",
            "0.1% 低熔点琼脂糖（可选，用于固定细胞）",
        ],
        "notes": "适用于光激活荧光蛋白（PA-FP），低背景荧光",
    },
}

# ── 模拟采集参数模板 ──────────────────────────────────────
ACQUISITION_TEMPLATES = {
    "standard_SMLM": {
        "laser_power_mW": 50,
        "exposure_time_ms": 30,
        "total_frames": 20000,
        "pixel_size_nm": 160,
        "objective": "100× TIRF, NA 1.49",
        "activation_laser": "405nm, 0.1-1 mW",
        "excitation_laser": "647nm, 50 mW",
        "notes": "标准 dSTORM 采集参数，适用于大多数有机染料",
    },
    "high_density": {
        "laser_power_mW": 80,
        "exposure_time_ms": 20,
        "total_frames": 30000,
        "pixel_size_nm": 100,
        "objective": "100× TIRF, NA 1.49",
        "activation_laser": "405nm, 0.5-2 mW",
        "excitation_laser": "640nm, 80 mW",
        "notes": "高密度标记样本，需要更高激光功率和帧数",
    },
    "live_cell": {
        "laser_power_mW": 20,
        "exposure_time_ms": 50,
        "total_frames": 5000,
        "pixel_size_nm": 160,
        "objective": "100× TIRF, NA 1.49",
        "activation_laser": "405nm, 0.05-0.5 mW",
        "excitation_laser": "561nm, 20 mW",
        "notes": "活细胞成像，低光照减少光毒性",
    },
}

# ── 模拟文献检索摘要 ──────────────────────────────────────
LITERATURE_SUMMARIES = [
    {
        "title": "Ultra-high resolution imaging of microtubules using dSTORM",
        "key_finding": "CF660R 结合 GODCAT 系统可实现 18nm 空间分辨率",
        "probe_used": "CF660R",
        "buffer": "GODCAT",
        "resolution_nm": 18,
    },
    {
        "title": "Live-cell SMLM with reduced phototoxicity",
        "key_finding": "PA-JF549 在活细胞中表现出优异的光稳定性，分辨率达 25nm",
        "probe_used": "PA-JF549",
        "buffer": "PBS + Na2SO3",
        "resolution_nm": 25,
    },
    {
        "title": "Deep learning enhanced SMLM reconstruction",
        "key_finding": "深度学习去噪可将 FRC 分辨率提升 30%",
        "method": "DECODE",
        "resolution_nm": 15,
    },
]
