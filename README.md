

# 🌲 Rooted-GPT:
 — A Hybrid AI System for Zero-Hallucination Medical Consultation.


## 📖 项目简介 (Introduction)

**Rooted-GPT** 是一个旨在解决医疗大模型（LLM）“幻觉问题”的混合智能系统。

传统的 LLM 在医疗问诊中容易产生事实性错误（Hallucination）。本项目提出了一种 **"逻辑外骨骼" (Logical Exoskeleton)** 架构：

## 📂 项目结构 (Structure)

```text
Rooted-GPT/
├── data/                   # [配置] 疾病特征定义文件 (JSON Schema)
│   ├── Heart_disease_data.json
│   └── ... (共5类疾病)
├── models/                 # [核心] 训练好的模型与决策规则
│   ├── Heart_model.pkl     # sklearn 二进制模型
│   └── Heart_rules.json    # 可解释的决策树规则 (供引擎读取)
├── io/                     # [接口] 与 LLM 进行通信的管道
│   ├── input.json          # 📥 输入: LLM 提取的用户特征
│   ├── output.json         # 📤 输出: 下一步指令或诊断结果
│   └── session_db.json     # 🧠 记忆: 用户会话状态存储
├── src/                    # 源代码目录
│   ├── algorithm/          # 算法核心 (如有)
│   └── configs/            # 配置文件
├── clean_data.py           # 🛠️ 数据清洗脚本 (CSV -> Cleaned CSV)
├── train_models.py         # 🏋️ 模型训练脚本 (CSV -> JSON Rules)
├── decision_tree.py        # 🚀 [主程序] 核心推理引擎与会话管理器
└── requirements.txt        # 环境依赖

```

---

## ⚡ 快速开始 (Quick Start)

### 1. 环境准备

确保安装 Python 3.8+，并安装依赖库：

```bash
pip install -r requirements.txt

```

*(主要依赖: pandas, numpy, scikit-learn)*


### 2. 启动推理引擎

该脚本会监听 `io/input.json`，处理请求并将结果写入 `io/output.json`。

```bash
python decision_tree.py

```

---

## 🤝 交互方式 (Protocol with LLM)


### 1. LLM 发送给 Decision Tree (`io/input.json`)

LLM 负责从用户对话中提取特征，并写入此文件。

```json
{
  "session_id": "user_123",      // 用户唯一标识
  "disease_scope": "Heart",      // 当前问诊的疾病类型 (Heart, Diabetes, etc.)
  "new_features": {              // 本轮对话新提取到的特征
    "age": 55,
    "cp": "ATA",                 // 支持简写，引擎会自动映射
    "trestbps": "UNKNOWN"        // 支持用户回答“不知道”，引擎将进行概率推断
  }
}

```

### 2. Decision Tree 返回给 LLM (`io/output.json`)

引擎运行后，会生成以下两种状态之一：

#### 状态 A: 需要追问 (Asking)

LLM 应根据 `feature_info` 构建自然语言问题询问用户。

```json
{
  "status": "asking",
  "target_feature": "Cholesterol",
  "feature_info": {
    "name_cn": "胆固醇",
    "type": "integer",
    "unit": "mm/dl",
    "description": "血清胆固醇含量"
  }
}

```

#### 状态 B: 诊断完成 (Finished)

LLM 应基于此结果生成最终诊断报告。

```json
{
  "status": "finished",
  "result": {
    "label": 1,               // 1 = 高风险, 0 = 低风险
    "probability": 0.8543,    // 置信度 (已进行加权校准)
    "note": "Inferred (missing: trestbps)" // 备注: 是否进行了缺失值推断
  }
}

```

---

## 🌟 核心特性 (Key Features)

1. **零幻觉 (Zero-Hallucination):** 所有的诊断路径均严格遵循决策树逻辑，杜绝了生成式 AI 的胡编乱造。
2. **概率推断 (Probabilistic Inference):** 当用户回答“不知道”某个关键指标时，系统利用左右子树的样本分布进行加权计算，给出最可能的推断结果，而非直接报错。
3. **记忆管理 (Session Management):** 内置轻量级 Session 数据库，LLM 只需传输增量信息。

---



# 🔌 Decision Tree System - 调用指南


本文档说明如何在 LLM 代码中直接调用决策树推理引擎 (`decision_tree.py`)。

## 1. 核心接口说明

* **文件名:** `decision_tree.py`
* **核心类:** `SessionManager`
* **交互模式:** **"写文件 -> 触发函数 -> 读文件"**
* 为了保持代码解耦，依然通过 JSON 文件交换数据，但可以直接在 Python 代码中触发处理逻辑，不需要使用 `subprocess` 命令行调用。


## 2. 如何在代码中调用

请在主程序（例如 `llm_agent.py`）中按以下步骤操作：

### 第一步：引入模块

确保 `decision_tree.py` 在你的 Python 路径下，或者和你的代码在同一目录。

```python
# 导入核心管理类
from decision_tree import SessionManager

# 初始化（建议在程序启动时做一次即可，不要重复初始化）
dt_engine = SessionManager()

```

### 第二步：执行交互循环 (Standard Workflow)

每次大模型从用户那里提取到信息后，请执行以下标准流程：

```python
import json
import os

def consult_decision_tree(session_id, disease_scope, extracted_features):
    """
    Args:
        session_id (str): 用户唯一ID
        disease_scope (str): 疾病域 (Heart, Asthma, Diabetes, Kidney, Cardio)
        extracted_features (dict): LLM提取到的特征 (如 {"age": 55, "cp": "ATA"})
    
    Returns:
        dict: 决策树的返回结果 (包含了下一步指令或诊断结果)
    """
    
    # 1. 构造输入数据 (Input Payload)
    input_data = {
        "session_id": session_id,
        "disease_scope": disease_scope,
        "new_features": extracted_features
    }
    
    # 2. 写入 io/input.json
    # (我的代码会从这里读取数据)
    with open('io/input.json', 'w', encoding='utf-8') as f:
        json.dump(input_data, f, indent=2, ensure_ascii=False)
        
    # 3. 触发我的核心逻辑
    # (这一步会读取 input，运行决策树，更新记忆，然后写入 output)
    print(f"🤖 [Call DT] 正在请求决策树推理 ({disease_scope})...")
    dt_engine.run_cycle()
    
    # 4. 读取 io/output.json 获取结果
    if os.path.exists('io/output.json'):
        with open('io/output.json', 'r', encoding='utf-8') as f:
            result = json.load(f)
        return result
    else:
        return {"status": "error", "msg": "Output file not found"}

```

## 3. 数据格式规范

### 输入 (Args)


* **`disease_scope`**: 必须是以下之一 (区分大小写)：
* `Heart`
* `Asthma`
* `Diabetes`
* `Kidney`
* `Cardio`


* **`extracted_features`**:
* 支持同时输入多个数据
* 支持用户不知道该数据：`{"trestbps": "UNKNOWN"}` 
格式如下：
```
{
  "session_id": "test_user_004",
  "disease_scope": "Diabetes",
  "new_features": {
    "Pregnancies": 6,
    "Glucose": 148,
    "BloodPressure": 72,
    "SkinThickness": 35,
    "Insulin": 0,
    "BMI": 33.6,
    "DiabetesPedigreeFunction": 0.627,
    "Age": 50
  }
}
```

### 输出 (Returns)

你拿到的 `result` 字典会有两种状态，请在 Prompt 中做不同处理：

#### 情况 A: `status == "asking"` (追问)

**含义：** 树还没走到头，需要 LLM 问用户问题。
**处理建议：** 使用 `feature_info` 构建 Prompt。

```json
{
  "status": "asking",
  "target_feature": "cp",
  "feature_info": {
    "name_cn": "胸痛类型",
    "type": "enum",
    "options": [
      {"value": 0, "label": "典型心绞痛"},
      ...
    ]
  }
}

```

#### 情况 B: `status == "finished"` (确诊)

**含义：** 推理完成，给出结果。
**处理建议：** 直接生成诊断报告。

```json
{
  "status": "finished",
  "result": {
    "label": 1,              // 1=患病/高风险
    "probability": 0.85,     // 置信度
    "note": "..."            // (可选) 备注信息
  }
}

```

## 4. 常见问题 (FAQ)

* **Q: 需要每次都传所有特征吗？**
* **A: 不需要。** 我的 `SessionManager` 有记忆功能。你只需要传**“这一轮新提取到的特征”**即可。


* **Q: 如果 `disease_scope` 传错了会怎样？**
* **A:** 系统会在控制台报错，并且不会生成有效的 `output.json`。请确保 Scope 拼写正确。