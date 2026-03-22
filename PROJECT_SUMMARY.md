# Mathematical Reasoning Evaluation Framework - Project Summary

## 项目概述

本项目是一个完整的**大语言模型数学推理能力评估框架**，专门针对小参数模型（1.5B级别）在有限性能环境下的表现进行评估。

## 核心创新：CEI (Comprehensive Efficiency Index)

### 设计动机

在边缘设备或低功耗服务器上部署小参数模型时，需要在**准确率**和**效率**之间取得平衡。传统指标只关注准确率，忽略了：
- Token生成速度
- 响应长度（内存/带宽消耗）
- 处理时间（用户体验）

### CEI公式

```
                    Accuracy × 100 × Speed_Efficiency
CEI_Score = ─────────────────────────────────────────────
                        Resource_Cost

其中:
• Speed_Efficiency = min(Tokens_Per_Second / 10, 5)
• Resource_Cost = (Avg_Response_Length / 100) × (Avg_Time / 5)
```

### 性能等级

| 等级 | CEI范围 | 含义 |
|------|---------|------|
| **S** | 80+ | 卓越 - 高准确 + 高速度 + 低资源 |
| **A** | 60-80 | 优秀 - 良好平衡，生产就绪 |
| **B** | 40-60 | 良好 - 可用，有优化空间 |
| **C** | 20-40 | 一般 - 勉强可用 |
| **D** | <20 | 较差 - 不推荐 |

## 项目结构

```
math_reasoning_eval/
├── README.md                    # 主文档
├── PROJECT_SUMMARY.md           # 本文件
├── requirements.txt             # Python依赖
├── quick_start.py              # 快速启动脚本
│
├── src/                         # 核心源代码
│   ├── __init__.py             # 包初始化
│   ├── config.py               # 配置（模型、数据集、CEI参数）
│   ├── main.py                 # CLI入口
│   ├── models.py               # Ollama API接口
│   ├── prompts.py              # 5种Prompt方法实现
│   ├── datasets.py             # 数据集加载器
│   ├── metrics.py              # CEI计算和评估指标
│   ├── evaluator.py            # 评估引擎
│   └── utils.py                # 工具函数和可视化
│
├── docs/                        # 文档
│   ├── CEI_Design.md           # CEI详细设计文档
│   └── architecture.png        # 架构图
│
├── examples/                    # 示例代码
│   └── custom_evaluation.py    # 自定义评估示例
│
├── notebooks/                   # Jupyter notebooks
│   └── analysis.ipynb          # 交互式分析
│
├── data/                        # 数据目录（运行时创建）
└── results/                     # 结果目录（运行时创建）
```

## 支持的模型

根据Ollama服务器配置，支持以下模型：

| 模型 | 参数量 | 大小 | 说明 |
|------|--------|------|------|
| `qwen2.5-math-1.5b` | 1.5B | 1.6GB | Qwen2.5数学专用模型 |
| `deepseek-r1-1.5b` | 1.5B | 1.1GB | DeepSeek R1蒸馏模型 |
| `qwen2-math-1.5b` | 1.5B | 934MB | Qwen2数学基础模型 |
| `qwen2.5-0.5b` | 0.5B | 1.0GB | Qwen2.5最小模型 |
| `qwen3.5-2b` | 2B | 2.7GB | Qwen3.5 2B模型 |
| `qwen3.5-4b` | 4B | 3.4GB | Qwen3.5 4B模型 |

## 支持的Prompt方法

1. **Chain of Thought (CoT)** - 思维链提示
   - 引导模型逐步推理
   - Reference: Wei et al. (2022)

2. **Self-Refine** - 自我精炼
   - 通过自我反馈迭代改进
   - 默认3轮迭代
   - Reference: Madaan et al. (2024)

3. **Self-Consistency** - 自一致性
   - 多次采样，多数投票
   - 默认5次采样（根据提示建议）
   - Reference: Wang et al. (2022)

4. **Least-to-Most** - 从简到繁
   - 将复杂问题分解为子问题
   - Reference: Zhou et al. (2023)

5. **Auto-CoT** - 自动思维链
   - 自动生成推理示例
   - Reference: Zhang et al. (2022)

## 支持的数据集

- **MATH-500**: 竞赛级数学问题
- **GSM8K**: 小学数学应用题（测试集）
- **AIME 2024**: 美国数学邀请赛2024题目

## 使用方法

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 快速测试

```bash
python quick_start.py
```

### 3. 测试模型连接

```bash
python src/main.py quick-test
```

### 4. 运行演示

```bash
python src/main.py demo
```

### 5. 完整评估

```bash
# 默认配置
python src/main.py evaluate

# 自定义配置
python src/main.py evaluate \
    --models qwen2.5-math-1.5b deepseek-r1-1.5b \
    --datasets gsm8k \
    --max-problems 50
```

### 6. 生成报告

```bash
python src/main.py report
```

## 关键特性

### 1. Cloudflare绕过

由于Cloudflare会自动阻挡被认为是攻击的行为，代码中强制包含必要的headers：

```python
default_headers = {"User-Agent": "Mozilla/5.0"}
```

### 2. 重试机制

API调用失败时自动重试：

```python
response = model.generate_with_retry(messages, max_retries=3)
```

### 3. 中间结果保存

评估过程中定期保存中间结果，防止数据丢失。

### 4. 智能答案提取

支持多种答案格式：
- LaTeX boxed: `\boxed{answer}`
- 自然语言: "The answer is X"
- 等式结尾: "= X"

## 代码示例

### 基本评估

```python
from src.evaluator import MathEvaluator
from src.config import CEI_CONFIG

evaluator = MathEvaluator(cei_config=CEI_CONFIG)

metrics = evaluator.evaluate_dataset(
    model_key='qwen2.5-math-1.5b',
    prompt_method='cot',
    dataset_name='gsm8k',
    max_problems=10
)

print(f"Accuracy: {metrics.accuracy:.2%}")
print(f"CEI Score: {metrics.cei_score:.2f} (Grade {metrics.cei_grade})")
```

### 自定义CEI配置

```python
from src.metrics import CEICalculator

# 实时应用配置
realtime_config = {
    'speed_cap': 20,
    'speed_max_bonus': 8,
    'ref_time_per_problem': 2,
}

calculator = CEICalculator(realtime_config)
cei, grade = calculator.calculate(metrics)
```

## 文档索引

| 文档 | 内容 |
|------|------|
| `README.md` | 主文档，包含完整使用指南 |
| `PROJECT_SUMMARY.md` | 本文件，项目概览 |
| `docs/CEI_Design.md` | CEI详细设计文档 |
| `docs/architecture.png` | 项目架构图 |
| `examples/custom_evaluation.py` | 自定义评估示例 |
| `notebooks/analysis.ipynb` | 交互式分析Notebook |

## 未来扩展

### 1. 添加新模型

在 `src/config.py` 中添加：

```python
MODELS['my-model'] = {
    'name': 'organization/model:tag',
    'size': '1.5GB',
    'params': '1.5B',
    'description': 'My custom model'
}
```

### 2. 添加新Prompt方法

在 `src/prompts.py` 中创建新类，继承 `PromptTemplate`。

### 3. 添加新数据集

在 `src/datasets.py` 中创建新loader，继承 `DatasetLoader`。

## 注意事项

1. **API配置**: 确保 `config.py` 中的Ollama URL和API密钥正确
2. **模型可用性**: 运行前确保所有测试模型已在Ollama服务器上部署
3. **网络连接**: 确保能够访问Ollama服务器
4. **资源消耗**: Self-Consistency方法会消耗大量token

## 参考文献

1. Wei, J., et al. (2022). Chain-of-thought prompting elicits reasoning in large language models. NeurIPS 2022.
2. Madaan, A., et al. (2024). Self-refine: Iterative refinement with self-feedback. NeurIPS 2024.
3. Wang, X., et al. (2022). Self-consistency improves chain of thought reasoning in language models. arXiv:2203.11171.
4. Zhou, D., et al. (2023). Least-to-most prompting enables complex reasoning in large language models. ICLR 2023.
5. Zhang, Z., et al. (2022). Automatic chain of thought prompting in large language models. arXiv:2210.03493.

## 许可证

MIT License

---

**项目完成日期**: 2024年  
**版本**: 1.0.0
