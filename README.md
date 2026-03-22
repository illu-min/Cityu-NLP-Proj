# Mathematical Reasoning Evaluation Framework

一个用于评估小参数大语言模型数学推理能力的综合框架，支持多种Prompt方法和性能评估指标。

## 项目概述

本项目旨在系统性地评估小参数模型（特别是1.5B参数级别）在数学推理任务上的表现，并引入**综合效率指数（CEI）**来衡量模型在有限性能环境下的综合表现。

### 支持的模型

根据你的Ollama服务器配置，支持以下模型：

| 模型 | 参数量 | 大小 | 描述 |
|------|--------|------|------|
| `qwen2.5-math-1.5b` | 1.5B | 1.6GB | Qwen2.5数学专用模型 |
| `deepseek-r1-1.5b` | 1.5B | 1.1GB | DeepSeek R1蒸馏模型 |
| `qwen2-math-1.5b` | 1.5B | 934MB | Qwen2数学基础模型 |
| `qwen2.5-0.5b` | 0.5B | 1.0GB | Qwen2.5最小模型 |
| `qwen3.5-2b` | 2B | 2.7GB | Qwen3.5 2B模型 |
| `qwen3.5-4b` | 4B | 3.4GB | Qwen3.5 4B模型 |

### 支持的Prompt方法

1. **Chain of Thought (CoT)** - 思维链提示
   - 引导模型逐步推理
   - Reference: Wei et al. (2022)

2. **Self-Refine** - 自我精炼
   - 通过自我反馈迭代改进答案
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

### 支持的数据集

- **MATH-500**: 竞赛级数学问题
- **GSM8K**: 小学数学应用题（测试集）
- **AIME 2024**: 美国数学邀请赛2024题目

## 综合效率指数 (CEI)

### 设计目标

在有限性能环境下评估小参数模型的综合表现，平衡"效果"与"效率"。

### 计算公式

```
CEI_Score = (Accuracy × 100) × Speed_Efficiency / Resource_Cost

其中：
• Speed_Efficiency = min(Tokens_Per_Second / 10, 5)
• Resource_Cost = (Avg_Response_Length / 100) × (Avg_Time / 5)
```

### 评估维度

1. **效果维度**: Accuracy（准确率）
2. **速度维度**: Tokens/Second（生成速度）
3. **资源维度**: Response Length（响应长度）
4. **时间维度**: Time per Problem（每题处理时间）

### 性能等级划分

| 等级 | CEI范围 | 含义 |
|------|---------|------|
| **S** | 80+ | 卓越 - 高准确率 + 高速度 + 低资源消耗 |
| **A** | 60-80 | 优秀 - 良好平衡，适合生产环境 |
| **B** | 40-60 | 良好 - 可用，但有优化空间 |
| **C** | 20-40 | 一般 - 勉强可用，需要权衡 |
| **D** | <20 | 较差 - 不推荐，效果或效率问题严重 |

## 安装依赖

```bash
pip install openai datasets tqdm matplotlib numpy
```

## 使用方法

### 1. 快速测试

测试所有模型是否能正常连接：

```bash
cd src
python main.py quick-test
```

### 2. 快速演示

运行小规模演示（5个问题）：

```bash
python main.py demo
```

### 3. 完整评估

运行完整评估：

```bash
python main.py evaluate
```

指定模型和数据集：

```bash
python main.py evaluate \
    --models qwen2.5-math-1.5b deepseek-r1-1.5b \
    --datasets gsm8k \
    --max-problems 50
```

### 4. 生成报告

生成HTML报告：

```bash
python main.py report
```

## 项目结构

```
math_reasoning_eval/
├── src/
│   ├── __init__.py          # 包初始化
│   ├── config.py            # 配置文件
│   ├── main.py              # 主程序入口
│   ├── models.py            # Ollama模型接口
│   ├── prompts.py           # Prompt方法实现
│   ├── datasets.py          # 数据集加载器
│   ├── metrics.py           # 评估指标和CEI计算
│   ├── evaluator.py         # 评估引擎
│   └── utils.py             # 工具函数
├── data/                     # 数据目录
├── results/                  # 结果目录
├── notebooks/                # Jupyter notebooks
└── README.md                 # 本文件
```

## 代码示例

### 基本使用

```python
from src.evaluator import MathEvaluator
from src.config import CEI_CONFIG

# 创建评估器
evaluator = MathEvaluator(cei_config=CEI_CONFIG)

# 评估单个配置
metrics = evaluator.evaluate_dataset(
    model_key='qwen2.5-math-1.5b',
    prompt_method='cot',
    dataset_name='gsm8k',
    max_problems=10
)

print(f"Accuracy: {metrics.accuracy:.2%}")
print(f"CEI Score: {metrics.cei_score:.2f} (Grade {metrics.cei_grade})")
```

### 完整评估

```python
from src.evaluator import MathEvaluator

# 创建评估器
evaluator = MathEvaluator()

# 运行完整评估
results = evaluator.run_full_evaluation(
    models=['qwen2.5-math-1.5b', 'deepseek-r1-1.5b'],
    prompt_methods=['cot', 'self_refine'],
    datasets=['gsm8k'],
    max_problems_per_dataset=50
)
```

### 自定义Prompt方法

```python
from src.prompts import PromptTemplate

class MyPrompt(PromptTemplate):
    def __init__(self):
        super().__init__(
            name="My Custom Prompt",
            description="Custom prompting strategy"
        )
    
    def format(self, problem: str, **kwargs) -> list:
        return [
            {"role": "system", "content": "You are a math expert."},
            {"role": "user", "content": f"Solve: {problem}"}
        ]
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

### 4. 答案提取

智能提取和比较数值答案，支持多种格式：
- LaTeX boxed格式: `\boxed{answer}`
- 自然语言: "The answer is X"
- 等式结尾: "= X"

## 注意事项

1. **API配置**: 确保 `config.py` 中的Ollama URL和API密钥正确
2. **模型可用性**: 运行前确保所有测试模型已在Ollama服务器上部署
3. **网络连接**: 确保能够访问Ollama服务器
4. **资源消耗**: Self-Consistency方法会消耗大量token，建议设置迭代次数为5

## 扩展功能

### 添加新模型

在 `config.py` 中添加：

```python
MODELS['my-model'] = {
    'name': 'organization/model:tag',
    'size': '1.5GB',
    'params': '1.5B',
    'description': 'My custom model'
}
```

### 添加新数据集

在 `datasets.py` 中创建新的loader类，继承 `DatasetLoader`。

### 自定义CEI参数

```python
from src.config import CEI_CONFIG

# 修改配置
CEI_CONFIG['speed_cap'] = 15
CEI_CONFIG['grade_thresholds']['S'] = 90
```

## 参考文献

1. Wei, J., et al. (2022). Chain-of-thought prompting elicits reasoning in large language models. NeurIPS 2022.
2. Madaan, A., et al. (2024). Self-refine: Iterative refinement with self-feedback. NeurIPS 2024.
3. Wang, X., et al. (2022). Self-consistency improves chain of thought reasoning in language models. arXiv:2203.11171.
4. Zhou, D., et al. (2023). Least-to-most prompting enables complex reasoning in large language models. ICLR 2023.
5. Zhang, Z., et al. (2022). Automatic chain of thought prompting in large language models. arXiv:2210.03493.

## License

MIT License
