# Comprehensive Efficiency Index (CEI) 设计文档

## 1. 设计背景与动机

### 1.1 问题定义

在有限性能环境下（如边缘设备、低功耗服务器），评估小参数语言模型面临独特挑战：

- **效果与效率的权衡**: 高准确率往往伴随着高资源消耗
- **速度差异显著**: 不同模型的token生成速度可能相差数倍
- **响应长度影响**: 冗长的响应增加带宽和存储压力
- **实时性需求**: 某些场景需要快速响应

### 1.2 现有指标的局限性

| 指标 | 局限性 |
|------|--------|
| 准确率 (Accuracy) | 仅关注效果，忽略效率 |
| BLEU/ROUGE | 适用于生成任务，不适用于数学推理 |
| Perplexity | 与推理能力相关性不强 |
| FLOPs | 难以实际测量，不反映用户体验 |

### 1.3 CEI的设计目标

1. **综合性**: 同时考虑效果、速度、资源消耗
2. **可解释性**: 分数含义明确，便于比较
3. **实用性**: 易于计算，无需额外硬件
4. **公平性**: 对不同规模模型公平

## 2. CEI数学模型

### 2.1 核心公式

```
                    Accuracy × 100 × Speed_Efficiency
CEI_Score = ─────────────────────────────────────────────
                        Resource_Cost
```

### 2.2 组件详解

#### 2.2.1 准确率基础分 (Accuracy × 100)

- 将准确率(0-1)映射到0-100分
- 作为CEI的基础分数
- 强调效果是最重要的维度

#### 2.2.2 速度效率因子 (Speed_Efficiency)

```
Speed_Efficiency = min(Tokens_Per_Second / Speed_Cap, Max_Bonus)

默认参数:
- Speed_Cap = 10 tokens/sec (参考基准)
- Max_Bonus = 5 (上限，防止速度过快导致分数失衡)
```

**设计理由**:
- 10 tokens/sec 是小模型的合理基准
- 上限防止速度过快掩盖准确率问题
- 线性增长保证可预测性

#### 2.2.3 资源成本因子 (Resource_Cost)

```
Resource_Cost = Length_Factor × Time_Factor

Length_Factor = max(Avg_Response_Length / Ref_Length, 0.5)
Time_Factor = max(Avg_Time_Per_Problem / Ref_Time, 0.5)

默认参数:
- Ref_Length = 100 characters
- Ref_Time = 5 seconds
- Min_Factor = 0.5 (防止过小导致分数过高)
```

**设计理由**:
- 响应长度反映内存和带宽消耗
- 处理时间反映用户体验
- 下限保证极端情况下的稳定性

### 2.3 完整公式展开

```
                            Accuracy × 100 × min(TPS/10, 5)
CEI_Score = ─────────────────────────────────────────────────────────
            max(Len/100, 0.5) × max(Time/5, 0.5)

其中:
- Accuracy: 准确率 (0-1)
- TPS: Tokens Per Second (tokens/sec)
- Len: 平均响应长度 (characters)
- Time: 平均每题处理时间 (seconds)
```

## 3. 性能等级划分

### 3.1 等级定义

| 等级 | CEI范围 | 描述 | 适用场景 |
|------|---------|------|----------|
| **S** | 80+ | 卓越 | 生产环境首选，效果与效率完美平衡 |
| **A** | 60-80 | 优秀 | 生产环境可用，良好平衡 |
| **B** | 40-60 | 良好 | 开发测试，有优化空间 |
| **C** | 20-40 | 一般 | 原型验证，需要权衡 |
| **D** | <20 | 较差 | 不推荐，问题严重 |

### 3.2 等级边界推导

```
S级 (80+): 需要 Accuracy ≈ 0.8, TPS ≈ 10, Len ≈ 100, Time ≈ 5
A级 (60-80): 需要 Accuracy ≈ 0.6, 或高准确率但效率略低
B级 (40-60): 中等表现，可用但不够理想
C级 (20-40): 勉强可用，有明显缺陷
D级 (<20): 严重问题，效果或效率极差
```

## 4. 参数调优指南

### 4.1 场景化配置

#### 场景1: 实时交互应用
```python
CEI_CONFIG = {
    'speed_cap': 20,        # 更高的速度要求
    'speed_max_bonus': 8,   # 更大的速度权重
    'ref_time_per_problem': 2,  # 更严格的时间要求
}
```

#### 场景2: 离线批处理
```python
CEI_CONFIG = {
    'speed_cap': 5,         # 较低的速度要求
    'speed_max_bonus': 3,   # 更关注准确率
    'ref_time_per_problem': 30,  # 宽松的时间要求
}
```

#### 场景3: 边缘设备
```python
CEI_CONFIG = {
    'ref_response_length': 50,  # 更严格的响应长度限制
    'ref_time_per_problem': 10,
    'speed_cap': 5,
}
```

### 4.2 敏感性分析

```python
# 准确率变化的影响
Accuracy: 0.5 → 0.7 (+40%)  → CEI: +40%

# 速度变化的影响
TPS: 5 → 15 (+200%)  → Speed_Efficiency: 0.5 → 1.5 (+200%) → CEI: +200%

# 响应长度变化的影响
Len: 200 → 100 (-50%)  → Length_Factor: 2 → 1 (-50%) → CEI: +100%

# 处理时间变化的影响
Time: 10 → 5 (-50%)  → Time_Factor: 2 → 1 (-50%) → CEI: +100%
```

## 5. 实际应用示例

### 5.1 示例1: 理想模型

```
Accuracy: 0.85
TPS: 12 tokens/sec
Avg Length: 120 characters
Avg Time: 6 seconds

计算:
Speed_Efficiency = min(12/10, 5) = 1.2
Length_Factor = max(120/100, 0.5) = 1.2
Time_Factor = max(6/5, 0.5) = 1.2
Resource_Cost = 1.2 × 1.2 = 1.44

CEI = (0.85 × 100 × 1.2) / 1.44 = 70.83

等级: A (优秀)
```

### 5.2 示例2: 高准确但慢速

```
Accuracy: 0.90
TPS: 3 tokens/sec
Avg Length: 150 characters
Avg Time: 15 seconds

计算:
Speed_Efficiency = min(3/10, 5) = 0.3
Length_Factor = max(150/100, 0.5) = 1.5
Time_Factor = max(15/5, 0.5) = 3.0
Resource_Cost = 1.5 × 3.0 = 4.5

CEI = (0.90 × 100 × 0.3) / 4.5 = 6.0

等级: D (较差)
分析: 虽然准确率高，但效率极低，不适合实际应用
```

### 5.3 示例3: 快速但低准确

```
Accuracy: 0.50
TPS: 25 tokens/sec
Avg Length: 80 characters
Avg Time: 2 seconds

计算:
Speed_Efficiency = min(25/10, 5) = 5.0
Length_Factor = max(80/100, 0.5) = 0.8
Time_Factor = max(2/5, 0.5) = 0.5
Resource_Cost = 0.8 × 0.5 = 0.4

CEI = (0.50 × 100 × 5.0) / 0.4 = 625.0

等级: S (但需注意)
分析: 分数异常高是因为资源成本极低，但准确率只有50%，实际应用价值有限
```

### 5.4 改进建议

对于示例3的情况，建议引入**准确率下限**:

```python
def calculate_cei_with_threshold(metrics, min_accuracy=0.6):
    if metrics.accuracy < min_accuracy:
        # 准确率过低，直接降级
        return metrics.accuracy * 100 * 0.1  # 大幅惩罚
    
    # 正常计算
    return calculate_cei(metrics)
```

## 6. 与其他指标的比较

### 6.1 对比表

| 指标 | 考虑因素 | 优点 | 缺点 |
|------|----------|------|------|
| Accuracy | 仅效果 | 简单直观 | 忽略效率 |
| F1 Score | 效果+平衡 | 分类任务好用 | 不适用于生成 |
| Latency | 仅速度 | 用户体验相关 | 忽略质量 |
| Throughput | 仅吞吐 | 系统容量相关 | 忽略单请求质量 |
| **CEI** | **效果+速度+资源** | **综合全面** | **参数需要调优** |

### 6.2 CEI的独特价值

1. **单一分数决策**: 便于模型选择和A/B测试
2. **成本意识**: 直接反映资源消耗
3. **用户体验导向**: 速度与质量并重
4. **可定制性**: 适应不同场景需求

## 7. 局限性与未来改进

### 7.1 当前局限性

1. **Token计数依赖**: 需要准确的token计数
2. **线性假设**: 各维度采用线性关系，可能过于简化
3. **无质量评估**: 不评估推理过程的正确性
4. **静态参数**: 参考值固定，不随模型发展调整

### 7.2 未来改进方向

1. **引入推理质量评分**: 评估中间步骤的正确性
2. **动态参考值**: 根据模型发展自动调整
3. **非线性模型**: 使用对数或指数关系
4. **多任务权重**: 不同任务类型使用不同权重
5. **置信度集成**: 结合模型输出的置信度

## 8. 实现细节

### 8.1 代码结构

```python
class CEICalculator:
    def __init__(self, config: Dict[str, Any]):
        self.speed_cap = config.get('speed_cap', 10)
        self.speed_max_bonus = config.get('speed_max_bonus', 5)
        self.ref_response_length = config.get('ref_response_length', 100)
        self.ref_time_per_problem = config.get('ref_time_per_problem', 5)
        self.grade_thresholds = config.get('grade_thresholds', {...})
    
    def calculate(self, metrics: EvaluationMetrics) -> Tuple[float, str]:
        # 计算速度效率
        speed_eff = self._calc_speed_efficiency(metrics)
        
        # 计算资源成本
        resource_cost = self._calc_resource_cost(metrics)
        
        # 计算CEI
        cei = (metrics.accuracy * 100 * speed_eff) / resource_cost
        
        # 确定等级
        grade = self._get_grade(cei)
        
        return cei, grade
```

### 8.2 使用示例

```python
from src.metrics import CEICalculator, EvaluationMetrics
from src.config import CEI_CONFIG

# 创建计算器
calculator = CEICalculator(CEI_CONFIG)

# 准备指标
metrics = EvaluationMetrics(
    accuracy=0.75,
    avg_response_length=150,
    avg_time_per_problem=8,
    tokens_per_second=12
)

# 计算CEI
cei_score, grade = calculator.calculate(metrics)

print(f"CEI Score: {cei_score:.2f}")
print(f"Grade: {grade}")
print(f"Description: {calculator.get_grade_description(grade)}")
```

## 9. 总结

CEI是一个为小参数语言模型设计的综合效率评估指标，它：

1. **平衡效果与效率**: 不只看准确率，也关注速度和资源
2. **易于理解和使用**: 单一分数，明确等级
3. **可定制**: 适应不同应用场景
4. **实用导向**: 关注实际部署价值

通过CEI，开发者可以在有限性能环境下做出更明智的模型选择决策。
