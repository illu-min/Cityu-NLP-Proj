"""
Mathematical Reasoning Evaluation Framework

A comprehensive framework for evaluating mathematical reasoning capabilities
of small parameter language models using various prompting strategies.

Features:
- Multiple prompt methods (CoT, Self-Refine, Self-Consistency, Least-to-Most, Auto-CoT)
- Support for MATH-500, GSM8K, and AIME 2024 datasets
- Comprehensive Efficiency Index (CEI) for performance evaluation
- Detailed analysis and reporting
"""

__version__ = '1.0.0'
__author__ = 'Mathematical Reasoning Evaluation Team'

from .config import (
    MODELS, DEFAULT_TEST_MODELS, DEFAULT_PROMPT_METHODS,
    DATASETS, EVAL_CONFIG, CEI_CONFIG
)
from .models import OllamaModel, ModelManager, create_model_manager, ModelResponse
from .prompts import (
    PromptTemplate, CoTPrompt, SelfRefinePrompt, SelfConsistencyPrompt,
    LeastToMostPrompt, AutoCoTPrompt, PromptFactory
)
from .dataset import (
    DatasetLoader, MATH500Loader, GSM8KLoader, AIME2024Loader,
    DatasetFactory, MathProblem
)
from .metrics import (
    EvaluationMetrics, AnswerExtractor, CEICalculator,
    MetricsAggregator, calculate_metrics
)
from .evaluator import MathEvaluator, QuickTester
from .utils import (
    save_json, load_json, format_time, format_number,
    create_comparison_table, plot_model_comparison,
    generate_report
)

__all__ = [
    # Config
    'MODELS', 'DEFAULT_TEST_MODELS', 'DEFAULT_PROMPT_METHODS',
    'DATASETS', 'EVAL_CONFIG', 'CEI_CONFIG',
    # Models
    'OllamaModel', 'ModelManager', 'create_model_manager', 'ModelResponse',
    # Prompts
    'PromptTemplate', 'CoTPrompt', 'SelfRefinePrompt', 'SelfConsistencyPrompt',
    'LeastToMostPrompt', 'AutoCoTPrompt', 'PromptFactory',
    # Datasets
    'DatasetLoader', 'MATH500Loader', 'GSM8KLoader', 'AIME2024Loader',
    'DatasetFactory', 'MathProblem',
    # Metrics
    'EvaluationMetrics', 'AnswerExtractor', 'CEICalculator',
    'MetricsAggregator', 'calculate_metrics',
    # Evaluator
    'MathEvaluator', 'QuickTester',
    # Utils
    'save_json', 'load_json', 'format_time', 'format_number',
    'create_comparison_table', 'plot_model_comparison', 'generate_report',
]
