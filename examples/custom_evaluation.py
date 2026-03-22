#!/usr/bin/env python3
"""
Custom Evaluation Example

This example shows how to:
1. Create a custom prompt method
2. Evaluate specific models on specific datasets
3. Analyze and visualize results
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.prompts import PromptTemplate, PromptFactory
from src.dataset import DatasetFactory, MathProblem
from src.models import create_model_manager
from src.evaluator import MathEvaluator
from src.metrics import EvaluationMetrics, CEICalculator, calculate_metrics
from src.config import CEI_CONFIG, MODELS


# =============================================================================
# Example 1: Custom Prompt Method
# =============================================================================

class FewShotPrompt(PromptTemplate):
    """
    Custom few-shot prompting strategy.
    
    Provides multiple examples before asking the model to solve a new problem.
    """
    
    def __init__(self):
        super().__init__(
            name="Few-Shot",
            description="Few-shot learning with multiple examples"
        )
        
        self.examples = [
            {
                "problem": "What is 15 + 27?",
                "solution": "15 + 27 = 42. The answer is 42."
            },
            {
                "problem": "A train travels at 60 km/h. How far does it travel in 2.5 hours?",
                "solution": "Distance = Speed × Time = 60 × 2.5 = 150 km. The answer is 150."
            },
            {
                "problem": "If 3 apples cost $1.50, how much do 10 apples cost?",
                "solution": "Cost per apple = $1.50 / 3 = $0.50. Cost for 10 apples = $0.50 × 10 = $5.00. The answer is 5."
            }
        ]
    
    def format(self, problem: str, **kwargs) -> list:
        """Format problem with few-shot examples."""
        # Build the prompt with examples
        prompt_parts = [
            "You are a mathematical reasoning assistant. Here are some examples:\n"
        ]
        
        for i, example in enumerate(self.examples, 1):
            prompt_parts.append(f"\nExample {i}:")
            prompt_parts.append(f"Problem: {example['problem']}")
            prompt_parts.append(f"Solution: {example['solution']}")
        
        prompt_parts.append("\nNow solve this problem following the same format:")
        prompt_parts.append(f"Problem: {problem}")
        prompt_parts.append("Solution:")
        
        return [
            {"role": "system", "content": "You are a helpful math assistant."},
            {"role": "user", "content": "\n".join(prompt_parts)}
        ]


# =============================================================================
# Example 2: Evaluate Single Problem
# =============================================================================

def evaluate_single_problem():
    """Evaluate a single problem with different models."""
    print("="*70)
    print("Example 2: Evaluate Single Problem")
    print("="*70)
    
    # Test problem
    problem = MathProblem(
        id="test_001",
        problem="A rectangle has a length of 12 cm and a width of 8 cm. "
                "What is the area of the rectangle?",
        answer="96",
        source="Custom"
    )
    
    print(f"\nProblem: {problem.problem}")
    print(f"Expected Answer: {problem.answer}\n")
    
    # Create model manager
    model_manager = create_model_manager(MODELS)
    
    # Test with different models
    models_to_test = ['qwen2.5-math-1.5b', 'deepseek-r1-1.5b']
    
    for model_key in models_to_test:
        try:
            model = model_manager.get_model(model_key)
            
            # Simple CoT prompt
            messages = [
                {"role": "system", "content": "You are a math assistant. Solve step by step."},
                {"role": "user", "content": f"Solve: {problem.problem}"}
            ]
            
            response = model.generate_with_retry(messages, max_tokens=256)
            
            print(f"\n{model_key}:")
            print(f"  Response: {response.content[:200]}...")
            print(f"  Time: {response.time_taken:.2f}s")
            print(f"  Tokens/sec: {response.tokens_per_second:.2f}")
            print(f"  Length: {response.response_length} chars")
            
        except Exception as e:
            print(f"\n{model_key}: Error - {e}")


# =============================================================================
# Example 3: Compare Prompt Methods
# =============================================================================

def compare_prompt_methods():
    """Compare different prompt methods on the same model."""
    print("\n" + "="*70)
    print("Example 3: Compare Prompt Methods")
    print("="*70)
    
    # Register custom prompt method
    PromptFactory._prompts['few_shot'] = FewShotPrompt
    
    evaluator = MathEvaluator(cei_config=CEI_CONFIG)
    
    model = 'qwen2.5-math-1.5b'
    dataset = 'gsm8k'
    max_problems = 3  # Small number for quick comparison
    
    methods = ['cot', 'few_shot']
    
    results = {}
    
    for method in methods:
        print(f"\nEvaluating {method}...")
        try:
            metrics = evaluator.evaluate_dataset(
                model_key=model,
                prompt_method=method,
                dataset_name=dataset,
                max_problems=max_problems
            )
            results[method] = metrics
        except Exception as e:
            print(f"  Error: {e}")
    
    # Print comparison
    print("\n" + "─"*70)
    print("Comparison Results:")
    print("─"*70)
    print(f"{'Method':<15} {'Accuracy':<12} {'CEI':<12} {'Time (s)':<12} {'Grade'}")
    print("─"*70)
    
    for method, metrics in results.items():
        print(f"{method:<15} {metrics.accuracy:<12.2%} {metrics.cei_score:<12.2f} "
              f"{metrics.avg_time_per_problem:<12.2f} {metrics.cei_grade}")


# =============================================================================
# Example 4: Custom CEI Analysis
# =============================================================================

def custom_cei_analysis():
    """Demonstrate custom CEI configuration."""
    print("\n" + "="*70)
    print("Example 4: Custom CEI Analysis")
    print("="*70)
    
    # Scenario 1: Real-time application (emphasize speed)
    realtime_config = {
        'speed_cap': 20,
        'speed_max_bonus': 8,
        'ref_time_per_problem': 2,
        'ref_response_length': 100,
        'grade_thresholds': {'S': 80, 'A': 60, 'B': 40, 'C': 20, 'D': 0}
    }
    
    # Scenario 2: Batch processing (emphasize accuracy)
    batch_config = {
        'speed_cap': 5,
        'speed_max_bonus': 3,
        'ref_time_per_problem': 30,
        'ref_response_length': 200,
        'grade_thresholds': {'S': 80, 'A': 60, 'B': 40, 'C': 20, 'D': 0}
    }
    
    # Sample metrics
    sample_metrics = EvaluationMetrics(
        total_problems=100,
        correct_answers=75,
        accuracy=0.75,
        avg_response_length=150,
        avg_time_per_problem=5,
        tokens_per_second=15
    )
    
    # Calculate CEI with different configs
    print("\nSample Model Metrics:")
    print(f"  Accuracy: {sample_metrics.accuracy:.2%}")
    print(f"  Avg Response Length: {sample_metrics.avg_response_length}")
    print(f"  Avg Time: {sample_metrics.avg_time_per_problem}s")
    print(f"  Tokens/sec: {sample_metrics.tokens_per_second}")
    
    print("\nCEI Scores with Different Configurations:")
    print("─"*70)
    
    realtime_calc = CEICalculator(realtime_config)
    rt_cei, rt_grade = realtime_calc.calculate(sample_metrics)
    print(f"Real-time Config:  CEI = {rt_cei:.2f} (Grade {rt_grade})")
    
    batch_calc = CEICalculator(batch_config)
    batch_cei, batch_grade = batch_calc.calculate(sample_metrics)
    print(f"Batch Config:      CEI = {batch_cei:.2f} (Grade {batch_grade})")
    
    default_calc = CEICalculator(CEI_CONFIG)
    def_cei, def_grade = default_calc.calculate(sample_metrics)
    print(f"Default Config:    CEI = {def_cei:.2f} (Grade {def_grade})")
    
    print("\nNote: Different configurations prioritize different aspects:")
    print("  - Real-time: Prioritizes speed (lower time requirements)")
    print("  - Batch: Prioritizes thoroughness (higher length tolerance)")
    print("  - Default: Balanced approach")


# =============================================================================
# Example 5: Process Results
# =============================================================================

def process_results_example():
    """Example of processing and analyzing results."""
    print("\n" + "="*70)
    print("Example 5: Process Results")
    print("="*70)
    
    # Simulate problem results
    problem_results = [
        {
            'problem_id': 'p1',
            'correct': True,
            'response_length': 120,
            'time_taken': 4.5,
            'tokens_generated': 80
        },
        {
            'problem_id': 'p2',
            'correct': True,
            'response_length': 150,
            'time_taken': 5.2,
            'tokens_generated': 100
        },
        {
            'problem_id': 'p3',
            'correct': False,
            'response_length': 200,
            'time_taken': 7.0,
            'tokens_generated': 140
        },
        {
            'problem_id': 'p4',
            'correct': True,
            'response_length': 100,
            'time_taken': 3.8,
            'tokens_generated': 65
        },
        {
            'problem_id': 'p5',
            'correct': False,
            'response_length': 180,
            'time_taken': 6.5,
            'tokens_generated': 120
        }
    ]
    
    # Calculate metrics
    metrics = calculate_metrics(problem_results, CEI_CONFIG)
    
    print("\nCalculated Metrics:")
    print("─"*70)
    print(f"Total Problems: {metrics.total_problems}")
    print(f"Correct Answers: {metrics.correct_answers}")
    print(f"Accuracy: {metrics.accuracy:.2%}")
    print(f"Avg Response Length: {metrics.avg_response_length:.1f} chars")
    print(f"Avg Time per Problem: {metrics.avg_time_per_problem:.2f}s")
    print(f"Tokens per Second: {metrics.tokens_per_second:.2f}")
    print(f"CEI Score: {metrics.cei_score:.2f}")
    print(f"CEI Grade: {metrics.cei_grade}")
    
    # Calculate per-problem CEI
    print("\nPer-Problem Analysis:")
    print("─"*70)
    print(f"{'Problem':<12} {'Correct':<10} {'Time (s)':<12} {'Length':<12} {'Tokens'}")
    print("─"*70)
    
    for result in problem_results:
        print(f"{result['problem_id']:<12} {str(result['correct']):<10} "
              f"{result['time_taken']:<12.2f} {result['response_length']:<12} "
              f"{result['tokens_generated']}")


# =============================================================================
# Main
# =============================================================================

def main():
    """Run all examples."""
    print("\n" + "="*70)
    print("Mathematical Reasoning Evaluation - Custom Examples")
    print("="*70)
    
    examples = [
        ("Evaluate Single Problem", evaluate_single_problem),
        ("Compare Prompt Methods", compare_prompt_methods),
        ("Custom CEI Analysis", custom_cei_analysis),
        ("Process Results", process_results_example),
    ]
    
    print("\nAvailable Examples:")
    for i, (name, _) in enumerate(examples, 1):
        print(f"  {i}. {name}")
    
    print("\nNote: Examples 1 and 2 require Ollama server connection.")
    print("      Examples 3 and 4 can run offline.\n")
    
    # Run examples that don't require connection
    print("\nRunning offline examples (3 and 4)...\n")
    custom_cei_analysis()
    process_results_example()
    
    print("\n" + "="*70)
    print("To run online examples (1 and 2), ensure Ollama is running.")
    print("="*70 + "\n")
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
