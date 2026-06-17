#!/usr/bin/env python3
"""
Quick Start Script for Mathematical Reasoning Evaluation

This script helps you get started quickly with the evaluation framework.
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.config import MODELS, DEFAULT_TEST_MODELS, CEI_CONFIG
from src.models import create_model_manager
from src.evaluator import QuickTester, MathEvaluator
from src.metrics import CEICalculator, EvaluationMetrics


def print_header(title):
    """Print formatted header."""
    print("\n" + "="*70)
    print(f"  {title}")
    print("="*70 + "\n")


def print_section(title):
    """Print section header."""
    print(f"\n{'─'*70}")
    print(f"  {title}")
    print(f"{'─'*70}\n")


def step1_test_connection():
    """Step 1: Test Ollama connection."""
    print_header("Step 1: Testing Ollama Connection")
    
    print("Creating model manager with configured models...")
    model_manager = create_model_manager(MODELS)
    
    print(f"\nRegistered models: {len(model_manager.list_models())}")
    for model in model_manager.list_models():
        print(f"  - {model}")
    
    print_section("Testing Model Connectivity")
    tester = QuickTester(model_manager)
    results = tester.test_all_models()
    
    print("\nResults:")
    all_passed = True
    for model, success in results.items():
        status = "✓ PASS" if success else "✗ FAIL"
        print(f"  {model:<30} {status}")
        if not success:
            all_passed = False
    
    if all_passed:
        print("\n✓ All models are working correctly!")
    else:
        print("\n✗ Some models failed. Please check:")
        print("  1. Ollama server is running")
        print("  2. API URL and key are correct in config.py")
        print("  3. Models are downloaded on the server")
    
    return all_passed


def step2_demo_evaluation():
    """Step 2: Run a demo evaluation."""
    print_header("Step 2: Demo Evaluation")
    
    print("Running a small-scale evaluation (5 problems on GSM8K)...")
    print("This will take a few minutes...\n")
    
    evaluator = MathEvaluator(cei_config=CEI_CONFIG)
    
    try:
        metrics = evaluator.evaluate_dataset(
            model_key='qwen2.5-math-1.5b',
            prompt_method='cot',
            dataset_name='gsm8k',
            max_problems=100
        )
        
        print("\n" + "─"*70)
        print("Demo Results:")
        print("─"*70)
        print(f"  Total Problems: {metrics.total_problems}")
        print(f"  Correct Answers: {metrics.correct_answers}")
        print(f"  Accuracy: {metrics.accuracy:.2%}")
        print(f"  Avg Response Length: {metrics.avg_response_length:.0f} chars")
        print(f"  Avg Time per Problem: {metrics.avg_time_per_problem:.2f}s")
        print(f"  Tokens per Second: {metrics.tokens_per_second:.2f}")
        print(f"  CEI Score: {metrics.cei_score:.2f}")
        print(f"  CEI Grade: {metrics.cei_grade}")
        print("─"*70)
        
        return True
        
    except Exception as e:
        print(f"\n✗ Demo evaluation failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def step3_explain_cei():
    """Step 3: Explain CEI."""
    print_header("Step 3: Understanding CEI (Comprehensive Efficiency Index)")
    
    print("""
CEI is a metric designed to evaluate small parameter models in resource-constrained
environments. It balances ACCURACY and EFFICIENCY.

Formula:
                    Accuracy × 100 × Speed_Efficiency
  CEI = ─────────────────────────────────────────────
                        Resource_Cost

Components:
  • Speed_Efficiency = min(Tokens_Per_Second / 10, 5)
  • Resource_Cost = (Avg_Length / 100) × (Avg_Time / 5)

Grade Scale:
  S (80+): Excellent - High accuracy with high efficiency
  A (60-80): Good - Well balanced, production-ready
  B (40-60): Fair - Usable with optimization potential
  C (20-40): Poor - Marginally usable
  D (<20): Very Poor - Not recommended

Example Calculation:
  If a model has:
    - Accuracy: 75%
    - Speed: 12 tokens/sec
    - Avg Length: 120 chars
    - Avg Time: 6 seconds
  
  Speed_Efficiency = min(12/10, 5) = 1.2
  Resource_Cost = (120/100) × (6/5) = 1.44
  CEI = (0.75 × 100 × 1.2) / 1.44 = 62.5 → Grade A
""")


def step4_next_steps():
    """Step 4: Suggest next steps."""
    print_header("Step 4: Next Steps")
    
    print("""
You can now run full evaluations using the main script:

1. Quick test all models:
   python src/main.py quick-test

2. Run full evaluation:
   python src/main.py evaluate

3. Run with specific options:
   python src/main.py evaluate \\
       --models qwen2.5-math-1.5b deepseek-r1-1.5b \\
       --datasets gsm8k \\
       --max-problems 50

4. Generate HTML report:
   python src/main.py report

5. Use Jupyter notebook for analysis:
   jupyter notebook notebooks/analysis.ipynb

For more information, see README.md
""")


def main():
    """Main quick start flow."""
    print_header("Mathematical Reasoning Evaluation - Quick Start")
    
    print("""
This script will guide you through:
  1. Testing Ollama connection
  2. Running a demo evaluation
  3. Understanding CEI metrics
  4. Next steps
""")
    
    input("Press Enter to continue...")
    
    # Step 1
    if not step1_test_connection():
        print("\n✗ Please fix connection issues before continuing.")
        return 1
    
    input("\nPress Enter to run demo evaluation...")
    
    # Step 2
    if not step2_demo_evaluation():
        print("\n✗ Demo evaluation failed. Please check the error message.")
        return 1
    
    input("\nPress Enter to learn about CEI...")
    
    # Step 3
    step3_explain_cei()
    
    input("\nPress Enter to see next steps...")
    
    # Step 4
    step4_next_steps()
    
    print_header("Quick Start Complete!")
    print("You're ready to run full evaluations. Check README.md for more details.\n")
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
