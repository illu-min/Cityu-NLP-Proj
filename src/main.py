"""
Main entry point for Mathematical Reasoning Evaluation.

Usage:
    python main.py [command] [options]

Commands:
    quick-test      Quick test of all models
    evaluate        Run full evaluation
    compare         Compare results
    report          Generate HTML report

Examples:
    python main.py quick-test
    python main.py evaluate --models qwen2.5-math-1.5b deepseek-r1-1.5b
    python main.py evaluate --datasets gsm8k --max-problems 50
    python main.py report --input results/summary_*.json
"""

import argparse
import sys
import json
import glob
from pathlib import Path
from datetime import datetime

from config import (
    MODELS, DEFAULT_TEST_MODELS, DEFAULT_PROMPT_METHODS, 
    DATASETS, EVAL_CONFIG, RESULTS_DIR, CEI_CONFIG
)
from models import create_model_manager
from evaluator import MathEvaluator, QuickTester
from utils import generate_report, plot_model_comparison, create_comparison_table


def cmd_quick_test(args):
    """Run quick test of all models."""
    print("="*70)
    print("QUICK TEST - Mathematical Reasoning Evaluation")
    print("="*70)
    
    # Create model manager
    model_manager = create_model_manager(MODELS)
    
    # Create quick tester
    tester = QuickTester(model_manager)
    
    # Test all models
    print("\nTesting all registered models...")
    results = tester.test_all_models()
    
    print("\n" + "-"*70)
    print("Test Results:")
    print("-"*70)
    for model, success in results.items():
        status = "✓ PASS" if success else "✗ FAIL"
        print(f"  {model:<30} {status}")
    
    all_passed = all(results.values())
    if all_passed:
        print("\n✓ All models are working correctly!")
    else:
        print("\n✗ Some models failed. Please check your Ollama setup.")
    
    return 0 if all_passed else 1


def cmd_evaluate(args):
    """Run full evaluation."""
    print("="*70)
    print("FULL EVALUATION - Mathematical Reasoning Evaluation")
    print("="*70)
    
    # Parse arguments
    models = args.models or DEFAULT_TEST_MODELS
    prompt_methods = args.methods or DEFAULT_PROMPT_METHODS
    datasets = args.datasets or ['gsm8k', 'math_500', 'aime_2024']
    max_problems = args.max_problems if args.max_problems is not None else EVAL_CONFIG['max_problems_per_dataset']
    
    print(f"\nConfiguration:")
    print(f"  Models: {', '.join(models)}")
    print(f"  Prompt Methods: {', '.join(prompt_methods)}")
    print(f"  Datasets: {', '.join(datasets)}")
    print(f"  Max Problems per Dataset: {max_problems}")
    print()
    
    # Create evaluator
    evaluator = MathEvaluator(cei_config=CEI_CONFIG)
    
    # Run evaluation
    results = evaluator.run_full_evaluation(
        models=models,
        prompt_methods=prompt_methods,
        datasets=datasets,
        max_problems_per_dataset=max_problems
    )
    
    print("\n✓ Evaluation complete!")
    return 0


def cmd_compare(args):
    """Compare evaluation results."""
    print("="*70)
    print("COMPARE RESULTS - Mathematical Reasoning Evaluation")
    print("="*70)
    
    # Load results
    if args.input:
        result_files = glob.glob(args.input)
    else:
        result_files = glob.glob(str(RESULTS_DIR / "summary_*.json"))
    
    if not result_files:
        print("No result files found!")
        return 1
    
    # Use most recent file
    result_files.sort()
    latest_file = result_files[-1]
    
    print(f"\nLoading results from: {latest_file}")
    
    with open(latest_file, 'r') as f:
        results = json.load(f)
    
    # Print comparison table
    if 'model_rankings' in results:
        print("\n" + create_comparison_table(results['model_rankings']))
    
    # Generate plot if requested
    if args.plot:
        plot_path = str(RESULTS_DIR / f"comparison_{datetime.now():%Y%m%d_%H%M%S}.png")
        plot_model_comparison(results.get('model_rankings', {}), save_path=plot_path)
    
    return 0


def cmd_report(args):
    """Generate HTML report."""
    print("="*70)
    print("GENERATE REPORT - Mathematical Reasoning Evaluation")
    print("="*70)
    
    # Load results
    if args.input:
        result_files = glob.glob(args.input)
    else:
        result_files = glob.glob(str(RESULTS_DIR / "summary_*.json"))
    
    if not result_files:
        print("No result files found!")
        return 1
    
    # Use most recent file
    result_files.sort()
    latest_file = result_files[-1]
    
    print(f"\nLoading results from: {latest_file}")
    
    with open(latest_file, 'r') as f:
        results = json.load(f)
    
    # Generate report
    output_path = args.output or str(RESULTS_DIR / f"report_{datetime.now():%Y%m%d_%H%M%S}.html")
    generate_report(results, output_path)
    
    print(f"\n✓ Report generated: {output_path}")
    return 0


def cmd_demo(args):
    """Run a quick demo evaluation."""
    print("="*70)
    print("DEMO - Mathematical Reasoning Evaluation")
    print("="*70)
    
    # Use small subset for demo
    models = ['qwen2.5-math-1.5b']
    prompt_methods = ['cot']
    datasets = ['gsm8k']
    max_problems = 5
    
    print(f"\nDemo Configuration:")
    print(f"  Models: {', '.join(models)}")
    print(f"  Prompt Methods: {', '.join(prompt_methods)}")
    print(f"  Datasets: {', '.join(datasets)}")
    print(f"  Max Problems: {max_problems}")
    print()
    
    # Create evaluator
    evaluator = MathEvaluator(cei_config=CEI_CONFIG)
    
    # Run evaluation
    results = evaluator.run_full_evaluation(
        models=models,
        prompt_methods=prompt_methods,
        datasets=datasets,
        max_problems_per_dataset=max_problems
    )
    
    print("\n✓ Demo complete!")
    return 0


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Mathematical Reasoning Evaluation Framework",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s quick-test                    # Test all models
  %(prog)s evaluate                      # Run full evaluation
  %(prog)s evaluate --max-problems 50    # Run with limited problems
  %(prog)s demo                          # Quick demo
  %(prog)s report                        # Generate HTML report
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # quick-test command
    quick_test_parser = subparsers.add_parser('quick-test', help='Quick test of all models')
    quick_test_parser.set_defaults(func=cmd_quick_test)
    
    # evaluate command
    eval_parser = subparsers.add_parser('evaluate', help='Run full evaluation')
    eval_parser.add_argument('--models', nargs='+', help='Models to evaluate')
    eval_parser.add_argument('--methods', nargs='+', help='Prompt methods to use')
    eval_parser.add_argument('--datasets', nargs='+', help='Datasets to use')
    eval_parser.add_argument('--max-problems', type=int, help='Max problems per dataset')
    eval_parser.set_defaults(func=cmd_evaluate)
    
    # compare command
    compare_parser = subparsers.add_parser('compare', help='Compare results')
    compare_parser.add_argument('--input', help='Input file pattern')
    compare_parser.add_argument('--plot', action='store_true', help='Generate plot')
    compare_parser.set_defaults(func=cmd_compare)
    
    # report command
    report_parser = subparsers.add_parser('report', help='Generate HTML report')
    report_parser.add_argument('--input', help='Input file pattern')
    report_parser.add_argument('--output', help='Output HTML file')
    report_parser.set_defaults(func=cmd_report)
    
    # demo command
    demo_parser = subparsers.add_parser('demo', help='Quick demo')
    demo_parser.set_defaults(func=cmd_demo)
    
    # Parse arguments
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return 1
    
    # Execute command
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
        return 130
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
