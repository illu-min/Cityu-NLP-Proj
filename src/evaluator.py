"""
Evaluation engine for mathematical reasoning.

Coordinates model evaluation across different prompt methods and datasets.
"""

import time
import json
import logging
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
from datetime import datetime

from tqdm import tqdm

from config import (
    MODELS,
    DEFAULT_TEST_MODELS,
    DEFAULT_PROMPT_METHODS,
    DATASETS,
    EVAL_CONFIG,
    RESULTS_DIR,
)
from models import ModelManager, create_model_manager, ModelResponse
from prompts import (
    PromptFactory,
    PromptTemplate,
    SelfRefinePrompt,
    SelfConsistencyPrompt,
    LeastToMostPrompt,
)
from dataset import DatasetFactory, MathProblem
from metrics import EvaluationMetrics, calculate_metrics, AnswerExtractor, CEICalculator


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MathEvaluator:
    """
    Main evaluator for mathematical reasoning tasks.

    Evaluates models using different prompt methods on various datasets.
    """

    def __init__(
        self,
        model_manager: ModelManager = None,
        data_dir: str = None,
        results_dir: str = None,
        cei_config: Dict[str, Any] = None,
    ):
        """
        Initialize evaluator.

        Args:
            model_manager: ModelManager instance (created if None)
            data_dir: Directory for datasets
            results_dir: Directory for results
            cei_config: CEI calculator configuration
        """
        self.model_manager = model_manager or self._create_default_model_manager()
        self.data_dir = data_dir or Path(__file__).parent.parent / "data"
        self.results_dir = Path(results_dir or RESULTS_DIR)
        self.results_dir.mkdir(parents=True, exist_ok=True)

        self.cei_config = cei_config
        self.answer_extractor = AnswerExtractor()

        self.results: List[Dict[str, Any]] = []

    def _create_default_model_manager(self) -> ModelManager:
        """Create default model manager with configured models."""
        return create_model_manager(MODELS)

    def evaluate_problem(
        self,
        model_key: str,
        prompt_method: str,
        problem: MathProblem,
        prompt_template: PromptTemplate = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Evaluate a single problem.

        Args:
            model_key: Model key
            prompt_method: Prompt method name
            problem: MathProblem instance
            prompt_template: Pre-created prompt template
            **kwargs: Additional arguments

        Returns:
            Dictionary with evaluation results
        """
        if not problem.problem or not problem.problem.strip():
            raise ValueError(f"Empty problem text: {problem.id}")

        if not problem.answer or not str(problem.answer).strip():
            raise ValueError(f"Empty ground truth: {problem.id}")

        model = self.model_manager.get_model(model_key)

        # Get or create prompt template
        if prompt_template is None:
            prompt_template = PromptFactory.get_prompt(prompt_method)

        # Format messages based on prompt method
        messages = self._format_messages(
            prompt_template, problem, prompt_method, **kwargs
        )

        # Generate response (retry once if output looks like a loop)
        if hasattr(messages, 'content'):
            response = messages
        else:
            response = model.generate_with_retry(messages)

        need_retry = False
        if self._is_looping_response(response.content):
            need_retry = True
        if not response.content or not response.content.strip():
            need_retry = True
        if "<answer>" not in response.content.lower():
            need_retry = True
        if response.tokens_generated and response.tokens_generated >= int(EVAL_CONFIG["max_tokens"] * 0.98):
            need_retry = True

        if need_retry:
            # Skip retry for multi-step methods (self_refine, least_to_most)
            # as they already handle multi-step generation internally
            if prompt_method in ("self_refine", "least_to_most"):
                logger.warning(f"Bad/incomplete response for {problem.id}, but skipping retry for {prompt_method}")
            else:
                logger.warning(f"Bad/incomplete response for {problem.id}, retrying with concise instruction...")
                retry_messages = messages + [
                    {
                        "role": "user",
                        "content": "Your previous response was incomplete. Re-solve briefly. Output exactly <reasoning>...</reasoning><answer>...</answer>."
                    }
                ]
                retry_response = model.generate_with_retry(
                    retry_messages,
                    max_tokens=min(EVAL_CONFIG["max_tokens"], 768)
                )
                if retry_response.content and retry_response.content.strip():
                    response = retry_response

        # Extract and compare answer
        predicted_answer = self.answer_extractor.extract_number(response.content)
        ground_truth = self.answer_extractor.extract_number(problem.answer)

        correct = False
        if predicted_answer is not None and ground_truth is not None:
            correct = self.answer_extractor.compare_answers(
                str(predicted_answer), str(ground_truth)
            )

        return {
            "problem_id": problem.id,
            "problem": problem.problem,
            "ground_truth": problem.answer,
            "predicted_answer": predicted_answer,
            "response": response.content,
            "correct": correct,
            "response_length": response.response_length,
            "tokens_generated": response.tokens_generated,
            "tokens_per_second": response.tokens_per_second,
            "time_taken": response.time_taken,
        }

    @staticmethod
    def _is_looping_response(text: str) -> bool:
        """Detect repetitive/looping model output anywhere in the response."""
        import re

        if not text or len(text) < 40:
            return False
        # Find any 2-6 char unit repeating 10+ times consecutively (anywhere in text)
        if re.search(r"(.{2,6})\1{9,}", text):
            return True
        return False

    def _format_messages(
        self,
        prompt_template: PromptTemplate,
        problem: MathProblem,
        prompt_method: str,
        **kwargs,
    ) -> List[Dict[str, str]]:
        """
        Format messages for the given prompt method.

        Handles special cases for multi-step methods.
        """
        if prompt_method == "self_refine":
            # Self-refine requires multiple iterations
            return self._run_self_refine(prompt_template, problem)

        elif prompt_method == "self_consistency":
            # Self-consistency requires multiple samples
            return self._run_self_consistency(prompt_template, problem)

        elif prompt_method == "least_to_most":
            # Least-to-most requires decomposition
            return self._run_least_to_most(prompt_template, problem)

        elif prompt_method == "auto_cot":
            # Auto-CoT may use demonstrations
            return prompt_template.format(
                problem.problem,
                example_problems=kwargs.get("example_problems"),
                example_solutions=kwargs.get("example_solutions"),
            )

        else:
            # Standard CoT
            return prompt_template.format(
                problem.problem,
                use_few_shot=kwargs.get("use_few_shot", True)
            )

    def _run_self_refine(
        self, prompt_template: SelfRefinePrompt, problem: MathProblem
    ) -> List[Dict[str, str]]:
        """
        Run self-refine prompting.

        Returns messages for the final refined solution.
        """
        model = self.model_manager.get_model(list(self.model_manager.models.keys())[0])

        # Initial solution
        initial_messages = prompt_template.format(problem.problem, iteration=0)
        initial_response = model.generate_with_retry(initial_messages)

        # Feedback
        feedback_messages = prompt_template.format(
            problem.problem, iteration=1, previous_solution=initial_response.content
        )
        feedback_response = model.generate_with_retry(feedback_messages)

        # Refinement
        refine_messages = prompt_template.format(
            problem.problem, iteration=2, feedback=feedback_response.content
        )
        refine_response = model.generate_with_retry(refine_messages)

        return refine_response

    def _run_self_consistency(
        self, prompt_template: SelfConsistencyPrompt, problem: MathProblem
    ) -> List[Dict[str, str]]:
        """
        Run self-consistency prompting.

        Note: This returns messages for a single sample.
        The evaluator will call this multiple times.
        """
        # For self-consistency, we just return the first sample
        # The evaluate_dataset method will handle multiple samples
        return prompt_template.format(problem.problem, sample_idx=0)

    def _run_least_to_most(
        self, prompt_template: LeastToMostPrompt, problem: MathProblem
    ) -> List[Dict[str, str]]:
        """
        Run least-to-most prompting.

        Returns messages for solving with decomposition.
        """
        model = self.model_manager.get_model(list(self.model_manager.models.keys())[0])

        # Decomposition
        decomp_messages = prompt_template.format(problem.problem, stage="decompose")
        decomp_response = model.generate_with_retry(decomp_messages)

        # Solving
        solve_messages = prompt_template.format(
            problem.problem, stage="solve", sub_problems=decomp_response.content
        )
        solve_response = model.generate_with_retry(solve_messages) 
        return solve_response

    def evaluate_dataset(
        self,
        model_key: str,
        prompt_method: str,
        dataset_name: str,
        max_problems: int = None,
        save_intermediate: bool = True,
    ) -> EvaluationMetrics:
        """
        Evaluate a model on a dataset with a prompt method.

        Args:
            model_key: Model key
            prompt_method: Prompt method name
            dataset_name: Dataset name
            max_problems: Maximum problems to evaluate
            save_intermediate: Whether to save intermediate results

        Returns:
            EvaluationMetrics object
        """
        logger.info(f"Evaluating {model_key} with {prompt_method} on {dataset_name}")

        # Load dataset using config-defined source and split
        dataset_config = DATASETS.get(dataset_name, {})
        loader = DatasetFactory.get_loader(
            dataset_name,
            str(self.data_dir),
            max_samples=max_problems,
            source=dataset_config.get("source"),
            split=dataset_config.get("split"),
        )
        problems = loader.load()

        if not problems:
            logger.warning(f"No problems loaded from {dataset_name}")
            return EvaluationMetrics()

        # Get prompt template
        prompt_template = PromptFactory.get_prompt(prompt_method)

        # Evaluate each problem
        problem_results = []

        for problem in tqdm(
            problems, desc=f"{model_key}/{prompt_method}/{dataset_name}"
        ):
            try:
                use_few_shot = dataset_name == "gsm8k"

                result = self.evaluate_problem(
                    model_key,
                    prompt_method,
                    problem,
                    prompt_template,
                    use_few_shot=use_few_shot,
                )
                problem_results.append(result)

                # Save intermediate results
                if save_intermediate and EVAL_CONFIG["save_intermediate"]:
                    if len(problem_results) % EVAL_CONFIG["intermediate_interval"] == 0:
                        self._save_intermediate(
                            model_key, prompt_method, dataset_name, problem_results
                        )

            except Exception as e:
                logger.error(f"Error evaluating problem {problem.id}: {e}")
                problem_results.append(
                    {
                        "problem_id": problem.id,
                        "problem": problem.problem,
                        "ground_truth": problem.answer,
                        "predicted_answer": None,
                        "response": f"ERROR: {str(e)}",
                        "correct": False,
                        "response_length": 0,
                        "tokens_generated": 0,
                        "tokens_per_second": 0,
                        "time_taken": 0,
                    }
                )

        # Calculate metrics
        metrics = calculate_metrics(problem_results, self.cei_config)

        # Store result
        result_record = {
            "timestamp": datetime.now().isoformat(),
            "model": model_key,
            "prompt_method": prompt_method,
            "dataset": dataset_name,
            "metrics": metrics.to_dict(),
            "problem_results": problem_results,
        }
        self.results.append(result_record)

        # Save final results
        self._save_results(model_key, prompt_method, dataset_name, result_record)

        logger.info(
            f"Evaluation complete: Accuracy={metrics.accuracy:.2%}, "
            f"CEI={metrics.cei_score:.2f} (Grade {metrics.cei_grade})"
        )

        return metrics

    def run_full_evaluation(
        self,
        models: List[str] = None,
        prompt_methods: List[str] = None,
        datasets: List[str] = None,
        max_problems_per_dataset: int = None,
    ) -> Dict[str, EvaluationMetrics]:
        """
        Run full evaluation across models, methods, and datasets.

        Args:
            models: List of model keys (default: DEFAULT_TEST_MODELS)
            prompt_methods: List of prompt methods (default: DEFAULT_PROMPT_METHODS)
            datasets: List of dataset names (default: all)
            max_problems_per_dataset: Max problems per dataset

        Returns:
            Dictionary mapping evaluation keys to metrics
        """
        models = models or DEFAULT_TEST_MODELS
        prompt_methods = prompt_methods or DEFAULT_PROMPT_METHODS
        datasets = datasets or ["math_500", "gsm8k", "aime_2024"]
        max_problems = (
            max_problems_per_dataset
            if max_problems_per_dataset is not None
            else EVAL_CONFIG["max_problems_per_dataset"]
        )

        all_results = {}

        total_evals = len(models) * len(prompt_methods) * len(datasets)
        logger.info(f"Running {total_evals} evaluations...")

        for model in models:
            for method in prompt_methods:
                for dataset in datasets:
                    eval_key = f"{model}_{method}_{dataset}"

                    try:
                        metrics = self.evaluate_dataset(
                            model, method, dataset, max_problems
                        )
                        all_results[eval_key] = metrics
                    except Exception as e:
                        logger.error(f"Error in {eval_key}: {e}")
                        all_results[eval_key] = EvaluationMetrics()

        # Save summary
        self._save_summary(all_results)

        return all_results

    def _save_intermediate(
        self, model: str, method: str, dataset: str, results: List[Dict[str, Any]]
    ):
        """Save intermediate results."""
        filename = f"{model}_{method}_{dataset}_intermediate.json"
        filepath = self.results_dir / filename

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    def _save_results(
        self, model: str, method: str, dataset: str, result: Dict[str, Any]
    ):
        """Save final results."""
        filename = f"{model}_{method}_{dataset}_{datetime.now():%Y%m%d_%H%M%S}.json"
        filepath = self.results_dir / filename

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

        logger.info(f"Results saved to {filepath}")

    def _save_summary(self, all_results: Dict[str, EvaluationMetrics]):
        """Save evaluation summary."""
        summary = {"timestamp": datetime.now().isoformat(), "evaluations": {}}

        for key, metrics in all_results.items():
            summary["evaluations"][key] = metrics.to_dict()

        # Calculate model rankings
        model_scores = {}
        for key, metrics in all_results.items():
            parts = key.split("_")
            model = parts[0]
            if model not in model_scores:
                model_scores[model] = []
            model_scores[model].append(metrics.cei_score)

        summary["model_rankings"] = {
            model: {
                "avg_cei": sum(scores) / len(scores) if scores else 0,
                "max_cei": max(scores) if scores else 0,
            }
            for model, scores in model_scores.items()
        }

        # Sort by average CEI
        summary["model_rankings"] = dict(
            sorted(
                summary["model_rankings"].items(),
                key=lambda x: x[1]["avg_cei"],
                reverse=True,
            )
        )

        filepath = self.results_dir / f"summary_{datetime.now():%Y%m%d_%H%M%S}.json"
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        logger.info(f"Summary saved to {filepath}")

        # Print summary table
        self._print_summary(summary)

    def _print_summary(self, summary: Dict[str, Any]):
        """Print summary table."""
        print("\n" + "=" * 80)
        print("EVALUATION SUMMARY")
        print("=" * 80)

        print("\nModel Rankings (by average CEI score):")
        print("-" * 60)
        print(f"{'Model':<25} {'Avg CEI':<12} {'Max CEI':<12} {'Grade'}")
        print("-" * 60)

        for model, scores in summary["model_rankings"].items():
            avg_cei = scores["avg_cei"]
            max_cei = scores["max_cei"]

            # Determine grade
            if avg_cei >= 80:
                grade = "S"
            elif avg_cei >= 60:
                grade = "A"
            elif avg_cei >= 40:
                grade = "B"
            elif avg_cei >= 20:
                grade = "C"
            else:
                grade = "D"

            print(f"{model:<25} {avg_cei:<12.2f} {max_cei:<12.2f} {grade}")

        print("-" * 60)
        print("\nGrade Legend:")
        print("  S (80+): Excellent - High accuracy with high efficiency")
        print("  A (60-80): Good - Well balanced, production-ready")
        print("  B (40-60): Fair - Usable with optimization potential")
        print("  C (20-40): Poor - Marginally usable")
        print("  D (<20): Very Poor - Not recommended")
        print("=" * 80 + "\n")


class QuickTester:
    """Quick test runner for sanity checks."""

    def __init__(self, model_manager: ModelManager = None):
        self.model_manager = model_manager or create_model_manager(MODELS)

    def test_all_models(self, test_problem: str = None) -> Dict[str, bool]:
        """Test all registered models."""
        return self.model_manager.test_all_models(test_problem)

    def test_prompt_methods(
        self, model_key: str, problem: str = None
    ) -> Dict[str, str]:
        """Test all prompt methods with a model."""
        problem = problem or "What is 25 + 37?"

        results = {}
        model = self.model_manager.get_model(model_key)

        for method in PromptFactory.list_methods():
            try:
                prompt_template = PromptFactory.get_prompt(method)
                messages = prompt_template.format(problem)

                response = model.generate_with_retry(messages, max_tokens=256)
                results[method] = response.content[:200] + "..."

            except Exception as e:
                results[method] = f"ERROR: {str(e)}"

        return results
