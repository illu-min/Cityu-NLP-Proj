"""
Metrics and Performance Index calculation for mathematical reasoning evaluation.

Implements:
1. Accuracy metrics
2. Response length metrics
3. Comprehensive Efficiency Index (CEI)
4. Token speed metrics
"""

import re
import math
import logging
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from collections import defaultdict


@dataclass
class EvaluationMetrics:
    """Data class for storing evaluation metrics."""
    # Basic metrics
    total_problems: int = 0
    correct_answers: int = 0
    accuracy: float = 0.0
    
    # Response metrics
    total_response_length: int = 0
    avg_response_length: float = 0.0
    
    # Time metrics
    total_time: float = 0.0
    avg_time_per_problem: float = 0.0
    
    # Token metrics (if available)
    total_tokens_generated: int = 0
    avg_tokens_per_problem: float = 0.0
    tokens_per_second: float = 0.0
    
    # CEI Score
    cei_score: float = 0.0
    cei_grade: str = 'D'
    
    # Detailed results
    problem_results: List[Dict[str, Any]] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'total_problems': self.total_problems,
            'correct_answers': self.correct_answers,
            'accuracy': self.accuracy,
            'total_response_length': self.total_response_length,
            'avg_response_length': self.avg_response_length,
            'total_time': self.total_time,
            'avg_time_per_problem': self.avg_time_per_problem,
            'total_tokens_generated': self.total_tokens_generated,
            'avg_tokens_per_problem': self.avg_tokens_per_problem,
            'tokens_per_second': self.tokens_per_second,
            'cei_score': self.cei_score,
            'cei_grade': self.cei_grade,
        }


logger = logging.getLogger(__name__)

class AnswerExtractor:
    """
    Final and Robust Answer Extractor for Mathematical Reasoning.

    This class handles the extraction and comparison of numerical answers,
    providing multiple fallback strategies for small models (1.5B) that
    may not follow formatting instructions strictly.
    """

    @staticmethod
    def extract_number(text: str) -> str:
        """
        Public entry point required by MathEvaluator.
        Directly redirects to the main extraction logic.
        """
        return AnswerExtractor.extract_answer(text)

    @staticmethod
    def extract_answer(text: str) -> str:
        """
        Extracts the numerical answer from the model's raw response.

        Strategy Hierarchy:
        1. LaTeX \boxed{} (Highest priority)
        2. Known conclusion markers (e.g., "The answer is", "####")
        3. Trailing numerical value (Fallback for inconsistent models)
        """
        if not text or not isinstance(text, str):
            return ""

        # --- Pre-processing ---
        # 1. Remove thousand separators (e.g., "1,200" -> "1200")
        processed_text = re.sub(r'(?<=\d),(?=\d)', '', text)
        # 2. Remove common formatting/currency symbols
        processed_text = processed_text.replace('$', '').replace('¥', '').replace('USD', '')

        # --- Strategy 1: LaTeX \boxed{...} ---
        # Matches the last boxed item in the thought chain
        boxed_matches = re.findall(r'\\boxed\{((?:[^{}]|{[^{}]*})*)\}', processed_text)
        if boxed_matches:
            return AnswerExtractor.clean_result(boxed_matches[-1])

        # --- Strategy 2: Conclusion Markers ---
        # Matches common phrases used by various models (Qwen, DeepSeek, etc.)
        markers = [
            r'[Tt]he answer is[:\s]*([-+]?\d*\.?\d+)',
            r'[Ff]inal [Aa]nswer[:\s]*([-+]?\d*\.?\d+)',
            r'####\s*([-+]?\d*\.?\d+)',
            r'ans[:\s]*([-+]?\d*\.?\d+)',
            r'[答结]案是[:\s]*([-+]?\d*\.?\d+)'
        ]
        for pattern in markers:
            marker_match = re.findall(pattern, processed_text)
            if marker_match:
                return AnswerExtractor.clean_result(marker_match[-1])

        # --- Strategy 3: Last Number Fallback ---
        # Extract the very last numerical value found in the string.
        # This is highly effective for 1.5B models that fail to use markers.
        all_numbers = re.findall(r'[-+]?\d*\.?\d+', processed_text)
        if all_numbers:
            return AnswerExtractor.clean_result(all_numbers[-1])

        return ""

    @staticmethod
    def clean_result(result: str) -> str:
        """
        Cleans the extracted string to ensure a pure numerical string is returned.
        """
        if not result:
            return ""

        result = result.strip()
        # Remove units and non-numeric characters (keep decimal points and signs)
        result = re.sub(r'[\s%％kmg元个只次]', '', result)

        # Handle cases like "x=11"
        if '=' in result:
            result = result.split('=')[-1]

        # Ensure only the numeric part is returned
        final_num_match = re.search(r'[-+]?\d*\.?\d+', result)
        return final_num_match.group(0) if final_num_match else result.strip()

    @staticmethod
    def compare_answers(model_output: str, gold_answer: str) -> bool:
        """
        The critical decision method called by MathEvaluator.
        Compares the model's output against the ground truth.
        """
        extracted = AnswerExtractor.extract_answer(model_output)
        # Also clean the gold answer to ensure consistency
        target = AnswerExtractor.extract_answer(gold_answer)

        if not extracted or not target:
            return False

        try:
            # Numerical comparison to handle "11" vs "11.0"
            return abs(float(extracted) - float(target)) < 1e-6
        except (ValueError, TypeError):
            # Fallback to string-based exact match
            return extracted.strip().lower() == target.strip().lower()

class CEICalculator:
    """
    Comprehensive Efficiency Index (CEI) Calculator.
    
    CEI measures the balance between performance (accuracy) and efficiency
    (speed, resource usage) for small parameter models.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize CEI calculator.
        
        Args:
            config: Configuration dictionary with keys:
                - speed_cap: Speed normalization factor (default: 10)
                - speed_max_bonus: Maximum speed bonus (default: 5)
                - ref_response_length: Reference response length (default: 100)
                - ref_time_per_problem: Reference time per problem (default: 5)
                - grade_thresholds: Grade thresholds dict
        """
        self.config = config or {}
        self.speed_cap = self.config.get('speed_cap', 10)
        self.speed_max_bonus = self.config.get('speed_max_bonus', 5)
        self.ref_response_length = self.config.get('ref_response_length', 100)
        self.ref_time_per_problem = self.config.get('ref_time_per_problem', 5)
        self.grade_thresholds = self.config.get('grade_thresholds', {
            'S': 80, 'A': 60, 'B': 40, 'C': 20, 'D': 0
        })
    
    def calculate(self, metrics: EvaluationMetrics) -> Tuple[float, str]:
        """
        Calculate CEI score and grade.
        
        Formula:
        CEI_Score = (Accuracy × 100) × Speed_Efficiency / Resource_Cost
        
        Where:
        - Speed_Efficiency = min(Tokens_Per_Second / speed_cap, speed_max_bonus)
        - Resource_Cost = (Avg_Response_Length / ref_response_length) × 
                          (Avg_Time / ref_time_per_problem)
        
        Args:
            metrics: Evaluation metrics
            
        Returns:
            Tuple of (CEI score, grade)
        """
        if metrics.total_problems == 0:
            return 0.0, 'D'
        
        # Base accuracy score (0-100)
        accuracy_score = metrics.accuracy * 100
        
        # Speed efficiency factor
        if metrics.tokens_per_second > 0:
            speed_efficiency = min(
                metrics.tokens_per_second / self.speed_cap,
                self.speed_max_bonus
            )
        else:
            # Fallback: use response time
            if metrics.avg_time_per_problem > 0:
                # Approximate tokens per second (assuming ~4 chars per token)
                approx_tokens_per_sec = (metrics.avg_response_length / 4) / metrics.avg_time_per_problem
                speed_efficiency = min(approx_tokens_per_sec / self.speed_cap, self.speed_max_bonus)
            else:
                speed_efficiency = 1.0
        
        # Resource cost factor
        length_factor = max(metrics.avg_response_length / self.ref_response_length, 0.5)
        time_factor = max(metrics.avg_time_per_problem / self.ref_time_per_problem, 0.5)
        resource_cost = length_factor * time_factor
        
        # Calculate CEI score
        cei_score = (accuracy_score * speed_efficiency) / resource_cost
        
        # Determine grade
        grade = self._get_grade(cei_score)
        
        return cei_score, grade
    
    def _get_grade(self, score: float) -> str:
        """Get grade based on score."""
        for grade, threshold in sorted(self.grade_thresholds.items(), 
                                       key=lambda x: x[1], reverse=True):
            if score >= threshold:
                return grade
        return 'D'
    
    def get_grade_description(self, grade: str) -> str:
        """Get description for a grade."""
        descriptions = {
            'S': 'Excellent - High accuracy with high speed and low resource usage',
            'A': 'Good - Well balanced, suitable for production',
            'B': 'Fair - Usable but has room for optimization',
            'C': 'Poor - Marginally usable, requires trade-offs',
            'D': 'Very Poor - Not recommended due to accuracy or efficiency issues',
        }
        return descriptions.get(grade, 'Unknown')


class MetricsAggregator:
    """Aggregate metrics across multiple evaluations."""
    
    def __init__(self):
        self.results: Dict[str, List[EvaluationMetrics]] = defaultdict(list)
    
    def add_result(self, model: str, prompt_method: str, 
                   dataset: str, metrics: EvaluationMetrics):
        """Add a result."""
        key = f"{model}_{prompt_method}_{dataset}"
        self.results[key].append(metrics)
    
    def get_summary(self) -> Dict[str, Any]:
        """Get summary of all results."""
        summary = {}
        
        for key, metrics_list in self.results.items():
            if not metrics_list:
                continue
            
            # Aggregate metrics
            total_problems = sum(m.total_problems for m in metrics_list)
            correct_answers = sum(m.correct_answers for m in metrics_list)
            
            summary[key] = {
                'total_problems': total_problems,
                'accuracy': correct_answers / total_problems if total_problems > 0 else 0,
                'avg_response_length': sum(m.avg_response_length for m in metrics_list) / len(metrics_list),
                'avg_time_per_problem': sum(m.avg_time_per_problem for m in metrics_list) / len(metrics_list),
                'avg_tokens_per_second': sum(m.tokens_per_second for m in metrics_list) / len(metrics_list),
                'avg_cei_score': sum(m.cei_score for m in metrics_list) / len(metrics_list),
            }
        
        return summary
    
    def compare_models(self) -> Dict[str, Dict[str, Any]]:
        """Compare models across all evaluations."""
        model_scores: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        
        for key, metrics_list in self.results.items():
            model = key.split('_')[0]
            for m in metrics_list:
                model_scores[model].append({
                    'accuracy': m.accuracy,
                    'cei_score': m.cei_score,
                    'cei_grade': m.cei_grade,
                    'avg_time': m.avg_time_per_problem,
                    'avg_length': m.avg_response_length,
                })
        
        comparison = {}
        for model, scores in model_scores.items():
            comparison[model] = {
                'avg_accuracy': sum(s['accuracy'] for s in scores) / len(scores),
                'avg_cei_score': sum(s['cei_score'] for s in scores) / len(scores),
                'avg_time': sum(s['avg_time'] for s in scores) / len(scores),
                'avg_length': sum(s['avg_length'] for s in scores) / len(scores),
                'best_grade': max(set(s['cei_grade'] for s in scores), 
                                 key=lambda g: {'S': 5, 'A': 4, 'B': 3, 'C': 2, 'D': 1}.get(g, 0)),
            }
        
        return comparison


def calculate_metrics(problem_results: List[Dict[str, Any]], 
                      cei_config: Optional[Dict[str, Any]] = None) -> EvaluationMetrics:
    """
    Calculate metrics from problem results.
    
    Args:
        problem_results: List of problem result dictionaries
        cei_config: CEI calculator configuration
        
    Returns:
        EvaluationMetrics object
    """
    metrics = EvaluationMetrics()
    
    if not problem_results:
        return metrics
    
    metrics.total_problems = len(problem_results)
    metrics.correct_answers = sum(1 for r in problem_results if r.get('correct', False))
    metrics.accuracy = metrics.correct_answers / metrics.total_problems
    
    # Response length
    lengths = [r.get('response_length', 0) for r in problem_results]
    metrics.total_response_length = sum(lengths)
    metrics.avg_response_length = sum(lengths) / len(lengths) if lengths else 0
    
    # Time metrics
    times = [r.get('time_taken', 0) for r in problem_results]
    metrics.total_time = sum(times)
    metrics.avg_time_per_problem = sum(times) / len(times) if times else 0
    
    # Token metrics (if available)
    tokens = [r.get('tokens_generated', 0) for r in problem_results]
    if any(tokens):
        metrics.total_tokens_generated = sum(tokens)
        metrics.avg_tokens_per_problem = sum(tokens) / len(tokens) if tokens else 0
        if metrics.total_time > 0:
            metrics.tokens_per_second = sum(tokens) / metrics.total_time
    
    # Calculate CEI
    cei_calc = CEICalculator(cei_config)
    metrics.cei_score, metrics.cei_grade = cei_calc.calculate(metrics)
    
    metrics.problem_results = problem_results
    
    return metrics
