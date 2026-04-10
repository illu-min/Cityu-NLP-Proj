"""
Dataset loaders for mathematical reasoning evaluation.

Supports:
- MATH-500
- GSM8K (Test Set)
- AIME 2024
"""

import os
import json
import re
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from abc import ABC, abstractmethod


@dataclass
class MathProblem:
    """Data class for a math problem."""

    id: str
    problem: str
    answer: str
    solution: Optional[str] = None
    level: Optional[str] = None
    type: Optional[str] = None
    source: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "problem": self.problem,
            "answer": self.answer,
            "solution": self.solution,
            "level": self.level,
            "type": self.type,
            "source": self.source,
        }


class DatasetLoader(ABC):
    """Abstract base class for dataset loaders."""

    def __init__(self, data_dir: str, max_samples: Optional[int] = None):
        self.data_dir = data_dir
        self.max_samples = max_samples
        self.problems: List[MathProblem] = []

    @abstractmethod
    def load(self) -> List[MathProblem]:
        """Load the dataset."""
        pass

    def get_problems(self) -> List[MathProblem]:
        """Get loaded problems."""
        if not self.problems:
            self.load()
        return self.problems

    def __len__(self) -> int:
        """Get number of problems."""
        return len(self.get_problems())

    def __getitem__(self, idx: int) -> MathProblem:
        """Get problem by index."""
        return self.get_problems()[idx]


class MATH500Loader(DatasetLoader):
    """
    Loader for MATH-500 dataset.

    The MATH dataset contains challenging competition mathematics problems.
    We'll use the competition_math dataset from HuggingFace.
    """

    def __init__(
        self,
        data_dir: str,
        max_samples: Optional[int] = None,
        source: Optional[str] = None,
        split: str = "test",
    ):
        super().__init__(data_dir, max_samples)
        self.split = split
        self.dataset_name = source or "hendrycks/competition_math"

    def load(self) -> List[MathProblem]:
        """Load MATH-500 dataset."""
        try:
            from datasets import load_dataset

            print(f"Loading MATH dataset ({self.split} split)...")
            dataset = load_dataset(self.dataset_name, split=self.split)

            # Filter to 500 samples if needed
            if self.max_samples:
                dataset = dataset.select(range(min(self.max_samples, len(dataset))))

            self.problems = []
            for idx, item in enumerate(dataset):
                problem = MathProblem(
                    id=f"math_{idx}",
                    problem=item["problem"],
                    answer=self._extract_answer(item["solution"]),
                    solution=item["solution"],
                    level=item.get("level", "unknown"),
                    type=item.get("type", "unknown"),
                    source="MATH-500",
                )
                self.problems.append(problem)

            print(f"Loaded {len(self.problems)} problems from MATH dataset")

        except Exception as e:
            print(f"Error loading MATH dataset: {e}")
            print("Falling back to mock data...")
            self.problems = self._load_mock_data()

        return self.problems

    def _extract_answer(self, solution: str) -> str:
        """Extract the final answer from solution."""
        # Look for boxed answer
        boxed_match = re.search(r"\\boxed\{([^}]+)\}", solution)
        if boxed_match:
            return boxed_match.group(1).strip()

        # Look for "the answer is" pattern
        answer_match = re.search(r"[Tt]he answer is[:\s]+([^\.\n]+)", solution)
        if answer_match:
            return answer_match.group(1).strip()

        # Return last line as fallback
        lines = [l.strip() for l in solution.split("\n") if l.strip()]
        return lines[-1] if lines else ""

    def _load_mock_data(self) -> List[MathProblem]:
        """Load mock data for testing."""
        mock_problems = [
            {
                "problem": "Find the value of x that satisfies $\\frac{\\sqrt{3x+5}}{\\sqrt{6x+5}}=\\frac{\\sqrt{5}}{3}$.",
                "solution": "Squaring both sides: $\\frac{3x+5}{6x+5}=\\frac{5}{9}$. Cross-multiplying: $9(3x+5)=5(6x+5)$. Expanding: $27x+45=30x+25$. Solving: $3x=20$, so $x=\\frac{20}{3}$. The answer is \\boxed{\\frac{20}{3}}.",
                "level": "Level 3",
                "type": "Algebra",
            },
            {
                "problem": "What is the sum of all positive integers n such that $\\frac{n+18}{n}$ is an integer?",
                "solution": "We have $\\frac{n+18}{n}=1+\\frac{18}{n}$. For this to be an integer, n must divide 18. The divisors of 18 are 1, 2, 3, 6, 9, 18. Sum = 1+2+3+6+9+18 = 39. The answer is \\boxed{39}.",
                "level": "Level 2",
                "type": "Number Theory",
            },
        ]

        problems = []
        for idx, item in enumerate(mock_problems):
            problems.append(
                MathProblem(
                    id=f"math_mock_{idx}",
                    problem=item["problem"],
                    answer=self._extract_answer(item["solution"]),
                    solution=item["solution"],
                    level=item["level"],
                    type=item["type"],
                    source="MATH-500 (Mock)",
                )
            )

        return problems


class GSM8KLoader(DatasetLoader):
    """
    Loader for GSM8K dataset.

    GSM8K contains grade school math word problems.
    """

    def __init__(
        self,
        data_dir: str,
        max_samples: Optional[int] = None,
        source: Optional[str] = None,
        split: str = "test",
    ):
        super().__init__(data_dir, max_samples)
        self.split = split
        self.dataset_name = source or "openai/gsm8k"

    def load(self) -> List[MathProblem]:
        """Load GSM8K dataset."""
        try:
            from datasets import load_dataset

            print(f"Loading GSM8K dataset ({self.split} split)...")
            dataset = load_dataset(self.dataset_name, "main", split=self.split)

            if self.max_samples:
                dataset = dataset.select(range(min(self.max_samples, len(dataset))))

            self.problems = []
            for idx, item in enumerate(dataset):
                problem = MathProblem(
                    id=f"gsm8k_{idx}",
                    problem=item["question"],
                    answer=self._extract_answer(item["answer"]),
                    solution=item["answer"],
                    level="grade_school",
                    type="word_problem",
                    source="GSM8K",
                )
                self.problems.append(problem)

            print(f"Loaded {len(self.problems)} problems from GSM8K dataset")

        except Exception as e:
            print(f"Error loading GSM8K dataset: {e}")
            print("Falling back to mock data...")
            self.problems = self._load_mock_data()

        return self.problems

    def _extract_answer(self, answer_text: str) -> str:
        """Extract numerical answer from GSM8K answer format."""
        # GSM8K answers end with "#### <number>"
        match = re.search(r"####\s*([\d,]+\.?\d*)", answer_text)
        if match:
            return match.group(1).replace(",", "")

        # Fallback: find last number
        numbers = re.findall(r"[\d,]+\.?\d*", answer_text)
        if numbers:
            return numbers[-1].replace(",", "")

        return ""

    def _load_mock_data(self) -> List[MathProblem]:
        """Load mock data for testing."""
        mock_problems = [
            {
                "question": "Janet buys a multi-flavor pack of cheese sticks. 15 of the sticks are cheddar, 30 are mozzarella, and 45 are pepperjack. If Janet picks a cheese stick at random, what is the percentage chance it will be pepperjack?",
                "answer": "First, find the total number of cheese sticks: 15 + 30 + 45 = 90. Then, calculate the percentage of pepperjack: (45 / 90) * 100 = 50%. #### 50",
            },
            {
                "question": "Roger has 5 tennis balls. He buys 2 more cans of tennis balls. Each can has 3 tennis balls. How many tennis balls does he have now?",
                "answer": "Roger starts with 5 tennis balls. He buys 2 cans with 3 balls each, so 2 * 3 = 6 balls. Total: 5 + 6 = 11. #### 11",
            },
            {
                "question": "A baker has 15 cupcakes. She sells 7 cupcakes and then makes 12 more. How many cupcakes does she have?",
                "answer": "The baker starts with 15 cupcakes. After selling 7, she has 15 - 7 = 8 cupcakes. After making 12 more, she has 8 + 12 = 20 cupcakes. #### 20",
            },
        ]

        problems = []
        for idx, item in enumerate(mock_problems):
            problems.append(
                MathProblem(
                    id=f"gsm8k_mock_{idx}",
                    problem=item["question"],
                    answer=self._extract_answer(item["answer"]),
                    solution=item["answer"],
                    level="grade_school",
                    type="word_problem",
                    source="GSM8K (Mock)",
                )
            )

        return problems


class AIME2024Loader(DatasetLoader):
    """
    Loader for AIME 2024 dataset.

    AIME (American Invitational Mathematics Examination) problems.
    Since this is a recent competition, we'll use manually collected problems.
    """

    def __init__(
        self,
        data_dir: str,
        max_samples: Optional[int] = None,
        source: Optional[str] = None,
        split: Optional[str] = None,
    ):
        super().__init__(data_dir, max_samples)
        self.source = source
        self.split = split or "train"
        self.data_file = os.path.join(data_dir, "aime_2024.json")

    def load(self) -> List[MathProblem]:
        """Load AIME 2024 dataset."""
        # If a local JSON file exists, prefer it.
        if os.path.exists(self.data_file):
            try:
                with open(self.data_file, "r", encoding="utf-8") as f:
                    data = json.load(f)

                self.problems = []
                for idx, item in enumerate(data.get("problems", [])):
                    problem = MathProblem(
                        id=f"aime2024_{idx}",
                        problem=item["problem"],
                        answer=str(item["answer"]),
                        solution=item.get("solution"),
                        level="AIME",
                        type=item.get("type", "competition"),
                        source="AIME 2024",
                    )
                    self.problems.append(problem)

                print(f"Loaded {len(self.problems)} problems from AIME 2024 local file")
                return self.problems

            except Exception as e:
                print(f"Error loading AIME 2024 file: {e}")

        # Fall back to Hugging Face source if provided
        if self.source:
            try:
                from datasets import load_dataset

                print(
                    f"Loading AIME 2024 dataset from {self.source} ({self.split} split)..."
                )
                dataset = load_dataset(self.source, split=self.split)
                if self.max_samples:
                    dataset = dataset.select(range(min(self.max_samples, len(dataset))))

                self.problems = []
                for idx, item in enumerate(dataset):
                    problem_text = str(
                        item.get("Problem")
                        or item.get("problem")
                        or item.get("question")
                        or item.get("prompt")
                        or ""
                    ).strip()

                    answer_text = str(
                        item.get("Answer")
                        or item.get("answer")
                        or item.get("ground_truth")
                        or item.get("final_answer")
                        or ""
                    ).strip()

                    solution_text = str(
                        item.get("Solution") or item.get("solution") or ""
                    ).strip()

                    problem_id = str(
                        item.get("ID") or item.get("id") or f"aime2024_{idx}"
                    ).strip()

                    problem = MathProblem(
                        id=problem_id,
                        problem=problem_text,
                        answer=answer_text,
                        solution=solution_text,
                        level="AIME",
                        type=item.get("type", "competition"),
                        source="AIME 2024",
                    )
                    self.problems.append(problem)

                print(f"Loaded {len(self.problems)} problems from AIME 2024 source")
                return self.problems
            except Exception as e:
                print(f"Error loading AIME 2024 source {self.source}: {e}")

        # Use mock data
        print("Using AIME 2024 mock data...")
        self.problems = self._load_mock_data()
        return self.problems

    def _load_mock_data(self) -> List[MathProblem]:
        """Load mock AIME 2024 problems."""
        mock_problems = [
            {
                "problem": "Find the number of ordered triples of positive integers (a, b, c) such that a + b + c = 20 and gcd(a, b, c) = 1.",
                "answer": "102",
                "solution": "Using generating functions and inclusion-exclusion...",
                "type": "Combinatorics",
            },
            {
                "problem": "Let ABC be a triangle with AB = 13, BC = 14, and CA = 15. Let D be the foot of the altitude from A to BC. Find the length of AD.",
                "answer": "12",
                "solution": "Using Heron's formula...",
                "type": "Geometry",
            },
            {
                "problem": "Find the sum of all positive integers n such that n^2 - 19n + 99 is a perfect square.",
                "answer": "38",
                "solution": "Let n^2 - 19n + 99 = k^2...",
                "type": "Number Theory",
            },
        ]

        problems = []
        for idx, item in enumerate(mock_problems):
            problems.append(
                MathProblem(
                    id=f"aime2024_mock_{idx}",
                    problem=item["problem"],
                    answer=item["answer"],
                    solution=item.get("solution"),
                    level="AIME",
                    type=item["type"],
                    source="AIME 2024 (Mock)",
                )
            )

        return problems

    def save_problems(self, problems: List[Dict[str, Any]]):
        """Save AIME problems to file."""
        os.makedirs(os.path.dirname(self.data_file), exist_ok=True)
        with open(self.data_file, "w", encoding="utf-8") as f:
            json.dump({"problems": problems}, f, indent=2, ensure_ascii=False)


# =============================================================================
# Dataset Factory
# =============================================================================


class DatasetFactory:
    """Factory for creating dataset loaders."""

    _loaders = {
        "math_500": MATH500Loader,
        "gsm8k": GSM8KLoader,
        "aime_2024": AIME2024Loader,
    }

    @classmethod
    def get_loader(
        cls,
        dataset_name: str,
        data_dir: str,
        max_samples: Optional[int] = None,
        source: Optional[str] = None,
        split: Optional[str] = None,
        **kwargs,
    ) -> DatasetLoader:
        """
        Get a dataset loader by name.

        Args:
            dataset_name: Name of the dataset
            data_dir: Directory for dataset storage
            max_samples: Maximum number of samples to load
            source: Optional dataset source or local path
            split: Optional dataset split
            **kwargs: Additional arguments for the loader

        Returns:
            DatasetLoader instance
        """
        if dataset_name not in cls._loaders:
            raise ValueError(
                f"Unknown dataset: {dataset_name}. "
                f"Available: {list(cls._loaders.keys())}"
            )

        return cls._loaders[dataset_name](
            data_dir, max_samples, source=source, split=split, **kwargs
        )

    @classmethod
    def list_datasets(cls) -> List[str]:
        """List available datasets."""
        return list(cls._loaders.keys())

    @classmethod
    def load_all(
        cls,
        data_dir: str,
        max_samples: Optional[int] = None,
        datasets: Optional[List[str]] = None,
    ) -> Dict[str, List[MathProblem]]:
        """
        Load multiple datasets.

        Args:
            data_dir: Directory for dataset storage
            max_samples: Maximum samples per dataset
            datasets: List of dataset names to load (None = all)

        Returns:
            Dictionary mapping dataset names to problem lists
        """
        if datasets is None:
            datasets = cls.list_datasets()

        results = {}
        for name in datasets:
            try:
                loader = cls.get_loader(name, data_dir, max_samples)
                results[name] = loader.load()
            except Exception as e:
                print(f"Error loading {name}: {e}")
                results[name] = []

        return results
