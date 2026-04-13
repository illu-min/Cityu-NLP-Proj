"""
Prompt methods for mathematical reasoning evaluation.

Implements various prompting strategies:
1. Chain of Thought (CoT)
2. Self-Refine
3. Self-Consistency
4. Least-to-Most
5. Auto-CoT
"""

from typing import List, Dict, Any
import random


class PromptTemplate:
    """Base class for prompt templates."""

    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description

    def format(
        self, problem: str, use_few_shot: bool = True, **kwargs
    ) -> List[Dict[str, str]]:
        if not problem or not problem.strip():
            raise ValueError("Empty problem text passed to CoTPrompt.format().")

        messages = [{"role": "system", "content": self.system_prompt}]


class CoTPrompt(PromptTemplate):
    """
    Chain of Thought (CoT) Prompting

    Reference: Wei et al. (2022) - Chain-of-thought prompting elicits reasoning
    in large language models. NeurIPS 2022.
    """

    def __init__(self):
        super().__init__(
            name="Chain of Thought (CoT)",
            description="Step-by-step reasoning with explicit thinking process",
        )

        self.system_prompt = """You are an expert mathematical reasoning assistant.
When solving problems, think step by step and show your reasoning clearly.
Important: always compute a specific final number as your answer — do not leave any formula unsolved.
Use every number and condition stated in the problem — do not skip any multiplier or rate.
If the question asks for a total, sum or difference, make sure to compute that final assembly step.

CRITICAL INSTRUCTIONS FOR OUTPUT FORMAT:
1. You must put all your step-by-step reasoning inside <reasoning> tags.
2. After you finish reasoning, you must put ONLY your final, specific numerical answer inside <answer> tags. Do not put formulas, units, or extra text in the <answer> tag."""

        self.few_shot_examples = [
            {
                "problem": "Maria jogs 4 laps around the park every morning, 5 days a week. Each lap is 300 meters. How many total meters does she jog in a week?",
                "solution": """<reasoning>
Step 1: Maria jogs 4 laps per day for 5 days, so total laps = 4 × 5 = 20.
Step 2: Each lap is 300 meters, so total distance = 20 × 300 = 6000.
</reasoning>
<answer>6000</answer>""",
            },
            {
                "problem": "A store buys a coat for $60 and sells it at a 30% markup. A customer then uses a $5 coupon at checkout. How much does the customer pay?",
                "solution": """<reasoning>
Step 1: Markup = 0.30 × 60 = 18.
Step 2: Price before coupon = 60 + 18 = 78.
Step 3: Final price = 78 - 5 = 73.
</reasoning>
<answer>73</answer>""",
            },
        ]

    def format(
        self, problem: str, use_few_shot: bool = True, **kwargs
    ) -> List[Dict[str, str]]:
        """Format problem with CoT prompting."""
        messages = [{"role": "system", "content": self.system_prompt}]

        if use_few_shot:
            for example in self.few_shot_examples:
                messages.append({"role": "user", "content": example["problem"]})
                messages.append({"role": "assistant", "content": example["solution"]})

        messages.append(
            {"role": "user", "content": f"Solve this problem step by step:\n{problem}"}
        )

        return messages


class SelfRefinePrompt(PromptTemplate):
    """
    Self-Refine Prompting

    Reference: Madaan et al. (2024) - Self-refine: Iterative refinement with
    self-feedback. NeurIPS 2024.
    """

    def __init__(self):
        super().__init__(
            name="Self-Refine", description="Iterative refinement through self-feedback"
        )

        self.system_prompt = """You are a mathematical reasoning assistant.
Your task is to solve problems and then improve your solution through self-reflection."""

        self.initial_prompt = """Solve the following problem:
{problem}

Provide your solution with step-by-step reasoning."""

        self.feedback_prompt = """Review your previous solution:
{previous_solution}

Provide critical feedback on:
1. Are the calculations correct?
2. Is the reasoning logical?
3. Could the solution be improved?
4. Are there any errors or missed steps?

Feedback:"""

        self.refine_prompt = """Based on your feedback:
{feedback}

Improve your solution to the original problem:
{problem}

Provide the refined solution with step-by-step reasoning.

Refined Solution:"""

    def format_initial(self, problem: str) -> List[Dict[str, str]]:
        """Format initial solution request."""
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": self.initial_prompt.format(problem=problem)},
        ]

    def format_feedback(self, previous_solution: str) -> List[Dict[str, str]]:
        """Format feedback request."""
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "assistant", "content": previous_solution},
            {
                "role": "user",
                "content": self.feedback_prompt.format(
                    previous_solution=previous_solution
                ),
            },
        ]

    def format_refinement(self, problem: str, feedback: str) -> List[Dict[str, str]]:
        """Format refinement request."""
        return [
            {"role": "system", "content": self.system_prompt},
            {
                "role": "user",
                "content": self.refine_prompt.format(
                    problem=problem, feedback=feedback
                ),
            },
        ]

    def format(
        self,
        problem: str,
        iteration: int = 0,
        previous_solution: str = None,
        feedback: str = None,
        **kwargs,
    ) -> List[Dict[str, str]]:
        """Format problem for self-refine at given iteration."""
        if iteration == 0:
            return self.format_initial(problem)
        elif iteration == 1:
            return self.format_feedback(previous_solution)
        else:
            return self.format_refinement(problem, feedback)


class SelfConsistencyPrompt(PromptTemplate):
    """
    Self-Consistency Prompting

    Reference: Wang et al. (2022) - Self-consistency improves chain of thought
    reasoning in language models. arXiv:2203.11171.

    Note: As suggested in the hint, we set iteration number to 5.
    """

    def __init__(self, num_samples: int = 5):
        super().__init__(
            name="Self-Consistency",
            description="Multiple sampling with majority voting",
        )
        self.num_samples = num_samples

        self.system_prompt = """You are a mathematical reasoning assistant.
Solve problems step by step. Be thorough in your reasoning."""

    def format(
        self, problem: str, sample_idx: int = 0, **kwargs
    ) -> List[Dict[str, str]]:
        """
        Format problem for self-consistency sampling.

        Args:
            problem: The math problem
            sample_idx: Index of the sample (for diversity)
        """
        # Add slight variations to encourage diverse reasoning paths
        variations = [
            "Solve this problem step by step:",
            "Think through this problem carefully:",
            "Work through this problem methodically:",
            "Approach this problem systematically:",
            "Analyze and solve this problem:",
        ]

        prompt_prefix = variations[sample_idx % len(variations)]

        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": f"{prompt_prefix}\n{problem}"},
        ]

    def aggregate_answers(self, answers: List[str]) -> str:
        """
        Aggregate multiple answers using majority voting.

        Args:
            answers: List of answers from different samples

        Returns:
            Most common answer
        """
        from collections import Counter

        # Extract numerical answers
        extracted = [self._extract_number(ans) for ans in answers]
        extracted = [e for e in extracted if e is not None]

        if not extracted:
            return answers[0] if answers else ""

        # Majority voting
        counter = Counter(extracted)
        most_common = counter.most_common(1)[0][0]

        # Return the full answer that matches the most common numerical answer
        for ans in answers:
            if self._extract_number(ans) == most_common:
                return ans

        return answers[0]

    def _extract_number(self, text: str) -> float:
        """Extract numerical answer from text."""
        import re

        patterns = [
            r"<answer>\s*([\d,\.\-]+)\s*</answer>",
            r"[Tt]he answer is[:\s]+([\d,\.\-]+)",
            r"[Aa]nswer[:\s]+([\d,\.\-]+)",
        ]

        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                try:
                    return float(match.group(1).replace(",", ""))
                except ValueError:
                    continue

        # Fallback: find all numbers and take the last one
        numbers = re.findall(r"[\d,]+\.?\d*", text)
        if numbers:
            try:
                return float(numbers[-1].replace(",", ""))
            except ValueError:
                pass

        return None


class LeastToMostPrompt(PromptTemplate):
    """
    Least-to-Most Prompting

    Reference: Zhou et al. (2023) - Least-to-most prompting enables complex
    reasoning in large language models. ICLR 2023.
    """

    def __init__(self):
        super().__init__(
            name="Least-to-Most",
            description="Break complex problems into simpler sub-problems",
        )

        self.system_prompt = """You are a careful mathematical problem solver.

        Rules:
        1. Solve the problem accurately and briefly.
        2. Use at most 4 short reasoning steps.
        3. Put all reasoning inside <reasoning>...</reasoning>.
        4. Put only the final exact answer inside <answer>...</answer>.
        5. Preserve the exact form required by the problem:
           - fractions like 14/3
           - radicals like 3sqrt(13) or 3\\sqrt{13}
           - pi expressions like -pi/6 or -\\frac{\\pi}{6}
           - coordinates like (3, pi/2)
           - complex numbers like 6+9i
           - polynomial or expression answers if required
           - multiple answers separated exactly as the problem requests
        6. Do not include units or explanation inside <answer>.
        7. Do not repeat the problem."""

        self.decomposition_prompt = """Break down the following problem into simpler sub-problems:

Problem: {problem}

List the sub-problems that need to be solved, from simplest to most complex.
Format your response as:
Sub-problem 1: [description]
Sub-problem 2: [description]
..."""

        self.solving_prompt = """Now solve each sub-problem step by step:

Original Problem: {problem}

{sub_problems}

Solve each sub-problem and then provide the final answer to the original problem."""

    def format_decomposition(self, problem: str) -> List[Dict[str, str]]:
        """Format problem decomposition request."""
        return [
            {"role": "system", "content": self.system_prompt},
            {
                "role": "user",
                "content": self.decomposition_prompt.format(problem=problem),
            },
        ]

    def format_solving(self, problem: str, sub_problems: str) -> List[Dict[str, str]]:
        """Format sub-problem solving request."""
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "assistant", "content": sub_problems},
            {
                "role": "user",
                "content": self.solving_prompt.format(
                    problem=problem, sub_problems=sub_problems
                ),
            },
        ]

    def format(
        self, problem: str, stage: str = "decompose", sub_problems: str = None, **kwargs
    ) -> List[Dict[str, str]]:
        """
        Format problem for least-to-most prompting.

        Args:
            problem: The math problem
            stage: 'decompose' or 'solve'
            sub_problems: Previously decomposed sub-problems (for solve stage)
        """
        if stage == "decompose":
            return self.format_decomposition(problem)
        else:
            return self.format_solving(problem, sub_problems)


class AutoCoTPrompt(PromptTemplate):
    """
    Automatic Chain of Thought (Auto-CoT) Prompting

    Reference: Zhang et al. (2022) - Automatic chain of thought prompting in
    large language models. arXiv:2210.03493.
    """

    def __init__(self):
        super().__init__(
            name="Auto-CoT",
            description="Automatically generated chain-of-thought demonstrations",
        )

        self.system_prompt = """You are a mathematical reasoning assistant.
Analyze the problem type and provide step-by-step reasoning appropriate to that type."""

        self.demonstration_prompt = """Given the following problems and their solutions, 
understand the reasoning pattern:

{demonstrations}

Now solve the new problem using a similar reasoning approach."""

    def generate_demonstrations(
        self, problems: List[str], solutions: List[str], k: int = 3
    ) -> str:
        """
        Generate demonstrations from similar problems.

        Args:
            problems: List of example problems
            solutions: List of example solutions
            k: Number of demonstrations to use

        Returns:
            Formatted demonstrations string
        """
        # Randomly select k demonstrations
        indices = random.sample(range(len(problems)), min(k, len(problems)))

        demos = []
        for idx in indices:
            demos.append(f"Problem: {problems[idx]}\nSolution: {solutions[idx]}\n")

        return "\n".join(demos)

    def format(
        self,
        problem: str,
        demonstrations: str = None,
        example_problems: List[str] = None,
        example_solutions: List[str] = None,
        **kwargs,
    ) -> List[Dict[str, str]]:
        """
        Format problem with Auto-CoT prompting.

        Args:
            problem: The math problem
            demonstrations: Pre-formatted demonstrations (optional)
            example_problems: List of example problems for auto-generation
            example_solutions: List of example solutions
        """
        messages = [{"role": "system", "content": self.system_prompt}]

        if demonstrations:
            content = self.demonstration_prompt.format(demonstrations=demonstrations)
            content += f"\n\nNew Problem: {problem}\nSolution:"
            messages.append({"role": "user", "content": content})
        elif example_problems and example_solutions:
            demos = self.generate_demonstrations(example_problems, example_solutions)
            content = self.demonstration_prompt.format(demonstrations=demos)
            content += f"\n\nNew Problem: {problem}\nSolution:"
            messages.append({"role": "user", "content": content})
        else:
            # Fallback to simple CoT
            messages.append(
                {"role": "user", "content": f"Solve step by step:\n{problem}"}
            )

        return messages


# =============================================================================
# Prompt Factory
# =============================================================================


class PromptFactory:
    """Factory for creating prompt templates."""

    _prompts = {
        "cot": CoTPrompt,
        "self_refine": SelfRefinePrompt,
        "self_consistency": SelfConsistencyPrompt,
        "least_to_most": LeastToMostPrompt,
        "auto_cot": AutoCoTPrompt,
    }

    @classmethod
    def get_prompt(cls, method: str, **kwargs) -> PromptTemplate:
        """
        Get a prompt template by method name.

        Args:
            method: Prompt method name
            **kwargs: Additional arguments for the prompt constructor

        Returns:
            PromptTemplate instance
        """
        if method not in cls._prompts:
            raise ValueError(
                f"Unknown prompt method: {method}. "
                f"Available: {list(cls._prompts.keys())}"
            )

        return cls._prompts[method](**kwargs)

    @classmethod
    def list_methods(cls) -> List[str]:
        """List available prompt methods."""
        return list(cls._prompts.keys())
