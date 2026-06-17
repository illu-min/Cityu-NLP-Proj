"""
Configuration file for Mathematical Reasoning Evaluation.
"""

import os

# =============================================================================
# Ollama API Configuration
# =============================================================================
OLLAMA_BASE_URL = 'https://ollama.lzysnas.top/v1'
OLLAMA_API_KEY = 'sk-2rG57sK9pQM8xJ3ztB7n'

# Default headers to avoid Cloudflare blocking
DEFAULT_HEADERS = {"User-Agent": "Mozilla/5.0"}

# =============================================================================
# Available Models (from ollama list)
# =============================================================================
MODELS = {
    # 1.5B models
    'qwen2.5-math-1.5b': {
        'name': 'mightykatun/qwen2.5-math:1.5b',
        'size': '1.6GB',
        'params': '1.5B',
        'description': 'Qwen2.5 Math specialized model'
    },
    'deepseek-r1-1.5b': {
        'name': 'deepseek-r1:1.5b',
        'size': '1.1GB',
        'params': '1.5B',
        'description': 'DeepSeek R1 distilled model'
    },
    'qwen2-math-1.5b': {
        'name': 'qwen2-math:1.5b',
        'size': '934MB',
        'params': '1.5B',
        'description': 'Qwen2 Math base model'
    },
    # Other models for comparison
    'qwen3.5-0.8b': {
        'name': 'qwen3.5:0.8b',
        'size': '1.0GB',
        'params': '0.8B',
        'description': 'Qwen3.5 smallest model'
    },
    'qwen3.5-2b': {
        'name': 'qwen3.5:2b',
        'size': '2.7GB',
        'params': '2B',
        'description': 'Qwen3.5 2B model'
    },
    'qwen3.5-4b': {
        'name': 'qwen3.5:4b',
        'size': '3.4GB',
        'params': '4B',
        'description': 'Qwen3.5 4B model'
    },
}

# Default models to test (focus on 1.5B models as required)
DEFAULT_TEST_MODELS = [
    'qwen2.5-math-1.5b',
    'deepseek-r1-1.5b',
    'qwen2-math-1.5b',
]

# Extended models for comprehensive comparison
EXTENDED_TEST_MODELS = list(MODELS.keys())

# =============================================================================
# Prompt Methods Configuration
# =============================================================================
PROMPT_METHODS = {
    'cot': {
        'name': 'Chain of Thought (CoT)',
        'description': 'Step-by-step reasoning',
        'iterations': 1,
    },
    'self_refine': {
        'name': 'Self-Refine',
        'description': 'Iterative self-feedback refinement',
        'iterations': 3,
    },
    'self_consistency': {
        'name': 'Self-Consistency',
        'description': 'Multiple sampling with majority voting',
        'iterations': 5,  # As suggested in the hint
    },
    'least_to_most': {
        'name': 'Least-to-Most',
        'description': 'Break complex problems into sub-problems',
        'iterations': 1,
    },
    'auto_cot': {
        'name': 'Auto-CoT',
        'description': 'Automatically generated chain-of-thought',
        'iterations': 1,
    },
}

# Default prompt methods to test
DEFAULT_PROMPT_METHODS = ['cot', 'self_refine', 'self_consistency', 'least_to_most', 'auto_cot']

# =============================================================================
# Dataset Configuration
# =============================================================================
DATASETS = {
    'math_500': {
        'name': 'MATH-500',
        'description': 'Mathematical reasoning dataset with 500 problems',
        'source': 'hendrycks/competition_math',
        'split': 'test',
        'max_samples': 500,
    },
    'gsm8k': {
        'name': 'GSM8K',
        'description': 'Grade school math word problems',
        'source': 'openai/gsm8k',
        'split': 'test',
        'max_samples': 1319,  # GSM8K test set size
    },
    'aime_2024': {
        'name': 'AIME 2024',
        'description': 'American Invitational Mathematics Examination 2024',
        'source': 'manual',  # Will need manual loading
        'split': None,
        'max_samples': 30,  # AIME typically has ~30 problems
    },
}

# =============================================================================
# Evaluation Configuration
# =============================================================================
EVAL_CONFIG = {
    # Model generation parameters
    'temperature': 0.1,
    'max_tokens': 512,
    'top_p': 0.8,
    # 'repetition_penalty': 1.15,
    'stop': [
            "\n\n",
            "<|im_end|>",
            "<|endoftext|>",
            "A farmer",
            "A baker",
            "Let's solve this problem"
        ],
    
    # Evaluation parameters
    'max_problems_per_dataset': 100,  # Limit for quick testing
    'full_eval_problems': 500,  # For full evaluation
    
    # Timeout settings (seconds)
    'request_timeout': 120,
    'max_retries': 3,
    'retry_delay': 2,
    
    # Output settings
    'save_intermediate': True,
    'intermediate_interval': 10,  # Save every N problems
}

# =============================================================================
# Performance Index (CEI) Configuration
# =============================================================================
CEI_CONFIG = {
    # Speed efficiency cap (tokens/sec / CEI_SPEED_CAP)
    'speed_cap': 10,
    'speed_max_bonus': 5,
    
    # Reference values for normalization
    'ref_response_length': 100,  # characters
    'ref_time_per_problem': 5,   # seconds
    
    # Grade thresholds
    'grade_thresholds': {
        'S': 80,   # Excellent
        'A': 60,   # Good
        'B': 40,   # Fair
        'C': 20,   # Poor
        'D': 0,    # Very Poor
    },
}

# =============================================================================
# Paths Configuration
# =============================================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
NOTEBOOKS_DIR = os.path.join(BASE_DIR, 'notebooks')

# Ensure directories exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(NOTEBOOKS_DIR, exist_ok=True)

# =============================================================================
# Logging Configuration
# =============================================================================
LOGGING_CONFIG = {
    'version': 1,
    'disable_existing_loggers': False,
    'formatters': {
        'standard': {
            'format': '%(asctime)s [%(levelname)s] %(name)s: %(message)s'
        },
    },
    'handlers': {
        'default': {
            'level': 'INFO',
            'formatter': 'standard',
            'class': 'logging.StreamHandler',
        },
        'file': {
            'level': 'INFO',
            'formatter': 'standard',
            'class': 'logging.FileHandler',
            'filename': os.path.join(RESULTS_DIR, 'evaluation.log'),
            'mode': 'a',
        },
    },
    'loggers': {
        '': {
            'handlers': ['default', 'file'],
            'level': 'INFO',
            'propagate': True
        }
    }
}
