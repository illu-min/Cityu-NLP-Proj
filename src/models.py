"""
Model interface for Ollama API.

Handles communication with Ollama server for model inference.
"""

import time
import logging
from typing import List, Dict, Any, Optional, Generator
from dataclasses import dataclass

from openai import OpenAI
from openai.types.chat import ChatCompletion

from src.config import OLLAMA_BASE_URL, OLLAMA_API_KEY, DEFAULT_HEADERS, EVAL_CONFIG


# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ModelResponse:
    """Data class for model response."""
    content: str
    tokens_generated: int = 0
    tokens_per_second: float = 0.0
    time_taken: float = 0.0
    response_length: int = 0
    raw_response: Optional[Any] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'content': self.content,
            'tokens_generated': self.tokens_generated,
            'tokens_per_second': self.tokens_per_second,
            'time_taken': self.time_taken,
            'response_length': self.response_length,
        }


class OllamaModel:
    """
    Interface for Ollama models.
    
    Handles API communication with proper error handling and retry logic.
    """
    
    def __init__(self, model_name: str, 
                 base_url: str = OLLAMA_BASE_URL,
                 api_key: str = OLLAMA_API_KEY,
                 headers: Dict[str, str] = None,
                 temperature: float = None,
                 max_tokens: int = None,
                 top_p: float = None):
        """
        Initialize Ollama model interface.
        
        Args:
            model_name: Full model name (e.g., 'mightykatun/qwen2.5-math:1.5b')
            base_url: Ollama API base URL
            api_key: API key for authentication
            headers: Additional headers (must include User-Agent to avoid Cloudflare blocking)
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            top_p: Nucleus sampling parameter
        """
        self.model_name = model_name
        self.base_url = base_url
        self.api_key = api_key
        
        # CRITICAL: Must include User-Agent to avoid Cloudflare blocking
        self.headers = headers or DEFAULT_HEADERS.copy()
        if "User-Agent" not in self.headers:
            self.headers["User-Agent"] = "Mozilla/5.0"
        
        # Generation parameters
        self.temperature = temperature if temperature is not None else EVAL_CONFIG['temperature']
        self.max_tokens = max_tokens if max_tokens is not None else EVAL_CONFIG['max_tokens']
        self.top_p = top_p if top_p is not None else EVAL_CONFIG['top_p']
        
        # Initialize client
        self.client = self._create_client()
        
        logger.info(f"Initialized Ollama model: {model_name}")
    
    def _create_client(self) -> OpenAI:
        """Create OpenAI client with Ollama configuration."""
        return OpenAI(
            base_url=self.base_url,
            api_key=self.api_key,
            default_headers=self.headers,
            timeout=EVAL_CONFIG['request_timeout'],
        )
    
    def generate(self, messages: List[Dict[str, str]], 
                 temperature: float = None,
                 max_tokens: int = None,
                 top_p: float = None,
                 stop: List[str] = None,
                 stream: bool = False) -> ModelResponse:
        """
        Generate response from model.
        
        Args:
            messages: List of message dictionaries
            temperature: Override temperature
            max_tokens: Override max_tokens
            top_p: Override top_p
            stream: Whether to stream the response
            
        Returns:
            ModelResponse object
        """
        temp = temperature if temperature is not None else self.temperature
        max_tok = max_tokens if max_tokens is not None else self.max_tokens
        p = top_p if top_p is not None else self.top_p

        stop_words = stop if stop is not None else EVAL_CONFIG.get('stop', [])
        
        start_time = time.time()
        
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=temp,
                max_tokens=max_tok,
                top_p=p,
                stream=stream,
                stop=stop_words,
            )
            
            elapsed_time = time.time() - start_time
            
            if stream:
                content = self._process_stream(response)
            else:
                content = response.choices[0].message.content
            
            # Extract token information if available
            tokens_generated = 0
            if hasattr(response, 'usage') and response.usage:
                tokens_generated = response.usage.completion_tokens or 0
            else:
                # Estimate tokens (rough approximation: 4 chars per token)
                tokens_generated = len(content) // 4
            
            tokens_per_second = tokens_generated / elapsed_time if elapsed_time > 0 else 0
            
            return ModelResponse(
                content=content,
                tokens_generated=tokens_generated,
                tokens_per_second=tokens_per_second,
                time_taken=elapsed_time,
                response_length=len(content),
                raw_response=response if not stream else None,
            )
            
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            raise
    
    def _process_stream(self, stream) -> str:
        """Process streaming response."""
        content_parts = []
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                content_parts.append(chunk.choices[0].delta.content)
        return ''.join(content_parts)
    
    def generate_with_retry(self, messages: List[Dict[str, str]], 
                           max_retries: int = None,
                           retry_delay: float = None,
                           **kwargs) -> ModelResponse:
        """
        Generate with retry logic.
        
        Args:
            messages: List of message dictionaries
            max_retries: Maximum number of retries
            retry_delay: Delay between retries in seconds
            **kwargs: Additional arguments for generate()
            
        Returns:
            ModelResponse object
        """
        max_retries = max_retries or EVAL_CONFIG['max_retries']
        retry_delay = retry_delay or EVAL_CONFIG['retry_delay']
        
        last_error = None
        
        for attempt in range(max_retries + 1):
            try:
                return self.generate(messages, **kwargs)
            except Exception as e:
                last_error = e
                if attempt < max_retries:
                    logger.warning(f"Attempt {attempt + 1} failed: {e}. Retrying in {retry_delay}s...")
                    time.sleep(retry_delay)
                    # Recreate client in case of connection issues
                    self.client = self._create_client()
                else:
                    logger.error(f"All {max_retries + 1} attempts failed")
        
        raise last_error


class ModelManager:
    """Manager for multiple models."""
    
    def __init__(self, base_url: str = OLLAMA_BASE_URL,
                 api_key: str = OLLAMA_API_KEY,
                 headers: Dict[str, str] = None):
        """
        Initialize model manager.
        
        Args:
            base_url: Ollama API base URL
            api_key: API key
            headers: Default headers
        """
        self.base_url = base_url
        self.api_key = api_key
        self.headers = headers or DEFAULT_HEADERS.copy()
        self.models: Dict[str, OllamaModel] = {}
    
    def register_model(self, model_key: str, model_name: str, **kwargs):
        """
        Register a model.
        
        Args:
            model_key: Short key for the model
            model_name: Full model name
            **kwargs: Additional arguments for OllamaModel
        """
        self.models[model_key] = OllamaModel(
            model_name=model_name,
            base_url=self.base_url,
            api_key=self.api_key,
            headers=self.headers.copy(),
            **kwargs
        )
        logger.info(f"Registered model: {model_key} -> {model_name}")
    
    def get_model(self, model_key: str) -> OllamaModel:
        """
        Get a registered model.
        
        Args:
            model_key: Model key
            
        Returns:
            OllamaModel instance
        """
        if model_key not in self.models:
            raise ValueError(f"Model not registered: {model_key}. "
                           f"Available: {list(self.models.keys())}")
        return self.models[model_key]
    
    def list_models(self) -> List[str]:
        """List registered model keys."""
        return list(self.models.keys())
    
    def test_model(self, model_key: str, test_problem: str = None) -> bool:
        """
        Test a model with a simple problem.
        
        Args:
            model_key: Model key
            test_problem: Test problem (default: simple math)
            
        Returns:
            True if model responds successfully
        """
        test_problem = test_problem or "What is 25 + 37?"
        
        try:
            model = self.get_model(model_key)
            messages = [
                {"role": "system", "content": "You are a helpful math assistant."},
                {"role": "user", "content": f"Solve: {test_problem}"}
            ]
            
            response = model.generate_with_retry(messages, max_tokens=256)
            
            logger.info(f"Model {model_key} test successful. "
                       f"Response time: {response.time_taken:.2f}s, "
                       f"Tokens/sec: {response.tokens_per_second:.2f}")
            return True
            
        except Exception as e:
            logger.error(f"Model {model_key} test failed: {e}")
            return False

    def test_all_models(self, test_problem: str = None) -> Dict[str, bool]:
        results = {}
        for model_key in self.models:
            results[model_key] = self.test_model(model_key, test_problem)  # 正确传递
        return results


def create_model_manager(model_configs: Dict[str, Dict[str, Any]]) -> ModelManager:
    """
    Create a model manager with pre-configured models.
    
    Args:
        model_configs: Dictionary mapping model keys to config dicts
            Each config should have 'name' key with full model name
            
    Returns:
        Configured ModelManager
    """
    manager = ModelManager()
    
    for key, config in model_configs.items():
        model_name = config['name']
        manager.register_model(
            model_key=key,
            model_name=model_name,
            temperature=config.get('temperature'),
            max_tokens=config.get('max_tokens'),
            top_p=config.get('top_p'),
        )
    
    return manager
