"""
LLM Provider Module

Low-level LLM access layer supporting multiple providers.
Handles direct communication with LLM APIs via LangChain or OpenAI library.
"""

import os
import logging
from typing import List, Dict, Optional
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    OpenAI = None

logger = logging.getLogger(__name__)


# Provider configurations
PROVIDER_CONFIGS = {
    "ollama": {
        "base_url": "http://localhost:11434/v1",
        "api_key": "ollama",
        "default_model": "llama3.2:3b"
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "api_key": os.getenv("OPENAI_API_KEY", ""),
        "default_model": "gpt-4o-mini"
    },
    "azure": {
        "base_url": os.getenv("AZURE_OPENAI_ENDPOINT", ""),
        "api_key": os.getenv("AZURE_OPENAI_API_KEY", ""),
        "default_model": "gpt-4"
    }
}


class BaseLLMProvider:
    """Base class for LLM providers"""
    
    def __init__(self, model: str, temperature: float = 0.1):
        self.model = model
        self.temperature = temperature
        self.last_token_usage = None  # Store last API call token usage
    
    def chat(self, messages: List[Dict[str, str]]) -> str:
        """
        Send chat messages to LLM and get response
        
        Args:
            messages: List of dicts with 'role' and 'content'
        
        Returns:
            Response content as string
        """
        raise NotImplementedError
    
    def get_token_usage(self) -> Optional[Dict]:
        """
        Get token usage from last API call
        
        Returns:
            Dict with token usage info or None if not available
            Example: {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70}
        """
        return self.last_token_usage


class LangChainProvider(BaseLLMProvider):
    """LangChain-based LLM provider (for Ollama)"""
    
    def __init__(self, model: str = "llama3.2:3b", temperature: float = 0.1):
        """
        Initialize LangChain provider
        
        Args:
            model: Ollama model name
            temperature: Sampling temperature
        """
        super().__init__(model, temperature)
        self.llm = ChatOllama(model=model, temperature=temperature)
        logger.info(f"🔗 LangChain Provider initialized: {model}")
    
    def chat(self, messages: List[Dict[str, str]]) -> str:
        """
        Send chat messages via LangChain
        
        Args:
            messages: List of message dicts with 'role' and 'content'
        
        Returns:
            Response content as string
        """
        # Convert to LangChain message format
        lc_messages = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            
            if role == "system":
                lc_messages.append(SystemMessage(content=content))
            elif role == "user":
                lc_messages.append(HumanMessage(content=content))
            # Skip assistant messages in history for simplicity
        
        try:
            response = self.llm.invoke(lc_messages)
            return response.content.strip()
        except Exception as e:
            logger.error(f"❌ LangChain call failed: {e}")
            raise


class APIProvider(BaseLLMProvider):
    """OpenAI API-based provider (supports multiple backends)"""
    
    def __init__(self,
                 provider: str = "ollama",
                 model: Optional[str] = None,
                 base_url: Optional[str] = None,
                 api_key: Optional[str] = None,
                 temperature: float = 0.1):
        """
        Initialize API provider
        
        Args:
            provider: Provider name ("ollama", "openai", "azure", "custom")
            model: Model name (uses provider default if not specified)
            base_url: Custom API base URL
            api_key: API key
            temperature: Sampling temperature
        """
        if not OPENAI_AVAILABLE:
            raise ImportError(
                "OpenAI library not installed. Install with: pip install openai"
            )
        
        self.provider = provider
        
        # Get configuration
        if provider in PROVIDER_CONFIGS:
            config = PROVIDER_CONFIGS[provider]
            self.base_url = base_url or config["base_url"]
            self.api_key = api_key or config["api_key"]
            model = model or config["default_model"]
        else:
            # Custom provider
            if not base_url or not model:
                raise ValueError(
                    "For custom provider, base_url and model must be specified"
                )
            self.base_url = base_url
            self.api_key = api_key or "dummy-key"
        
        super().__init__(model, temperature)
        
        # Initialize OpenAI client
        self.client = OpenAI(
            base_url=self.base_url,
            api_key=self.api_key
        )
        
        logger.info(f"🔌 API Provider initialized")
        logger.info(f"   Provider: {self.provider}")
        logger.info(f"   Model: {self.model}")
        logger.info(f"   Base URL: {self.base_url}")
    
    def chat(self, messages: List[Dict[str, str]]) -> str:
        """
        Send chat messages via OpenAI-compatible API
        
        Args:
            messages: List of message dicts with 'role' and 'content'
        
        Returns:
            Response content as string
        """
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature
            )
            
            # Store token usage if available
            if hasattr(response, 'usage') and response.usage:
                self.last_token_usage = {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens
                }
            else:
                self.last_token_usage = None
            
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"❌ API call failed: {e}")
            raise


def create_provider(provider_type: str = "langchain", **kwargs) -> BaseLLMProvider:
    """
    Factory function to create LLM provider
    
    Args:
        provider_type: "langchain" or "api"
        **kwargs: Provider-specific arguments
    
    Returns:
        LLM provider instance
    
    Examples:
        # LangChain with Ollama
        provider = create_provider("langchain", model="llama3.2:3b")
        
        # API with Ollama
        provider = create_provider("api", provider="ollama")
        
        # API with OpenAI
        provider = create_provider("api", provider="openai", model="gpt-4o-mini")
        
        # API with custom endpoint
        provider = create_provider(
            "api",
            provider="custom",
            base_url="http://localhost:1234/v1",
            model="local-model"
        )
    """
    if provider_type == "langchain":
        return LangChainProvider(**kwargs)
    elif provider_type == "api":
        return APIProvider(**kwargs)
    else:
        raise ValueError(f"Unknown provider type: {provider_type}")


def test_provider():
    """Test LLM providers"""
    logger.info("🧪 Testing LLM Providers\n")
    
    # Test LangChain provider
    logger.info("="*60)
    logger.info("Test 1: LangChain Provider")
    logger.info("="*60)
    
    try:
        provider = LangChainProvider(model="llama3.2:3b")
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Say 'Hello from LangChain!'"}
        ]
        response = provider.chat(messages)
        logger.info(f"Response: {response[:100]}...")
        logger.info("✅ LangChain provider works\n")
    except Exception as e:
        logger.error(f"❌ LangChain provider failed: {e}\n")
    
    # Test API provider
    if OPENAI_AVAILABLE:
        logger.info("="*60)
        logger.info("Test 2: API Provider (Ollama)")
        logger.info("="*60)
        
        try:
            provider = APIProvider(provider="ollama")
            messages = [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Say 'Hello from API!'"}
            ]
            response = provider.chat(messages)
            logger.info(f"Response: {response[:100]}...")
            logger.info("✅ API provider works\n")
        except Exception as e:
            logger.error(f"❌ API provider failed: {e}\n")
    
    logger.info("="*60)
    logger.info("✅ Provider tests completed")
    logger.info("="*60)


if __name__ == "__main__":
    import sys
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[logging.StreamHandler(sys.stdout)]
    )
    
    test_provider()
