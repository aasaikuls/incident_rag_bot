"""
LLM Service Module

High-level business logic for incident RAG chatbot.
Handles filter extraction, answer generation, and prompt formatting.
"""

import json
import logging
import yaml
from pathlib import Path
from typing import List, Dict, Optional
from llm_provider import BaseLLMProvider, create_provider

logger = logging.getLogger(__name__)


class PromptManager:
    """Manages prompts from YAML configuration"""
    
    def __init__(self, prompts_file: str = "prompts.yaml"):
        """
        Initialize prompt manager
        
        Args:
            prompts_file: Path to prompts YAML file
        """
        self.prompts_file = prompts_file
        self.prompts = self._load_prompts()
    
    def _load_prompts(self) -> Dict:
        """Load prompts from YAML file"""
        try:
            prompts_path = Path(__file__).parent / self.prompts_file
            with open(prompts_path, 'r', encoding='utf-8') as f:
                prompts = yaml.safe_load(f)
            logger.info(f"✅ Loaded prompts from {self.prompts_file}")
            return prompts
        except Exception as e:
            logger.error(f"❌ Failed to load prompts: {e}")
            # Return empty dict as fallback
            return {}
    
    def get_filter_extraction_prompt(self) -> str:
        """Get system prompt for filter extraction"""
        config = self.prompts.get("filter_extraction", {})
        prompt = config.get("system_prompt", "")
        
        # Add examples if available
        examples = config.get("examples", [])
        if examples:
            prompt += "\n\nExamples:\n"
            for ex in examples:
                prompt += f"\nQuery: \"{ex['query']}\"\n"
                prompt += f"Output: {ex['output']}\n"
        
        # Add note
        note = config.get("note", "")
        if note:
            prompt += f"\n\n{note}"
        
        return prompt
    
    def get_answer_generation_prompt(self) -> str:
        """Get system prompt for answer generation"""
        config = self.prompts.get("answer_generation", {})
        prompt = config.get("system_prompt", "")
        
        # Add example response
        example = config.get("example_response", "")
        if example:
            prompt += f"\n\nExample response format:\n\n{example}"
        
        return prompt
    
    def format_user_message(self, query: str, context: str, 
                           history: str, filters: Dict) -> str:
        """
        Format user message for answer generation
        
        Args:
            query: User query
            context: Retrieved incidents context
            history: Formatted chat history
            filters: Applied filters dict
        
        Returns:
            Formatted user message
        """
        config = self.prompts.get("answer_generation", {})
        template = config.get("user_message_template", "")
        
        filters_str = filters if filters else "None (semantic search only)"
        
        return template.format(
            query=query,
            context=context,
            history=history,
            filters=filters_str
        )
    
    def format_incident(self, index: int, metadata: Dict) -> str:
        """
        Format incident data for context
        
        Args:
            index: Incident number (1-indexed)
            metadata: Incident metadata dict
        
        Returns:
            Formatted incident string
        """
        config = self.prompts.get("incident_format", {})
        template = config.get("template", "")
        
        return template.format(
            index=index,
            incident_id=metadata.get('incident_id', 'N/A'),
            category=metadata.get('category', 'N/A'),
            subcategory=metadata.get('subcategory', 'N/A'),
            priority=metadata.get('priority', 'N/A'),
            service_name=metadata.get('service_name', 'N/A'),
            assignment_group=metadata.get('assignment_group', 'N/A'),
            resolution_notes=metadata.get('resolution_notes', 'N/A'),
            root_cause=metadata.get('root_cause', 'N/A')
        )
    
    def get_chat_history_config(self) -> Dict:
        """Get chat history configuration"""
        return self.prompts.get("chat_history_format", {
            "max_messages": 10,
            "truncate_length": 150,
            "template": "{role}: {content}",
            "no_history_message": "No previous conversation."
        })


class LLMService:
    """High-level LLM service for incident RAG"""
    
    def __init__(self, 
                 provider: BaseLLMProvider,
                 prompts_file: str = "prompts.yaml"):
        """
        Initialize LLM service
        
        Args:
            provider: LLM provider instance
            prompts_file: Path to prompts YAML file
        """
        self.provider = provider
        self.prompt_manager = PromptManager(prompts_file)
        logger.info("✅ LLM Service initialized")
    
    def extract_filters(self, query: str) -> Dict:
        """
        Extract metadata filters from natural language query
        
        Args:
            query: User query string
        
        Returns:
            Dict with filters (empty dict if no filters detected or on error)
            Example: {"priority": "P1", "category": "Database"}
        """
        system_prompt = self.prompt_manager.get_filter_extraction_prompt()
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Query: {query}"}
        ]
        
        try:
            response_content = self.provider.chat(messages)
            content = response_content.strip()
            
            # Extract JSON from response
            content = self._extract_json(content)
            
            # Parse JSON
            filters = json.loads(content)
            
            # Clean up null values
            cleaned_filters = {
                k: v for k, v in filters.items()
                if v is not None and v != "" and v != "null"
            }
            
            return cleaned_filters
            
        except (json.JSONDecodeError, Exception) as e:
            logger.warning(f"⚠️  Filter extraction failed: {e}")
            logger.info("   Proceeding with semantic search only")
            return {}
    
    def generate_answer(self, 
                       query: str, 
                       documents: List,
                       chat_history: List[Dict], 
                       applied_filters: Dict) -> str:
        """
        Generate answer based on retrieved incidents
        
        Args:
            query: User query
            documents: Retrieved incident documents
            chat_history: List of previous conversation messages
            applied_filters: Dict of filters that were applied
        
        Returns:
            Generated answer as markdown string
        """
        system_prompt = self.prompt_manager.get_answer_generation_prompt()
        
        # Format context and history
        context_text = self._format_context(documents)
        history_text = self._format_chat_history(chat_history)
        
        # Build user message
        user_message = self.prompt_manager.format_user_message(
            query=query,
            context=context_text,
            history=history_text,
            filters=applied_filters
        )
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message}
        ]
        
        try:
            response_content = self.provider.chat(messages)
            return response_content.strip()
        except Exception as e:
            return f"⚠️ Error generating response: {e}"
    
    def get_token_usage(self) -> Optional[Dict]:
        """
        Get token usage from last LLM call
        
        Returns:
            Dict with token usage or None if not available
        """
        return self.provider.get_token_usage()
    
    def _extract_json(self, content: str) -> str:
        """Extract JSON from markdown code blocks"""
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0].strip()
        elif "```" in content:
            content = content.split("```")[1].split("```")[0].strip()
        return content
    
    def _format_context(self, documents: List) -> str:
        """Format retrieved documents for LLM context"""
        if not documents:
            return "No incidents found matching the query."
        
        context_parts = []
        for i, doc in enumerate(documents, 1):
            incident_text = self.prompt_manager.format_incident(i, doc.metadata)
            context_parts.append(incident_text)
        
        return "\n".join(context_parts)
    
    def _format_chat_history(self, chat_history: List[Dict]) -> str:
        """Format chat history for context"""
        config = self.prompt_manager.get_chat_history_config()
        
        if not chat_history:
            return config["no_history_message"]
        
        max_messages = config["max_messages"]
        truncate_length = config["truncate_length"]
        template = config["template"]
        
        history_parts = []
        for msg in chat_history[-max_messages:]:
            role = msg.get("role", "user").upper()
            content = msg.get("content", "")
            
            # Truncate long messages
            if len(content) > truncate_length:
                content = content[:truncate_length] + "..."
            
            history_parts.append(template.format(role=role, content=content))
        
        return "\n".join(history_parts)


def create_llm_service(provider_type: str = "langchain", 
                       prompts_file: str = "prompts.yaml",
                       **provider_kwargs) -> LLMService:
    """
    Factory function to create LLM service with provider
    
    Args:
        provider_type: "langchain" or "api"
        prompts_file: Path to prompts YAML file
        **provider_kwargs: Provider-specific arguments
    
    Returns:
        LLM service instance
    
    Examples:
        # LangChain with Ollama
        service = create_llm_service("langchain", model="llama3.2:3b")
        
        # API with Ollama
        service = create_llm_service("api", provider="ollama")
        
        # API with OpenAI
        service = create_llm_service(
            "api", 
            provider="openai", 
            model="gpt-4o-mini"
        )
    """
    provider = create_provider(provider_type, **provider_kwargs)
    return LLMService(provider, prompts_file)


def test_service():
    """Test LLM service"""
    import sys
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[logging.StreamHandler(sys.stdout)]
    )
    
    logger.info("🧪 Testing LLM Service\n")
    
    # Test with LangChain provider
    logger.info("="*60)
    logger.info("Test: Filter Extraction")
    logger.info("="*60)
    
    try:
        service = create_llm_service("langchain", model="llama3.2:3b")
        
        test_queries = [
            "Show me critical database incidents",
            "What are common network timeout issues?",
            "Login failures in authentication service"
        ]
        
        for query in test_queries:
            logger.info(f"\nQuery: '{query}'")
            filters = service.extract_filters(query)
            logger.info(f"Filters: {filters}")
        
        logger.info("\n✅ Service tests completed")
        
    except Exception as e:
        logger.error(f"❌ Service test failed: {e}")


if __name__ == "__main__":
    test_service()
