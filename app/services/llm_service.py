"""LLM service for managing language model instances."""

from typing import Dict, Literal, Optional

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage

from app.config import settings
from app.logging import get_logger

logger = get_logger(__name__)

# Type definitions
ModelProvider = Literal["OPENAI", "VERTEX", "BEDROCK"]
AgentType = Literal[
    "supervisor", "memory_agent", "retrieval_agent", "research_agent", 
    "react_agent", "grooming_agent", "standup_agent", "project_review_agent"
]

class LLMService:
    """Service for managing LLM instances and interactions."""
    
    def __init__(self):
        self._llm_cache: Dict[str, BaseChatModel] = {}
    
    def _normalize_provider(self, provider: str) -> str:
        """Normalize provider name to uppercase for consistent caching and comparison."""
        return provider.upper() if provider else ""
    
    def _get_agent_setting(self, agent_type: str, setting_name: str, default_value: str = None) -> str:
        """Get agent-specific setting with fallback to global default."""
        agent_setting = getattr(settings, f"{agent_type}_{setting_name}", None)
        if agent_setting is None:
            global_setting = getattr(settings, f"model_{setting_name}", None)
            result = global_setting if global_setting is not None else default_value
            logger.info(f"🔧 Agent setting {agent_type}_{setting_name}: agent_specific=None, global={global_setting}, result={result}")
            return result
        logger.info(f"🔧 Agent setting {agent_type}_{setting_name}: agent_specific={agent_setting}")
        return agent_setting
    
    def _validate_provider_model(self, provider: str, model: str) -> tuple[str, str]:
        """Validate and normalize provider and model values."""
        if not provider:
            raise ValueError("Provider cannot be empty")
        if not model:
            raise ValueError("Model cannot be empty")
        
        provider = self._normalize_provider(provider)
        
        # Validate provider is supported
        if provider not in ["OPENAI", "VERTEX", "BEDROCK"]:
            raise ValueError(f"Unsupported provider: {provider}. Must be one of: OPENAI, VERTEX, BEDROCK")
        
        # Validate OpenAI model names
        if provider == "OPENAI":
            valid_models = [
                "gpt-4o", "gpt-4o-mini", "gpt-4", "gpt-4-turbo", 
                "gpt-3.5-turbo", "gpt-3.5-turbo-16k"
            ]
            if model not in valid_models:
                logger.warning(f"Model '{model}' may not be valid for OpenAI. Valid models: {valid_models}")
                # Don't fail, just warn - OpenAI may have newer models
        
        return provider, model
    
    def get_llm(self, agent_type: Optional[AgentType] = None) -> BaseChatModel:
        """Get the configured LLM instance for a specific agent type."""
        if agent_type:
            return self.get_agent_llm(agent_type)
        
        # Fallback to default LLM with validation
        provider, model = self._validate_provider_model(settings.model_provider, settings.model_name)
        cache_key = f"default_{provider}_{model}"
        if cache_key not in self._llm_cache:
            self._llm_cache[cache_key] = self._create_llm(provider, model)
        return self._llm_cache[cache_key]
    
    def get_agent_llm(self, agent_type: AgentType) -> BaseChatModel:
        """Get the configured LLM instance for a specific agent."""
        # Get agent-specific settings with fallback to global defaults
        provider = self._get_agent_setting(agent_type, "provider", settings.model_provider)
        model = self._get_agent_setting(agent_type, "model", settings.model_name)
        
        # Validate and normalize provider and model
        provider, model = self._validate_provider_model(provider, model)
        
        cache_key = f"{agent_type}_{provider}_{model}"
        if cache_key not in self._llm_cache:
            self._llm_cache[cache_key] = self._create_llm(provider, model)
            logger.info(f"Created {provider} LLM for {agent_type}: {model}")
        
        return self._llm_cache[cache_key]
    
    def _create_llm(self, provider: ModelProvider, model_name: str) -> BaseChatModel:
        """Create LLM instance based on provider and model configuration."""
        
        # Debug logging
        logger.info(f"Creating LLM with provider={provider}, model_name={model_name}")
        logger.info(f"Settings: vertex_enabled={settings.vertex_enabled}, vertex_project_id={settings.vertex_project_id}")
        
        if provider == "OPENAI":
            try:
                from langchain_openai import ChatOpenAI
                llm = ChatOpenAI(
                    model=model_name,
                    api_key=settings.openai_api_key,
                    max_tokens=settings.max_tokens,
                    temperature=0.7,
                    # Performance optimizations
                    request_timeout=30,  # Reduce from default 60s
                    max_retries=1,       # Reduce from default 2
                    streaming=True       # Enable streaming for better UX
                )
                logger.info(f"Initialized OpenAI LLM: {model_name} (optimized for speed)")
                return llm
            except ImportError:
                logger.error("langchain-openai not available")
                raise RuntimeError("OpenAI provider not available - install langchain-openai")
        
        elif provider == "VERTEX":
            logger.info(f"Attempting to create Vertex AI LLM...")
            if not settings.vertex_enabled:
                logger.error(f"Vertex AI not enabled. vertex_enabled={settings.vertex_enabled}")
                raise RuntimeError("Vertex AI not properly configured - check GCP settings")
            
            # Debug logging
            logger.info(f"Creating Vertex AI LLM with model_name={model_name}, project={settings.vertex_project_id}, location={settings.vertex_location}")
            
            try:
                from langchain_google_vertexai import ChatVertexAI
                logger.info("Successfully imported ChatVertexAI")
                
                # Try different parameter combinations based on the version
                try:
                    logger.info("Trying with 'model' parameter...")
                    # Try with 'model' parameter first (newer versions)
                    llm = ChatVertexAI(
                        model=model_name,
                        project=settings.vertex_project_id,
                        location=settings.vertex_location,
                        max_output_tokens=settings.max_tokens,
                        temperature=0.7,
                        streaming=True  # Enable streaming for better UX
                    )
                    logger.info(f"✅ SUCCESS: Initialized Vertex AI LLM with 'model' parameter: {model_name}")
                    return llm
                except Exception as e:
                    logger.warning(f"❌ Failed with 'model' parameter: {e}")
                    logger.info("Trying with 'model_name' parameter...")
                    # Fallback to 'model_name' parameter (older versions)
                    llm = ChatVertexAI(
                        model_name=model_name,
                        project=settings.vertex_project_id,
                        location=settings.vertex_location,
                        max_output_tokens=settings.max_tokens,
                        temperature=0.7,
                        streaming=True  # Enable streaming for better UX
                    )
                    logger.info(f"✅ SUCCESS: Initialized Vertex AI LLM with 'model_name' parameter: {model_name}")
                    return llm
                
            except ImportError as e:
                logger.error(f"langchain-google-vertexai not available: {e}")
                raise RuntimeError("Vertex AI provider not available - install langchain-google-vertexai")
            except Exception as e:
                logger.error(f"Failed to create Vertex AI LLM: {e}")
                raise
        
        elif provider == "BEDROCK":
            if not settings.bedrock_enabled:
                raise RuntimeError("Bedrock not properly configured - check AWS settings")
            
            try:
                from langchain_aws import ChatBedrock
                llm = ChatBedrock(
                    model_id=model_name,
                    region_name=settings.bedrock_region,
                    credentials_profile_name=None,  # Use environment variables
                    model_kwargs={
                        "max_tokens": settings.max_tokens,
                        "temperature": 0.7
                    }
                )
                logger.info(f"Initialized Bedrock LLM: {model_name}")
                return llm
            except ImportError:
                logger.error("langchain-aws not available")
                raise RuntimeError("Bedrock provider not available - install langchain-aws")
        

    async def estimate_tokens(self, messages: list[BaseMessage]) -> int:
        """Estimate token count for messages."""
        # Simple estimation: ~4 characters per token
        total_chars = sum(len(msg.content) for msg in messages)
        return total_chars // 4
    
    async def estimate_cost(self, input_tokens: int, output_tokens: int, provider: ModelProvider = None, model_name: str = None) -> float:
        """Estimate cost for token usage based on provider and model."""
        if provider is None:
            provider = settings.model_provider
        if model_name is None:
            model_name = settings.model_name
        
        # Normalize provider casing for consistent comparison
        provider = self._normalize_provider(provider)
            
        if provider == "OPENAI":
            # OpenAI pricing (rough estimates)
            if "gpt-4o" in model_name.lower():
                input_cost = input_tokens * 0.0025 / 1000  # $2.50 per 1M tokens
                output_cost = output_tokens * 0.010 / 1000  # $10.00 per 1M tokens
            elif "gpt-4" in model_name.lower():
                input_cost = input_tokens * 0.030 / 1000  # $30.00 per 1M tokens
                output_cost = output_tokens * 0.060 / 1000  # $60.00 per 1M tokens
            else:  # gpt-3.5, gpt-4o-mini, etc.
                input_cost = input_tokens * 0.0005 / 1000  # $0.50 per 1M tokens
                output_cost = output_tokens * 0.0015 / 1000  # $1.50 per 1M tokens
            return input_cost + output_cost
            
        elif provider == "VERTEX":
            # Vertex AI pricing (rough estimates for Gemini)
            input_cost = input_tokens * 0.00025 / 1000  # $0.25 per 1M tokens
            output_cost = output_tokens * 0.0005 / 1000  # $0.50 per 1M tokens
            return input_cost + output_cost
            
        elif provider == "BEDROCK":
            # Bedrock pricing (rough estimates for Claude)
            if "claude-3-5" in model_name.lower():
                input_cost = input_tokens * 0.003 / 1000  # $3.00 per 1M tokens
                output_cost = output_tokens * 0.015 / 1000  # $15.00 per 1M tokens
            else:
                input_cost = input_tokens * 0.0008 / 1000  # $0.80 per 1M tokens
                output_cost = output_tokens * 0.0024 / 1000  # $2.40 per 1M tokens
            return input_cost + output_cost
        
        # Unknown providers
        return 0.0


# Global LLM service instance
llm_service = LLMService()
