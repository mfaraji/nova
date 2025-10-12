"""Application configuration using Pydantic Settings."""

import os
from typing import Literal, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )
    
    # Application
    app_env: Literal["dev", "prod"] = Field(default="dev", validation_alias="APP_ENV")
    
    # Database
    database_url: str = Field(
        default="postgresql+asyncpg://emagent:emagent_password@localhost:5432/emagent",
        validation_alias="DATABASE_URL"
    )
    
    # LLM Configuration - Global Defaults
    model_provider: str = Field(default="OPENAI", validation_alias="MODEL_PROVIDER")
    model_name: str = Field(default="gpt-4o-mini", validation_alias="MODEL_NAME")
    max_tokens: int = Field(default=4096, validation_alias="MAX_TOKENS")
    max_steps: int = Field(default=50, validation_alias="MAX_STEPS")
    cost_cap_usd: float = Field(default=10.0, validation_alias="COST_CAP_USD")
    
    # OpenAI
    openai_api_key: Optional[str] = Field(default=None, validation_alias="OPENAI_API_KEY")
    openai_enabled: bool = Field(default=False)
    
    # Vertex AI (also aliased as GCP for embedding service)
    vertex_project_id: Optional[str] = Field(default=None, validation_alias="VERTEX_PROJECT_ID")
    vertex_location: str = Field(default="us-central1", validation_alias="VERTEX_LOCATION")
    vertex_enabled: bool = Field(default=False)
    
    # GCP aliases for embedding service
    @property
    def gcp_project(self) -> Optional[str]:
        """Alias for vertex_project_id used by embedding service."""
        return self.vertex_project_id
    
    @property
    def gcp_location(self) -> str:
        """Alias for vertex_location used by embedding service."""
        return self.vertex_location
    
    # AWS Bedrock
    bedrock_region: str = Field(default="us-east-1", validation_alias="BEDROCK_REGION")
    bedrock_enabled: bool = Field(default=False)
    
    # LangSmith
    langsmith_api_key: Optional[str] = Field(default=None, validation_alias="LANGSMITH_API_KEY")
    langsmith_project: str = Field(default="personal-em-agent", validation_alias="LANGSMITH_PROJECT")
    langsmith_endpoint: str = Field(default="https://api.smith.langchain.com", validation_alias="LANGSMITH_ENDPOINT")
    langsmith_enabled: bool = Field(default=False, validation_alias="LANGSMITH_ENABLED")
    
    # Feature Flags
    research_enabled: bool = Field(default=True, validation_alias="RESEARCH_ENABLED")
    jira_enabled: bool = Field(default=False, validation_alias="JIRA_ENABLED")
    confluence_enabled: bool = Field(default=False, validation_alias="CONFLUENCE_ENABLED")
    google_enabled: bool = Field(default=False, validation_alias="GOOGLE_ENABLED")
    scheduler_enabled: bool = Field(default=True, validation_alias="SCHEDULER_ENABLED")
    scheduler_timezone: str = Field(default="UTC", validation_alias="SCHEDULER_TIMEZONE")
    
    # Jira Configuration
    jira_base_url: Optional[str] = Field(default=None, validation_alias="JIRA_BASE_URL")
    jira_email: Optional[str] = Field(default=None, validation_alias="JIRA_EMAIL")
    jira_token: Optional[str] = Field(default=None, validation_alias="JIRA_TOKEN")
    
    # Confluence Configuration
    confluence_base_url: Optional[str] = Field(default=None, validation_alias="CONFLUENCE_BASE_URL")
    confluence_email: Optional[str] = Field(default=None, validation_alias="CONFLUENCE_EMAIL")
    confluence_token: Optional[str] = Field(default=None, validation_alias="CONFLUENCE_TOKEN")
    
    # Google Configuration
    google_credentials_file: Optional[str] = Field(default=None, validation_alias="GOOGLE_CREDENTIALS_FILE")
    google_token_path: str = Field(default="token.json", validation_alias="GOOGLE_TOKEN_PATH")
    
    @property
    def google_credentials_json_path(self) -> Optional[str]:
        """Alias for google_credentials_file used by google_tools."""
        return self.google_credentials_file
    
    # Embeddings Configuration
    embeddings_enabled: bool = Field(default=True, validation_alias="EMBEDDINGS_ENABLED")
    embeddings_provider: Optional[str] = Field(default="openai", validation_alias="EMBEDDINGS_PROVIDER")
    embeddings_model: Optional[str] = Field(default="text-embedding-3-small", validation_alias="EMBEDDINGS_MODEL")
    embeddings_dimensions: Optional[int] = Field(default=None, validation_alias="EMBEDDINGS_DIMENSIONS")
    embeddings_max_chars: int = Field(default=8000, validation_alias="EMBEDDINGS_MAX_CHARS")
    embeddings_batch_size: int = Field(default=128, validation_alias="EMBEDDINGS_BATCH_SIZE")
    
    # NLI (Natural Language Inference) for Memory
    memory_nli_enabled: bool = Field(default=False, validation_alias="MEMORY_NLI_ENABLED")
    memory_nli_model: str = Field(default="facebook/bart-large-mnli", validation_alias="MEMORY_NLI_MODEL")
    
    # Per-Agent Configuration
    # Supervisor Agent
    supervisor_provider: Optional[str] = Field(default=None, validation_alias="SUPERVISOR_PROVIDER")
    supervisor_model: Optional[str] = Field(default=None, validation_alias="SUPERVISOR_MODEL")
    
    # Memory Agent
    memory_agent_provider: Optional[str] = Field(default=None, validation_alias="MEMORY_AGENT_PROVIDER")
    memory_agent_model: Optional[str] = Field(default=None, validation_alias="MEMORY_AGENT_MODEL")
    
    # Retrieval Agent
    retrieval_agent_provider: Optional[str] = Field(default=None, validation_alias="RETRIEVAL_AGENT_PROVIDER")
    retrieval_agent_model: Optional[str] = Field(default=None, validation_alias="RETRIEVAL_AGENT_MODEL")
    
    # Research Agent
    research_agent_provider: Optional[str] = Field(default=None, validation_alias="RESEARCH_AGENT_PROVIDER")
    research_agent_model: Optional[str] = Field(default=None, validation_alias="RESEARCH_AGENT_MODEL")
    
    # React Agent
    react_agent_provider: Optional[str] = Field(default=None, validation_alias="REACT_AGENT_PROVIDER")
    react_agent_model: Optional[str] = Field(default=None, validation_alias="REACT_AGENT_MODEL")
    
    # Grooming Agent
    grooming_agent_provider: Optional[str] = Field(default=None, validation_alias="GROOMING_AGENT_PROVIDER")
    grooming_agent_model: Optional[str] = Field(default=None, validation_alias="GROOMING_AGENT_MODEL")
    
    # Standup Agent
    standup_agent_provider: Optional[str] = Field(default=None, validation_alias="STANDUP_AGENT_PROVIDER")
    standup_agent_model: Optional[str] = Field(default=None, validation_alias="STANDUP_AGENT_MODEL")
    
    # Project Review Agent
    project_review_agent_provider: Optional[str] = Field(default=None, validation_alias="PROJECT_REVIEW_AGENT_PROVIDER")
    project_review_agent_model: Optional[str] = Field(default=None, validation_alias="PROJECT_REVIEW_AGENT_MODEL")
    
    def model_post_init(self, __context) -> None:
        """Post-initialization processing to compute derived settings."""
        # Enable OpenAI if API key is provided
        if self.openai_api_key:
            self.openai_enabled = True
        
        # Enable Vertex AI if project ID is provided
        if self.vertex_project_id:
            self.vertex_enabled = True
        
        # Enable Bedrock if AWS credentials are in environment
        if os.getenv("AWS_ACCESS_KEY_ID") and os.getenv("AWS_SECRET_ACCESS_KEY"):
            self.bedrock_enabled = True
        
        # Enable LangSmith if API key is provided and explicitly enabled
        if self.langsmith_api_key and self.langsmith_enabled:
            self.langsmith_enabled = True
        else:
            self.langsmith_enabled = False
        
        # Validate integrations are enabled if their configs are set
        if self.jira_base_url and self.jira_token:
            self.jira_enabled = True
        
        if self.confluence_base_url and self.confluence_token:
            self.confluence_enabled = True
        
        if self.google_credentials_file:
            self.google_enabled = True
    
    def get_enabled_agents(self) -> list[str]:
        """Get list of enabled agents based on configuration."""
        agents = ["supervisor", "memory_agent", "retrieval_agent", "react_agent"]
        
        if self.research_enabled:
            agents.append("research_agent")
        
        if self.jira_enabled:
            agents.extend(["grooming_agent", "standup_agent", "project_review_agent"])
        
        return agents
    
    def get_enabled_tools(self) -> list[str]:
        """Get list of enabled tools based on configuration."""
        tools = ["memory", "date"]
        
        if self.jira_enabled:
            tools.append("jira")
        
        if self.confluence_enabled:
            tools.append("confluence")
        
        if self.google_enabled:
            tools.append("google")
        
        if self.research_enabled:
            tools.append("research")
        
        return tools


# Global settings instance
settings = Settings()

