"""Add tool catalog tables with pgvector support

Revision ID: 004_add_tool_catalog_tables
Revises: 003_add_deleted_at_to_memories
Create Date: 2025-09-24 00:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = '004_add_tool_catalog_tables'
down_revision: Union[str, None] = '003_add_deleted_at_to_memories'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Enable pgvector extension
    op.execute('CREATE EXTENSION IF NOT EXISTS vector')
    
    # Create tools table
    op.create_table('tools',
        sa.Column('id', sa.UUID(), nullable=False),
        sa.Column('name', sa.Text(), nullable=False),
        sa.Column('version', sa.Text(), nullable=False, server_default='1.0.0'),
        sa.Column('signature_json', postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column('description_short', sa.Text(), nullable=False),
        sa.Column('description_long', sa.Text(), nullable=True),
        sa.Column('capabilities', postgresql.ARRAY(sa.Text()), nullable=False, server_default='{}'),
        sa.Column('vendor', sa.Text(), nullable=False, server_default='internal'),
        sa.Column('sensitivity', sa.Text(), nullable=False, server_default='read'),
        sa.Column('owner_team', sa.Text(), nullable=True),
        sa.Column('auth_scope', sa.Text(), nullable=True),
        sa.Column('enabled', sa.Boolean(), nullable=False, server_default='true'),
        sa.Column('tenant_id', sa.Text(), nullable=True),
        sa.Column('created_at', sa.TIMESTAMP(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.Column('updated_at', sa.TIMESTAMP(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.Column('deprecation_at', sa.TIMESTAMP(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('name')
    )
    
    # Create tool_embeddings table
    op.create_table('tool_embeddings',
        sa.Column('tool_id', sa.UUID(), nullable=False),
        sa.Column('chunk_type', sa.Text(), nullable=False),
        sa.Column('weight', sa.Float(), nullable=False, server_default='1.0'),
        sa.Column('embedding', postgresql.ARRAY(sa.Float()), nullable=False),  # Will be converted to vector type
        sa.ForeignKeyConstraint(['tool_id'], ['tools.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('tool_id', 'chunk_type')
    )
    
    # Create tool_stats table  
    op.create_table('tool_stats',
        sa.Column('tool_id', sa.UUID(), nullable=False),
        sa.Column('weekly_calls', sa.Integer(), nullable=False, server_default='0'),
        sa.Column('success_rate', sa.Float(), nullable=False, server_default='0.0'),
        sa.Column('avg_latency_ms', sa.Float(), nullable=False, server_default='0.0'),
        sa.Column('last_used_at', sa.TIMESTAMP(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(['tool_id'], ['tools.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('tool_id')
    )
    
    # Create tool_policies table (scaffold for future use)
    op.create_table('tool_policies',
        sa.Column('tool_id', sa.UUID(), nullable=False),
        sa.Column('policy_json', postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.ForeignKeyConstraint(['tool_id'], ['tools.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('tool_id')
    )
    
    # Convert embedding column to vector type (1536 dims for OpenAI ada-002)
    # TODO: Make dimensions configurable based on embedding service
    op.execute('ALTER TABLE tool_embeddings ALTER COLUMN embedding TYPE vector(1536) USING embedding::vector(1536)')
    
    # Create indexes
    op.create_index('ix_tools_enabled', 'tools', ['enabled'])
    op.create_index('ix_tools_capabilities', 'tools', ['capabilities'], postgresql_using='gin')
    op.create_index('ix_tools_tenant_id', 'tools', ['tenant_id'])
    op.create_index('ix_tools_sensitivity', 'tools', ['sensitivity'])
    
    op.create_index('ix_tool_embeddings_embedding', 'tool_embeddings', ['embedding'], postgresql_using='ivfflat', postgresql_ops={'embedding': 'vector_cosine_ops'})
    
    op.create_index('ix_tool_stats_last_used', 'tool_stats', ['last_used_at'])
    op.create_index('ix_tool_stats_success_rate', 'tool_stats', ['success_rate'])


def downgrade() -> None:
    op.drop_table('tool_policies')
    op.drop_table('tool_stats') 
    op.drop_table('tool_embeddings')
    op.drop_table('tools')
    # Note: We don't drop the vector extension as other tables might use it
