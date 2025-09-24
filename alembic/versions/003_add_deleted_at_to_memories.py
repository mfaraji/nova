"""Add deleted_at column to memories table

Revision ID: 003_add_deleted_at_to_memories
Revises: 002_update_models_jsonb_enums
Create Date: 2025-01-20 15:00:00.000000

"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision = '003_add_deleted_at_to_memories'
down_revision = '002_update_models_jsonb_enums'
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Add deleted_at column to memories table
    op.add_column('memories', sa.Column('deleted_at', sa.DateTime(timezone=True), nullable=True))
    
    # Add index on deleted_at for soft delete queries
    op.create_index('ix_mem_deleted_at', 'memories', ['deleted_at'])


def downgrade() -> None:
    # Drop index and column
    op.drop_index('ix_mem_deleted_at', table_name='memories')
    op.drop_column('memories', 'deleted_at')
