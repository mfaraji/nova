"""add pgvector index

Revision ID: 001_add_pgvector_index
Revises: 
Create Date: 2025-01-20 10:00:00.000000

"""
from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = '001_add_pgvector_index'
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Create pgvector index for cosine similarity search
    op.execute("""
        CREATE INDEX IF NOT EXISTS idx_memories_embedding_cos 
        ON memories USING ivfflat (embedding vector_cosine_ops) 
        WITH (lists=100)
    """)


def downgrade() -> None:
    # Drop the index
    op.execute("DROP INDEX IF EXISTS idx_memories_embedding_cos")
