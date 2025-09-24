"""Update message and memory models with JSONB, enums, and indexes

Revision ID: 002_update_models_jsonb_enums
Revises: 001_add_pgvector_index
Create Date: 2025-01-20 12:00:00.000000

"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision = '002_update_models_jsonb_enums'
down_revision = '001_add_pgvector_index'
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Create message_role enum type with uppercase values to match Python enum
    message_role_enum = postgresql.ENUM('USER', 'AGENT', 'TOOL', 'SYSTEM', name='message_role')
    message_role_enum.create(op.get_bind())
    
    # Update messages table
    # 1. Convert JSON to JSONB for meta_data
    op.execute("ALTER TABLE messages ALTER COLUMN meta_data TYPE jsonb USING meta_data::jsonb")
    
    # 2. First normalize any lowercase role values to uppercase
    op.execute("UPDATE messages SET role = UPPER(role)")
    
    # 3. Convert role column to use enum
    op.execute("ALTER TABLE messages ALTER COLUMN role TYPE message_role USING role::message_role")
    
    # 3. Add unique constraint on (session_id, seq_no)
    op.create_unique_constraint('uq_message_session_seq', 'messages', ['session_id', 'seq_no'])
    
    # 4. Add index on (session_id, seq_no)
    op.create_index('ix_message_session_seq', 'messages', ['session_id', 'seq_no'])
    
    # 5. Add GIN index on meta_data
    op.create_index('ix_message_meta_data_gin', 'messages', ['meta_data'], postgresql_using='gin')
    
    # Update memories table
    # 1. Convert JSON to JSONB for value
    op.execute("ALTER TABLE memories ALTER COLUMN value TYPE jsonb USING value::jsonb")
    
    # 2. Add GIN index on value
    op.create_index('ix_mem_value_gin', 'memories', ['value'], postgresql_using='gin')
    
    # Update sessions table
    # 1. Convert JSON to JSONB for meta_data
    op.execute("ALTER TABLE sessions ALTER COLUMN meta_data TYPE jsonb USING meta_data::jsonb")
    
    # 2. Add GIN index on meta_data
    op.create_index('ix_session_meta_data_gin', 'sessions', ['meta_data'], postgresql_using='gin')


def downgrade() -> None:
    # Drop indexes
    op.drop_index('ix_session_meta_data_gin', table_name='sessions')
    op.drop_index('ix_mem_value_gin', table_name='memories')
    op.drop_index('ix_message_meta_data_gin', table_name='messages')
    op.drop_index('ix_message_session_seq', table_name='messages')
    
    # Drop unique constraint
    op.drop_constraint('uq_message_session_seq', 'messages', type_='unique')
    
    # Convert back to JSON
    op.execute("ALTER TABLE sessions ALTER COLUMN meta_data TYPE json USING meta_data::json")
    op.execute("ALTER TABLE memories ALTER COLUMN value TYPE json USING value::json")
    op.execute("ALTER TABLE messages ALTER COLUMN meta_data TYPE json USING meta_data::json")
    
    # Convert role back to string
    op.execute("ALTER TABLE messages ALTER COLUMN role TYPE varchar(20) USING role::varchar(20)")
    
    # Drop enum type
    message_role_enum = postgresql.ENUM('USER', 'AGENT', 'TOOL', 'SYSTEM', name='message_role')
    message_role_enum.drop(op.get_bind())
