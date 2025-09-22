#!/usr/bin/env python3
"""
Script to setup PostgreSQL checkpointer tables.
Run this once to initialize the checkpoint tables in your database.
"""

import asyncio
import os
import sys
from pathlib import Path

# Add the project root to the Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from app.services.graph import setup_checkpointer
from app.logging import get_logger

logger = get_logger(__name__)


async def main():
    """Setup checkpointer tables."""
    try:
        logger.info("Setting up PostgreSQL checkpointer...")
        
        checkpointer = await setup_checkpointer()
        
        if checkpointer:
            logger.info("✅ Checkpointer setup completed successfully!")
            logger.info("The following tables were created:")
            logger.info("  - checkpoints")
            logger.info("  - checkpoint_blobs") 
            logger.info("  - checkpoint_writes")
        else:
            logger.warning("⚠️  Checkpointer setup skipped (no database URL found)")
            logger.info("Set DATABASE_URL environment variable to enable checkpointing")
            
    except Exception as e:
        logger.error(f"❌ Failed to setup checkpointer: {e}")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
