#!/usr/bin/env python3
"""
Tool Catalog Sync Script

Synchronizes tools from the ToolRegistry to the database catalog.
Supports incremental sync (add new tools) and full refresh (delete all + reload).
"""

import argparse
import asyncio
import os
import sys
from datetime import datetime
from typing import Dict, List, Any, Optional

# Add the project root to the Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))

from app.models import AsyncSessionLocal
from app.repositories.tool_repository import ToolRepository
from app.services.embedding_service import embedding_service
from app.services.tools.registry import tool_registry
from app.logging import get_logger

logger = get_logger(__name__)


async def get_all_registry_tools() -> List[Dict[str, Any]]:
    """Extract all tools from the registry with their metadata."""
    tools = []
    
    # Get all tools from all capabilities
    for capability in ["general", "memory", "jira", "confluence", "retrieval", "metrics"]:
        try:
            capability_tools = tool_registry.get_tools(capability, include_writes=True)
            for tool in capability_tools:
                # Look up metadata from the registry
                tool_metadata = {
                    "name": tool.name,
                    "description_short": tool.description,
                    "description_long": getattr(tool, 'long_description', None) or tool.description,
                    "capabilities": [capability],
                    "vendor": "internal",
                    "sensitivity": "read",
                    "owner_team": "dev-tools",
                }
                
                # Get signature from args schema
                signature_json = {}
                if hasattr(tool, 'args_schema') and tool.args_schema:
                    try:
                        # Use model_json_schema() for Pydantic v2 compatibility
                        if hasattr(tool.args_schema, 'model_json_schema'):
                            signature_json = tool.args_schema.model_json_schema()
                        elif hasattr(tool.args_schema, 'schema'):
                            signature_json = tool.args_schema.schema()
                        else:
                            signature_json = {"type": "object", "properties": {}}
                    except Exception as e:
                        logger.warning(f"Failed to get schema for {tool.name}: {e}")
                        signature_json = {"type": "object", "properties": {}}
                
                # Look up real metadata from registry entries
                if tool.name in tool_registry._name_to_factory:
                    factory, metadata = tool_registry._name_to_factory[tool.name]
                    tool_metadata.update({
                        "sensitivity": metadata.get("sensitivity", "read"),
                        "vendor": metadata.get("vendor", "internal"),
                        "owner_team": metadata.get("owner_team", "dev-tools"),
                        "capabilities": metadata.get("capabilities", [capability]),
                    })
                
                tool_metadata["signature_json"] = signature_json
                
                # Avoid duplicates (same tool in multiple capabilities)
                if not any(t["name"] == tool.name for t in tools):
                    tools.append(tool_metadata)
                    
        except Exception as e:
            logger.warning(f"Failed to get tools for capability '{capability}': {e}")
    
    logger.info(f"Extracted {len(tools)} unique tools from registry")
    return tools


async def sync_tool_embeddings(tool_repo: ToolRepository, tool_record, tool_metadata: Dict[str, Any]) -> None:
    """Generate and sync embeddings for a tool."""
    if not embedding_service.enabled:
        logger.warning("Embedding service disabled, skipping embeddings")
        return
    
    embeddings_data = []
    
    # Generate embeddings for different parts of the tool
    texts_to_embed = [
        (tool_metadata["name"], "name", 1.0),
        (tool_metadata["description_short"], "short", 0.8),
        (tool_metadata.get("description_long", ""), "long", 0.6),
    ]
    
    for text, chunk_type, weight in texts_to_embed:
        if text and text.strip():
            try:
                embedding = await embedding_service.embed_text(text.strip())
                if embedding:
                    embeddings_data.append((chunk_type, weight, embedding))
                else:
                    logger.warning(f"Failed to generate embedding for {tool_record.name} ({chunk_type})")
            except Exception as e:
                logger.warning(f"Error generating embedding for {tool_record.name} ({chunk_type}): {e}")
    
    if embeddings_data:
        try:
            await tool_repo.upsert_embeddings(tool_record.id, embeddings_data)
            logger.debug(f"Synced {len(embeddings_data)} embeddings for {tool_record.name}")
        except Exception as e:
            logger.error(f"Failed to sync embeddings for {tool_record.name}: {e}")


async def sync_tools_incremental(tools: List[Dict[str, Any]]) -> None:
    """Sync tools incrementally - add new ones, update existing ones."""
    async with AsyncSessionLocal() as db:
        tool_repo = ToolRepository(db)
        
        added_count = 0
        updated_count = 0
        
        for tool_metadata in tools:
            try:
                # Check if tool exists
                existing_tool = await tool_repo.get_by_name(tool_metadata["name"])
                
                if existing_tool:
                    # Tool exists - check if we need to update
                    needs_update = (
                        existing_tool.description_short != tool_metadata["description_short"] or
                        existing_tool.signature_json != tool_metadata["signature_json"] or
                        existing_tool.sensitivity != tool_metadata["sensitivity"]
                    )
                    
                    if needs_update:
                        logger.info(f"Updating existing tool: {tool_metadata['name']}")
                        tool_record = await tool_repo.upsert_tool(
                            name=tool_metadata["name"],
                            signature_json=tool_metadata["signature_json"],
                            description_short=tool_metadata["description_short"],
                            description_long=tool_metadata.get("description_long"),
                            capabilities=tool_metadata.get("capabilities"),
                            vendor=tool_metadata.get("vendor", "internal"),
                            sensitivity=tool_metadata.get("sensitivity", "read"),
                            owner_team=tool_metadata.get("owner_team"),
                        )
                        await sync_tool_embeddings(tool_repo, tool_record, tool_metadata)
                        updated_count += 1
                    else:
                        logger.debug(f"Tool {tool_metadata['name']} is up to date")
                else:
                    # New tool - add it
                    logger.info(f"Adding new tool: {tool_metadata['name']}")
                    tool_record = await tool_repo.upsert_tool(
                        name=tool_metadata["name"],
                        signature_json=tool_metadata["signature_json"],
                        description_short=tool_metadata["description_short"],
                        description_long=tool_metadata.get("description_long"),
                        capabilities=tool_metadata.get("capabilities"),
                        vendor=tool_metadata.get("vendor", "internal"),
                        sensitivity=tool_metadata.get("sensitivity", "read"),
                        owner_team=tool_metadata.get("owner_team"),
                    )
                    await sync_tool_embeddings(tool_repo, tool_record, tool_metadata)
                    added_count += 1
                    
            except Exception as e:
                logger.error(f"Failed to sync tool {tool_metadata['name']}: {e}")
                continue
        
        await db.commit()
        logger.info(f"Incremental sync completed: {added_count} added, {updated_count} updated")


async def sync_tools_full_refresh(tools: List[Dict[str, Any]]) -> None:
    """Full refresh - delete all tools and reload from scratch."""
    async with AsyncSessionLocal() as db:
        tool_repo = ToolRepository(db)
        
        # Delete all existing tools (cascades to embeddings and stats)
        logger.info("Deleting all existing tools for full refresh...")
        try:
            # Use raw SQL for efficient bulk delete
            await db.execute("DELETE FROM tool_embeddings")
            await db.execute("DELETE FROM tool_stats") 
            await db.execute("DELETE FROM tool_policies")
            await db.execute("DELETE FROM tools")
            await db.commit()
            logger.info("Cleared existing tool catalog")
        except Exception as e:
            logger.error(f"Failed to clear existing tools: {e}")
            await db.rollback()
            return
        
        # Add all tools fresh
        added_count = 0
        for tool_metadata in tools:
            try:
                logger.info(f"Adding tool: {tool_metadata['name']}")
                tool_record = await tool_repo.upsert_tool(
                    name=tool_metadata["name"],
                    signature_json=tool_metadata["signature_json"],
                    description_short=tool_metadata["description_short"],
                    description_long=tool_metadata.get("description_long"),
                    capabilities=tool_metadata.get("capabilities"),
                    vendor=tool_metadata.get("vendor", "internal"),
                    sensitivity=tool_metadata.get("sensitivity", "read"),
                    owner_team=tool_metadata.get("owner_team"),
                )
                await sync_tool_embeddings(tool_repo, tool_record, tool_metadata)
                added_count += 1
                
            except Exception as e:
                logger.error(f"Failed to add tool {tool_metadata['name']}: {e}")
                continue
        
        await db.commit()
        logger.info(f"Full refresh completed: {added_count} tools loaded")


async def main():
    parser = argparse.ArgumentParser(description="Sync tool catalog from registry to database")
    parser.add_argument(
        "--full-refresh", 
        action="store_true",
        help="Delete all existing tools and reload from scratch"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true", 
        help="Show what would be done without making changes"
    )
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("Tool Catalog Sync")
    print("=" * 60)
    
    if args.dry_run:
        print("DRY RUN MODE - No changes will be made")
    
    if args.full_refresh:
        print("Mode: Full refresh (delete all + reload)")
    else:
        print("Mode: Incremental sync (add new + update existing)")
    
    try:
        # Extract tools from registry
        print("Extracting tools from registry...")
        tools = await get_all_registry_tools()
        
        if not tools:
            print("⚠️  No tools found in registry")
            return
        
        print(f"Found {len(tools)} tools to sync:")
        for tool in tools:
            sensitivity_note = f" [{tool['sensitivity']}]" if tool['sensitivity'] != 'read' else ""
            capabilities_note = f" ({', '.join(tool['capabilities'])})" if tool['capabilities'] else ""
            print(f"  • {tool['name']}: {tool['description_short'][:60]}...{sensitivity_note}{capabilities_note}")
        
        if args.dry_run:
            print("DRY RUN - Skipping database operations")
            return
        
        # Sync to database
        if args.full_refresh:
            await sync_tools_full_refresh(tools)
        else:
            await sync_tools_incremental(tools)
            
        print("✅ Tool catalog sync completed successfully!")
        
    except Exception as e:
        print(f"❌ Tool catalog sync failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
