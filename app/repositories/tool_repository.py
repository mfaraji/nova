"""Repository for tool catalog operations with semantic search."""

import asyncio
from datetime import datetime, timedelta
from typing import List, Optional, Dict, Any, Tuple
from uuid import UUID

from sqlalchemy import select, and_, or_, func, text
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.models.tool import Tool, ToolEmbedding, ToolStats, ToolPolicy
from app.logging import get_logger

logger = get_logger(__name__)


class ToolRepository:
    """Repository for tool catalog operations with embedding-based semantic search."""
    
    def __init__(self, db_session: AsyncSession):
        self.db = db_session
    
    async def list_enabled(
        self, 
        capabilities: Optional[List[str]] = None,
        tenant_id: Optional[str] = None,
        auth_scope: Optional[str] = None,
        sensitivity_levels: Optional[List[str]] = None
    ) -> List[Tool]:
        """List enabled tools filtered by capabilities, tenant, and auth scope."""
        import time
        list_start = time.time()
        
        query_build_start = time.time()
        query = select(Tool).options(
            selectinload(Tool.stats),
            selectinload(Tool.embeddings)
        ).where(Tool.enabled == True)
        
        # Filter by capabilities (array overlap)
        if capabilities:
            query = query.where(Tool.capabilities.op('&&')(capabilities))
        
        # Filter by tenant
        if tenant_id:
            query = query.where(or_(Tool.tenant_id == tenant_id, Tool.tenant_id.is_(None)))
        
        # Filter by auth scope
        if auth_scope:
            query = query.where(or_(Tool.auth_scope == auth_scope, Tool.auth_scope.is_(None)))
        
        # Filter by sensitivity levels
        if sensitivity_levels:
            query = query.where(Tool.sensitivity.in_(sensitivity_levels))
        query_build_time = (time.time() - query_build_start) * 1000
        
        execute_start = time.time()
        result = await self.db.execute(query)
        tools_list = list(result.scalars().all())
        execute_time = (time.time() - execute_start) * 1000
        total_time = (time.time() - list_start) * 1000
        
        logger.info(f"🔧 DB_LIST_ENABLED_TIMING: list_enabled={total_time:.1f}ms "
                   f"(query_build={query_build_time:.1f}ms, execute={execute_time:.1f}ms) "
                   f"-> {len(tools_list)} tools (caps={capabilities}, tenant={tenant_id}, auth={auth_scope})")
        return tools_list
    
    async def get_by_name(self, name: str) -> Optional[Tool]:
        """Get a tool by name."""
        query = select(Tool).options(
            selectinload(Tool.stats),
            selectinload(Tool.embeddings),
            selectinload(Tool.policies)
        ).where(Tool.name == name)
        
        result = await self.db.execute(query)
        return result.scalar_one_or_none()
    
    async def get_by_id(self, tool_id: UUID) -> Optional[Tool]:
        """Get a tool by ID."""
        query = select(Tool).options(
            selectinload(Tool.stats),
            selectinload(Tool.embeddings),
            selectinload(Tool.policies)
        ).where(Tool.id == tool_id)
        
        result = await self.db.execute(query)
        return result.scalar_one_or_none()
    
    async def upsert_tool(
        self,
        name: str,
        signature_json: Dict[str, Any],
        description_short: str,
        description_long: Optional[str] = None,
        capabilities: Optional[List[str]] = None,
        vendor: str = "internal",
        sensitivity: str = "read",
        owner_team: Optional[str] = None,
        auth_scope: Optional[str] = None,
        tenant_id: Optional[str] = None,
        version: str = "1.0.0"
    ) -> Tool:
        """Create or update a tool."""
        # Check if tool exists
        existing_tool = await self.get_by_name(name)
        
        if existing_tool:
            # Update existing tool
            existing_tool.version = version
            existing_tool.signature_json = signature_json
            existing_tool.description_short = description_short
            existing_tool.description_long = description_long
            existing_tool.capabilities = capabilities or []
            existing_tool.vendor = vendor
            existing_tool.sensitivity = sensitivity
            existing_tool.owner_team = owner_team
            existing_tool.auth_scope = auth_scope
            existing_tool.tenant_id = tenant_id
            existing_tool.updated_at = datetime.utcnow()
            
            await self.db.flush()
            return existing_tool
        else:
            # Create new tool
            new_tool = Tool(
                name=name,
                version=version,
                signature_json=signature_json,
                description_short=description_short,
                description_long=description_long,
                capabilities=capabilities or [],
                vendor=vendor,
                sensitivity=sensitivity,
                owner_team=owner_team,
                auth_scope=auth_scope,
                tenant_id=tenant_id
            )
            
            self.db.add(new_tool)
            await self.db.flush()
            
            # Create initial stats
            stats = ToolStats(tool_id=new_tool.id)
            self.db.add(stats)
            
            await self.db.flush()
            return new_tool
    
    async def upsert_embeddings(
        self,
        tool_id: UUID,
        chunks: List[Tuple[str, float, List[float]]]  # (chunk_type, weight, embedding)
    ) -> None:
        """Create or update tool embeddings."""
        # Delete existing embeddings
        await self.db.execute(
            text("DELETE FROM tool_embeddings WHERE tool_id = :tool_id"),
            {"tool_id": tool_id}
        )
        
        # Insert new embeddings
        for chunk_type, weight, embedding in chunks:
            embedding_obj = ToolEmbedding(
                tool_id=tool_id,
                chunk_type=chunk_type,
                weight=weight,
                embedding=embedding
            )
            self.db.add(embedding_obj)
        
        await self.db.flush()
    
    async def semantic_search(
        self,
        query_embedding: List[float],
        filter_tool_ids: Optional[List[UUID]] = None,
        k: int = 10,
        similarity_threshold: float = 0.3
    ) -> List[Tuple[Tool, float]]:
        """Perform semantic search over tool embeddings."""
        import time
        search_start = time.time()
        
        # Build the query with vector similarity
        query_build_start = time.time()
        query = select(
            Tool,
            func.max(1 - ToolEmbedding.embedding.cosine_distance(query_embedding)).label('similarity')
        ).join(ToolEmbedding).options(
            selectinload(Tool.stats)
        ).where(Tool.enabled == True)
        
        # Filter by specific tool IDs if provided
        if filter_tool_ids:
            query = query.where(Tool.id.in_(filter_tool_ids))
        
        # Group by tool and order by best similarity
        query = query.group_by(Tool.id).having(
            func.max(1 - ToolEmbedding.embedding.cosine_distance(query_embedding)) >= similarity_threshold
        ).order_by(
            func.max(1 - ToolEmbedding.embedding.cosine_distance(query_embedding)).desc()
        ).limit(k)
        query_build_time = (time.time() - query_build_start) * 1000
        
        try:
            execute_start = time.time()
            result = await self.db.execute(query)
            results_list = [(tool, float(similarity)) for tool, similarity in result.all()]
            execute_time = (time.time() - execute_start) * 1000
            total_time = (time.time() - search_start) * 1000
            
            logger.info(f"🔧 DB_SEMANTIC_SEARCH_TIMING: semantic_search={total_time:.1f}ms "
                       f"(query_build={query_build_time:.1f}ms, execute={execute_time:.1f}ms) "
                       f"-> {len(results_list)} results (threshold={similarity_threshold}, k={k})")
            return results_list
        except Exception as e:
            execute_time = (time.time() - search_start) * 1000
            logger.warning(f"🔧 DB_SEMANTIC_SEARCH_TIMING: semantic_search={execute_time:.1f}ms -> FAILED: {e}, using fallback")
            
            # Fallback to simple enabled tools query
            fallback_start = time.time()
            simple_query = select(Tool).options(selectinload(Tool.stats)).where(Tool.enabled == True)
            if filter_tool_ids:
                simple_query = simple_query.where(Tool.id.in_(filter_tool_ids))
            simple_query = simple_query.limit(k)
            
            result = await self.db.execute(simple_query)
            fallback_results = [(tool, 0.5) for tool in result.scalars().all()]  # Default similarity
            fallback_time = (time.time() - fallback_start) * 1000
            total_time = (time.time() - search_start) * 1000
            
            logger.info(f"🔧 DB_SEMANTIC_SEARCH_TIMING: fallback={fallback_time:.1f}ms, total={total_time:.1f}ms -> {len(fallback_results)} results")
            return fallback_results
    
    async def record_outcome(
        self,
        tool_id: UUID,
        success: bool,
        latency_ms: int
    ) -> None:
        """Record tool execution outcome for statistics."""
        try:
            # Get current stats
            stats_query = select(ToolStats).where(ToolStats.tool_id == tool_id)
            result = await self.db.execute(stats_query)
            stats = result.scalar_one_or_none()
            
            if not stats:
                # Create new stats record
                stats = ToolStats(
                    tool_id=tool_id,
                    weekly_calls=1,
                    success_rate=1.0 if success else 0.0,
                    avg_latency_ms=float(latency_ms),
                    last_used_at=datetime.utcnow()
                )
                self.db.add(stats)
            else:
                # Update existing stats with exponential moving average
                alpha = 0.1  # Smoothing factor
                stats.weekly_calls += 1
                
                # Update success rate (exponential moving average)
                current_success = 1.0 if success else 0.0
                stats.success_rate = (1 - alpha) * stats.success_rate + alpha * current_success
                
                # Update latency (exponential moving average)
                stats.avg_latency_ms = (1 - alpha) * stats.avg_latency_ms + alpha * float(latency_ms)
                
                stats.last_used_at = datetime.utcnow()
            
            await self.db.flush()
            
        except Exception as e:
            logger.error(f"Failed to record tool outcome for {tool_id}: {e}")
            # Don't raise - stats recording should not break tool execution
    
    async def cleanup_old_stats(self, days_old: int = 30) -> int:
        """Clean up old statistics (weekly_calls reset, old unused tools)."""
        cutoff_date = datetime.utcnow() - timedelta(days=days_old)
        
        # Reset weekly calls for old stats
        update_query = text("""
            UPDATE tool_stats 
            SET weekly_calls = 0 
            WHERE last_used_at < :cutoff_date OR last_used_at IS NULL
        """)
        
        result = await self.db.execute(update_query, {"cutoff_date": cutoff_date})
        return result.rowcount
    
    async def get_top_tools_by_usage(
        self,
        capabilities: Optional[List[str]] = None,
        limit: int = 10
    ) -> List[Tool]:
        """Get top tools by usage statistics."""
        query = select(Tool).join(ToolStats).options(
            selectinload(Tool.stats)
        ).where(Tool.enabled == True)
        
        if capabilities:
            query = query.where(Tool.capabilities.op('&&')(capabilities))
        
        # Order by composite score: usage * success_rate / avg_latency
        query = query.order_by(
            (ToolStats.weekly_calls * ToolStats.success_rate / 
             func.greatest(ToolStats.avg_latency_ms, 1.0)).desc()
        ).limit(limit)
        
        result = await self.db.execute(query)
        return result.scalars().all()
