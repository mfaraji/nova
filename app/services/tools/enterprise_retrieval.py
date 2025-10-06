"""Enterprise retrieval orchestrator with bounded fan-out across dynamic sources."""

from __future__ import annotations

import asyncio
import time
from typing import Any, Dict, List, Optional

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.logging import get_logger

logger = get_logger(__name__)


class EnterpriseRetrievalArgs(BaseModel):
    """Arguments for enterprise retrieval orchestration."""
    query: str = Field(..., description="Search query")
    exclude: List[str] = Field(default=[], description="Source IDs to exclude")
    time_budget_s: int = Field(default=6, description="Maximum time budget in seconds")
    top_k: int = Field(default=5, description="Maximum results to return")
    prefer: Optional[str] = Field(None, description="Source ID to lightly boost in ranking")


@tool("enterprise_retrieval", args_schema=EnterpriseRetrievalArgs)
async def enterprise_retrieval(
    query: str,
    exclude: List[str] = [],
    time_budget_s: int = 6,
    top_k: int = 5,
    prefer: Optional[str] = None
) -> dict:
    """
    Orchestrate concurrent retrieval across multiple knowledge sources with time budget.
    
    Args:
        query: Search query string
        exclude: List of source IDs to exclude from search
        time_budget_s: Maximum time budget for all searches
        top_k: Maximum number of results to return
        prefer: Source ID to boost in ranking
        
    Returns:
        Aggregated and ranked results from multiple sources
    """
    start_time = time.time()
    exclude = exclude or []
    
    try:
        # Get available sources, excluding specified ones (lazy import to avoid circular dependency)
        from app.services.tools.registry import tool_registry
        all_handles = tool_registry.get_sources("search")
        handles = [h for h in all_handles if h.spec().id not in exclude]
        
        if not handles:
            return {
                "ok": False,
                "error": "No available sources after exclusions",
                "query": query,
                "elapsed_s": time.time() - start_time,
                "sources": [],
                "diagnostics": [],
                "results": []
            }
        
        logger.info(f"Starting enterprise retrieval across {len(handles)} sources for: '{query}'")
        
        # Create search tasks for each source
        tasks = []
        source_specs = {}
        
        for handle in handles:
            spec = handle.spec()
            source_specs[spec.id] = spec
            
            # Determine top_k for this source (distribute evenly)
            source_top_k = max(1, top_k // len(handles))
            
            # Create task with per-source timeout
            task = asyncio.create_task(
                _search_with_timeout(handle, query, source_top_k, spec.per_call_timeout_s),
                name=f"search_{spec.id}"
            )
            tasks.append((task, spec.id))
        
        # Wait for tasks with global time budget
        completed_tasks = []
        pending_tasks = []
        
        try:
            done, pending = await asyncio.wait(
                [task for task, _ in tasks],
                timeout=time_budget_s,
                return_when=asyncio.ALL_COMPLETED
            )
            
            # Process completed tasks
            for task in done:
                for original_task, source_id in tasks:
                    if original_task == task:
                        completed_tasks.append((task, source_id))
                        break
            
            # Cancel pending tasks
            for task in pending:
                task.cancel()
                for original_task, source_id in tasks:
                    if original_task == task:
                        pending_tasks.append(source_id)
                        break
                        
        except asyncio.TimeoutError:
            # Cancel all tasks if global timeout exceeded
            for task, source_id in tasks:
                if not task.done():
                    task.cancel()
                    pending_tasks.append(source_id)
        
        # Collect results and diagnostics
        all_results = []
        diagnostics = []
        successful_sources = []
        
        for task, source_id in completed_tasks:
            try:
                result = await task
                diagnostics.append({
                    "ok": result.get("ok", False),
                    "source": source_id,
                    "results_count": len(result.get("results", [])),
                    "error": result.get("error")
                })
                
                if result.get("ok", False):
                    successful_sources.append(source_id)
                    # Add source metadata to each result
                    for item in result.get("results", []):
                        item["_src"] = source_id
                        all_results.append(item)
                        
            except Exception as e:
                logger.warning(f"Error processing results from {source_id}: {e}")
                diagnostics.append({
                    "ok": False,
                    "source": source_id,
                    "results_count": 0,
                    "error": str(e)
                })
        
        # Add diagnostics for cancelled/pending sources
        for source_id in pending_tasks:
            diagnostics.append({
                "ok": False,
                "source": source_id,
                "results_count": 0,
                "error": "Cancelled due to time budget"
            })
        
        # Rank and limit results
        ranked_results = _rank_results(all_results, source_specs, prefer)
        final_results = ranked_results[:top_k]
        
        elapsed_s = time.time() - start_time
        
        logger.info(f"Enterprise retrieval completed in {elapsed_s:.2f}s: "
                   f"{len(final_results)} results from {len(successful_sources)} sources")
        
        return {
            "ok": True,
            "query": query,
            "elapsed_s": elapsed_s,
            "sources": [h.spec().id for h in handles],
            "diagnostics": diagnostics,
            "results": final_results
        }
        
    except Exception as e:
        logger.error(f"Enterprise retrieval error: {e}")
        return {
            "ok": False,
            "error": str(e),
            "query": query,
            "elapsed_s": time.time() - start_time,
            "sources": [],
            "diagnostics": [],
            "results": []
        }


async def _search_with_timeout(handle, query: str, top_k: int, timeout_s: int) -> Dict[str, Any]:
    """Execute search with per-source timeout."""
    try:
        return await asyncio.wait_for(
            handle.search(query, top_k),
            timeout=timeout_s
        )
    except asyncio.TimeoutError:
        return {
            "ok": False,
            "results": [],
            "error": f"Timeout after {timeout_s}s"
        }
    except Exception as e:
        return {
            "ok": False,
            "results": [],
            "error": str(e)
        }


def _rank_results(results: List[Dict[str, Any]], source_specs: Dict[str, Any], prefer: Optional[str]) -> List[Dict[str, Any]]:
    """Rank results by quality and preference."""
    
    def calculate_score(result: Dict[str, Any]) -> float:
        score = 0.0
        
        # Base quality score
        if result.get("title") or result.get("summary"):
            score += 2.0
        if result.get("url"):
            score += 1.0
        if result.get("updated"):
            score += 1.0
        
        # Source preference bonus
        source_id = result.get("_src")
        if source_id == prefer:
            score += 0.5
        
        # Confidence bonus from source
        if source_id in source_specs:
            spec = source_specs[source_id]
            if spec.confidence_fn:
                try:
                    # Create a mock payload for confidence calculation
                    mock_payload = {"ok": True, "results": [result]}
                    confidence = spec.confidence_fn(mock_payload)
                    score += confidence * 1.0
                except Exception:
                    pass  # Skip confidence bonus if calculation fails
        
        return score
    
    # Sort by calculated score (descending)
    return sorted(results, key=calculate_score, reverse=True)
