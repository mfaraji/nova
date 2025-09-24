from datetime import date, timedelta
from typing import List, Tuple, Callable
from pydantic import BaseModel, Field
from langchain_core.tools import tool

from .metadata import ToolMetadata

class DateSpanArgs(BaseModel):
    span: str = Field(..., description="e.g. 'last month', 'this month', 'last 7 days'")

@tool("resolve_date_span", args_schema=DateSpanArgs)
def resolve_date_span(span: str) -> dict:
    """Resolve natural spans into [start,end) ISO dates (UTC, day granularity)."""
    today = date.today()
    if span.lower() == "last month":
        # Get first day of current month
        current_month_start = today.replace(day=1)
        end = current_month_start
        # Get first day of last month
        start = (current_month_start - timedelta(days=1)).replace(day=1)
    elif span.lower() == "this month":
        start = today.replace(day=1)
        # naive: next month start
        if today.month == 12:
            end = date(today.year+1, 1, 1)
        else:
            end = date(today.year, today.month+1, 1)
    else:
        # fallback: last 30 days
        end = date.today() + timedelta(days=1)
        start = end - timedelta(days=30)
    return {"start": start.isoformat(), "end": end.isoformat(), "label": span}


def get_date_entries() -> List[Tuple[Callable[[], tool], ToolMetadata]]:
    """Get date tool entries for the tool registry."""
    return [
        (
            lambda: resolve_date_span,
            ToolMetadata(
                capabilities=["general"],
                vendor="internal",
                rate_limit_per_minute=60,
                timeout_seconds=10
            )
        )
    ]
