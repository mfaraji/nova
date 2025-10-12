from datetime import date, timedelta, datetime, timezone
from typing import List, Tuple, Callable
from pydantic import BaseModel, Field
from langchain_core.tools import tool
import os
import time
from zoneinfo import ZoneInfo

from .metadata import ToolMetadata

class DateSpanArgs(BaseModel):
    span: str = Field(..., description="e.g. 'last month', 'this month', 'last 7 days'")

@tool("resolve_date_span", args_schema=DateSpanArgs)
def resolve_date_span(span: str) -> dict:
    """Resolve natural spans into [start,end) ISO dates (system timezone, day granularity)."""
    # Use local timezone from TZ environment variable
    tz_name = os.environ.get('TZ', 'UTC')
    try:
        # Try to parse timezone name (e.g., "America/Toronto")
        if '/' in tz_name:
            local_tz = ZoneInfo(tz_name)
        else:
            # Handle abbreviated timezone names like "EDT"
            # For EDT, we know it's America/Toronto or America/New_York
            if tz_name in ['EDT', 'EST']:
                local_tz = ZoneInfo('America/Toronto')
            else:
                local_tz = ZoneInfo('UTC')
    except Exception:
        local_tz = ZoneInfo('UTC')
    
    # Get current time in the local timezone
    now_utc = datetime.now(timezone.utc)
    now_local = now_utc.astimezone(local_tz)
    today = now_local.date()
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
    elif span.lower() == "last 7 days":
        end = today
        start = end - timedelta(days=7)
    elif span.lower() == "last 30 days":
        end = today
        start = end - timedelta(days=30)
    elif span.lower() == "last 90 days":
        end = today
        start = end - timedelta(days=90)
    elif span.lower() == "last 180 days":
        end = today
        start = end - timedelta(days=180)
    elif span.lower() == "last 365 days":
        end = today
        start = end - timedelta(days=365)
    elif span.lower() == "today":
        end = today
        start = end
    elif span.lower() == "yesterday":
        end = today - timedelta(days=1)
        start = end
    elif span.lower() == "tomorrow":
        end = today + timedelta(days=1)
        start = end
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
