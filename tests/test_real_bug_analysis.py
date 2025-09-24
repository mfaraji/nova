"""
Real end-to-end test for bug resolution analysis workflow.
Tests actual ReAct supervisor with: "Give me the average bug resolution last month"
"""

import asyncio
import uuid
from datetime import date

from app.services.graph.graph import create_react_graph, run_once
from app.services.graph.state import AgentState
from app.logging import get_logger

logger = get_logger(__name__)


async def test_real_bug_resolution_workflow():
    """
    Real test: Ask the ReAct supervisor to analyze bug resolution times.
    This will exercise the complete workflow with actual tools.
    """
    print("🧪 Starting Real Bug Resolution Analysis Test")
    print("=" * 60)
    
    # Create the actual ReAct graph
    print("1. Creating ReAct graph...")
    graph = await create_react_graph()
    print("   ✅ Graph created successfully")
    
    # Generate unique session ID
    session_id = uuid.uuid4()
    user_id = "test_user"
    
    # The actual user query
    user_query = "Give me the average bug resolution last month"
    
    print(f"2. Running query: '{user_query}'")
    print("   Session ID:", str(session_id))
    print("   User ID:", user_id)
    print()
    
    try:
        # Run the actual workflow
        result = await run_once(
            graph=graph,
            session_id=session_id,
            user_message=user_query,
            user_id=user_id
        )
        
        print("3. Workflow completed! Analyzing results...")
        print("=" * 60)
        
        # Analyze the conversation flow
        messages = result.get("messages", [])
        print(f"Total messages in conversation: {len(messages)}")
        print()
        
        # Track the actual workflow steps
        workflow_steps = []
        
        for i, msg in enumerate(messages):
            msg_type = type(msg).__name__
            print(f"Message {i+1}: {msg_type}")
            
            if hasattr(msg, 'content') and msg.content:
                content_preview = msg.content[:100] + "..." if len(msg.content) > 100 else msg.content
                print(f"   Content: {content_preview}")
            
            if hasattr(msg, 'tool_calls') and msg.tool_calls:
                for tool_call in msg.tool_calls:
                    tool_name = tool_call.get('name', 'unknown')
                    tool_args = tool_call.get('args', {})
                    workflow_steps.append(tool_name)
                    print(f"   🔧 Tool Call: {tool_name}")
                    print(f"      Args: {tool_args}")
            
            if hasattr(msg, 'name') and msg.name:
                print(f"   Tool: {msg.name}")
                if hasattr(msg, 'content'):
                    try:
                        # Try to parse tool result
                        import json
                        result_data = json.loads(msg.content)
                        print(f"   Result keys: {list(result_data.keys()) if isinstance(result_data, dict) else 'Not a dict'}")
                    except:
                        result_preview = msg.content[:100] + "..." if len(msg.content) > 100 else msg.content
                        print(f"   Result: {result_preview}")
            
            print()
        
        # Analyze the workflow
        print("4. Workflow Analysis:")
        print("=" * 60)
        print(f"Steps executed: {workflow_steps}")
        print()
        
        # Check if we followed the expected workflow
        expected_steps = ["resolve_date_span", "memory_search", "jira_search_issues"]
        
        print("Expected workflow validation:")
        for step in expected_steps:
            if step in workflow_steps:
                print(f"   ✅ {step} - EXECUTED")
            else:
                print(f"   ❌ {step} - MISSING")
        
        # Check for date resolution
        if "resolve_date_span" in workflow_steps:
            print("\n📅 Date Resolution Analysis:")
            # Find the date resolution result
            for i, msg in enumerate(messages):
                if hasattr(msg, 'name') and msg.name == 'resolve_date_span':
                    try:
                        import json
                        date_result = json.loads(msg.content)
                        print(f"   Date span: {date_result.get('label', 'unknown')}")
                        print(f"   Start: {date_result.get('start', 'unknown')}")
                        print(f"   End: {date_result.get('end', 'unknown')}")
                        
                        # Validate the dates
                        start_date = date.fromisoformat(date_result['start'])
                        end_date = date.fromisoformat(date_result['end'])
                        print(f"   ✅ Date range validated: {start_date} to {end_date}")
                    except Exception as e:
                        print(f"   ❌ Could not parse date result: {e}")
                    break
        
        # Check final response
        final_message = messages[-1] if messages else None
        if final_message and hasattr(final_message, 'content') and final_message.content:
            print("\n📊 Final Response:")
            print("=" * 40)
            print(final_message.content)
            print("=" * 40)
            
            # Check if response seems reasonable
            response_lower = final_message.content.lower()
            quality_checks = {
                "mentions_average": "average" in response_lower,
                "mentions_bugs": "bug" in response_lower,
                "mentions_time_period": any(term in response_lower for term in ["last month", "august", "month"]),
                "has_numbers": any(char.isdigit() for char in final_message.content),
            }
            
            print("\n🔍 Response Quality Analysis:")
            for check, passed in quality_checks.items():
                status = "✅" if passed else "❌"
                print(f"   {status} {check.replace('_', ' ').title()}: {passed}")
        
        # State analysis
        print(f"\n📈 State Analysis:")
        print(f"   Step count: {result.get('step_count', 0)}")
        print(f"   Agent turns: {result.get('agent_turns', {})}")
        print(f"   Errors: {len(result.get('errors', []))}")
        if result.get('errors'):
            print(f"   Error details: {result['errors']}")
        
        print("\n" + "=" * 60)
        print("🎉 Real workflow test completed!")
        
        return result
        
    except Exception as e:
        print(f"❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        raise


async def main():
    """Run the real test."""
    result = await test_real_bug_resolution_workflow()
    return result


if __name__ == "__main__":
    # Run the real test
    asyncio.run(main())
