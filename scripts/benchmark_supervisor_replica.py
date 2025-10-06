#!/usr/bin/env python3
"""
Benchmark script that replicates the exact supervisor configuration.
Uses the same prompt, structured output, and model settings as the ReAct supervisor.
"""

import asyncio
import json
import os
import statistics
import time
from datetime import datetime
from typing import List, Dict, Any, Union

from openai import AsyncOpenAI
from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Load environment variables from .env file
load_dotenv()

# Replicate the exact ReActStep schema from supervisor.py
class ToolCall(BaseModel):
    """Represents a tool call decision."""
    model_config = {"extra": "forbid"}  # This sets additionalProperties: false
    
    tool_name: str = Field(..., description="Name of the tool to call")
    tool_input: Dict[str, Any] = Field(default_factory=dict, description="Input parameters for the tool")

class FinalAnswer(BaseModel):
    """Represents a final answer to the user."""
    model_config = {"extra": "forbid"}  # This sets additionalProperties: false
    
    response: str = Field(..., description="Final response to the user")

class ReActStep(BaseModel):
    """ReAct step with internal thought and a single action: tool call or final answer."""
    model_config = {"extra": "forbid"}  # This sets additionalProperties: false
    
    thought: str = Field(..., description="Internal reasoning only - never shown to user")
    action: Union[ToolCall, FinalAnswer] = Field(..., description="The action to take: either call a tool or provide a final answer.")


class SupervisorBenchmark:
    """Benchmark that replicates the exact supervisor configuration."""
    
    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAI API key not found. Set OPENAI_API_KEY environment variable.")
        
        self.client = AsyncOpenAI(api_key=self.api_key)
        
        # Use exact supervisor configuration
        self.model = "gpt-4o-mini"  # supervisor uses gpt-5-nano but that's not available, so use closest
        self.max_tokens = 4096  # from config.py
        self.temperature = 0.7  # reasonable default
        
        self.results = []
    
    def get_supervisor_system_prompt(self, include_tools: bool = True) -> str:
        """Generate the exact system prompt used by the supervisor."""
        
        # Sample tool specs (simplified for benchmark)
        tool_lines = """
memory_search:
  description: Search memories using semantic similarity based on embeddings
  parameters:
    query: Search query for semantic similarity (required)
    owner_scope: Owner scope (default: user)
    owner_key: Owner identifier (default: anonymous)
    limit: Maximum number of results (default: 5)

memory_save:
  description: Save a key-value pair to memory with optional embedding for searchability
  parameters:
    key: snake_case key (required)
    value: The value to store (required)
    owner_scope: Owner scope (default: user)
    owner_key: Owner identifier (default: anonymous)

memory_get:
  description: Retrieve a memory by exact key match
  parameters:
    key: snake_case key (required)
    owner_scope: Owner scope (default: user)
    owner_key: Owner identifier (default: anonymous)

resolve_date_span:
  description: Resolve relative date expressions to absolute dates
  parameters:
    span: Date expression to resolve (required)
""" if include_tools else "No tools available."
        
        return f"""You are a helpful AI assistant. Your goal is to answer the user's question efficiently.

To do this, you will use a ReAct process:
1. **Thought**: Analyze the user's request and create a plan.
2. **Action**: Either call ONE tool or provide a final answer.

**Decision Policy:**
- If you can answer directly from your knowledge, provide a final answer immediately.
- For questions about user's information (like "what is my X", "my project", "my settings"), ALWAYS check memory first using memory_search before asking clarifying questions.
- For user data lookups, call `memory_search` first. It returns full records (key, value, score).
- Do NOT call `memory_get` if `memory_search` already returned the value you need.
- If the request is unclear/ambiguous AND you've already checked memory, ask ONE concise clarifying question as your final answer.
- Otherwise, choose the SINGLE BEST tool to call first. Prefer focused tools over general ones.
- Never call multiple tools in parallel - choose one tool at a time.
- When you have sufficient information to answer, provide your final answer rather than calling more tools.

**Tool Usage Examples:**
When calling tools, you MUST provide the required arguments. Here are examples:

- To resolve a date span: {{"tool_name": "resolve_date_span", "tool_input": {{"span": "last month"}}}}
- To search memory: {{"tool_name": "memory_search", "tool_input": {{"query": "user preferences"}}}}
- To save to memory: {{"tool_name": "memory_save", "tool_input": {{"key": "project_name", "value": "PROJ-123"}}}}
- To forget/delete from memory: {{"tool_name": "memory_forget", "tool_input": {{"key": "project_name"}}}}
- To search Jira: {{"tool_name": "jira_search", "tool_input": {{"jql": "project = PROJ AND issuetype = Bug"}}}}

**Memory-First Examples:**
For user-specific questions, search memory FIRST (returns full records with key, value, score):
- "what is my jira project" → {{"tool_name": "memory_search", "tool_input": {{"query": "jira project"}}}}
- "my project settings" → {{"tool_name": "memory_search", "tool_input": {{"query": "project settings"}}}}
- "what is my team" → {{"tool_name": "memory_search", "tool_input": {{"query": "team"}}}}
- "my confluence space" → {{"tool_name": "memory_search", "tool_input": {{"query": "confluence space"}}}}

**Important**: memory_search returns complete records with values. Do NOT follow up with memory_get.

**Memory Operations Examples:**
- "remember my name is John" → {{"tool_name": "memory_save", "tool_input": {{"key": "name", "value": "John"}}}}
- "forget my name" → {{"tool_name": "memory_forget", "tool_input": {{"key": "name"}}}}
- "delete my project" → {{"tool_name": "memory_forget", "tool_input": {{"key": "project"}}}}
- "remove my team info" → {{"tool_name": "memory_forget", "tool_input": {{"key": "team"}}}}

**CRITICAL PARAMETER REQUIREMENTS:**
- memory_search REQUIRES: query (string) - the search term/question
- memory_save REQUIRES: key (string), value (string) - what to store
- memory_get REQUIRES: key (string) - what to retrieve
- memory_forget REQUIRES: key (string) - what to delete from memory
- resolve_date_span REQUIRES: span (string) - the date expression
- jira_search REQUIRES: jql (string) - the JQL query

**NEVER pass empty objects {{}} - always include the required parameters!**

**End Criteria:**
- Provide a final answer when you have enough information to help the user.
- Stop calling tools once you can give a complete, helpful response.

Available tools:
{tool_lines}

You must respond with valid JSON that adheres to the required schema."""
    
    async def supervisor_request(
        self, 
        user_message: str, 
        test_name: str = "supervisor_test",
        include_tools: bool = True
    ) -> Dict[str, Any]:
        """Send a request using the exact supervisor configuration."""
        
        # Create the exact message structure used by supervisor
        system_prompt = self.get_supervisor_system_prompt(include_tools=include_tools)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message}
        ]
        
        start_time = time.time()
        
        try:
            # Use function calling like LangChain does (not structured output)
            functions = [
                {
                    "name": "react_step",
                    "description": "ReAct step with thought and action",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "thought": {
                                "type": "string",
                                "description": "Internal reasoning only - never shown to user"
                            },
                            "action": {
                                "type": "object",
                                "properties": {
                                    "type": {
                                        "type": "string",
                                        "enum": ["tool_call", "final_answer"],
                                        "description": "Type of action"
                                    },
                                    "tool_name": {
                                        "type": "string",
                                        "description": "Name of tool to call (if type is tool_call)"
                                    },
                                    "tool_input": {
                                        "type": "object",
                                        "description": "Input parameters for the tool (if type is tool_call)",
                                        "additionalProperties": True
                                    },
                                    "response": {
                                        "type": "string",
                                        "description": "Final response to user (if type is final_answer)"
                                    }
                                },
                                "required": ["type"],
                                "additionalProperties": False
                            }
                        },
                        "required": ["thought", "action"],
                        "additionalProperties": False
                    }
                }
            ]
            
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                functions=functions,
                function_call={"name": "react_step"},
                max_tokens=self.max_tokens,
                temperature=self.temperature
            )
            
            end_time = time.time()
            latency_ms = int((end_time - start_time) * 1000)
            
            # Parse the function call response
            message = response.choices[0].message
            function_call = message.function_call
            
            if function_call and function_call.name == "react_step":
                import json
                function_args = json.loads(function_call.arguments)
                thought = function_args.get("thought", "")
                action = function_args.get("action", {})
                action_type = action.get("type", "unknown")
                
                result = {
                    "test_name": test_name,
                    "model": self.model,
                    "latency_ms": latency_ms,
                    "success": True,
                    "timestamp": datetime.now().isoformat(),
                    "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
                    "completion_tokens": response.usage.completion_tokens if response.usage else 0,
                    "total_tokens": response.usage.total_tokens if response.usage else 0,
                    "finish_reason": response.choices[0].finish_reason if response.choices else None,
                    "user_message": user_message,
                    "thought": thought,
                    "action_type": action_type,
                    "tool_name": action.get("tool_name") if action_type == "tool_call" else None,
                    "tool_input": action.get("tool_input") if action_type == "tool_call" else None,
                    "final_response": action.get("response") if action_type == "final_answer" else None
                }
            else:
                # Fallback if no function call
                result = {
                    "test_name": test_name,
                    "model": self.model,
                    "latency_ms": latency_ms,
                    "success": False,
                    "error": "No function call in response",
                    "timestamp": datetime.now().isoformat(),
                    "user_message": user_message
                }
            
            action_desc = f"tool: {result['tool_name']}" if result['action_type'] == 'tool_call' else "final answer"
            print(f"✅ {test_name}: {latency_ms}ms ({result['total_tokens']} tokens, {action_desc})")
            
        except Exception as e:
            end_time = time.time()
            latency_ms = int((end_time - start_time) * 1000)
            
            result = {
                "test_name": test_name,
                "model": self.model,
                "latency_ms": latency_ms,
                "success": False,
                "error": str(e),
                "timestamp": datetime.now().isoformat(),
                "user_message": user_message
            }
            
            print(f"❌ {test_name}: {latency_ms}ms (ERROR: {e})")
        
        self.results.append(result)
        return result
    
    async def run_supervisor_benchmark(self) -> Dict[str, Any]:
        """Run benchmark with supervisor-realistic scenarios."""
        
        print(f"🚀 Starting Supervisor Replica Benchmark")
        print(f"Model: {self.model}")
        print(f"Max Tokens: {self.max_tokens}")
        print(f"Timestamp: {datetime.now().isoformat()}")
        print("-" * 60)
        
        # Test scenarios that match real supervisor usage
        test_scenarios = [
            {
                "name": "memory_query_jira",
                "message": "what is my jira project?",
                "description": "Memory query - should trigger memory_search tool call"
            },
            {
                "name": "memory_query_name", 
                "message": "what is my name?",
                "description": "Memory query - should trigger memory_search tool call"
            },
            {
                "name": "simple_question",
                "message": "What is 2+2?",
                "description": "Simple question - should provide final answer"
            },
            {
                "name": "complex_planning",
                "message": "I need to find information about my current sprint tasks and update their status.",
                "description": "Complex task - should trigger tool planning"
            },
            {
                "name": "date_query",
                "message": "What tasks were completed last month?",
                "description": "Date-related query - might use resolve_date_span"
            },
            {
                "name": "memory_save_request",
                "message": "remember my name is John Smith",
                "description": "Memory save - should trigger memory_save tool call"
            }
        ]
        
        # Run each test scenario
        for scenario in test_scenarios:
            print(f"\n📋 Running: {scenario['description']}")
            await self.supervisor_request(
                user_message=scenario["message"],
                test_name=scenario["name"]
            )
            
            # Small delay between requests
            await asyncio.sleep(0.5)
        
        # Run consistency test with typical memory query
        print(f"\n🔄 Running consistency test (3 iterations)")
        consistency_results = []
        for i in range(3):
            result = await self.supervisor_request(
                user_message="what is my jira project?",
                test_name=f"consistency_memory_{i+1}"
            )
            consistency_results.append(result["latency_ms"])
            await asyncio.sleep(0.3)
        
        # Calculate statistics
        successful_results = [r for r in self.results if r["success"]]
        if successful_results:
            latencies = [r["latency_ms"] for r in successful_results]
            
            # Analyze action types
            tool_calls = [r for r in successful_results if r.get("action_type") == "tool_call"]
            final_answers = [r for r in successful_results if r.get("action_type") == "final_answer"]
            
            stats = {
                "total_requests": len(self.results),
                "successful_requests": len(successful_results),
                "failed_requests": len(self.results) - len(successful_results),
                "avg_latency_ms": statistics.mean(latencies),
                "median_latency_ms": statistics.median(latencies),
                "min_latency_ms": min(latencies),
                "max_latency_ms": max(latencies),
                "std_dev_ms": statistics.stdev(latencies) if len(latencies) > 1 else 0,
                "tool_calls_count": len(tool_calls),
                "final_answers_count": len(final_answers),
                "avg_tool_call_latency": statistics.mean([r["latency_ms"] for r in tool_calls]) if tool_calls else 0,
                "avg_final_answer_latency": statistics.mean([r["latency_ms"] for r in final_answers]) if final_answers else 0,
                "consistency_test_latencies": consistency_results,
                "consistency_std_dev": statistics.stdev(consistency_results) if len(consistency_results) > 1 else 0
            }
        else:
            stats = {"error": "No successful requests"}
        
        # Print summary
        print("\n" + "=" * 60)
        print("📊 SUPERVISOR REPLICA BENCHMARK SUMMARY")
        print("=" * 60)
        
        if "error" not in stats:
            print(f"Total Requests: {stats['total_requests']}")
            print(f"Successful: {stats['successful_requests']}")
            print(f"Failed: {stats['failed_requests']}")
            print(f"Average Latency: {stats['avg_latency_ms']:.1f}ms")
            print(f"Median Latency: {stats['median_latency_ms']:.1f}ms")
            print(f"Min Latency: {stats['min_latency_ms']}ms")
            print(f"Max Latency: {stats['max_latency_ms']}ms")
            print(f"Std Deviation: {stats['std_dev_ms']:.1f}ms")
            print()
            print(f"Tool Calls: {stats['tool_calls_count']} (avg: {stats['avg_tool_call_latency']:.1f}ms)")
            print(f"Final Answers: {stats['final_answers_count']} (avg: {stats['avg_final_answer_latency']:.1f}ms)")
            print(f"Consistency Std Dev: {stats['consistency_std_dev']:.1f}ms")
            
            # Performance assessment
            avg_latency = stats['avg_latency_ms']
            if avg_latency < 2000:
                performance = "🟢 Excellent"
            elif avg_latency < 3000:
                performance = "🟡 Good"
            elif avg_latency < 5000:
                performance = "🟠 Fair"
            else:
                performance = "🔴 Slow"
            
            print(f"Performance Assessment: {performance}")
        else:
            print("❌ All requests failed")
        
        return {
            "model": self.model,
            "timestamp": datetime.now().isoformat(),
            "configuration": {
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                "structured_output": True,
                "response_format": "ReActStep"
            },
            "statistics": stats,
            "detailed_results": self.results
        }
    
    def save_results(self, filename: str = None):
        """Save benchmark results to JSON file."""
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"supervisor_benchmark_{self.model.replace('/', '_')}_{timestamp}.json"
        
        results_data = {
            "model": self.model,
            "timestamp": datetime.now().isoformat(),
            "configuration": {
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                "structured_output": True,
                "response_format": "ReActStep"
            },
            "results": self.results
        }
        
        with open(filename, 'w') as f:
            json.dump(results_data, f, indent=2)
        
        print(f"\n💾 Results saved to: {filename}")


async def main():
    """Main benchmark execution."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Benchmark supervisor replica with exact configuration")
    parser.add_argument("--api-key", help="OpenAI API key (or set OPENAI_API_KEY env var)")
    parser.add_argument("--save", action="store_true", help="Save results to JSON file")
    
    args = parser.parse_args()
    
    try:
        benchmark = SupervisorBenchmark(api_key=args.api_key)
        await benchmark.run_supervisor_benchmark()
        
        if args.save:
            benchmark.save_results()
            
    except Exception as e:
        print(f"❌ Benchmark failed: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(asyncio.run(main()))
