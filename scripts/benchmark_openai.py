#!/usr/bin/env python3
"""
Benchmark script to measure OpenAI API response times.
Tests different models, message lengths, and scenarios.
"""

import asyncio
import json
import os
import statistics
import time
from datetime import datetime
from typing import List, Dict, Any

import openai
from openai import AsyncOpenAI
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Configuration
DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_MAX_TOKENS = 4096
DEFAULT_TEMPERATURE = 0.7


class OpenAIBenchmark:
    """Benchmark OpenAI API response times."""
    
    def __init__(self, api_key: str = None, model: str = DEFAULT_MODEL):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAI API key not found. Set OPENAI_API_KEY environment variable.")
        
        self.client = AsyncOpenAI(api_key=self.api_key)
        self.model = model
        self.results = []
    
    async def single_request(
        self, 
        messages: List[Dict[str, str]], 
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
        test_name: str = "default"
    ) -> Dict[str, Any]:
        """Send a single request and measure response time."""
        
        start_time = time.time()
        
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature
            )
            
            end_time = time.time()
            latency_ms = int((end_time - start_time) * 1000)
            
            result = {
                "test_name": test_name,
                "model": self.model,
                "latency_ms": latency_ms,
                "success": True,
                "timestamp": datetime.now().isoformat(),
                "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
                "completion_tokens": response.usage.completion_tokens if response.usage else 0,
                "total_tokens": response.usage.total_tokens if response.usage else 0,
                "response_length": len(response.choices[0].message.content) if response.choices else 0,
                "finish_reason": response.choices[0].finish_reason if response.choices else None
            }
            
            print(f"✅ {test_name}: {latency_ms}ms ({result['total_tokens']} tokens)")
            
        except Exception as e:
            end_time = time.time()
            latency_ms = int((end_time - start_time) * 1000)
            
            result = {
                "test_name": test_name,
                "model": self.model,
                "latency_ms": latency_ms,
                "success": False,
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            }
            
            print(f"❌ {test_name}: {latency_ms}ms (ERROR: {e})")
        
        self.results.append(result)
        return result
    
    async def run_benchmark_suite(self) -> Dict[str, Any]:
        """Run a comprehensive benchmark suite."""
        
        print(f"🚀 Starting OpenAI Benchmark Suite")
        print(f"Model: {self.model}")
        print(f"Timestamp: {datetime.now().isoformat()}")
        print("-" * 60)
        
        # Test scenarios
        test_scenarios = [
            {
                "name": "simple_question",
                "messages": [{"role": "user", "content": "What is 2+2?"}],
                "description": "Simple arithmetic question"
            },
            {
                "name": "memory_query_simulation",
                "messages": [{"role": "user", "content": "What is my jira project?"}],
                "description": "Simulates typical memory query"
            },
            {
                "name": "react_planning",
                "messages": [
                    {"role": "system", "content": "You are a helpful AI assistant. Analyze the user's request and decide what action to take."},
                    {"role": "user", "content": "I need to find information about my current sprint tasks and update their status."}
                ],
                "description": "ReAct-style planning task"
            },
            {
                "name": "structured_output",
                "messages": [
                    {"role": "system", "content": "Respond with a JSON object containing 'thought' and 'action' fields."},
                    {"role": "user", "content": "Help me organize my day"}
                ],
                "description": "Structured output request"
            },
            {
                "name": "long_context",
                "messages": [
                    {"role": "system", "content": "You are a helpful assistant. " + "Context: " + "This is background information. " * 100},
                    {"role": "user", "content": "Summarize the key points from the context."}
                ],
                "description": "Long context processing"
            }
        ]
        
        # Run each test scenario
        for scenario in test_scenarios:
            print(f"\n📋 Running: {scenario['description']}")
            await self.single_request(
                messages=scenario["messages"],
                test_name=scenario["name"]
            )
            
            # Small delay between requests to be respectful
            await asyncio.sleep(0.5)
        
        # Run multiple iterations of a simple test for consistency analysis
        print(f"\n🔄 Running consistency test (5 iterations)")
        consistency_results = []
        for i in range(5):
            result = await self.single_request(
                messages=[{"role": "user", "content": "Hello, how are you?"}],
                test_name=f"consistency_test_{i+1}"
            )
            consistency_results.append(result["latency_ms"])
            await asyncio.sleep(0.3)
        
        # Calculate statistics
        successful_results = [r for r in self.results if r["success"]]
        if successful_results:
            latencies = [r["latency_ms"] for r in successful_results]
            
            stats = {
                "total_requests": len(self.results),
                "successful_requests": len(successful_results),
                "failed_requests": len(self.results) - len(successful_results),
                "avg_latency_ms": statistics.mean(latencies),
                "median_latency_ms": statistics.median(latencies),
                "min_latency_ms": min(latencies),
                "max_latency_ms": max(latencies),
                "std_dev_ms": statistics.stdev(latencies) if len(latencies) > 1 else 0,
                "consistency_test_latencies": consistency_results,
                "consistency_std_dev": statistics.stdev(consistency_results) if len(consistency_results) > 1 else 0
            }
        else:
            stats = {"error": "No successful requests"}
        
        # Print summary
        print("\n" + "=" * 60)
        print("📊 BENCHMARK SUMMARY")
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
            print(f"Consistency Std Dev: {stats['consistency_std_dev']:.1f}ms")
            
            # Performance assessment
            avg_latency = stats['avg_latency_ms']
            if avg_latency < 1000:
                performance = "🟢 Excellent"
            elif avg_latency < 2000:
                performance = "🟡 Good"
            elif avg_latency < 3000:
                performance = "🟠 Fair"
            else:
                performance = "🔴 Slow"
            
            print(f"Performance Assessment: {performance}")
        else:
            print("❌ All requests failed")
        
        return {
            "model": self.model,
            "timestamp": datetime.now().isoformat(),
            "statistics": stats,
            "detailed_results": self.results
        }
    
    def save_results(self, filename: str = None):
        """Save benchmark results to JSON file."""
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"openai_benchmark_{self.model.replace('/', '_')}_{timestamp}.json"
        
        results_data = {
            "model": self.model,
            "timestamp": datetime.now().isoformat(),
            "results": self.results
        }
        
        with open(filename, 'w') as f:
            json.dump(results_data, f, indent=2)
        
        print(f"\n💾 Results saved to: {filename}")


async def main():
    """Main benchmark execution."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Benchmark OpenAI API response times")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="OpenAI model to test")
    parser.add_argument("--api-key", help="OpenAI API key (or set OPENAI_API_KEY env var)")
    parser.add_argument("--save", action="store_true", help="Save results to JSON file")
    parser.add_argument("--simple", action="store_true", help="Run only a simple test")
    
    args = parser.parse_args()
    
    try:
        benchmark = OpenAIBenchmark(api_key=args.api_key, model=args.model)
        
        if args.simple:
            # Simple single test
            print(f"🧪 Simple OpenAI Response Time Test")
            print(f"Model: {args.model}")
            print("-" * 40)
            
            await benchmark.single_request(
                messages=[{"role": "user", "content": "Hello! How are you today?"}],
                test_name="simple_test"
            )
        else:
            # Full benchmark suite
            await benchmark.run_benchmark_suite()
        
        if args.save:
            benchmark.save_results()
            
    except Exception as e:
        print(f"❌ Benchmark failed: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(asyncio.run(main()))
