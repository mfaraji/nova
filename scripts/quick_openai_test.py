#!/usr/bin/env python3
"""
Quick OpenAI response time test - single request.
"""

import asyncio
import os
import time
from openai import AsyncOpenAI
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


async def quick_test():
    """Quick single request test."""
    
    # Get API key
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("❌ Error: OPENAI_API_KEY environment variable not set")
        return
    
    # Configuration
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    test_message = "Hello! Please respond with a brief greeting."
    
    print(f"🧪 Quick OpenAI Response Time Test")
    print(f"Model: {model}")
    print(f"Message: {test_message}")
    print("-" * 50)
    
    client = AsyncOpenAI(api_key=api_key)
    
    try:
        # Measure response time
        start_time = time.time()
        
        response = await client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": test_message}],
            max_tokens=100,
            temperature=0.7
        )
        
        end_time = time.time()
        latency_ms = int((end_time - start_time) * 1000)
        
        # Display results
        print(f"✅ Response received in: {latency_ms}ms")
        
        if response.usage:
            print(f"📊 Token usage:")
            print(f"   Prompt tokens: {response.usage.prompt_tokens}")
            print(f"   Completion tokens: {response.usage.completion_tokens}")
            print(f"   Total tokens: {response.usage.total_tokens}")
        
        if response.choices:
            content = response.choices[0].message.content
            print(f"💬 Response: {content[:100]}{'...' if len(content) > 100 else ''}")
            print(f"📏 Response length: {len(content)} characters")
        
        # Performance assessment
        if latency_ms < 1000:
            assessment = "🟢 Excellent (< 1s)"
        elif latency_ms < 2000:
            assessment = "🟡 Good (1-2s)"
        elif latency_ms < 3000:
            assessment = "🟠 Fair (2-3s)"
        else:
            assessment = "🔴 Slow (> 3s)"
        
        print(f"⚡ Performance: {assessment}")
        
    except Exception as e:
        end_time = time.time()
        latency_ms = int((end_time - start_time) * 1000)
        print(f"❌ Error after {latency_ms}ms: {e}")


if __name__ == "__main__":
    asyncio.run(quick_test())
