# OpenAI Benchmark Scripts

Scripts to measure OpenAI API response times and help identify performance bottlenecks.

## Scripts

### 1. `quick_openai_test.py` - Quick Single Test
Simple script for a fast response time check.

**Usage:**
```bash
# API key is automatically loaded from .env file
# Just run the test (uses gpt-4o-mini by default)
python scripts/quick_openai_test.py

# Use different model
OPENAI_MODEL="gpt-4o" python scripts/quick_openai_test.py

# Or set API key manually if needed
OPENAI_API_KEY="your-key" python scripts/quick_openai_test.py
```

**Example Output:**
```
🧪 Quick OpenAI Response Time Test
Model: gpt-4o-mini
Message: Hello! Please respond with a brief greeting.
--------------------------------------------------
✅ Response received in: 847ms
📊 Token usage:
   Prompt tokens: 15
   Completion tokens: 12
   Total tokens: 27
💬 Response: Hello! It's great to hear from you. How can I assist you today?
📏 Response length: 67 characters
⚡ Performance: 🟢 Excellent (< 1s)
```

### 2. `benchmark_openai.py` - Comprehensive Benchmark Suite
Full benchmark suite with multiple test scenarios and statistical analysis.

**Usage:**
```bash
# Basic benchmark suite
python scripts/benchmark_openai.py

# Test specific model
python scripts/benchmark_openai.py --model gpt-4o

# Save results to JSON file
python scripts/benchmark_openai.py --save

# Quick simple test only
python scripts/benchmark_openai.py --simple

# Custom API key
python scripts/benchmark_openai.py --api-key your-key-here
```

**Test Scenarios:**
- **Simple Question**: Basic arithmetic (baseline)
- **Memory Query**: Simulates "what is my..." queries
- **ReAct Planning**: Complex reasoning task
- **Structured Output**: JSON response formatting
- **Long Context**: Large prompt processing
- **Consistency Test**: 5 identical requests for variance analysis

**Example Output:**
```
🚀 Starting OpenAI Benchmark Suite
Model: gpt-4o-mini
Timestamp: 2024-01-15T10:30:45
------------------------------------------------------------

📋 Running: Simple arithmetic question
✅ simple_question: 623ms (27 tokens)

📋 Running: Simulates typical memory query  
✅ memory_query_simulation: 891ms (31 tokens)

📋 Running: ReAct-style planning task
✅ react_planning: 1247ms (89 tokens)

📋 Running: Structured output request
✅ structured_output: 1156ms (67 tokens)

📋 Running: Long context processing
✅ long_context: 2341ms (156 tokens)

🔄 Running consistency test (5 iterations)
✅ consistency_test_1: 734ms (23 tokens)
✅ consistency_test_2: 812ms (25 tokens)
✅ consistency_test_3: 698ms (21 tokens)
✅ consistency_test_4: 756ms (24 tokens)
✅ consistency_test_5: 723ms (22 tokens)

============================================================
📊 BENCHMARK SUMMARY
============================================================
Total Requests: 10
Successful: 10
Failed: 0
Average Latency: 998.1ms
Median Latency: 745.0ms
Min Latency: 623ms
Max Latency: 2341ms
Std Deviation: 524.7ms
Consistency Std Dev: 42.1ms
Performance Assessment: 🟢 Excellent

💾 Results saved to: openai_benchmark_gpt-4o-mini_20240115_103045.json
```

## Performance Interpretation

### Response Time Ranges:
- **🟢 Excellent**: < 1000ms
- **🟡 Good**: 1000-2000ms  
- **🟠 Fair**: 2000-3000ms
- **🔴 Slow**: > 3000ms

### What Affects Response Time:
1. **Model Size**: gpt-4o > gpt-4o-mini > gpt-3.5-turbo
2. **Prompt Length**: Longer prompts = slower responses
3. **Response Length**: More tokens = more time
4. **Complexity**: Reasoning tasks take longer
5. **API Load**: Peak times may be slower
6. **Network**: Your connection to OpenAI servers

### Troubleshooting Slow Responses:

**If consistently > 3000ms:**
- Check your internet connection
- Try different model (gpt-4o-mini is faster)
- Reduce prompt length
- Check OpenAI status page

**If high variance (std dev > 500ms):**
- Network instability
- API load fluctuations
- Try running tests at different times

## Integration with Your App

Compare these baseline times with your supervisor timing logs:

```
# Your app logs:
DEBUG: Tool selection: 12ms, System prompt: 2ms, LLM response: 1847ms

# Benchmark results:
Average Latency: 998ms
```

If your app's LLM response time is significantly higher than the benchmark:
- Check for prompt complexity
- Verify model configuration
- Look for network/connection issues
- Review structured output overhead

## Environment Variables

The scripts automatically load environment variables from your `.env` file using `python-dotenv`.

**Required in `.env` file:**
```bash
OPENAI_API_KEY=your-api-key-here
```

**Optional in `.env` file:**
```bash
OPENAI_MODEL=gpt-4o-mini  # Default model for quick test
```

**Or set manually:**
```bash
export OPENAI_API_KEY="your-api-key"
export OPENAI_MODEL="gpt-4o-mini"
```

## Dependencies

The scripts use the official OpenAI Python library:
```bash
pip install openai
```

## Output Files

When using `--save`, results are saved as JSON:
```json
{
  "model": "gpt-4o-mini",
  "timestamp": "2024-01-15T10:30:45",
  "results": [
    {
      "test_name": "simple_question",
      "latency_ms": 623,
      "success": true,
      "prompt_tokens": 12,
      "completion_tokens": 15,
      "total_tokens": 27
    }
  ]
}
```

This data can be used for:
- Performance trend analysis
- Model comparison
- Regression testing
- Capacity planning
