# Personal EM Agent API Documentation

## Overview

The Personal EM Agent provides a comprehensive REST API for managing chat sessions, processing messages through a multi-agent LangGraph system, and scheduling automated EM workflows.

**Base URL**: `http://localhost:8080`  
**OpenAPI Spec**: Available at `/docs` (Swagger UI) and `/redoc` (ReDoc)  
**OpenAPI JSON**: Available at `/openapi.json`

## Authentication

Currently, the API runs locally without authentication. For production deployment, implement proper authentication middleware.

## Core Concepts

- **Sessions/Threads**: Chat conversations with persistent message history
- **Messages**: Individual chat messages with role-based typing (human, ai, system, tool)
- **Agents**: Specialized AI agents for different tasks (memory, retrieval, research, react, specialists)
- **Tools**: LangChain Community integrations (Jira, Confluence, Google Drive, LinearB)
- **Runs**: Message processing executions through the LangGraph system
- **Streaming**: Real-time Server-Sent Events for live responses

---

## 🏥 Health & Configuration

### GET /healthz
**Description**: Health check endpoint  
**Response**: `{"status": "ok", "version": "0.1.0"}`

### GET /config
**Description**: Get application configuration and enabled features  
**Response**: Configuration object with feature flags, enabled agents, and tools

### GET /monitoring/health/detailed
**Description**: Detailed health status including all integrations  
**Response**: Comprehensive system status

### GET /monitoring/langsmith
**Description**: LangSmith tracing status and project information  
**Response**: LangSmith configuration and project URL

---

## 💬 Session Management

### Original Sessions API

#### POST /sessions
**Description**: Create a new chat session  
**Body**: 
```json
{
  "title": "Optional session title",
  "metadata": {"key": "value"}
}
```
**Response**: `{"session_id": "uuid"}`

#### GET /sessions
**Description**: List recent chat sessions  
**Query Parameters**: `limit` (default: 50, max: 100)  
**Response**: Array of session summaries

#### GET /sessions/{session_id}
**Description**: Get session details  
**Response**: Complete session information with message count

---

## 🧵 Threads API (LangGraph Compatible)

### POST /threads
**Description**: Create a new thread (LangGraph compatible)  
**Body**: Same as sessions  
**Response**: `{"thread_id": "uuid"}`

### GET /threads
**Description**: List recent threads  
**Response**: Array of thread summaries in LangGraph format

### GET /threads/{thread_id}
**Description**: Get thread details  
**Response**: Thread information in LangGraph format

### POST /threads/{thread_id}/runs
**Description**: Create a run (send message) - LangGraph compatible  
**Body**: 
```json
{
  "assistant_id": "em-agent",
  "input": {"prompt": "Your message here"},
  "metadata": {}
}
```
**Response**: Run information with output

### GET /threads/{thread_id}/runs
**Description**: List runs for a thread  
**Response**: Array of completed runs

### GET /threads/{thread_id}/messages
**Description**: Get messages for a thread in LangGraph format  
**Response**: Array of messages with LangGraph schema

---

## 📨 Message Management

### GET /messages
**Description**: Get ordered message history for a session  
**Query Parameters**: 
- `session_id` (required): Session UUID
- `limit` (default: 50, max: 100)
**Response**: Array of messages ordered by sequence number

### POST /messages
**Description**: Send a message and get AI response (non-streaming)  
**Headers**: 
- `Idempotency-Key` (optional): Prevents duplicate processing
**Body**:
```json
{
  "session_id": "uuid",
  "content": "Your message content",
  "metadata": {}
}
```
**Response**: AI response message

### GET /stream
**Description**: Stream AI response using Server-Sent Events  
**Query Parameters**:
- `session_id`: Session UUID
- `message`: Message content to process
**Response**: SSE stream with events: `token`, `tool_start`, `tool_end`, `final`

---

## 🤖 Assistant & Chat API (Agent Chat UI Compatible)

### GET /assistants
**Description**: List available assistants  
**Response**: 
```json
[{
  "assistant_id": "em-agent",
  "graph_id": "em-agent-graph", 
  "name": "Personal EM Agent",
  "description": "Personal Engineering Manager Agent with multi-agent capabilities",
  "version": "0.1.0"
}]
```

### GET /assistants/{assistant_id}
**Description**: Get assistant details  
**Response**: Assistant information

### GET /chat/stream
**Description**: Stream chat responses for Agent Chat UI  
**Query Parameters**: 
- `payload`: JSON string with `{"prompt": "message", "session_id": "uuid"}`
**Response**: SSE stream compatible with Agent Chat UI

---

## ⏰ Scheduler Management

### GET /scheduler/status
**Description**: Get scheduler status and job information  
**Response**: 
```json
{
  "status": "running",
  "jobs": [
    {
      "id": "daily_standup",
      "name": "Daily Standup Summary",
      "next_run": "2025-09-18T09:00:00+00:00",
      "trigger": "cron[hour='9', minute='0']"
    }
  ],
  "timezone": "UTC"
}
```

### GET /scheduler/jobs
**Description**: List all scheduled jobs with next run times  
**Response**: Detailed job information

---

## 🎯 Multi-Agent System

The API routes messages through a LangGraph multi-agent system:

### Available Agents
- **supervisor**: Routes requests to appropriate agents
- **memory_agent**: Manages user and project memories
- **retrieval_agent**: Searches Confluence and Google Drive documents
- **research_agent**: Performs web research (if enabled)
- **react_agent**: Handles general tasks and write operations
- **grooming_agent**: Analyzes backlog for grooming (if Jira enabled)
- **standup_agent**: Generates daily standup summaries (if Jira enabled)
- **project_review_agent**: Creates project reviews (if Jira enabled)

### Agent Routing
Messages are automatically routed based on content analysis:
- **"remember", "save", "recall"** → memory_agent
- **"search confluence", "documents"** → retrieval_agent  
- **"research", "web search"** → research_agent
- **"grooming", "backlog"** → grooming_agent
- **"standup", "daily"** → standup_agent
- **"project review", "milestones"** → project_review_agent
- **Default** → react_agent

---

## 🔗 Integration Tools

### Jira Tools (LangChain Community)
- `jira_search`: Search issues with JQL
- `jira_create_issue`: Create new issues
- `jira_update_issue`: Update existing issues
- `jira_get_issue`: Get issue details
- `jira_get_projects`: List projects

### Confluence Tools
- `confluence_search`: Search pages and content
- `confluence_get_page`: Get page content

### Google Drive Tools
- `google_drive_search`: Search documents
- `google_drive_get_document`: Get document content

### LinearB Tools
- `linearb_team_metrics`: Get team performance metrics
- `linearb_person_metrics`: Get individual metrics

---

## 🔄 Scheduled Jobs

### Daily Standup (9:00 AM)
Automatically generates standup summaries with yesterday/today/blocked items

### Weekly Project Review (Friday 4:00 PM)  
Creates comprehensive project reviews with milestones, risks, and next steps

### Grooming Sweep (Mon/Wed/Fri 10:00 AM)
Analyzes backlog and provides grooming recommendations (requires approval)

---

## 🛡️ Safety Features

### Execution Limits
- **MAX_STEPS**: Maximum agent execution steps (default: 6)
- **MAX_TOKENS**: Maximum token usage (default: 4096)
- **COST_CAP_USD**: Maximum API cost (default: 0)

### Idempotency
- Use `Idempotency-Key` header to prevent duplicate message processing
- Cached responses returned for duplicate keys

### Approval Workflow
- Write operations require approval (grooming sweep, Jira updates)
- Specialists return Plans, only ReactAgent executes writes

---

## 📊 LangSmith Integration

### Tracing
All agent interactions are traced in LangSmith project: `pr-sunny-courtroom-64`

### Monitoring
- View traces at: https://smith.langchain.com/o/default/projects/p/pr-sunny-courtroom-64
- Performance metrics and error tracking
- Agent execution analysis

---

## 🔧 Configuration for Agent Chat UI

To use with [LangChain Agent Chat UI](https://github.com/langchain-ai/agent-chat-ui):

### Agent Chat UI .env file:
```env
NEXT_PUBLIC_API_URL=http://localhost:8080
NEXT_PUBLIC_ASSISTANT_ID=em-agent
```

### Available Endpoints for Agent Chat UI:
- **GET /assistants** - List assistants (returns `em-agent`)
- **GET /assistants/em-agent** - Get assistant details
- **POST /threads** - Create new thread
- **POST /threads/{thread_id}/runs** - Send message
- **GET /chat/stream** - Stream responses

---

## 📝 Example Usage

### 1. Create Session/Thread
```bash
curl -X POST http://localhost:8080/threads \
  -H "Content-Type: application/json" \
  -d '{"title": "My Chat", "metadata": {}}'
```

### 2. Send Message
```bash
curl -X POST http://localhost:8080/threads/{thread_id}/runs \
  -H "Content-Type: application/json" \
  -d '{"assistant_id": "em-agent", "input": {"prompt": "Generate my standup"}, "metadata": {}}'
```

### 3. Stream Response
```bash
curl -N "http://localhost:8080/chat/stream?payload=%7B%22prompt%22%3A%22Hello%22%2C%22session_id%22%3A%22{thread_id}%22%7D"
```

---

## 🗄️ Database Schema

### PostgreSQL + pgvector
- **sessions**: Chat sessions with metadata
- **messages**: Individual messages with sequence ordering
- **memories**: User and project context storage (with optional vector embeddings)

### Data Persistence
- Database mounted to `./data/postgres/` for persistence across container rebuilds
- All conversations and agent interactions stored permanently

---

## 🚀 Quick Start

```bash
# Start the system
make docker-build
make run

# Test basic functionality
curl http://localhost:8080/healthz
curl http://localhost:8080/assistants

# Create thread and send message
THREAD_ID=$(curl -s -X POST http://localhost:8080/threads -H "Content-Type: application/json" -d '{"title": "Test"}' | jq -r .thread_id)
curl -X POST "http://localhost:8080/threads/$THREAD_ID/runs" -H "Content-Type: application/json" -d '{"assistant_id": "em-agent", "input": {"prompt": "Hello!"}, "metadata": {}}'
```

---

## 📚 Additional Resources

- **Swagger UI**: http://localhost:8080/docs
- **ReDoc**: http://localhost:8080/redoc  
- **OpenAPI JSON**: http://localhost:8080/openapi.json
- **LangSmith Project**: https://smith.langchain.com/o/default/projects/p/pr-sunny-courtroom-64
- **Agent Chat UI**: https://github.com/langchain-ai/agent-chat-ui
