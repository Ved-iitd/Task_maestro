# LangGraph & Agentic RAG Study Cheat Sheet

## State & Reducers
- **Default Reducer**: Overwrites state keys when a node returns a dictionary update.
- **`operator.add`**: Concatenates lists instead of overwriting them.
- **`add_messages`**: Appends new messages, updates messages with matching `id`, and deletes messages wrapped in `RemoveMessage(id=...)`.

## Corrective RAG (CRAG) Pattern
1. **Retrieve**: Fetch candidate chunks from the local knowledge base using hybrid search (BM25 keyword + vector similarity).
2. **Grade**: Use a structured LLM grader (`relevant: yes/no`) to filter out noisy or off-topic chunks before generation.
3. **Rewrite & Web Fallback**: If local chunks are irrelevant, rewrite the search query and fall back to Tavily web search so the agent never hallucinates from bad context.
