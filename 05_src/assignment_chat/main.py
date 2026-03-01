"""
main.py
=======
LangGraph graph for NutriWise chat agent.
Follows the same pattern as course_chat/main.py from the course.

Memory Management:
- Conversation history is maintained throughout the session.
- When the conversation exceeds MAX_MESSAGES turns, older messages are
  trimmed and replaced with a running summary to stay within context limits.
- This demonstrates short-term memory management as per assignment requirements.
"""

from langgraph.graph import StateGraph, MessagesState, START
from langchain.chat_models import init_chat_model
from langgraph.prebuilt.tool_node import ToolNode, tools_condition
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from dotenv import load_dotenv
from pathlib import Path
import os

from assignment_chat.prompts import return_instructions
from assignment_chat.tools_usda import get_food_nutrition
from assignment_chat.tools_nutrition import search_nutrition_textbook
from assignment_chat.tools_calculator import calculate_daily_calories, calculate_bmi
from utils.logger import get_logger

_logs = get_logger(__name__)

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
load_dotenv(ROOT / ".secrets")

# ── Model ─────────────────────────────────────────────────────────────────────
chat_agent = init_chat_model("openai:gpt-4o")

# ── Tools ─────────────────────────────────────────────────────────────────────
tools = [
    get_food_nutrition,
    search_nutrition_textbook,
    calculate_daily_calories,
    calculate_bmi,
]

instructions = return_instructions()

# ── Memory Management Config ──────────────────────────────────────────────────
# Maximum number of human+assistant message PAIRS to keep in full.
# Beyond this, older messages are replaced with a summary.
MAX_MESSAGE_PAIRS = 6   # = 12 individual messages before trimming kicks in


def summarise_old_messages(messages: list) -> str:
    """
    Ask the LLM to produce a brief summary of older conversation turns.
    This summary is injected back into context so nothing critical is lost.
    """
    _logs.info("Summarising old messages for memory management.")
    conversation_text = ""
    for msg in messages:
        if isinstance(msg, HumanMessage):
            conversation_text += f"User: {msg.content}\n"
        elif isinstance(msg, AIMessage):
            content = msg.content[:500] + "..." if len(msg.content) > 500 else msg.content
            conversation_text += f"Assistant: {content}\n"

    summary_prompt = [
        SystemMessage(content=(
            "You are a helpful assistant. Summarise the following conversation "
            "in 3-5 sentences, preserving key facts the user shared "
            "(name, weight, height, dietary preferences, health goals, foods discussed). "
            "Be concise."
        )),
        HumanMessage(content=f"Conversation to summarise:\n\n{conversation_text}")
    ]

    summary_response = chat_agent.invoke(summary_prompt)
    summary = summary_response.content
    _logs.info(f"Summary generated: {summary[:100]}...")
    return summary


def manage_memory(messages: list) -> list:
    """
    Trim conversation history when it exceeds MAX_MESSAGE_PAIRS.

    Strategy (matches LangGraph short-term memory pattern from course):
    - Count human+assistant message pairs
    - If over limit: summarise the oldest half, replace with a single
      SystemMessage containing the summary, keep recent messages in full
    - This keeps context window manageable while preserving key information

    Returns the managed message list.
    """
    human_ai_messages = [m for m in messages if isinstance(m, (HumanMessage, AIMessage))]
    num_pairs = len(human_ai_messages) // 2

    if num_pairs <= MAX_MESSAGE_PAIRS:
        return messages  # No trimming needed

    _logs.info(
        f"Memory management triggered: {num_pairs} pairs exceeds "
        f"limit of {MAX_MESSAGE_PAIRS}. Trimming..."
    )

    split_point = len(human_ai_messages) // 2
    old_messages = human_ai_messages[:split_point]
    recent_messages = human_ai_messages[split_point:]

    summary_text = summarise_old_messages(old_messages)

    summary_message = SystemMessage(
        content=(
            f"[Conversation Summary - earlier messages have been condensed]\n"
            f"{summary_text}"
        )
    )

    managed = [summary_message] + recent_messages
    _logs.info(
        f"Memory managed: {len(human_ai_messages)} messages condensed to "
        f"1 summary + {len(recent_messages)} recent messages"
    )
    return managed

def sanitize_tool_pairs(messages: list) -> list:
    """
    Remove orphaned tool calls from message history.
    When memory management trims messages, it can leave assistant messages
    with tool_calls that have no corresponding tool response.
    OpenAI requires every tool_call to have a matching tool response.
    """
    # Collect all tool call IDs that have responses
    responded_ids = set()
    for msg in messages:
        if hasattr(msg, 'type') and msg.type == 'tool':
            if hasattr(msg, 'tool_call_id'):
                responded_ids.add(msg.tool_call_id)

    clean = []
    for msg in messages:
        if hasattr(msg, 'type') and msg.type == 'ai':
            tool_calls = getattr(msg, 'tool_calls', [])
            if tool_calls:
                # Only keep if ALL tool calls have responses
                all_responded = all(
                    tc.get('id') in responded_ids 
                    for tc in tool_calls
                )
                if not all_responded:
                    _logs.info("Removed orphaned tool call message from history")
                    continue
        clean.append(msg)
    return clean

# ── Graph nodes ───────────────────────────────────────────────────────────────
def call_model(state: MessagesState):
    messages = state["messages"]

    # Step 1: Memory management
    messages = manage_memory(messages)
    messages = sanitize_tool_pairs(messages) 

    # Step 2: Hybrid search — lexical pre-filter + semantic injection
    # Only inject RAG for nutrition science questions, not calculator/food lookup
    last_user_msg = ""
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            last_user_msg = msg.content
            break

    enhanced_instructions = instructions
    
    # Lexical pre-filter: only trigger RAG for science/concept questions
    SCIENCE_KEYWORDS = SCIENCE_KEYWORDS = [
    "why", "how does", "explain",
    "role of", "function of", "effect of", "difference between",
    "deficiency", "benefit", "metabolism", "absorb",
    "important", "vitamin", "mineral",
    "fiber", "health effect", "disease", "what does"
]
    
    msg_lower = last_user_msg.lower()
    is_science_question = any(kw in msg_lower for kw in SCIENCE_KEYWORDS)
    
    if is_science_question and last_user_msg:
        try:
            context = search_nutrition_textbook.invoke(last_user_msg)
            enhanced_instructions = (
                instructions +
                f"\n\nRelevant nutrition textbook context retrieved via "
                f"semantic search (use this to ground your answer):\n{context}"
            )
            _logs.info(f"Hybrid search: lexical match -> semantic retrieval for: {last_user_msg[:60]}")
        except Exception as e:
            _logs.warning(f"RAG retrieval failed: {e}")
    else:
        _logs.info(f"Hybrid search: no lexical match, skipping RAG for: {last_user_msg[:60]}")

    # Step 3: Invoke model with tools
    filtered_messages = [m for m in messages if not isinstance(m, SystemMessage)]
    response = chat_agent.bind_tools(tools).invoke(
        [SystemMessage(content=enhanced_instructions)] + filtered_messages
    )
    return {"messages": [response]}

def get_graph():
    """Build and return the compiled LangGraph graph."""
    builder = StateGraph(MessagesState)
    builder.add_node(call_model)
    builder.add_node(ToolNode(tools))
    builder.add_edge(START, "call_model")
    builder.add_conditional_edges("call_model", tools_condition)
    builder.add_edge("tools", "call_model")
    graph = builder.compile()
    _logs.info("NutriWise graph compiled successfully.")
    return graph
