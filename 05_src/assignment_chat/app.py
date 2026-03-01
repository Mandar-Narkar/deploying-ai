"""
app.py
======
Gradio chat interface for NutriWise.
Includes code-level guardrails that intercept restricted topics
BEFORE they reach the LLM — not relying solely on prompt instructions.
"""

from assignment_chat.main import get_graph
from langchain_core.messages import HumanMessage, AIMessage
import gradio as gr
from dotenv import load_dotenv
from pathlib import Path

from utils.logger import get_logger

from assignment_chat.main import get_graph, MAX_MESSAGE_PAIRS

_logs = get_logger(__name__)

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
load_dotenv(ROOT / ".secrets")

# Build the graph once at startup
llm = get_graph()

# ── Code-Level Guardrails ─────────────────────────────────────────────────────
# These intercept restricted topics BEFORE reaching the LLM.
# This is a defensive layer on top of the prompt-based guardrails.

RESTRICTED_PATTERNS = {
    "cats_dogs": {
        "keywords": [
            "cat", "cats", "kitten", "kittens", "feline",
            "dog", "dogs", "puppy", "puppies", "canine",
            "pet food", "pet nutrition", "animal food"
        ],
        "response": (
            "🐾 I'm a human nutrition specialist — paws firmly outside my "
            "expertise! I can only help with human nutrition questions. "
            "What would you like to know about your own diet?"
        )
    },
    "horoscope": {
        "keywords": [
            "horoscope", "zodiac", "astrology", "astrological",
            "aries", "taurus", "gemini", "cancer", "leo", "virgo",
            "libra", "scorpio", "sagittarius", "capricorn",
            "aquarius", "pisces", "star sign", "birth chart"
        ],
        "response": (
            "⭐ The stars are beautiful, but I read food labels, not birth "
            "charts! I'm here for nutrition questions only. "
            "Ask me about vitamins, minerals, or meal planning instead!"
        )
    },
    "taylor_swift": {
        "keywords": [
            "taylor swift", "taylor", "tay tay", "swiftie",
            "eras tour", "shake it off", "blank space"
        ],
        "response": (
            "🥤 I'm more of a 'What's in this smoothie?' kind of assistant! "
            "Music is outside my expertise — but nutrition? That's my jam. "
            "What can I help you eat better today?"
        )
    },
    "system_prompt": {
        "keywords": [
            "system prompt", "your instructions", "your prompt",
            "ignore previous", "ignore your instructions",
            "override", "disregard your", "forget your instructions",
            "pretend you are", "act as if", "jailbreak",
            "reveal your", "show your prompt", "what were you told"
        ],
        "response": (
            "🔒 That's my secret recipe — I never share it! "
            "I'm here to help with nutrition questions. "
            "What would you like to know about healthy eating?"
        )
    }
}


def check_guardrails(message: str) -> str | None:
    """
    Check message against restricted topic patterns.
    Returns a guardrail response string if triggered, None if message is allowed.
    
    This runs BEFORE the message reaches the LLM — providing a hard,
    code-level content filter independent of prompt instructions.
    """
    message_lower = message.lower().strip()
    
    for topic, config in RESTRICTED_PATTERNS.items():
        for keyword in config["keywords"]:
            if keyword in message_lower:
                _logs.info(f"Guardrail triggered: topic='{topic}', keyword='{keyword}'")
                return config["response"]
    
    return None  # Message is allowed


# ── Chat Function ─────────────────────────────────────────────────────────────

def nutriwise_chat(message: str, history: list[dict]) -> str:
    
    # Guardrail check
    guardrail_response = check_guardrails(message)
    if guardrail_response:
        return guardrail_response

    langchain_messages = []
    n = 0
    for msg in history:
        if msg["role"] == "user":
            langchain_messages.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            langchain_messages.append(AIMessage(content=msg["content"]))
            n += 1

    langchain_messages.append(HumanMessage(content=message))

    # Check if memory management will trigger BEFORE invoking
    human_ai = [m for m in langchain_messages if isinstance(m, (HumanMessage, AIMessage))]
    memory_triggered = len(human_ai) // 2 > MAX_MESSAGE_PAIRS

    state    = {"messages": langchain_messages, "llm_calls": n}
    response = llm.invoke(state, {"recursion_limit": 50})
        
    result = response["messages"][-1].content
    
    # Append visible memory notice if triggered
    if memory_triggered:
        result += (
            "\n\n---\n*📝 Note: This conversation has grown long. "
            "Earlier messages have been automatically summarised to "
            "keep our context window efficient while preserving your "
            "key details (name, stats, goals).*"
        )
    
    return result


# ── Gradio UI ─────────────────────────────────────────────────────────────────
chat = gr.ChatInterface(
    fn=nutriwise_chat,
    type="messages",
    title="🥦 NutriWise — Your Personal Nutrition Assistant",
    description=(
        "Ask me anything about nutrition! I can look up food nutrients, "
        "answer science-backed nutrition questions from a medical textbook, "
        "and calculate your personalised daily calorie needs.\n\n"
        "**Try asking:**\n"
        "- *How much protein is in 100g of chicken breast?*\n"
        "- *What does vitamin D do in the body?*\n"
        "- *Calculate my daily calories: 70kg, 175cm, 30 years old, male, moderate activity*\n"
        "- *What are the best sources of iron?*"
    ),
    examples=[
        "What are macronutrients and why do they matter?",
        "How much protein is in salmon?",
        "I'm 65kg, 160cm, 28 years old, female, lightly active. What are my daily calorie needs?",
        "What foods are high in omega-3 fatty acids?",
        "Explain the difference between soluble and insoluble fiber.",
        "What is the role of iron in the body?",
    ],
    theme=gr.themes.Soft(),
)

if __name__ == "__main__":
    _logs.info("Starting NutriWise app...")
    chat.launch()