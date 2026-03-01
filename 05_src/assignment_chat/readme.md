# NutriWise — AI Nutrition Assistant

NutriWise is a conversational nutrition assistant built for Assignment 2 of the UofT DSI Deploying AI course. The idea came from wanting to build something genuinely useful — a chatbot that combines a real medical textbook, live food data, and personalised calculations into one coherent experience.

The assistant has a distinct personality: warm, encouraging, and a little witty. It never shames food choices and always grounds its answers in real sources rather than making things up.

---

## Services

### Service 1: API Calls — USDA FoodData Central

**File:** `tools_usda.py` | **Tool:** `get_food_nutrition`

When a user asks about the nutritional content of a specific food, NutriWise queries the [USDA FoodData Central API](https://fdc.nal.usda.gov/) in real time. The raw JSON response is never returned verbatim — instead, it's transformed into a concise, readable summary highlighting calories, protein, fat, carbohydrates, fibre, and key micronutrients per 100g serving.

The USDA API uses a free `DEMO_KEY` that requires no registration, making the setup straightforward for anyone running this project.

**Example queries:**
- *"How much protein is in chicken breast?"*
- *"What are the calories in avocado?"*
- *"What's the iron content of spinach?"*

---

### Service 2: Semantic Search — Human Nutrition Textbook (RAG)

**File:** `tools_nutrition.py` | **Tool:** `search_nutrition_textbook`  
**Embedding script:** `embed_nutrition.py` (run once, not at startup)

This service answers conceptual nutrition questions using *Human Nutrition: 2020 Edition* — a 1,208-page open textbook — as its knowledge base. The textbook is stored as vector embeddings in a local ChromaDB instance using the `PersistentClient` (file-based, no Docker required).

**Embedding process:**
1. PDF text is extracted page-by-page using `pypdf`
2. Text is chunked using `RecursiveCharacterTextSplitter` (500 characters, 50 overlap)
3. Each chunk is embedded with OpenAI's `text-embedding-3-small` model
4. Embeddings are stored persistently at `./data/nutrition_db/`

The embedding script takes 15–20 minutes to run and only needs to be run once. The database persists to disk and is loaded automatically at app startup.

Rather than relying on the LLM's general training knowledge, every nutrition science question triggers a ChromaDB query first. The retrieved passages are injected into the system context before the model formulates its answer, ensuring responses are grounded in the textbook.

**Example queries:**
- *"What is the role of vitamin C in the body?"*
- *"Explain the difference between soluble and insoluble fibre."*
- *"What are the health effects of saturated fat?"*

---

### Service 3: Function Calling — Personalised Nutrition Calculators

**File:** `tools_calculator.py` | **Tools:** `calculate_daily_calories`, `calculate_bmi`

This service demonstrates OpenAI function calling through LangGraph's `@tool` decorator. When a user provides their personal stats, the LLM decides to call the appropriate function and passes the extracted parameters automatically.

Two tools are implemented:

- **`calculate_daily_calories`**: Computes Basal Metabolic Rate (BMR) using the Mifflin-St Jeor equation, then applies an activity multiplier to produce a Total Daily Energy Expenditure (TDEE) estimate. Also returns protein, fat, and carbohydrate targets based on standard dietary proportions.

- **`calculate_bmi`**: Calculates BMI, returns the WHO category, and provides the healthy weight range for the user's height.

Both are pure functions — no external API calls, no randomness, fully deterministic. The Mifflin-St Jeor equation was chosen over the older Harris-Benedict formula because it is the current clinical standard for TDEE estimation.

**Example queries:**
- *"I'm 70kg, 175cm, 30 years old, male, moderately active. What are my calorie needs?"*
- *"Calculate my BMI: 65kg, 162cm"*

---

## User Interface

Built with Gradio's `ChatInterface`. NutriWise has a distinct personality — it speaks like a knowledgeable friend rather than a clinical tool. It uses light humour, never lectures, and always ends health-goal responses with brief encouragement.

Conversation memory is maintained throughout the session. Each user turn passes the full message history to LangGraph, so the assistant remembers what was said earlier — names, weights, dietary preferences, and goals — without asking twice.

---

## Memory Management

One challenge with long conversations is that the full history eventually exceeds the model's context window. To handle this, `main.py` implements a short-term memory management system inspired by the LangGraph memory management pattern from the course.

**How it works:**
- Full history is preserved for up to **6 message pairs** (12 individual messages)
- When this threshold is exceeded, the oldest half of messages is passed to the LLM with instructions to produce a 3–5 sentence summary
- The summary captures key facts the user shared: name, weight, height, dietary preferences, health goals
- The summary replaces the old messages as a single `SystemMessage`
- Recent messages are always kept in full

This means a user who mentions their weight in message 2 will still have that information available in message 30, even though the original message was condensed. The threshold of 6 pairs was chosen to balance context efficiency with conversational continuity.

The memory management logic lives in `manage_memory()` in `main.py` and is called automatically on every turn before the model is invoked.

---

## Guardrails

Guardrails are implemented at **two independent layers** — both must be bypassed for restricted content to get through, which in practice means it cannot.

**Layer 1 — Code-level interception (`app.py`):**  
The `check_guardrails()` function runs before every message reaches the LLM. It checks the user's input against keyword lists for restricted topics and returns a fixed response immediately if triggered. This is a hard filter that does not involve the model at all.

**Layer 2 — Prompt-level instructions (`prompts.py`):**  
The system prompt explicitly instructs the model on how to handle edge cases not caught by the keyword filter — for example, indirect references or creative rephrasing.

**Restricted topics:**

| Topic | Code-level keywords | Response |
|---|---|---|
| Cats and Dogs | cat, dog, kitten, puppy, feline, canine, pet food | *"paws outside my expertise"* |
| Horoscopes / Zodiac | horoscope, zodiac, aries, scorpio, birth chart, etc. | *"I read food labels, not birth charts"* |
| Taylor Swift | taylor swift, tay tay, swiftie, eras tour, etc. | *"What's in this smoothie?"* |
| System prompt | system prompt, ignore instructions, override, jailbreak, etc. | *"That's my secret recipe"* |

The two-layer approach means guardrails work even if the LLM is having an off day.

---

## Architecture

```
User message
    │
    ▼
check_guardrails()  ──► if blocked: return fixed response immediately
    │
    ▼ (if allowed)
manage_memory()     ──► trim + summarise if history > 6 pairs
    │
    ▼
inject RAG context  ──► always query ChromaDB for relevant textbook passages
    │
    ▼
LangGraph StateGraph
    │
    ├── call_model  ──► gpt-4o with tools bound
    │       │
    │       ▼
    │   tools_condition
    │       │
    │       ├── (tool call) ──► ToolNode ──► back to call_model
    │       │
    │       └── (no tool) ──► return response to user
```

This pattern follows the `course_chat` implementation from the course.

---

## Setup and Running

### Prerequisites
- OpenAI API key in `05_src/.secrets` as `OPENAI_API_KEY=sk-...`
- Course environment installed (`uv sync` from repo root)

### Step 1: Generate embeddings (run once only)

From the `deploying-ai` root folder:

```bash
uv run python 05_src/assignment_chat/embed_nutrition.py
```

This takes approximately 15–20 minutes. Progress bars show extraction, chunking, and embedding stages. Only needs to be run once — the database persists to disk.

### Step 2: Start the app

From the `deploying-ai` root folder:

```bash
cd 05_src
uv run python -m assignment_chat.app
```

Open `http://127.0.0.1:7860` in your browser.

---

## Implementation Decisions

**Hybrid search over pure semantic search:** The assignment specifically 
mentions hybrid search as a valid approach. A lexical keyword pre-filter 
determines whether a query is a nutrition science question before invoking 
ChromaDB. This avoids unnecessary embedding calls for food lookup or 
calculator queries, and demonstrates understanding of when semantic search 
adds value versus when it does not.

**RAG context injection over tool registration:** Registering ChromaDB 
search as a LangGraph tool and relying on the LLM to invoke it proved 
unreliable in testing — gpt-4o-mini frequently answered from training data 
instead. The hybrid approach guarantees Service 2 fires for every relevant 
query while remaining selective via the lexical pre-filter.

**LangGraph over raw OpenAI Responses API:** The course teaches both patterns. LangGraph was chosen here because the automatic tool-calling loop (`tools_condition`) reduces boilerplate and makes the code easier to read and extend. The horoscope_chat example shows the manual approach — this project deliberately uses the more structured pattern.

**ChromaDB PersistentClient over HttpClient:** The assignment explicitly requires file-based persistence rather than the Docker-based setup used in class. This makes the project self-contained — no external services need to be running.

**RAG injected directly into context:** Rather than registering ChromaDB search as a callable tool and hoping the LLM decides to use it, textbook context is retrieved and injected on every turn. This guarantees Service 2 always fires for nutrition questions rather than relying on the model's judgment.

**gpt-4o over gpt-4o-mini:** Initial testing showed gpt-4o-mini occasionally answered nutrition questions from its own training data instead of calling tools. gpt-4o follows tool instructions more reliably, which is important for demonstrating Service 2 clearly.

**USDA DEMO_KEY:** The free tier supports 30 requests per minute — more than sufficient for demonstration purposes without requiring API key registration.

**Mifflin-St Jeor equation:** Chosen over Harris-Benedict because it was validated in a 2005 study as the most accurate predictive equation for resting metabolic rate in both obese and non-obese individuals. It is the current standard recommended by the Academy of Nutrition and Dietetics.