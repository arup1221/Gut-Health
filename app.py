import os
from dotenv import load_dotenv
import streamlit as st
from typing import TypedDict

from langchain_groq import ChatGroq
from langgraph.graph import StateGraph


load_dotenv()
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")
os.environ["LANGCHAIN_API_KEY"]=os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"]="true"
os.environ["LANGSMITH_PROJECT"]=os.getenv("LANGSMITH_PROJECT")
os.environ["LANGSMITH_ENDPOINT"]=os.getenv("LANGSMITH_ENDPOINT")

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.3,
    max_tokens=600,
)


FOOD_REPORT_PROMPT = """
You are a gut-aware nutrition intelligence assistant.

Analyse the given food and produce a detailed but non-clinical report.

Rules:
- Do NOT give medical advice
- No disease diagnosis
- Be culturally respectful
- Use plain English
- Assume general gut health context

Food:
{meal}

Return the output in the EXACT structure below:

### Food Composition
- Protein:
- Fat / Oiliness:
- Fibre:
- Spice / Heat:
- Processing level:

### Gut Impact Signals
- Digestion impact:
- Inflammation risk:
- Microbiome support:

### Gut Friendliness Verdict
One of: GOOD / MODERATE / CAUTION
Short explanation (1–2 lines)

### Micro Nudge
Provide ONE small, practical improvement suggestion (1–2 sentences max).

INCLUDE:
- Simple ingredient swaps or additions (e.g., "add a side of yogurt", "sprinkle some seeds")
- Cooking method adjustments (e.g., "steam instead of deep-frying", "use less oil")
- Timing or pairing suggestions (e.g., "have some water after", "pair with a salad")
- Portion moderation tips (e.g., "have a smaller portion", "balance with vegetables")

DO NOT INCLUDE:
- Medical advice or supplements
- Complex dietary restrictions
- Generic advice unrelated to the specific meal
- Multiple suggestions (only ONE)
- Prescriptive "must" or "should" language - use gentle suggestions instead
"""


class FoodState(TypedDict):
    meal: str
    response: str


def analyse_food(state: FoodState):
    prompt = FOOD_REPORT_PROMPT.format(meal=state["meal"])
    result = llm.invoke(prompt)
    return {"response": result.content}



graph_builder = StateGraph(FoodState)
graph_builder.add_node("analyse_food", analyse_food)
graph_builder.set_entry_point("analyse_food")
graph_builder.set_finish_point("analyse_food")
graph = graph_builder.compile()

st.set_page_config(
    page_title="Gut & Food Intelligence",
    layout="centered"
)

st.title("🥗 Gut & Food Intelligence Companion")
st.caption("Deep food insights → simple gut-friendly actions")

st.divider()

meal = st.text_area(
    "What did you eat?",
    placeholder="e.g. chilli chicken, rice, dal",
    height=120
)

if st.button("Analyse Meal"):
    if not meal.strip():
        st.warning("Please enter a meal.")
    else:
        with st.spinner("Analysing nutritional and gut impact..."):
            result = graph.invoke({"meal": meal})

        st.success("Analysis complete")

        response = result["response"]

        verdict = "MODERATE"
        if "GOOD" in response:
            verdict = "GOOD"
        elif "CAUTION" in response:
            verdict = "CAUTION"

        if verdict == "GOOD":
            st.markdown(
                "<div style='background:#1f3d2b;padding:16px;border-radius:10px;color:#b6f2c2'>"
                "🟢 <b>Gut Friendly</b></div>",
                unsafe_allow_html=True
            )
        elif verdict == "CAUTION":
            st.markdown(
                "<div style='background:#3d1f1f;padding:16px;border-radius:10px;color:#f2b6b6'>"
                "🔴 <b>Use With Caution</b></div>",
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                "<div style='background:#3d3a1f;padding:16px;border-radius:10px;color:#f2e6b6'>"
                "🟡 <b>Moderate Gut Impact</b></div>",
                unsafe_allow_html=True
            )

        st.markdown("### 🧠 Detailed Food Report")
        st.markdown(response)