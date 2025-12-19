import os
from dotenv import load_dotenv
import streamlit as st
from typing import TypedDict
import re
from pathlib import Path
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

DATASET_PATH = Path(__file__).with_name("data.csv")


@st.cache_resource
def load_food_dataset_and_index(csv_path: str):
    
    import pandas as pd  # type: ignore
    from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore

    df = pd.read_csv(csv_path)
    if "meal" not in df.columns:
        raise ValueError("data.csv must contain a 'meal' column.")

    
    searchable_cols = [c for c in df.columns if c in {
        "meal",
        "protein",
        "fat_oiliness",
        "fibre",
        "spice_heat",
        "processing_level",
        "digestion_impact",
        "inflammation_risk",
        "microbiome_support",
        "verdict",
        "micro_nudge",
    }]
    text = (
        df[searchable_cols]
        .fillna("")
        .astype(str)
        .agg(" | ".join, axis=1)
        .tolist()
    )

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(text)
    return df, vectorizer, matrix


def retrieve_examples(query: str, df, vectorizer, matrix, k: int = 3):
    from sklearn.metrics.pairwise import cosine_similarity  # type: ignore

    qv = vectorizer.transform([query])
    sims = cosine_similarity(qv, matrix).ravel()
    if sims.size == 0:
        return df.iloc[0:0], []

    top_idx = sims.argsort()[::-1][:k]
    top_sims = sims[top_idx].tolist()
    return df.iloc[top_idx], top_sims


FOOD_REPORT_PROMPT = """
You are a gut-aware nutrition intelligence assistant.

Analyse the given food and produce a detailed but non-clinical report.

Rules:
- Do NOT give medical advice
- No disease diagnosis
- Be culturally respectful
- Use plain English
- Assume general gut health context

You also have access to a small reference dataset of past examples. Use it to ground your analysis:
- Prefer patterns from the closest matches (ingredients, cooking method, oiliness, spice, fibre).
- Do NOT copy text verbatim; adapt to the user's meal.
- If the matches are not relevant, say so briefly and proceed with general reasoning.

Reference examples (top matches):
{examples}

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
Provide ONE small, practical improvement suggestion in this exact mini-format:
- Add:
- Reduce / Avoid:
- Not needed:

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
    meal = state["meal"]

    examples_block = "No dataset loaded."
    try:
        df, vectorizer, matrix = load_food_dataset_and_index(str(DATASET_PATH))
        top_df, top_sims = retrieve_examples(meal, df, vectorizer, matrix, k=3)
        if len(top_df) == 0:
            examples_block = "No close match found in dataset."
        else:
            rows = []
            for i, (_, row) in enumerate(top_df.iterrows()):
                sim = top_sims[i] if i < len(top_sims) else None
                
                rows.append(
                    f"- Match {i+1} (similarity={sim:.3f}): "
                    f"meal='{row.get('meal','')}', "
                    f"protein='{row.get('protein','')}', fat_oiliness='{row.get('fat_oiliness','')}', "
                    f"fibre='{row.get('fibre','')}', spice_heat='{row.get('spice_heat','')}', "
                    f"processing_level='{row.get('processing_level','')}', "
                    f"verdict={row.get('verdict','')}, micro_nudge='{row.get('micro_nudge','')}'"
                )
            examples_block = "\n".join(rows)
    except Exception as e:
        examples_block = f"Dataset unavailable ({type(e).__name__}: {e})."

    prompt = FOOD_REPORT_PROMPT.format(meal=meal, examples=examples_block)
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

st.title("AI-Powered Gut & Food Guidance Companion")
st.caption("Deep food insights → simple gut-friendly actions")

st.divider()

with st.sidebar:
    st.subheader("Dataset grounding")
    st.caption("This app retrieves similar examples from `data.csv` and uses them as context.")
    dataset_ok = DATASET_PATH.exists()
    st.write(f"Using dataset: `{DATASET_PATH.name}`")
    if not dataset_ok:
        st.warning("`data.csv` not found. Add it next to `app.py` to enable grounding.")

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
        m = re.search(r"###\s*Gut Friendliness Verdict\s*\n(?:.*\n)*?(GOOD|MODERATE|CAUTION)", response, flags=re.IGNORECASE)
        if m:
            verdict = m.group(1).upper()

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

        with st.expander("See dataset matches used (grounding)"):
            if not DATASET_PATH.exists():
                st.info("No `data.csv` found next to `app.py`.")
            else:
                try:
                    df, vectorizer, matrix = load_food_dataset_and_index(str(DATASET_PATH))
                    top_df, top_sims = retrieve_examples(meal, df, vectorizer, matrix, k=3)
                    if len(top_df) == 0:
                        st.write("No close match found in dataset.")
                    else:
                        show = top_df.copy()
                        show.insert(0, "similarity", [round(s, 3) for s in top_sims])
                        cols = [c for c in ["similarity", "meal", "verdict", "micro_nudge"] if c in show.columns]
                        st.dataframe(show[cols], use_container_width=True)
                except Exception as e:
                    st.warning(f"Could not load dataset for display: {type(e).__name__}: {e}")

        st.markdown("### 🧠 Detailed Food Report")
        st.markdown(response)