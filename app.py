"""AI-DSA Learning Companion — Local Streamlit app for practicing DSA, AST complexity analysis, and ML recommendations."""

from datetime import date
import json
from pathlib import Path
import re
import pandas as pd
import streamlit as st

from src.complexity_analyzer import analyze_python_code
from src.recommender import compute_topic_mastery, rank_next_problems
from src.sandbox import run_test_cases

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
PROBLEMS_PATH = DATA_DIR / "dsa_problems.json"
ATTEMPTS_PATH = DATA_DIR / "learner_attempts.csv"

st.set_page_config(page_title="AI-DSA Learning Companion", page_icon="🧠", layout="wide")


@st.cache_data
def load_problems() -> pd.DataFrame:
    with open(PROBLEMS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return pd.DataFrame(data)


def load_attempts() -> pd.DataFrame:
    if ATTEMPTS_PATH.exists():
        return pd.read_csv(ATTEMPTS_PATH)
    return pd.DataFrame(
        columns=["problem_id", "topic", "difficulty", "passed", "solve_time_sec", "claimed_time_complexity", "claimed_space_complexity", "date"]
    )


def save_attempt(row: dict) -> None:
    df = load_attempts()
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(ATTEMPTS_PATH, index=False)


def extract_func_name(starter_code: str) -> str:
    match = re.search(r"def\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", starter_code)
    return match.group(1) if match else "solution"


def main() -> None:
    st.title("🧠 AI-DSA Learning Companion")
    st.caption("100% local, zero-API-key DSA practice lab with AST complexity estimation and scikit-learn mastery recommendations.")

    problems_df = load_problems()
    attempts_df = load_attempts()
    all_topics = sorted(problems_df["topic"].unique().tolist())

    ranked_df, model_name = rank_next_problems(problems_df, attempts_df)
    mastery_df = compute_topic_mastery(attempts_df, all_topics)

    # Sidebar: ML Recommendations
    st.sidebar.header("🎯 Recommended Next")
    st.sidebar.caption(f"Ranking engine: {model_name}")
    for _, row in ranked_df.head(3).iterrows():
        st.sidebar.markdown(f"**{row['title']}** ({row['difficulty']})")
        st.sidebar.caption(f"{row['topic']} • Priority {row['priority_score']}")

    tab_practice, tab_analytics, tab_catalog = st.tabs(["💻 Practice Lab", "📊 Mastery Analytics", "📚 Problem Catalog"])

    with tab_practice:
        col_left, col_right = st.columns([1.05, 1.15], gap="large")

        with col_left:
            problem_titles = [f"{r['id']}: {r['title']} ({r['difficulty']})" for _, r in problems_df.iterrows()]
            selected_idx = st.selectbox("Select a DSA Problem", range(len(problem_titles)), format_func=lambda i: problem_titles[i])
            prob = problems_df.iloc[selected_idx]

            st.subheader(prob["title"])
            st.write(f"**Topic:** {prob['topic']} | **Difficulty:** {prob['difficulty']} | **Target:** `{prob['time_complexity']}` time, `{prob['space_complexity']}` space")
            st.write(prob["prompt"])

            if st.checkbox("Show Socratic Hint"):
                st.info(prob["hint"])
            if st.checkbox("Reveal Reference Solution"):
                st.code(prob["reference_solution"], language="python")

        with col_right:
            code = st.text_area("Python Solution", value=prob["starter_code"], height=260)
            c1, c2 = st.columns(2)
            claimed_time = c1.selectbox("Your Time Complexity", ["O(1)", "O(log n)", "O(n)", "O(n log k)", "O(n log n)", "O(n^2)", "O(m*n)"])
            claimed_space = c2.selectbox("Your Space Complexity", ["O(1)", "O(k)", "O(n)", "O(m*n)"])
            solve_time = st.slider("Solve Time (seconds)", min_value=5, max_value=300, value=45, step=5)

            if st.button("Run Tests & Analyze", type="primary"):
                func_name = extract_func_name(prob["starter_code"])
                test_res = run_test_cases(code, func_name, prob["test_cases"])
                ast_res = analyze_python_code(code)

                if test_res["error"]:
                    st.error(test_res["error"])
                else:
                    passed_count = sum(1 for r in test_res["results"] if r["passed"])
                    total_count = len(test_res["results"])
                    if test_res["passed_all"]:
                        st.success(f"All {total_count}/{total_count} test cases passed!")
                    else:
                        st.warning(f"Passed {passed_count}/{total_count} test cases.")
                    st.dataframe(pd.DataFrame(test_res["results"]), use_container_width=True, hide_index=True)

                st.markdown("#### Static Complexity & Code Check")
                st.write(f"- **Estimated Time:** `{ast_res['estimated_time']}` | **Estimated Space:** `{ast_res['estimated_space']}` | **Max Loop Depth:** `{ast_res['loop_depth']}`")
                for tip in ast_res["feedback"]:
                    st.caption(f"• {tip}")

                save_attempt({
                    "problem_id": prob["id"],
                    "topic": prob["topic"],
                    "difficulty": prob["difficulty"],
                    "passed": int(test_res["passed_all"]),
                    "solve_time_sec": float(solve_time),
                    "claimed_time_complexity": claimed_time,
                    "claimed_space_complexity": claimed_space,
                    "date": str(date.today()),
                })
                st.toast("Attempt logged to data/learner_attempts.csv")

    with tab_analytics:
        st.subheader("Topic Mastery Scores (0–100)")
        st.bar_chart(mastery_df.set_index("topic")["mastery_score"])
        st.dataframe(mastery_df, use_container_width=True, hide_index=True)

        st.subheader("Recent Attempt History")
        st.dataframe(attempts_df.sort_values("date", ascending=False), use_container_width=True, hide_index=True)

    with tab_catalog:
        st.subheader("Prioritized Problem Queue")
        display_cols = ["id", "title", "topic", "difficulty", "time_complexity", "predicted_pass_prob", "priority_score", "attempted"]
        st.dataframe(ranked_df[display_cols], use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
