"""ML-powered DSA topic mastery tracker and next-problem recommender (scikit-learn)."""

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder


DIFF_MAP = {"Easy": 1.0, "Medium": 2.0, "Hard": 3.0}


def compute_topic_mastery(attempts_df: pd.DataFrame, all_topics: List[str]) -> pd.DataFrame:
    """Compute per-topic accuracy, average solve time, and a 0-100 mastery score."""
    rows = []
    for topic in all_topics:
        sub = attempts_df[attempts_df["topic"] == topic]
        if sub.empty:
            rows.append({
                "topic": topic,
                "attempts": 0,
                "pass_rate": 0.0,
                "avg_time_sec": 0.0,
                "mastery_score": 15.0,
            })
            continue
        attempts = len(sub)
        pass_rate = float(sub["passed"].mean())
        avg_time = float(sub["solve_time_sec"].mean())
        time_bonus = max(0.0, min(1.0, (90.0 - avg_time) / 90.0))
        volume_bonus = min(1.0, attempts / 3.0)
        score = round((0.65 * pass_rate + 0.20 * time_bonus + 0.15 * volume_bonus) * 100, 1)
        rows.append({
            "topic": topic,
            "attempts": attempts,
            "pass_rate": round(pass_rate * 100, 1),
            "avg_time_sec": round(avg_time, 1),
            "mastery_score": score,
        })
    return pd.DataFrame(rows).sort_values("mastery_score", ascending=True)


def rank_next_problems(
    problems_df: pd.DataFrame,
    attempts_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, str]:
    """Train a lightweight LogisticRegression model on attempt history to rank weakest next problems."""
    df = problems_df.copy()
    df["diff_num"] = df["difficulty"].map(DIFF_MAP).fillna(1.5)

    topic_stats = compute_topic_mastery(attempts_df, sorted(df["topic"].unique().tolist()))
    mastery_map = dict(zip(topic_stats["topic"], topic_stats["mastery_score"]))
    df["topic_mastery"] = df["topic"].map(mastery_map).fillna(25.0)

    # Fit a small classifier if enough varied attempts exist; otherwise use heuristic weakness score
    model_used = "Mastery-Gap Heuristic"
    if len(attempts_df) >= 6 and attempts_df["passed"].nunique() > 1:
        try:
            enc = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
            X_topic = enc.fit_transform(attempts_df[["topic"]])
            diff_vals = attempts_df["difficulty"].map(DIFF_MAP).fillna(1.5).to_numpy().reshape(-1, 1)
            time_vals = (attempts_df["solve_time_sec"].to_numpy() / 60.0).reshape(-1, 1)
            X_train = np.hstack([X_topic, diff_vals, time_vals])
            y_train = attempts_df["passed"].astype(int).to_numpy()

            clf = LogisticRegression(max_iter=500)
            clf.fit(X_train, y_train)

            X_cand_topic = enc.transform(df[["topic"]])
            X_cand = np.hstack([X_cand_topic, df["diff_num"].to_numpy().reshape(-1, 1), np.ones((len(df), 1))])
            pred_pass_prob = clf.predict_proba(X_cand)[:, 1]
            df["predicted_pass_prob"] = np.round(pred_pass_prob * 100, 1)
            df["priority_score"] = np.round((1.0 - pred_pass_prob) * 70 + (100.0 - df["topic_mastery"]) * 0.3, 1)
            model_used = "LogisticRegression Pass-Probability Model"
        except Exception:
            df["predicted_pass_prob"] = np.round(df["topic_mastery"], 1)
            df["priority_score"] = np.round(100.0 - df["topic_mastery"], 1)
    else:
        df["predicted_pass_prob"] = np.round(df["topic_mastery"], 1)
        df["priority_score"] = np.round(100.0 - df["topic_mastery"], 1)

    attempted_ids = set(attempts_df["problem_id"].tolist()) if not attempts_df.empty else set()
    df["attempted"] = df["id"].isin(attempted_ids)
    # Slightly boost unattempted problems
    df["priority_score"] = np.where(~df["attempted"], df["priority_score"] + 10.0, df["priority_score"])
    return df.sort_values("priority_score", ascending=False), model_used
