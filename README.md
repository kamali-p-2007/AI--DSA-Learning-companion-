# AI-DSA Learning Companion

An offline, zero-API-key **Data Structures & Algorithms (DSA) Learning Companion** built with Python, Streamlit, AST static analysis, and scikit-learn.

## Overview
Practice classic DSA problems in a local sandbox, receive heuristic time/space complexity feedback via Python's `ast` module, track topic mastery, and get ML-ranked next-problem recommendations.

## Features
- **Interactive Practice Lab:** Socratic hints, starter code, toggleable reference solutions, and local test-case execution.
- **AST Complexity Estimator:** Detects loop nesting depth, recursion, sorting/heap calls, and common optimization opportunities.
- **ML Mastery & Recommender:** Computes per-topic mastery scores and ranks weak areas using a `LogisticRegression` pass-probability model (with automatic heuristic fallback).
- **Persistent Local Logs:** Saves attempts to `data/learner_attempts.csv` so progress updates across sessions.

## Tech Stack
- **UI:** Streamlit
- **Data & ML:** pandas, NumPy, scikit-learn
- **Static Analysis & Sandbox:** Python `ast` & restricted `exec` runner

## Project Structure
```text
ai_dsa_learning_companion/
├── app.py
├── requirements.txt
├── README.md
├── data/
│   ├── dsa_problems.json
│   └── learner_attempts.csv
└── src/
    ├── __init__.py
    ├── complexity_analyzer.py
    ├── recommender.py
    └── sandbox.py
```

## Setup & Run
```bash
pip install -r requirements.txt
streamlit run app.py
```
