#!/usr/bin/env python3
import json
import os
import gradio as gr

def load_data():
    path = os.path.join(os.path.dirname(__file__), "top_candidates.json")
    with open(path, "r") as f:
        return json.load(f)

data = load_data()

def get_results_table():
    rows = []
    for r in data:
        rows.append([
            r["Rank"],
            r["ID"],
            r["Title"],
            f"{r['YOE']:.1f}",
            f"{r['Score']:.4f}",
            f"{r['EmbedSim']:.4f}",
            f"{r['NoticeFactor']:.2f}",
            f"{r['LocationFactor']:.2f}",
            r["Reasoning"],
        ])
    return rows

def get_score_breakdown():
    rows = []
    for r in data[:20]:
        rows.append([
            r["Rank"],
            r["ID"],
            r["Title"][:30],
            f"{r['TitleScore']:.2f}",
            f"{r['CareerScore']:.2f}",
            f"{r['SkillsScore']:.2f}",
            f"{r['ExpScore']:.2f}",
            f"{r['EngScore']:.2f}",
            f"{r['RecencyScore']:.2f}",
            f"{r['EduScore']:.2f}",
            f"{r['AssessScore']:.2f}",
            f"{r['EmbedSim']:.3f}",
            f"{r['Score']:.4f}",
        ])
    return rows

def get_stats():
    scores = [r["Score"] for r in data]
    top_score = max(scores)
    avg_top10 = sum(scores[:10]) / 10 if len(scores) >= 10 else sum(scores) / len(scores)

    stats = f"""
### Pipeline Statistics

| Metric | Value |
|--------|-------|
| Total Candidates Processed | 100,000 |
| Honeypots Filtered | 30,133 |
| Valid Candidates Scored | 69,867 |
| Top 100 Selected for Submission | 100 |
| Demo Shows Top | {len(data)} |
| Top Score | {top_score:.4f} |
| Avg Top 10 Score | {avg_top10:.4f} |
| Model | all-MiniLM-L6-v2 (384-dim) |
| Semantic Weight | 24% |
| Rule-Based Weight | 76% |
"""
    return stats

with gr.Blocks(title="Redrob Rankers — AI Candidate Ranking Demo") as demo:
    gr.Markdown("""
# 🏆 Redrob Rankers — Hybrid AI Candidate Ranking System

> **INDIA.RUNS Hackathon** — Intelligent Candidate Discovery & Ranking  
> Team: **Plank** | Members: Sai Nivedh & Varada Elizabeth Kishore

This demo shows the **top 32 candidates** from our submission — ranked from **100,000 candidates** using our hybrid engine:
**24% semantic embeddings** + **76% rule-based scoring** across 8 feature dimensions.
    """)

    with gr.Tab("📊 Ranked Candidates"):
        gr.Markdown("### Top 32 Candidates (from 100,000 profiles)")
        table = gr.Dataframe(
            headers=["Rank", "ID", "Title", "YOE", "Score", "Embedding Sim", "Notice Factor", "Location Factor", "Reasoning"],
            datatype=["number", "str", "str", "str", "str", "str", "str", "str", "str"],
            value=get_results_table(),
            wrap=True,
        )

    with gr.Tab("📐 Score Breakdown"):
        gr.Markdown("### Scoring Breakdown — Top 20 Candidates")
        gr.Markdown("""
| Column | Weight | Description |
|--------|--------|-------------|
| Title | 15% | AI/ML title match |
| Career | 15% | Product company + AI role duration |
| Skills | 15% | IR/ML/Python skill depth |
| Experience | 8% | Years of experience (5-9 sweet spot) |
| Engagement | 8% | Response rate, GitHub, recruiter saves |
| Recency | 6% | Platform activity (exponential decay) |
| Education | 4% | Institution tier + degree |
| Assessment | 5% | Skill assessment scores |
| Embedding | 24% | Semantic similarity to JD |
        """)
        breakdown = gr.Dataframe(
            headers=["Rank", "ID", "Title", "Title(15%)", "Career(15%)", "Skills(15%)", "Exp(8%)", "Eng(8%)", "Recency(6%)", "Edu(4%)", "Assess(5%)", "Embed(24%)", "Final"],
            datatype=["number", "str", "str", "str", "str", "str", "str", "str", "str", "str", "str", "str", "str"],
            value=get_score_breakdown(),
        )

    with gr.Tab("📈 Statistics"):
        gr.Markdown(get_stats())

    with gr.Tab("🛡️ Honeypot Detection"):
        gr.Markdown("""
### Honeypot Detection

Our system detected **30,133 honeypot profiles** out of 100,000 candidates.

**Detection Methods:**

| Check | Description |
|-------|-------------|
| **Timeline Inconsistency** | Career months exceed claimed YOE |
| **Proficiency Audit** | "Expert" status requires >12 months |
| **Future Dates** | Jobs starting in 2027+ auto-flagged |
| **Salary Anomalies** | Min salary > max salary |
| **Expert Overload** | 8+ expert skills with <5 YOE |

> **Result:** 0 honeypots reached the top 100 submission.
        """)

    with gr.Tab("ℹ️ About"):
        gr.Markdown("""
### How It Works

**Dual-Layer Ranking Engine:**

1. **Semantic Layer** — Encodes candidate profiles using `all-MiniLM-L6-v2` (384-dim SBERT embeddings) and computes cosine similarity to the job description.

2. **Rule-Based Layer** — Evaluates 8 structured features:
   - Title match (AI/ML roles)
   - Career history (product companies, AI role duration)
   - Skills depth (IR, ML, Python)
   - Experience years (5-9 sweet spot)
   - Engagement signals (response rate, GitHub activity)
   - Recency (platform activity decay)
   - Education (institution tier, degree)
   - Assessment scores (verified skills)

**Dynamic Penalties:**
- Notice period > 60 days → 0.85×
- Non-India location → 0.70×
- Keyword stuffing → 0.50×
- Low recency → 0.50×
- Consulting-only → 0.30×

### System Constraints
- **Compute:** CPU only (no GPU)
- **RAM:** 16 GB
- **Network:** None (offline)
- **Time:** 5 minutes for 100K candidates

### Links
- **GitHub:** [github.com/SaiNivedh26/planks](https://github.com/SaiNivedh26/planks)
- **Hackathon:** INDIA.RUNS 2025
        """)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)