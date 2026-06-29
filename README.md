# 🏆 Redrob Rankers — Hybrid AI Candidate Ranking System

> Built for the **INDIA.RUNS Hackathon** — Track 01: AI Systems & Workflow Innovation Challenge  
> Organized by **Redrob × Hack2Skill**

**Team:** Redrob Rankers  
**Members:** Sai Nivedh & Varada Elizabeth Kishore  
**Problem Statement:** Intelligent Candidate Discovery & Ranking

---

## 🧠 Overview

A production-grade, offline candidate ranking engine that goes beyond keyword matching. It combines **semantic understanding** (sentence-transformer embeddings) with **strict rule-based scoring** (8 feature signals + penalty multipliers) to surface the top 100 most hirable AI engineers from a pool of 100,000 candidates — running entirely on CPU in under 5 minutes.

> *"The right answer is not 'find candidates whose skills section contains the most AI keywords.' That's a trap."*

---

## ⚙️ How It Works

### Dual-Layer Ranking Engine

| Layer | Description |
|-------|-------------|
| **Semantic Layer** | Encodes candidate profiles using `all-MiniLM-L6-v2` (384-dim embeddings via SBERT) |
| **Rule-Based Layer** | Evaluates 8 structured features: title match, career history, skills, experience, engagement, recency, education, assessments |

### Two-Stage Pipeline

**Stage 1 — Precomputation (`precompute.py`)**
- Builds text representations from profiles and career history
- Generates 384-dim embeddings via `all-MiniLM-L6-v2`
- Executes rule-based scoring and honeypot detection
- Stores compact Pickle artifacts (~12 MB) for fast reloading

**Stage 2 — Ranking & Reasoning (`rank.py`)**
- Loads precomputed artifacts and sorts by hybrid score
- Analyzes top 300 profiles for specific highlights
- Generates 1–2 sentence fact-based justifications for top 100 picks

---

## 📐 Scoring Formula

```python
hybrid_score = (
    s_title      * 0.15 +
    s_career     * 0.15 +
    s_skills     * 0.15 +
    s_exp        * 0.08 +
    s_eng        * 0.08 +
    s_recency    * 0.06 +
    s_edu        * 0.04 +
    s_assess     * 0.05 +
    embedding_sim * 0.24
)
```

### Weight Breakdown

| Tier | Component | Weight |
|------|-----------|--------|
| **Core Signals (69%)** | Semantic Similarity | 24% |
| | Title Match | 15% |
| | Career History | 15% |
| | Skills Match | 15% |
| **Experience (8%)** | Years of Experience | 8% |
| **Behavioral (14%)** | Engagement (response rate, GitHub) | 8% |
| | Recency (exponential decay) | 6% |
| **Contextual (9%)** | Assessments (Python, ML, NLP) | 5% |
| | Education (institution, degree) | 4% |

### Dynamic Penalty Multipliers

| Condition | Multiplier |
|-----------|-----------|
| Notice period > 60 days | 0.85× |
| Non-India location | 0.70× |
| Keyword stuffing detected | 0.50× |
| Low recency (inactive > 180 days) | 0.50× |
| Consulting-only background | 0.30× |

---

## 🎯 JD Understanding

**Role:** Senior AI Engineer — Redrob AI (Series A), Pune/Noida Hybrid

### Hard Requirements
| Requirement | Target |
|-------------|--------|
| Total Experience | 5–9 Years |
| Applied ML/AI | 4–5 Years at product companies |
| Core Stack | Python, IR, Embeddings, Vector DB |
| Systems Built | End-to-end ranking/search/recommendation |

### Explicit Disqualifiers
- Consulting-only backgrounds (TCS, Infosys, Wipro, etc.)
- Pure research (no production systems shipped)
- Recent LangChain/OpenAI wrapper projects without depth
- Title-chasers (inflated titles, frequent switches)
- CV/Robotics-only profiles (no NLP/IR exposure)

---

## 🛡️ Honeypot Detection

~30% of the 100K dataset contained honeypot profiles with subtly impossible data. Detected via:

```python
if total_months > (yoe * 12 + 24):
    return "Honeypot"
```

| Check | Description |
|-------|-------------|
| **Timeline Inconsistency** | Career months exceed claimed YOE |
| **Proficiency Audit** | "Expert" status requires >12 months of use |
| **Future Dates** | Jobs starting in 2027+ auto-flagged |
| **Salary Anomalies** | Min salary > max salary flagged |

**30,133 honeypots detected** — 0 reached the top 100.

---

## 📊 Results

| Metric | Value |
|--------|-------|
| Top 10 Average Score | **0.869** |
| Top 50 Average Score | **0.815** |
| Top 100 Average Score | **0.783** |
| Honeypots in Top 100 | **0** |
| Total Runtime | **~5 min precompute + ~30s ranking** |
| Memory Usage | **~4 GB RAM** |
| Network / GPU | **None Required** |

Top candidates sourced from **Microsoft, Zoho, Niramind, Salesforce, and Paytm** — 100% product companies, 6–9 YOE, 78–95% recruiter response rates.

---

## 🔬 Explainability

Every ranking decision is grounded in verifiable profile data:

- **Fact-Based References** — Direct extraction of titles, YOE, companies, and skills
- **Concern Acknowledgement** — Flags notice periods, location gaps, consulting backgrounds
- **Rank-Aware Tone** — Top 10: detailed analysis → Top 50: moderate → Top 100: "stretch pick"
- **Zero Hallucination** — No assumptions beyond explicitly stated profile data

---

## 🛠️ Tech Stack

| Category | Technology |
|----------|-----------|
| **Language** | Python 3.12 |
| **ML Framework** | PyTorch (CPU-only) |
| **Embeddings** | `all-MiniLM-L6-v2` (384-dim, 80M params) |
| **Data Processing** | NumPy, Pandas |
| **Artifact Storage** | Pickle (~12 MB) |

> No hosted LLMs, no API calls, no network dependency — runs entirely **offline** within the 5-minute constraint.

---

## 📁 Repository Structure

```
├── precompute.py              # Stage 1: embedding + rule-based scoring
├── rank.py                    # Stage 2: ranking + reasoning generation
├── validate_submission.py     # Format validator
├── requirements.txt           # Python dependencies
├── candidates.jsonl           # 100K candidate pool
├── candidate_schema.json      # Data schema reference
├── job_description.md         # Target JD
├── submission_spec.md         # Submission rules
├── submission_metadata.yaml   # Portal metadata
├── artifacts/
│   ├── artifacts.pkl          # Precomputed embeddings + scores (~12 MB)
│   └── all_scores.csv         # Full scoring breakdown (~10 MB)
└── submission.csv             # Final ranked output (100 candidates)
```

---

## 🚀 Getting Started

### Prerequisites
- Python 3.10+
- 16 GB RAM
- CPU-only (no GPU required)

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Run Precomputation
```bash
python precompute.py
```

### Run Ranking & Generate Submission
```bash
python rank.py
```

### Validate Submission
```bash
python validate_submission.py
```

---

## 🏗️ System Constraints

| Constraint | Limit |
|------------|-------|
| Compute | CPU Only |
| RAM | 16 GB |
| Network | None (offline) |
| Time Limit | 5 Minutes |
| Max Submissions | 3 |

---

## 🔗 Links

- 📦 **GitHub:** [github.com/SaiNivedh26/redrob-rankers](https://github.com/SaiNivedh26/redrob-rankers)
- 🏅 **Hackathon:** INDIA.RUNS 2025

---

*Built at INDIA.RUNS Hackathon 2025 — "Build what next India runs on"*
