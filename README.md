<img width="809" height="344" alt="image" src="https://github.com/user-attachments/assets/d6d9a120-a7c1-435b-8990-db3396649bb0" />


## **Team:** Planks 
## **Problem Statement:** Intelligent Candidate Discovery & Ranking

<br>
<br>

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU--Only-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Sentence Transformers](https://img.shields.io/badge/SentenceTransformers-all--MiniLM--L6--v2-FF6F00?style=flat-square)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![Pickle](https://img.shields.io/badge/Pickle-12_MB-4B8BBE?style=flat-square)

<img width="1252" height="408" alt="image" src="https://github.com/user-attachments/assets/41560500-32c4-49ff-9900-0c700c1a0229" />

## Overview

An offline candidate ranking engine that goes beyond keyword matching. It combines **semantic understanding** (sentence-transformer embeddings) with **strict rule-based scoring** (8 feature signals + penalty multipliers) to surface the top 100 most hireable AI engineers from a pool of 100,000 candidates — running entirely on CPU in under 5 minutes.

Our system employs a dual-layer ranking engine designed to overcome the limitations of keyword
matching. It balances deep semantic understanding with strict engineering requirements.

We strongly position ourselves as a credible, experience-first platform that
Looks beyond keyword stuffing.



---

##  How It Works

### Dual-Layer Ranking Engine

| Layer | Description |
|-------|-------------|
| **Semantic Layer** | Encodes candidate profiles using `all-MiniLM-L6-v2` (384-dim embeddings via SBERT) |
| **Rule-Based Layer** | Evaluates 8 structured features: title match, career history, skills, experience, engagement, recency, education, assessments |

### Two-Stage Pipeline

*<img width="666" height="632" alt="image" src="https://github.com/user-attachments/assets/1e73caf7-27a4-4a88-9c09-cd1166e51aa6" />


---

## Scoring Formula

<img width="1701" height="573" alt="image" src="https://github.com/user-attachments/assets/28055a31-446a-46b1-9c90-720b54ac5d68" />

The logic rationale is that semantic anchor uses 24% weight on embeddings to catch conceptual matches without exact
keywords, career depth is measured in months to distinguish long-term AI engineers from recent pivoters, and
availability bias applies heavy penalties for inactivity and long notice periods to prioritize “hirable” talent.

<br>

---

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

<br>

## JD Understanding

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

## Honeypot Detection


<img width="602" height="660" alt="image" src="https://github.com/user-attachments/assets/53d0e56c-008d-41ac-9336-399ff0ed4bbf" />

<br>

| Check | Description |
|-------|-------------|
| **Timeline Inconsistency** | Career months exceed claimed YOE |
| **Proficiency Audit** | "Expert" status requires >12 months of use |
| **Future Dates** | Jobs starting in 2027+ auto-flagged |
| **Salary Anomalies** | Min salary > max salary flagged |

**30,133 honeypots detected** — 0 reached the top 100.

---


<br>

## Results

Top candidates sourced from **Microsoft, Zoho, Niramind, Salesforce, and Paytm** — 100% product companies, 6–9 YOE, 78–95% recruiter response rates.

<img width="446" height="339" alt="image" src="https://github.com/user-attachments/assets/22727acc-82cd-43de-a029-e07c0fbef095" />

<br>

<img width="445" height="378" alt="image" src="https://github.com/user-attachments/assets/10b2b792-3b4f-4ddc-b841-bd5557996914" />



---

## Explainability

Every ranking decision is grounded in verifiable profile data. Decisions are justified through profile-driven narratives that connect candidate facts to JD requirements.To ensure 100% accuracy, the system employsstrict validation layers for HALLUCINATION PREVENTION

- **Fact-Based References** — Direct extraction of titles, YOE, companies, and skills
- **Concern Acknowledgement** — Flags notice periods, location gaps, consulting backgrounds
- **Rank-Aware Tone** — Top 10: detailed analysis → Top 50: moderate → Top 100: "stretch pick"
- **Zero Hallucination** — No assumptions beyond explicitly stated profile data


---

## Repository Structure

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

## Getting Started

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

##  Links

- **Live Demo:** [HuggingFace Space](https://pandago-planks.hf.space/) — Interactive demo showing top 32 candidates from our submission
- **Submission File:** [Submission](submission.csv)
- **PPT:** [Presentation](https://storage.googleapis.com/vision-hack2skill-production/innovator/USER00011839/1782670886011-dataplankcompressed.pdf)

---

## Interactive Demo

Try our ranking system live at **[pandago-planks.hf.space](https://pandago-planks.hf.space/)**

The demo showcases the **top 32 candidates** from our submission, ranked from 100,000 profiles using our hybrid engine.

### What You Can Explore

| Tab | Description |
|-----|-------------|
|  **Ranked Candidates** | Full ranking table with scores, embedding similarity, notice/location factors, and reasoning |
|  **Score Breakdown** | Per-feature scoring for top 20 candidates showing how each dimension contributes |
|  **Statistics** | Pipeline stats: 100K processed → 30K honeypots filtered → 69K scored → top 100 selected |
| 🛡 **Honeypot Detection** | How we detect impossible profiles (timeline inconsistencies, fake expertise, future dates) |
| ℹ️**About** | Architecture overview and methodology |

### Key Features Demonstrated

- **Real AI/ML Engineers** at the top — AI Engineer (Microsoft), Applied ML Engineer (Zoho), Senior NLP Engineer (Niramai)
- **Score Range:** 0.898 (top) to 0.794 (rank 32)
- **Zero Honeypots** in submission — 30,133 filtered from 100K pool
- **Explainable Rankings** — Every candidate has specific, fact-based reasoning tied to profile data
- **CPU-Only** — Runs entirely offline, no GPU or network required

### Technology Stack

- **Gradio 5.27.0** for the interactive UI
- **Docker** containerization (Python 3.12-slim)
- Deployed on **HuggingFace Spaces** with Docker SDK

<br>


------

![Material wave loading](https://github.com/user-attachments/assets/a08255eb-9647-471d-9881-61871332249f)
### Developed with ❤️ by [Sai Nivedh](https://github.com/SaiNivedh26) and [Varada Elizabeth Kishore](https://github.com/Varada-Elizabeth)

