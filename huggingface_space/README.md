---
title: Redrob Rankers — AI Candidate Ranking
emoji: 🏆
colorFrom: blue
colorTo: purple
sdk: docker
pinned: false
---

# 🏆 Redrob Rankers — Hybrid AI Candidate Ranking System

> Built for the **INDIA.RUNS Hackathon** — Track 01: AI Systems & Workflow Innovation Challenge  
> Organized by **Redrob × Hack2Skill**

**Team:** Plank  
**Members:** Sai Nivedh & Varada Elizabeth Kishore

---

## What This Demo Does

This HuggingFace Space demonstrates our **hybrid candidate ranking engine** that combines:

- **24% Semantic Similarity** — `all-MiniLM-L6-v2` sentence-transformer embeddings (384-dim)
- **76% Rule-Based Scoring** — 8 feature dimensions: title, career, skills, experience, engagement, recency, education, assessments

The demo ranks **50 sample candidates** for a **Senior AI Engineer** role at Redrob AI.

## Tabs

| Tab | Description |
|-----|-------------|
| 📊 **Ranked Candidates** | Full ranking table with scores and reasoning |
| 📐 **Score Breakdown** | Per-feature scoring for top 20 candidates |
| 📈 **Statistics** | Pipeline stats and model info |
| 🛡️ **Honeypot Detection** | How we filter impossible profiles |
| ℹ️ **About** | Architecture and methodology |

## Key Features

- ✅ **Honeypot Detection** — Filters profiles with timeline inconsistencies, impossible proficiency claims, future dates
- ✅ **Dynamic Penalties** — Notice period, location, keyword stuffing, consulting-only backgrounds
- ✅ **Explainable Rankings** — Every candidate has fact-based reasoning tied to profile data
- ✅ **CPU-Only** — Runs entirely offline, no GPU or network required

## Full System

The full pipeline processes **100,000 candidates** in under 5 minutes on CPU:
- `precompute.py` — Embedding generation + rule-based scoring
- `rank.py` — Top 100 selection + reasoning generation

**GitHub:** [github.com/SaiNivedh26/planks](https://github.com/SaiNivedh26/planks)

---

*Built at INDIA.RUNS Hackathon 2025*
