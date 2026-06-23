#!/usr/bin/env python3
"""
Generate final submission CSV with reasoning for top 100 candidates.
"""
import json
import pickle
import pandas as pd
from pathlib import Path

TODAY_STR = "2026-06-21"

JD_KEYWORDS = [
    "ranking", "retrieval", "embeddings", "vector database", "hybrid search",
    "Python", "evaluation", "NDCG", "product company", "shipped",
    "sentence-transformers", "FAISS", "Milvus", "Qdrant", "OpenSearch",
]

def load_candidates(candidates_path):
    with open(candidates_path, "r") as f:
        return {json.loads(line)["candidate_id"]: json.loads(line) for line in f}

def get_ai_months_from_career(career):
    ai_months = 0
    for job in career:
        title = job.get("title", "").lower()
        desc = job.get("description", "").lower()
        dur = job.get("duration_months", 0)
        
        is_ai = False
        for kw in ["ai", "ml", "machine learning", "nlp", "data scientist", "retrieval", 
                   "ranking", "embedding", "search", "recommendation"]:
            if kw in title or kw in desc:
                is_ai = True
                break
        
        if is_ai:
            ai_months += dur
    
    return ai_months

def extract_career_highlights(career):
    """Extract key achievements from career history."""
    highlights = []
    for job in career[:3]:
        desc = job.get("description", "").lower()
        company = job.get("company", "")
        
        if any(kw in desc for kw in ["retrieval", "ranking", "search", "recommendation", "embedding"]):
            highlights.append(f"built retrieval/ranking systems at {company}")
        elif any(kw in desc for kw in ["machine learning", "ml system", "ai system"]):
            highlights.append(f"ML systems work at {company}")
        elif any(kw in desc for kw in ["nlp", "natural language"]):
            highlights.append(f"NLP work at {company}")
    
    return highlights

def generate_reasoning(candidate, rank, score):
    profile = candidate.get("profile", {})
    signals = candidate.get("redrob_signals", {})
    skills = candidate.get("skills", [])
    career = candidate.get("career_history", [])
    education = candidate.get("education", [])
    
    title = profile.get("current_title", "")
    yoe = profile.get("years_of_experience", 0)
    company = profile.get("current_company", "")
    location = profile.get("location", "")
    country = profile.get("country", "")
    industry = profile.get("current_industry", "")
    summary = profile.get("summary", "")[:300]
    
    response_rate = signals.get("recruiter_response_rate", 0)
    notice_days = signals.get("notice_period_days", 0)
    last_active = signals.get("last_active_date", "")
    open_to_work = signals.get("open_to_work_flag", False)
    github_score = signals.get("github_activity_score", -1)
    saved_by_recruiters = signals.get("saved_by_recruiters_30d", 0)
    willing_to_relocate = signals.get("willing_to_relocate", False)
    
    ai_months = get_ai_months_from_career(career)
    career_highlights = extract_career_highlights(career)
    
    ir_skills = [s for s in [sk["name"] for sk in skills] if any(kw in s.lower() for kw in 
                 ["faiss", "milvus", "qdrant", "weaviate", "opensearch", "elasticsearch", "vector search"])]
    ml_skills = [s for s in [sk["name"] for sk in skills] if any(kw in s.lower() for kw in 
                 ["pytorch", "tensorflow", "transformers", "scikit", "xgboost", "embedding", 
                  "fine-tuning", "lora", "rag", "retrieval", "ranking", "recommendation"])]
    python_skills = [s for s in [sk["name"] for sk in skills] if "python" in s.lower()]
    
    consulting_firms = ["tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini", 
                       "hcl", "tech mahindra", "mindtree", "ltimindtree"]
    is_consulting = any(firm in company.lower() for firm in consulting_firms)
    
    is_india = country.lower() == "india"
    is_target_city = any(city in location.lower() for city in ["pune", "noida", "hyderabad", "mumbai", "delhi", "bangalore", "gurgaon"])
    
    if rank <= 10:
        parts = []
        
        if ai_months >= 24:
            parts.append(f"{title} with {yoe:.1f} yrs, {ai_months//12}+ yrs in applied ML/AI")
        else:
            parts.append(f"{title} with {yoe:.1f} yrs")
        
        if career_highlights:
            parts.append(career_highlights[0])
        elif ir_skills:
            parts.append(f"experience with {', '.join(ir_skills[:2])}")
        elif ml_skills:
            parts.append(f"strong {', '.join(ml_skills[:3])} background")
        
        if "retrieval" in summary.lower() or "ranking" in summary.lower():
            parts.append("shipped retrieval/ranking systems")
        elif "recommendation" in summary.lower():
            parts.append("built recommendation systems")
        
        if response_rate >= 0.7:
            parts.append(f"highly engaged (response rate {response_rate:.0%})")
        
        if is_india:
            if is_target_city:
                parts.append(f"{location}-based")
            else:
                parts.append(f"India-based ({location})")
        
        concerns = []
        if notice_days > 60:
            concerns.append(f"{notice_days}-day notice period")
        elif notice_days > 30:
            concerns.append(f"{notice_days}-day notice")
        
        if not is_india:
            concerns.append(f"located in {country}")
        
        if is_consulting and ai_months < 24:
            concerns.append("consulting background")
        
        if not open_to_work:
            concerns.append("not actively looking")
        
        reasoning = "; ".join(parts)
        if concerns:
            reasoning += f"; concerns: {', '.join(concerns)}"
        
    elif rank <= 50:
        parts = []
        
        parts.append(f"{title} with {yoe:.1f} yrs at {company}")
        
        if ai_months >= 12:
            parts.append(f"{ai_months//12} yrs in ML/AI roles")
        
        if career_highlights:
            parts.append(career_highlights[0])
        elif ml_skills:
            parts.append(f"skills: {', '.join(ml_skills[:2])}")
        
        if response_rate >= 0.5:
            parts.append(f"response rate {response_rate:.0%}")
        
        concerns = []
        if notice_days > 60:
            concerns.append(f"{notice_days}-day notice")
        if not is_india:
            concerns.append(f"{country} location")
        if is_consulting:
            concerns.append("services company")
        if not open_to_work:
            concerns.append("not actively looking")
        
        reasoning = "; ".join(parts)
        if concerns:
            reasoning += f"; concerns: {', '.join(concerns)}"
        
    else:
        parts = []
        
        parts.append(f"{title} with {yoe:.1f} yrs")
        
        if ml_skills:
            parts.append(f"some {ml_skills[0]} experience")
        
        if ai_months >= 6:
            parts.append(f"{ai_months} months AI experience")
        
        concerns = []
        if notice_days > 60:
            concerns.append(f"{notice_days}-day notice")
        if not is_india:
            concerns.append(f"{country} location")
        if ai_months < 12:
            concerns.append("limited AI experience")
        if not open_to_work:
            concerns.append("not actively looking")
        
        reasoning = "; ".join(parts)
        if concerns:
            reasoning += f"; concerns: {', '.join(concerns)}"
        else:
            reasoning += "; adjacent skills, included as stretch pick"
    
    return reasoning

def main():
    artifacts_dir = Path("artifacts")
    candidates_path = Path("candidates.jsonl")
    output_path = Path("submission.csv")
    
    print("Loading artifacts...")
    with open(artifacts_dir / "artifacts.pkl", "rb") as f:
        artifacts = pickle.load(f)
    
    df_all = artifacts["df_all"]
    honeypot_ids = artifacts["honeypot_ids"]
    
    print(f"Total valid candidates: {len(df_all)}")
    print(f"Honeypots detected: {len(honeypot_ids)}")
    
    df_top = df_all.head(300).copy()
    
    print("Loading candidates for reasoning generation...")
    candidates_dict = load_candidates(candidates_path)
    
    print("Generating reasoning...")
    reasonings = []
    for idx, row in df_top.iterrows():
        cid = row["candidate_id"]
        candidate = candidates_dict.get(cid, {})
        rank = idx + 1
        score = row["hybrid_score"]
        reasoning = generate_reasoning(candidate, rank, score)
        reasonings.append(reasoning)
    
    df_top["reasoning"] = reasonings
    
    df_final = df_top.head(100).copy()
    df_final["rank"] = range(1, 101)
    df_final = df_final[["candidate_id", "rank", "hybrid_score", "reasoning"]]
    df_final.columns = ["candidate_id", "rank", "score", "reasoning"]
    
    df_final.to_csv(output_path, index=False)
    
    print(f"\nSubmission saved to {output_path}")
    print(f"Top 10 candidates:")
    for _, row in df_final.head(10).iterrows():
        print(f"  Rank {row['rank']}: {row['candidate_id']} score={row['score']:.4f}")
        print(f"    {row['reasoning'][:100]}...")

if __name__ == "__main__":
    main()
