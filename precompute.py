#!/usr/bin/env python3
import json
import os
import re
import pickle
import numpy as np
import pandas as pd
from datetime import datetime, date
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

TODAY = date(2026, 6, 21)

CONSULTING_FIRMS = {
    "tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini",
    "hcl", "tech mahindra", "mindtree", "ltimindtree", "l&t infotech",
    "lt infotech", "mphasis", "persistent systems", "epam", "lt technology",
    "lt technologies", "ltim", "lt technology services", "lt technologies services",
}

AI_ENGINEER_TITLES = [
    "ai engineer", "ml engineer", "machine learning engineer",
    "applied scientist", "research engineer", "nlp engineer",
    "ai/ml", "ai / ml", "data scientist", "mle",
    "ai researcher", "deep learning engineer", "llm engineer",
    "ai lead", "ml lead", "head of ai", "head of ml",
    "ai architect", "ml architect", "ai founding", "founding engineer",
    "staff engineer", "senior engineer", "senior data scientist",
    "senior ml", "senior ai", "principal engineer",
]

RELEVANT_TITLES = [
    "ai", "ml", "machine learning", "nlp", "deep learning",
    "data scientist", "data science", "mle", "applied",
    "research engineer", "llm", "retrieval", "ranking",
    "search engineer", "recommendation", "embedding",
]

IR_SKILLS = [
    "faiss", "milvus", "qdrant", "weaviate", "pinecone", "opensearch",
    "elasticsearch", "chroma", "annoy", "hnsw", "vector database",
    "vector search", "vector db", "hybrid search", "bm25",
    "information retrieval", "search engine", "semantic search",
]

ML_SKILLS = [
    "sentence-transformers", "sentence transformers", "transformers",
    "pytorch", "tensorflow", "scikit-learn", "sklearn", "xgboost",
    "lightgbm", "embedding", "embeddings", "fine-tuning", "finetuning",
    "lora", "qlora", "peft", "rag", "retrieval-augmented",
    "learning to rank", "ltr", "reranking", "re-ranking",
    "ranking", "recommendation system", "recommendation",
]

PYTHON_SKILLS = ["python", "fastapi", "django", "flask", "numpy", "pandas", "scipy"]

CV_RED_FLAG_SKILLS = [
    "yolo", "object detection", "image segmentation", "opencv",
    "tts", "text to speech", "speech synthesis", "robotics",
    "ros", "autonomous", "lidar", "point cloud",
]

NEGATIVE_KEYWORDS = [
    "pure cv", "only cv", "computer vision only", "speech only",
    "only nlp", "only deep learning",
]


def is_honeypot(candidate):
    profile = candidate.get("profile", {})
    signals = candidate.get("redrob_signals", {})
    skills = candidate.get("skills", [])
    career = candidate.get("career_history", [])

    sal = signals.get("expected_salary_range_inr_lpa", {})
    if sal and sal.get("min", 0) > sal.get("max", 0) and sal.get("max", 0) > 0:
        return True

    yoe = profile.get("years_of_experience", 0)
    for s in skills:
        dur = s.get("duration_months", 0)
        prof = s.get("proficiency", "")
        if prof == "expert" and dur < 12:
            return True
        if dur > yoe * 12 + 6 and dur > 0 and yoe > 0:
            return True

    total_months = sum(j.get("duration_months", 0) for j in career)
    if total_months > yoe * 12 + 24 and yoe > 0:
        return True

    for j in career:
        try:
            start = datetime.strptime(j["start_date"], "%Y-%m-%d").date()
            if start.year > TODAY.year + 1:
                return True
        except (ValueError, KeyError):
            pass

    expert_count = sum(1 for s in skills if s.get("proficiency") == "expert")
    if expert_count >= 8 and yoe < 5:
        return True

    return False


def compute_recency_score(signals):
    last_active = signals.get("last_active_date", "")
    if not last_active:
        return 0.0
    try:
        last_dt = datetime.strptime(last_active, "%Y-%m-%d").date()
        days_ago = (TODAY - last_dt).days
        if days_ago <= 7:
            return 1.0
        elif days_ago <= 30:
            return 0.9
        elif days_ago <= 60:
            return 0.7
        elif days_ago <= 90:
            return 0.5
        elif days_ago <= 180:
            return 0.2
        else:
            return 0.0
    except ValueError:
        return 0.0


def compute_engagement_score(signals):
    score = 0.0
    score += min(signals.get("profile_views_received_30d", 0) / 20.0, 1.0) * 0.2
    score += min(signals.get("saved_by_recruiters_30d", 0) / 5.0, 1.0) * 0.25
    score += min(signals.get("search_appearance_30d", 0) / 15.0, 1.0) * 0.15
    score += signals.get("recruiter_response_rate", 0) * 0.15
    score += signals.get("interview_completion_rate", 0) * 0.1
    score += min(signals.get("github_activity_score", 0) / 50.0, 1.0) * 0.15
    if signals.get("open_to_work_flag", False):
        score += 0.1
    if signals.get("verified_email", False):
        score += 0.05
    if signals.get("verified_phone", False):
        score += 0.05
    if signals.get("linkedin_connected", False):
        score += 0.05
    return min(score, 1.0)


def title_match_score(title):
    title_lower = title.lower()
    for t in AI_ENGINEER_TITLES:
        if t in title_lower:
            return 1.0
    for t in RELEVANT_TITLES:
        if t in title_lower:
            return 0.6
    return 0.0


def career_history_score(career):
    score = 0.0
    ai_months = 0
    product_months = 0
    consulting_only = True

    for job in career:
        company = job.get("company", "").lower()
        title = job.get("title", "").lower()
        desc = job.get("description", "").lower()
        dur = job.get("duration_months", 0)
        industry = job.get("industry", "").lower()

        is_consulting = any(firm in company for firm in CONSULTING_FIRMS)
        if not is_consulting:
            consulting_only = False

        is_ai_role = False
        for kw in RELEVANT_TITLES:
            if kw in title:
                is_ai_role = True
                break
        if not is_ai_role:
            ai_desc_keywords = ["embedding", "retrieval", "ranking", "nlp",
                                "machine learning", "ml system", "ai system",
                                "recommendation", "search", "rAG", "vector"]
            for kw in ai_desc_keywords:
                if kw.lower() in desc:
                    is_ai_role = True
                    break

        if is_ai_role:
            ai_months += dur

        if not is_consulting and industry not in ["it services", "staffing", "consulting", "outsourcing"]:
            product_months += dur

    total_months = sum(j.get("duration_months", 0) for j in career)
    if total_months == 0:
        return 0.0, consulting_only, 0

    ai_fraction = ai_months / total_months
    score = ai_fraction * 0.5
    if product_months > 0:
        score += min(product_months / 60.0, 1.0) * 0.3
    if ai_months >= 24:
        score += 0.2
    elif ai_months >= 12:
        score += 0.1

    return min(score, 1.0), consulting_only, ai_months


def skills_match_score(skills):
    ir_score = 0.0
    ml_score = 0.0
    python_score = 0.0
    cv_penalty = 0.0
    skill_names_lower = {s["name"].lower() for s in skills}

    for s in skills:
        name = s["name"].lower()
        prof = s.get("proficiency", "beginner")
        dur = s.get("duration_months", 0)
        endorse = s.get("endorsements", 0)
        prof_weight = {"beginner": 0.2, "intermediate": 0.5, "advanced": 0.8, "expert": 1.0}.get(prof, 0.3)
        dur_weight = min(dur / 24.0, 1.0)
        endorse_weight = min(endorse / 20.0, 1.0)
        skill_score = (prof_weight * 0.5 + dur_weight * 0.3 + endorse_weight * 0.2)

        if any(ir in name for ir in IR_SKILLS):
            ir_score = max(ir_score, skill_score)
        if any(ml in name for ml in ML_SKILLS):
            ml_score = max(ml_score, skill_score)
        if name in PYTHON_SKILLS or any(p in name for p in PYTHON_SKILLS):
            python_score = max(python_score, skill_score)
        if any(cv in name for cv in CV_RED_FLAG_SKILLS):
            cv_penalty += 0.1

    ir_count = sum(1 for n in skill_names_lower if any(ir in n for ir in IR_SKILLS))
    ml_count = sum(1 for n in skill_names_lower if any(ml in n for ml in ML_SKILLS))

    combined = ir_score * 0.4 + ml_score * 0.35 + python_score * 0.25
    if ir_count >= 2 and ml_count >= 3:
        combined += 0.1
    combined = min(combined - cv_penalty, 1.0)
    return max(combined, 0.0)


def experience_score(yoe):
    if 5 <= yoe <= 9:
        return 1.0
    elif 4 <= yoe < 5 or 9 < yoe <= 12:
        return 0.7
    elif 3 <= yoe < 4 or 12 < yoe <= 15:
        return 0.4
    elif yoe < 3:
        return 0.1
    else:
        return 0.2


def education_score(education):
    score = 0.0
    for edu in education:
        tier = edu.get("tier", "unknown")
        degree = edu.get("degree", "").lower()
        field = edu.get("field_of_study", "").lower()
        if tier == "tier_1":
            score = max(score, 1.0)
        elif tier == "tier_2":
            score = max(score, 0.7)
        elif tier == "tier_3":
            score = max(score, 0.4)
        if "master" in degree or "phd" in degree or "m.tech" in degree or "m.s" in degree:
            score = min(score + 0.15, 1.0)
        if any(f in field for f in ["computer science", "data science", "artificial intelligence",
                                     "machine learning", "mathematics", "statistics", "electrical"]):
            score = min(score + 0.1, 1.0)
    return score


def assessment_score(signals):
    scores = signals.get("skill_assessment_scores", {})
    if not scores:
        return 0.0
    relevant_keys = ["python", "machine learning", "nlp", "deep learning",
                     "data science", "ai", "ml", "ranking", "retrieval",
                     "information retrieval", "search"]
    relevant_scores = []
    for k, v in scores.items():
        if any(rk in k.lower() for rk in relevant_keys):
            relevant_scores.append(v)
    if relevant_scores:
        return np.mean(relevant_scores) / 100.0
    return np.mean(list(scores.values())) / 100.0 if scores else 0.0


def build_text_for_embedding(candidate):
    profile = candidate.get("profile", {})
    title = profile.get("current_title", "")
    headline = profile.get("headline", "")
    summary = profile.get("summary", "")
    skill_names = [s["name"] for s in candidate.get("skills", [])]
    career_descs = []
    for job in candidate.get("career_history", [])[:3]:
        career_descs.append(f"{job.get('title', '')} at {job.get('company', '')}: {job.get('description', '')[:200]}")

    text = f"{title}. {headline}. {summary[:300]}. Skills: {', '.join(skill_names[:15])}. "
    text += " ".join(career_descs)[:500]
    return text[:1000]


def compute_keyword_stuffing_score(candidate):
    profile = candidate.get("profile", {})
    title = profile.get("current_title", "").lower()
    headline = profile.get("headline", "").lower()
    skills = candidate.get("skills", [])

    ai_keywords_in_skills = 0
    for s in skills:
        name = s["name"].lower()
        for kw in ["ai", "ml", "nlp", "deep learning", "machine learning",
                    "llm", "rag", "embedding", "retrieval", "transformer"]:
            if kw in name:
                ai_keywords_in_skills += 1
                break

    title_is_relevant = any(r in title for r in RELEVANT_TITLES)
    headline_is_relevant = any(r in headline for r in RELEVANT_TITLES)

    if ai_keywords_in_skills >= 5 and not title_is_relevant and not headline_is_relevant:
        return 0.8
    return 0.0


def process_candidates(candidates_path, output_dir="artifacts"):
    os.makedirs(output_dir, exist_ok=True)

    print("Loading model...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    jd_text = (
        "Senior AI Engineer founding team. Build ranking, retrieval, and matching systems. "
        "Embeddings-based retrieval, vector databases, hybrid search. "
        "Python, NLP, evaluation frameworks, NDCG, MAP. "
        "Production ML systems, sentence-transformers, FAISS, Milvus, Qdrant, OpenSearch. "
        "Learning to rank, LLM fine-tuning, LoRA. "
        "Product company experience, shipped end-to-end ranking or search system."
    )
    jd_embedding = model.encode(jd_text, normalize_embeddings=True)

    print("Processing candidates...")
    results = []
    honeypot_ids = set()

    with open(candidates_path, "r") as f:
        candidates = [json.loads(line) for line in tqdm(f, desc="Loading JSONL")]

    print(f"Loaded {len(candidates)} candidates")

    texts = []
    for c in tqdm(candidates, desc="Building texts"):
        texts.append(build_text_for_embedding(c))

    print("Encoding candidate texts...")
    embeddings = model.encode(texts, batch_size=256, show_progress_bar=True,
                              normalize_embeddings=True, convert_to_numpy=True)

    print("Computing features and scores...")
    for i, candidate in enumerate(tqdm(candidates, desc="Scoring")):
        cid = candidate["candidate_id"]
        profile = candidate.get("profile", {})
        signals = candidate.get("redrob_signals", {})
        skills = candidate.get("skills", [])
        career = candidate.get("career_history", [])
        education = candidate.get("education", [])

        if is_honeypot(candidate):
            honeypot_ids.add(cid)
            continue

        yoe = profile.get("years_of_experience", 0)
        title = profile.get("current_title", "")

        s_title = title_match_score(title)
        s_career, consulting_only, ai_months = career_history_score(career)
        s_skills = skills_match_score(skills)
        s_experience = experience_score(yoe)
        s_engagement = compute_engagement_score(signals)
        s_recency = compute_recency_score(signals)
        s_education = education_score(education)
        s_assessment = assessment_score(signals)
        s_stuffing = compute_keyword_stuffing_score(candidate)

        embedding_sim = float(np.dot(embeddings[i], jd_embedding))

        notice = signals.get("notice_period_days", 0)
        notice_factor = 1.0
        if notice > 60:
            notice_factor = 0.85
        elif notice > 30:
            notice_factor = 0.95

        country = profile.get("country", "")
        location_factor = 1.0
        if country.lower() != "india":
            location_factor = 0.7

        if consulting_only and ai_months < 12:
            s_career *= 0.3

        if s_recency < 0.2:
            notice_factor *= 0.5

        hybrid_score = (
            s_title * 0.15 +
            s_career * 0.15 +
            s_skills * 0.15 +
            s_experience * 0.08 +
            s_engagement * 0.08 +
            s_recency * 0.06 +
            s_education * 0.04 +
            s_assessment * 0.05 +
            embedding_sim * 0.24
        )

        hybrid_score *= notice_factor
        hybrid_score *= location_factor
        hybrid_score *= (1.0 - s_stuffing * 0.5)

        results.append({
            "candidate_id": cid,
            "hybrid_score": hybrid_score,
            "embedding_sim": embedding_sim,
            "s_title": s_title,
            "s_career": s_career,
            "s_skills": s_skills,
            "s_experience": s_experience,
            "s_engagement": s_engagement,
            "s_recency": s_recency,
            "s_education": s_education,
            "s_assessment": s_assessment,
            "s_stuffing": s_stuffing,
            "yoe": yoe,
            "title": title,
            "notice_factor": notice_factor,
            "location_factor": location_factor,
            "ai_months": ai_months,
        })

    df = pd.DataFrame(results)
    print(f"Valid candidates: {len(df)}, Honeypots detected: {len(honeypot_ids)}")

    df_sorted = df.sort_values("hybrid_score", ascending=False).reset_index(drop=True)
    df_sorted["rank"] = range(1, len(df_sorted) + 1)

    top_n = min(500, len(df_sorted))
    df_top = df_sorted.head(top_n)

    top_indices = df_top.index.tolist()
    top_embeddings = embeddings[top_indices]

    artifacts = {
        "df_all": df_sorted,
        "top_embeddings": top_embeddings,
        "top_candidate_ids": df_top["candidate_id"].tolist(),
        "jd_embedding": jd_embedding,
        "honeypot_ids": honeypot_ids,
    }

    with open(os.path.join(output_dir, "artifacts.pkl"), "wb") as f:
        pickle.dump(artifacts, f)

    df_sorted.to_csv(os.path.join(output_dir, "all_scores.csv"), index=False)

    print(f"\nTop 10 candidates:")
    for _, row in df_sorted.head(10).iterrows():
        print(f"  {row['candidate_id']}: score={row['hybrid_score']:.4f} "
              f"title={row['title'][:40]} yoe={row['yoe']}")

    print(f"\nArtifacts saved to {output_dir}/")
    return artifacts


if __name__ == "__main__":
    process_candidates("candidates.jsonl", "artifacts")
