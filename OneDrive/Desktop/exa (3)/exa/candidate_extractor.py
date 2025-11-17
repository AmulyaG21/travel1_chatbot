# from fastapi import APIRouter, HTTPException, Body
# from pydantic import BaseModel, Field
# from typing import List, Dict
# import logging

# # Import required functions from llm_extractor
# from llm_extractor import search_exa, fetch_contents, extract_with_local_llm

# logger = logging.getLogger("endpoint")
# router = APIRouter(prefix="/extract_candidates", tags=["Candidates"])

# # Request model for the API
# class NaturalRequest(BaseModel):
#     job_title: str = Field(..., min_length=1)
#     experience: int = Field(..., ge=0)
#     limit: int = Field(5, ge=1, le=20)
    
#     @property
#     def effective_limit(self) -> int:
#         return self.limit

# # Response model for the API
# class Candidate(BaseModel):
#     full_name: str = ""
#     email: str = ""
#     phone_number: str = ""
#     phone_country_code: str = ""
#     current_location: Dict = {"city": "", "state": "", "country": ""}
#     current_designation: str = ""
#     current_company: str = ""
#     overall_experience_years: int = 0
#     degrees: List[str] = []
#     education: Dict = {}
#     work_experience: List[Dict] = []
#     Key_Skills: Dict = {}
#     external_links: Dict = {}
#     projects: List[Dict] = []
#     resume_scores: Dict = {}

#     def dict(self, *args, **kwargs):
#         d = super().dict(*args, **kwargs)
#         d["Key Skills"] = d.pop("Key_Skills")
#         return d

#     @property
#     def job_title(self) -> str:
#         return getattr(self, "_job_title", "")

#     @property
#     def experience(self) -> int:
#         return getattr(self, "_experience", 0)

#     @property
#     def effective_limit(self) -> int:
#         return getattr(self, "_limit", self.limit)

# @router.post("", response_model=dict)
# async def extract_candidates(req: NaturalRequest):
#     """
#     Accepts a natural-language sentence and extracts LinkedIn candidates.
#     """
#     job_title   = req.job_title
#     experience  = req.experience
#     limit       = req.effective_limit

#     logger.info(
#         f"Natural request → job:'{job_title}' exp:{experience}y limit:{limit}"
#     )

#     # ------------------------------------------------------------------
#     # The rest of the logic is **exactly the same** as before
#     # ------------------------------------------------------------------
#     query = (
#         f"{job_title} {experience} years experience and skills also site:linkedin.com/in"
#     )
#     results = search_exa(query, limit * 2)
#     urls = [
#         r["url"] for r in results
#         if "linkedin.com/in/" in r.get("url", "")
#     ][: limit * 2]

#     if not urls:
#         raise HTTPException(404, "No profiles found")

#     contents = fetch_contents(urls)
#     candidates = []

#     for item in contents:
#         text = item.get("text", "")
#         if not text:
#             continue

#         data = extract_with_local_llm(text, experience)
#         if not data:
#             continue

#         data["overall_experience_years"] = experience
#         if "Key Skills" not in data:
#             data["Key Skills"] = data.pop("Key_Skills", {})

#         try:
#             cand = Candidate(**data)
#             candidates.append(cand)
#             if len(candidates) >= limit:
#                 break
#         except Exception as e:
#             logger.error(f"Validation failed: {e}")
#             continue

#     if not candidates:
#         raise HTTPException(404, "No valid candidates extracted")

#     return {"candidates": [c.dict() for c in candidates]}


# app/candidate_extractor.py
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from datetime import datetime
from typing import List, Dict
import logging
import os
import re

# Import required functions from llm_extractor
from llm_extractor import search_exa, fetch_contents, extract_with_local_llm

logger = logging.getLogger("endpoint")
router = APIRouter(prefix="/extract_candidates", tags=["Candidates"])

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)  # Create folder if not exists

# === NATURAL LANGUAGE REQUEST MODEL ===
class NaturalQuery(BaseModel):
    query: str = Field(..., min_length=5, description="Natural-language job search, e.g. 'Python developer with 3 years of experience'")
    limit: int = Field(5, ge=1, le=20, description="Max number of candidates to return")


# === PARSE NATURAL QUERY ===
def parse_natural_query(sentence: str) -> tuple[str, int]:
    """
    Extract job title and experience from a natural sentence.
    Returns (job_title, experience_years). Experience defaults to 0 if not found.
    """
    sentence = sentence.strip()
    lower = sentence.lower()

    # Extract experience: "3 years", "5+ years", "at least 2 yrs", etc.
    exp_match = re.search(r"(\d+)\s*(?:\+?)\s*(?:years?|yrs?)\b", lower)
    experience = int(exp_match.group(1)) if exp_match else 0

    # Remove experience part and clean up
    title = re.sub(r"\b\d+\s*(?:\+?)\s*(?:years?|yrs?)\b.*?(experience)?\b", "", sentence, flags=re.I)
    title = re.sub(r"\s+with\s+", " ", title, flags=re.I)
    title = re.sub(r"\s+and\s+", " ", title, flags=re.I)
    title = re.sub(r"\s+", " ", title).strip()

    # Fallback: if title empty, use original minus numbers
    if not title:
        title = re.sub(r"\d+", "", sentence).strip()

    return title.strip().title(), experience


# === CANDIDATE RESPONSE MODEL ===
class Candidate(BaseModel):
    full_name: str = ""
    email: str = ""
    phone_number: str = ""
    phone_country_code: str = ""
    current_location: Dict = {"city": "", "state": "", "country": ""}
    current_designation: str = ""
    current_company: str = ""
    overall_experience_years: int = 0
    degrees: List[str] = []
    education: Dict = {}
    work_experience: List[Dict] = []
    Key_Skills: Dict = {}
    external_links: Dict = {}
    projects: List[Dict] = []
    resume_scores: Dict = {}

    def dict(self, *args, **kwargs):
        d = super().dict(*args, **kwargs)
        d["Key Skills"] = d.pop("Key_Skills")
        return d

    @property
    def job_title(self) -> str:
        return getattr(self, "_job_title", "")

    @property
    def experience(self) -> int:
        return getattr(self, "_experience", 0)

    @property
    def effective_limit(self) -> int:
        return getattr(self, "_limit", 5)



# === MAIN ENDPOINT ===
@router.post("", response_model=dict)
async def extract_candidates(req: NaturalQuery):
    """
    Accepts a natural-language sentence and extracts LinkedIn candidates.
    Example: "Senior Data Scientist with 5+ years of experience in NLP"
    """
    job_title, experience = parse_natural_query(req.query)
    limit = req.limit

    logger.info(
        f"Natural query → raw:'{req.query}' | parsed title:'{job_title}' "
        f"exp:{experience}y limit:{limit}"
    )

    # Build Exa search query
    search_query = (
        f"{job_title} {experience} years experience and skills also site:linkedin.com/in"
    )
    results = search_exa(search_query, limit * 2)
    urls = [
        r["url"] for r in results
        if "linkedin.com/in/" in r.get("url", "")
    ][: limit * 2]

    if not urls:
        raise HTTPException(404, "No LinkedIn profiles found")

    contents = fetch_contents(urls)
    candidates = []

    for item in contents:
        text = item.get("text", "")
        if not text:
            continue

        data = extract_with_local_llm(text, experience)
        if not data:
            continue

        data["overall_experience_years"] = experience
        # LLM returns "Key Skills", Pydantic expects "Key_Skills"
        if "Key Skills" in data:
            data["Key_Skills"] = data.pop("Key Skills")

        try:
            cand = Candidate(**data)
            candidates.append(cand)
            if len(candidates) >= limit:
                break
        except Exception as e:
            logger.error(f"Validation failed: {e}")
            continue

    if not candidates:
        raise HTTPException(404, "No valid candidates extracted")

    return {"candidates": [c.dict() for c in candidates]}