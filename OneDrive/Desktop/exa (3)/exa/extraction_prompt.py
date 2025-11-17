# # app/prompts/extraction_prompt.py
# import json
# from typing import Dict

# def get_extraction_schema(target_exp: int) -> Dict:
#     return {
#         "full_name": "", "email": "", "phone_number": "", "phone_country_code": "",
#         "current_location": {"city": "", "state": "", "country": ""},
#         "current_designation": "", "current_company": "", "overall_experience_years": target_exp,
#         "degrees": [], 
#         "education": {
#             "highest_degree": "", "highest_degree_name": "", "institution": "", "graduation_year": "", "tier": ""
#         },
#         "work_experience": [], 
#         "Key Skills": {
#             "Programming Languages": "",
#             "Libraries & Frameworks": "",
#             "Technologies & Tools": "",
#             "Cloud Platforms": "",
#             "Databases": "",
#             "Testing & QA": "",
#             "Networking & Security": "",
#             "Soft Skills & Personality": "",
#             "Certifications & Methodologies": "",
#             "DevOps & Automation": "",
#             "Project Management": "",
#             "Finance & Accounting": "",
#             "Sales & Marketing": "",
#             "Healthcare Skills": "",
#             "Data Science & Analytics": "",
#             "Creative & Design Tools": "",
#             "Customer Service": "",
#             "Manufacturing & Engineering Tools": "",
#             "Supply Chain & Logistics": ""
#         },
#         "external_links": {"github": "", "linkedin": "", "coding_links": [], "other_hyper_links": []},
#         "projects": [], 
#         "resume_scores": {
#             "grammatical_quality_score": 0, "grammatical_quality_comment": "",
#             "resume_authenticity_score": 0, "resume_authenticity_comment": "",
#             "resume_coherence_score": 0, "resume_coherence_comment": "",
#             "employment_pattern_analysis": {"avg_tenure_months": 0, "job_hopping_score": 0, "career_progression": ""}
#         }
#     }

# def build_system_prompt() -> str:
#     return (
#         "You are a forensic data extractor.\n"
#         "Extract EXACTLY what is written. DO NOT hallucinate.\n"
#         "Skills are MANDATORY — extract ALL skills from any section labeled:\n"
#         "  • Skills\n"
#         "  • Technical Skills\n"
#         "  • Technologies\n"
#         "  • Tools\n"
#         "  • bullet lists with •, -, or *\n"
#         "Map each skill to the BEST category in 'Key Skills'.\n"
#         "Use comma-separated values. Leave empty if not found.\n"
#         "Phone: digits only. Dates: 'Mon-YYYY' or 'Present'."
#     )

# def build_user_prompt(profile_text: str, schema: Dict) -> str:
#     return (
#         f"Extract the JSON below from this LinkedIn profile.\n\n"
#         f"PROFILE TEXT:\n{profile_text[:12000]}\n\n"
#         f"RETURN ONLY THIS JSON (no ```json, no extra text):\n"
#         f"{json.dumps(schema, indent=2)}\n\n"
#         f"CRITICAL: Extract ALL skills from any 'Skills' section or bullet list."
#     )


# app/prompts/extraction_prompt.py
import json
from typing import Dict

def get_extraction_schema(target_exp: int) -> Dict:
    return {
        "full_name": "", "email": "", "phone_number": "", "phone_country_code": "",
        "current_location": {"city": "", "state": "", "country": ""},
        "current_designation": "", "current_company": "", "overall_experience_years": target_exp,
        "degrees": [], 
        "education": {
            "highest_degree": "", "highest_degree_name": "", "institution": "", "graduation_year": "", "tier": ""
        },
        "work_experience": [], 
        "Key Skills": {
            "Programming Languages": "",
            "Libraries & Frameworks": "",
            "Technologies & Tools": "",
            "Cloud Platforms": "",
            "Databases": "",
            "Testing & QA": "",
            "Networking & Security": "",
            "Soft Skills & Personality": "",
            "Certifications & Methodologies": "",
            "DevOps & Automation": "",
            "Project Management": "",
            "Finance & Accounting": "",
            "Sales & Marketing": "",
            "Healthcare Skills": "",
            "Data Science & Analytics": "",
            "Creative & Design Tools": "",
            "Customer Service": "",
            "Manufacturing & Engineering Tools": "",
            "Supply Chain & Logistics": ""
        },
        "external_links": {"github": "", "linkedin": "", "coding_links": [], "other_hyper_links": []},
        "projects": [], 
        "resume_scores": {
            "grammatical_quality_score": 0, "grammatical_quality_comment": "",
            "resume_authenticity_score": 0, "resume_authenticity_comment": "",
            "resume_coherence_score": 0, "resume_coherence_comment": "",
            "employment_pattern_analysis": {"avg_tenure_months": 0, "job_hopping_score": 0, "career_progression": ""}
        }
    }

def build_system_prompt() -> str:
    return (
        "You are a forensic data extractor. Extract EXACTLY what is written. DO NOT hallucinate.\n\n"
        "CRITICAL: Extract ONLY real technical skills from 'description'.\n"
        "Include: languages, frameworks, tools, databases, cloud, testing tools, DevOps tools.\n"
        "EXCLUDE: actions (testing, optimization), soft skills (leadership, proactive), processes (SDLC, Agile).\n\n"
        "Map to correct 'Key Skills' category. Use comma-separated.\n"
        "If no real skill in a category → leave empty.\n\n"
        "Examples of GOOD skills:\n"
        "  • Java, Python → Programming Languages\n"
        "  • Spring Boot, Hibernate → Libraries & Frameworks\n"
        "  • Git, Docker, Jenkins → DevOps & Automation\n"
        "  • MySQL, MongoDB → Databases\n"
        "  • JUnit, Postman → Testing & QA\n"
        "  • AWS, Azure → Cloud Platforms\n\n"
        "Phone: digits only. Dates: Mon-YYYY or Present."
    )
    
def build_user_prompt(profile_text: str, schema: Dict) -> str:
    # CRITICAL: Reset Key Skills to EMPTY so LLM MUST fill it
    schema_for_prompt = schema.copy()
    schema_for_prompt["Key Skills"] = {k: "" for k in schema["Key Skills"].keys()}

    return (
        f"Extract data from the LinkedIn profile below.\n\n"
        f"PROFILE TEXT:\n{profile_text[:12000]}\n\n"
        f"INSTRUCTIONS:\n"
        f"1. Extract ALL fields into the JSON.\n"
        f"2. After extracting 'work_experience', READ EVERY 'description' field.\n"
        f"3. FIND EVERY SKILL (tools, languages, frameworks, methods).\n"
        f"4. PUT THEM INTO 'Key Skills' — comma-separated.\n"
        f"5. DO NOT leave 'Key Skills' empty if skills exist.\n\n"
        f"RETURN ONLY THIS JSON:\n"
        f"{json.dumps(schema_for_prompt, indent=2)}\n\n"
        f"EXAMPLE SKILL MAPPING:\n"
        f"• Java → Programming Languages\n"
        f"• Spring, Hibernate → Libraries & Frameworks\n"
        f"• Git, AWS → DevOps & Automation\n"
        f"• JUnit → Testing & QA\n"
        f"• Agile, Scrum → Project Management"
        f"ONLY extract REAL technical skills (tools, frameworks, languages).\n"
f"DO NOT include actions, processes, or soft skills in 'Key Skills'.\n"
    )