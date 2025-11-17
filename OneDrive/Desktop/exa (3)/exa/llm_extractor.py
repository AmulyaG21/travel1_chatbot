# # # app/core/llm_extractor.py

# # from dotenv import load_dotenv
# # import os
# # import re
# # import json
# # import logging
# # import requests
# # from typing import List, Dict, Any
# # from extraction_prompt import get_extraction_schema, build_system_prompt, build_user_prompt

# # load_dotenv()

# # logger = logging.getLogger("core")

# # EXA_API_KEY = os.getenv("EXA_API_KEY")
# # LOCAL_LLM_URL = os.getenv("LOCAL_LLM_URL")
# # LOCAL_LLM_MODEL = os.getenv("LOCAL_LLM_MODEL")
# # LOCAL_LLM_TIMEOUT = int(os.getenv("LOCAL_LLM_TIMEOUT", "120"))

# # # app/core/llm_extractor.py

# # def search_exa(query: str, num_results: int) -> List[Dict]:
# #     """
# #     Search Exa for LinkedIn profiles using correct payload format.
# #     """
# #     url = "https://api.exa.ai/search"
# #     headers = {
# #         "x-api-key": EXA_API_KEY,
# #         "Content-Type": "application/json"
# #     }
# #     payload = {
# #         "query": query,
# #         "numResults": num_results,           # Correct key
# #         "contents": {                        # Required for LinkedIn
# #             "include": {
# #                 "type": "neural",
# #                 "category": "linkedin profile"
# #             }
# #         }
# #     }

# #     logger.info(f"Exa search → query: '{query}' | numResults: {num_results}")

# #     try:
# #         resp = requests.post(url, json=payload, headers=headers, timeout=30)
# #         resp.raise_for_status()
# #         data = resp.json()
# #         results = data.get("results", [])
# #         logger.info(f"Exa returned {len(results)} results")
# #         return results
# #     except requests.exceptions.HTTPError as e:
# #         logger.error(f"Exa API HTTP Error: {e.response.status_code} {e.response.text}")
# #         raise HTTPException(status_code=502, detail="Exa search failed")
# #     except Exception as e:
# #         logger.error(f"Exa search unexpected error: {e}")
# #         raise HTTPException(status_code=502, detail="Exa search service error")

# # def fetch_contents(urls: List[str]) -> List[Dict]:
# #     url = "https://api.exa.ai/contents"
# #     payload = {"urls": urls, "text": True}
# #     resp = requests.post(url, json=payload, headers={"x-api-key": EXA_API_KEY}, timeout=45)
# #     resp.raise_for_status()
# #     return resp.json().get("results", [])

# # def extract_with_local_llm(profile_text: str, target_exp: int) -> Dict:
# #     logger.info("Extracting with local gpt-oss-20b")
# #     schema = get_extraction_schema(target_exp)
# #     system = build_system_prompt()
# #     user = build_user_prompt(profile_text, schema)

# #     payload = {
# #         "model": LOCAL_LLM_MODEL,
# #         "messages": [
# #             {"role": "system", "content": [{"type": "text", "text": system}]},
# #             {"role": "user", "content": [{"type": "text", "text": user}]}
# #         ],
# #         "temperature": 0.0,
# #         "max_tokens": 5000
# #     }

# #     try:
# #         resp = requests.post(LOCAL_LLM_URL, json=payload, timeout=LOCAL_LLM_TIMEOUT)
# #         resp.raise_for_status()
# #         raw = resp.json()["choices"][0]["message"]["content"].strip()
# #         raw = re.sub(r"^```json\s*|```$", "", raw, flags=re.MULTILINE).strip()
# #         parsed = json.loads(raw)

# #         if _verify_extraction(parsed, profile_text):
# #             logger.info("Extraction verified")
# #             return parsed
# #         else:
# #             logger.warning("Extraction failed verification")
# #             return {}
# #     except Exception as e:
# #         logger.error(f"LLM extraction failed: {e}")
# #         return {}

# # def _verify_extraction(data: Dict, text: str) -> bool:
# #     """Anti-hallucination: check key fields exist in raw text."""
# #     text_lower = text.lower()

# #     # Full name
# #     if data["full_name"] and data["full_name"].lower() not in text_lower:
# #         return False

# #     # Email
# #     if data["email"] and data["email"] not in text:
# #         return False

# #     # Current company
# #     if data["current_company"] and data["current_company"].lower() not in text_lower:
# #         return False

# #     # Phone
# #     if data["phone_number"]:
# #         digits = re.sub(r"\D", "", data["phone_number"])
# #         if digits not in text:
# #             return False

# #     return True

# # app/core/llm_extractor.py

# from dotenv import load_dotenv
# import os
# import re
# import json
# import logging
# import requests
# from typing import List, Dict
# from extraction_prompt import get_extraction_schema, build_system_prompt, build_user_prompt

# load_dotenv()

# logger = logging.getLogger("core")

# EXA_API_KEY = os.getenv("EXA_API_KEY")
# LOCAL_LLM_URL = "https://gateway.dev.bud.studio/v1/chat/completions"  # NEW ENDPOINT
# LOCAL_LLM_MODEL = "gpt-oss-20b"
# LOCAL_LLM_TIMEOUT = int(os.getenv("LOCAL_LLM_TIMEOUT", "120"))

# # Bearer token (set in .env as LLM_BEARER_TOKEN)
# LLM_BEARER_TOKEN = os.getenv("LLM_BEARER_TOKEN")  # e.g. bud_admin_cp_bZeTKV9RfIIi0Ja2l5HXXp76IgYtrNnfOXPsy17k

# if not LLM_BEARER_TOKEN:
#     raise RuntimeError("LLM_BEARER_TOKEN is required in .env")

# def search_exa(query: str, num_results: int) -> List[Dict]:
#     """
#     Search Exa for LinkedIn profiles using correct payload format.
#     """
#     url = "https://api.exa.ai/search"
#     headers = {
#         "x-api-key": EXA_API_KEY,
#         "Content-Type": "application/json"
#     }
#     payload = {
#         "query": query,
#         "numResults": num_results,
#         "contents": {
#             "include": {
#                 "type": "neural",
#                 "category": "linkedin profile"
#             }
#         }
#     }

#     logger.info(f"Exa search → query: '{query}' | numResults: {num_results}")

#     try:
#         resp = requests.post(url, json=payload, headers=headers, timeout=30)
#         resp.raise_for_status()
#         data = resp.json()
#         results = data.get("results", [])
#         logger.info(f"Exa returned {len(results)} results")
#         return results
#     except requests.exceptions.HTTPError as e:
#         logger.error(f"Exa API HTTP Error: {e.response.status_code} {e.response.text}")
#         raise HTTPException(status_code=502, detail="Exa search failed")
#     except Exception as e:
#         logger.error(f"Exa search unexpected error: {e}")
#         raise HTTPException(status_code=502, detail="Exa search service error")

# def fetch_contents(urls: List[str]) -> List[Dict]:
#     url = "https://api.exa.ai/contents"
#     payload = {"urls": urls, "text": True}
#     resp = requests.post(url, json=payload, headers={"x-api-key": EXA_API_KEY}, timeout=45)
#     resp.raise_for_status()
#     return resp.json().get("results", [])

# def extract_with_local_llm(profile_text: str, target_exp: int) -> Dict:
#     logger.info("Extracting with gpt-oss-20b via Bud Studio")
#     schema = get_extraction_schema(target_exp)
#     system = build_system_prompt()
#     user = build_user_prompt(profile_text, schema)

#     payload = {
#         "model": LOCAL_LLM_MODEL,
#         "messages": [
#             {"role": "system", "content": [{"type": "text", "text": system}]},
#             {"role": "user", "content": [{"type": "text", "text": user}]}
#         ],
#         "temperature": 0.0,
#         "max_tokens": 5000
#     }

#     headers = {
#         "Authorization": f"Bearer {LLM_BEARER_TOKEN}",
#         "Content-Type": "application/json"
#     }

#     try:
#         resp = requests.post(
#             LOCAL_LLM_URL,
#             json=payload,
#             headers=headers,
#             timeout=LOCAL_LLM_TIMEOUT
#         )
#         resp.raise_for_status()
#         raw = resp.json()["choices"][0]["message"]["content"].strip()
#         raw = re.sub(r"^```json\s*|```$", "", raw, flags=re.MULTILINE).strip()
#         parsed = json.loads(raw)

#         if _verify_extraction(parsed, profile_text):
#             logger.info("Extraction verified")
#             return parsed
#         else:
#             logger.warning("Extraction failed verification")
#             return {}
#     except Exception as e:
#         logger.error(f"LLM extraction failed: {e}")
#         return {}

# def _verify_extraction(data: Dict, text: str) -> bool:
#     """Anti-hallucination: check key fields exist in raw text."""
#     text_lower = text.lower()

#     # Full name
#     if data["full_name"] and data["full_name"].lower() not in text_lower:
#         return False

#     # Email
#     if data["email"] and data["email"] not in text:
#         return False

#     # Current company
#     if data["current_company"] and data["current_company"].lower() not in text_lower:
#         return False

#     # Phone
#     if data["phone_number"]:
#         digits = re.sub(r"\D", "", data["phone_number"])
#         if digits not in text:
#             return False

#     return True

# app/core/llm_extractor.py
from dotenv import load_dotenv
import os
import re
import json
import logging
import requests
from typing import List, Dict
from extraction_prompt import get_extraction_schema, build_system_prompt, build_user_prompt

load_dotenv()

logger = logging.getLogger("core")

EXA_API_KEY = os.getenv("EXA_API_KEY")
LOCAL_LLM_URL = "https://gateway.dev.bud.studio/v1/chat/completions"
LOCAL_LLM_MODEL = "gpt-oss-20b"
LOCAL_LLM_TIMEOUT = int(os.getenv("LOCAL_LLM_TIMEOUT", "120"))

LLM_BEARER_TOKEN = os.getenv("LLM_BEARER_TOKEN")
if not LLM_BEARER_TOKEN:
    raise RuntimeError("LLM_BEARER_TOKEN is required in .env")


def search_exa(query: str, num_results: int) -> List[Dict]:
    url = "https://api.exa.ai/search"
    headers = {
        "x-api-key": EXA_API_KEY,
        "Content-Type": "application/json"
    }
    payload = {
        "query": query,
        "numResults": num_results,
        "contents": {
            "include": {
                "type": "neural",
                "category": "linkedin profile"
            }
        }
    }

    logger.info(f"Exa search → query: '{query}' | numResults: {num_results}")
    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        results = data.get("results", [])
        logger.info(f"Exa returned {len(results)} results")
        return results
    except requests.exceptions.HTTPError as e:
        logger.error(f"Exa API HTTP Error: {e.response.status_code} {e.response.text}")
        raise
    except Exception as e:
        logger.error(f"Exa search unexpected error: {e}")
        raise


def fetch_contents(urls: List[str]) -> List[Dict]:
    url = "https://api.exa.ai/contents"
    payload = {"urls": urls, "text": True}
    resp = requests.post(url, json=payload, headers={"x-api-key": EXA_API_KEY}, timeout=45)
    resp.raise_for_status()
    return resp.json().get("results", [])


def extract_with_local_llm(profile_text: str, target_exp: int) -> Dict:
    logger.info("Extracting with gpt-oss-20b via Bud Studio")
    schema = get_extraction_schema(target_exp)
    system = build_system_prompt()
    user = build_user_prompt(profile_text, schema)

    payload = {
        "model": LOCAL_LLM_MODEL,
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": system}]},
            {"role": "user", "content": [{"type": "text", "text": user}]}
        ],
        "temperature": 0.0,
        "max_tokens": 5000
    }

    headers = {
        "Authorization": f"Bearer {LLM_BEARER_TOKEN}",
        "Content-Type": "application/json"
    }

    try:
        resp = requests.post(
            LOCAL_LLM_URL,
            json=payload,
            headers=headers,
            timeout=LOCAL_LLM_TIMEOUT
        )
        resp.raise_for_status()
        raw = resp.json()["choices"][0]["message"]["content"].strip()
        raw = re.sub(r"^```json\s*|```$", "", raw, flags=re.MULTILINE).strip()
        parsed = json.loads(raw)

        if _verify_extraction(parsed, profile_text):
            logger.info("Extraction verified")
            return parsed
        else:
            logger.warning("Extraction failed verification")
            return {}
    except Exception as e:
        logger.error(f"LLM extraction failed: {e}")
        return {}


def _verify_extraction(data: Dict, text: str) -> bool:
    text_lower = text.lower()
    if data["full_name"] and data["full_name"].lower() not in text_lower:
        return False
    if data["email"] and data["email"] not in text:
        return False
    if data["current_company"] and data["current_company"].lower() not in text_lower:
        return False
    if data["phone_number"]:
        digits = re.sub(r"\D", "", data["phone_number"])
        if digits and digits not in text:
            return False
    return True