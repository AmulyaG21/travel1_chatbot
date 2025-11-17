# # app/main.py
# from fastapi import FastAPI
# from candidate_extractor import router
# from dotenv import load_dotenv
# import os

# load_dotenv()

# app = FastAPI(title="LinkedIn Extractor", version="1.0")

# app.include_router(router)

# @app.get("/")
# async def root():
#     return {"message": "POST to /extract_candidates"}


# app/main.py
from fastapi import FastAPI
from candidate_extractor import router
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="LinkedIn Candidate Extractor", version="1.0")

app.include_router(router)

@app.get("/")
async def root():
    return {"message": "POST to /extract_candidates with a natural-language query"}