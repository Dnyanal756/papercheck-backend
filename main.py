import os
import json
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from google import genai
from google.genai import types

app = FastAPI(title="PaperCheck AI API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

class EvaluateRequest(BaseModel):
    image_urls: list[str]
    question_text: str
    model_answer: str
    rubric: str
    max_marks: float

@app.get("/")
def health_check():
    return {"status": "PaperCheck AI backend is running"}

@app.post("/evaluate")
async def evaluate_answer(req: EvaluateRequest):
    try:
        image_parts = []
        async with httpx.AsyncClient(timeout=30.0) as http:
            for url in req.image_urls:
                r = await http.get(url)
                r.raise_for_status()
                content_type = r.headers.get("content-type", "image/jpeg")
                image_parts.append(
                    types.Part.from_bytes(data=r.content, mime_type=content_type)
                )

        prompt = f"""
        You are an expert university examiner.
        1. Transcribe the student's handwritten answer from the attached image(s).
        2. Evaluate it based on conceptual understanding and meaning (NOT exact wording) against the rubric.
        3. Award partial marks fairly. Do not assume missing parts mean zero if implied.

        Question: {req.question_text}
        Max Marks: {req.max_marks}
        Model Answer: {req.model_answer}
        Rubric: {req.rubric}

        Return strictly valid JSON with these keys:
        {{
          "extracted_text": "transcribed handwriting",
          "ai_marks": number between 0 and {req.max_marks},
          "feedback": "clear explanation of marks awarded and missing concepts",
          "needs_review": boolean (true if handwriting is unclear or grading is borderline)
        }}
        """

        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[prompt, *image_parts],
            config=types.GenerateContentConfig(
                response_mime_type="application/json"
            ),
        )
        return json.loads(response.text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
