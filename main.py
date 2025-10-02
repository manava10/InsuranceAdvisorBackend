import os
import uuid
import logging
from typing import List, Optional, Dict, Any
from datetime import datetime
import json

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, ValidationError
import pypdf
from sentence_transformers import SentenceTransformer
from supabase import create_client, Client
from dotenv import load_dotenv
from groq import Groq

# --------------------------------------------------
# Environment & Logging
# --------------------------------------------------
load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

if not all([GROQ_API_KEY, SUPABASE_URL, SUPABASE_KEY]):
    raise ValueError("Missing required environment variables (GROQ_API_KEY, SUPABASE_URL, SUPABASE_KEY)")

# --------------------------------------------------
# App
# --------------------------------------------------
app = FastAPI(
    title="Insurance Policy Document Processor",
    description="API for processing and analyzing insurance policy documents",
    version="1.2.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # tighten for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --------------------------------------------------
# External Clients
# --------------------------------------------------
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)
embedder = SentenceTransformer("all-MiniLM-L6-v2")
groq_client = Groq(api_key=GROQ_API_KEY)

# --------------------------------------------------
# Models
# --------------------------------------------------
class PolicySummary(BaseModel):
    coverage_overview: str
    exclusions: List[str]
    deductibles: Dict[str, str]
    claim_limits: Dict[str, str]
    waiting_periods: Dict[str, str]
    key_terms: List[str]
    premium_details: Optional[str]

class PolicyQuery(BaseModel):
    query: str
    policy_id: str

SUMMARY_PROMPT = """
You are an expert insurance policy analyzer.
Extract a structured summary of the policy text.

Return STRICT JSON ONLY with keys:
coverage_overview (string),
exclusions (array of strings),
deductibles (object key->string),
claim_limits (object key->string),
waiting_periods (object key->string),
key_terms (array of strings),
premium_details (string or null).

Rules:
- If missing: use "Not specified in document"
- No extra commentary
- Output ONLY JSON.
"""

QUERY_PROMPT = """
You are an insurance policy expert. Answer ONLY from the provided policy context.
If the answer is not present, reply exactly: "The document does not provide that information."
Be concise and clear.
"""

# --------------------------------------------------
# Helpers
# --------------------------------------------------
def extract_text_from_pdf(file_content: bytes) -> List[tuple]:
    import io
    try:
        pdf_file = io.BytesIO(file_content)
        reader = pypdf.PdfReader(pdf_file)
        pages = []
        for i, page in enumerate(reader.pages):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append((i + 1, text))
        return pages
    except Exception as e:
        logger.error(f"PDF extraction failed: {e}")
        raise HTTPException(status_code=400, detail="Failed to extract text from PDF")

def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    if len(text) <= chunk_size:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        if end >= len(text):
            chunks.append(text[start:])
            break
        break_point = text.rfind('.', start, end)
        if break_point == -1:
            break_point = text.rfind(' ', start, end)
        if break_point == -1:
            break_point = end
        else:
            break_point += 1
        chunks.append(text[start:break_point])
        start = break_point - overlap
    return chunks

async def store_chunks_in_db(policy_id: str, chunks_data: List[Dict]):
    try:
        for ch in chunks_data:
            embedding = embedder.encode(ch["content"]).tolist()
            supabase.table("policy_chunks").insert({
                "id": str(uuid.uuid4()),
                "policy_id": policy_id,
                "content": ch["content"],
                "page_number": ch["page_number"],
                "chunk_index": ch["chunk_index"],
                "embedding": embedding
            }).execute()
    except Exception as e:
        logger.error(f"Error storing chunks: {e}")
        raise HTTPException(status_code=500, detail="Failed to store document chunks")

async def get_relevant_chunks(policy_id: str, query: Optional[str] = None, limit: int = 10) -> List[Dict]:
    # Placeholder retrieval (no semantic similarity yet)
    try:
        resp = supabase.table("policy_chunks").select("*").eq("policy_id", policy_id).limit(limit if query else 1000).execute()
        return resp.data
    except Exception as e:
        logger.error(f"Error retrieving chunks: {e}")
        return []

def _clean_json(raw: str) -> str:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.lower().startswith("json"):
            raw = raw.split("\n", 1)[1]
    return raw.strip()

async def generate_policy_summary(text: str) -> PolicySummary:
    prompt = f"{SUMMARY_PROMPT}\n\nPOLICY TEXT START\n{text}\nPOLICY TEXT END\n\nReturn ONLY JSON now."
    try:
        completion = groq_client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": "You output ONLY valid JSON following instructions."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.2,
            max_tokens=1100
        )
        raw = completion.choices[0].message.content
        cleaned = _clean_json(raw)
        data = json.loads(cleaned)
        return PolicySummary(**data)
    except (json.JSONDecodeError, ValidationError) as e:
        logger.error(f"Summary parse error: {e}")
    except Exception as e:
        logger.error(f"Groq summary error: {e}")

    return PolicySummary(
        coverage_overview="Not specified in document",
        exclusions=["Not specified in document"],
        deductibles={"general": "Not specified in document"},
        claim_limits={"general": "Not specified in document"},
        waiting_periods={"general": "Not specified in document"},
        key_terms=["Not specified in document"],
        premium_details="Not specified in document"
    )

async def answer_policy_query(context: str, question: str) -> str:
    prompt = (
        f"{QUERY_PROMPT}\n\nPOLICY CONTEXT START\n{context}\nPOLICY CONTEXT END\n\nUSER QUESTION: {question}\nAnswer:"
    )
    try:
        completion = groq_client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": "Answer strictly from context."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.2,
            max_tokens=600
        )
        return completion.choices[0].message.content.strip()
    except Exception as e:
        logger.error(f"Groq query error: {e}")
        return "Failed to generate answer."

# --------------------------------------------------
# Startup
# --------------------------------------------------
@app.on_event("startup")
async def startup_event():
    logger.info("API startup complete")

# --------------------------------------------------
# Routes
# --------------------------------------------------
@app.post("/upload", response_model=Dict[str, str])
async def upload_policy_document(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    policy_id = str(uuid.uuid4())
    try:
        content = await file.read()
        pages = extract_text_from_pdf(content)

        all_chunks = []
        idx = 0
        for page_num, page_text in pages:
            for ch in chunk_text(page_text):
                all_chunks.append({
                    "content": ch,
                    "page_number": page_num,
                    "chunk_index": idx
                })
                idx += 1

        supabase.table("policy_documents").insert({
            "id": policy_id,
            "filename": file.filename,
            "upload_date": datetime.now().isoformat(),
            "total_chunks": len(all_chunks),
            "status": "processing"
        }).execute()

        await store_chunks_in_db(policy_id, all_chunks)

        supabase.table("policy_documents").update({"status": "completed"}).eq("id", policy_id).execute()

        return {
            "policy_id": policy_id,
            "message": f"Document uploaded and processed successfully. Generated {len(all_chunks)} chunks.",
            "filename": file.filename
        }
    except Exception as e:
        logger.error(f"Upload error: {e}")
        try:
            supabase.table("policy_documents").update({"status": "failed"}).eq("id", policy_id).execute()
        except:
            pass
        raise HTTPException(status_code=500, detail=f"Failed to process document: {e}")

@app.get("/policy/{policy_id}", response_model=Dict[str, Any])
async def get_policy_summary(policy_id: str):
    try:
        resp = supabase.table("policy_documents").select("*").eq("id", policy_id).execute()
        if not resp.data:
            raise HTTPException(status_code=404, detail="Policy not found")
        doc = resp.data[0]

        if doc["status"] != "completed":
            return {"policy_id": policy_id, "status": doc["status"], "message": "Document is still being processed"}

        chunks = await get_relevant_chunks(policy_id)
        if not chunks:
            raise HTTPException(status_code=404, detail="No chunks found")

        max_chars = 12000
        combined = ""
        used = 0
        for c in chunks[:20]:
            if len(combined) + len(c["content"]) > max_chars:
                break
            combined += c["content"] + "\n\n"
            used += 1

        summary = await generate_policy_summary(combined[:max_chars])

        return {
            "policy_id": policy_id,
            "filename": doc["filename"],
            "upload_date": doc["upload_date"],
            "total_chunks": doc["total_chunks"],
            "status": doc["status"],
            "summary": summary.dict(),
            "chunks_analyzed": used
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Summary retrieval error: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve summary")

@app.post("/policy/{policy_id}/query", response_model=Dict[str, Any])
async def query_policy(policy_id: str, query_data: PolicyQuery):
    if query_data.policy_id != policy_id:
        raise HTTPException(status_code=400, detail="policy_id mismatch")

    try:
        chunks = await get_relevant_chunks(policy_id, query=query_data.query, limit=6)
        if not chunks:
            raise HTTPException(status_code=404, detail="No relevant content found")

        context = "\n\n".join(ch["content"] for ch in chunks)
        answer = await answer_policy_query(context, query_data.query)

        return {
            "policy_id": policy_id,
            "query": query_data.query,
            "answer": answer,
            "sources": [f"Page {c['page_number']}, Chunk {c['chunk_index']}" for c in chunks]
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Query processing error: {e}")
        raise HTTPException(status_code=500, detail="Failed to process query")

@app.get("/policies", response_model=List[Dict[str, Any]])
async def list_policies():
    try:
        resp = supabase.table("policy_documents").select("*").order("upload_date", desc=True).execute()
        return resp.data
    except Exception as e:
        logger.error(f"List policies error: {e}")
        raise HTTPException(status_code=500, detail="Failed to list policies")

@app.get("/health")
async def health():
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)