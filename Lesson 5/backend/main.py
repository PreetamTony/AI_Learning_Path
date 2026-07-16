from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import os
import uvicorn
from backend.agent import process_query

app = FastAPI(title="Multi-Agent Support System")

# Request schema
class ChatRequest(BaseModel):
    query: str

class ChatResponse(BaseModel):
    response: str

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    try:
        if not request.query:
            raise HTTPException(status_code=400, detail="Query cannot be empty")
        
        # Process the query using LangGraph agent
        answer = process_query(request.query)
        return ChatResponse(response=answer)
    except Exception as e:
        print("Error processing query:", e)
        raise HTTPException(status_code=500, detail="An error occurred while processing the query")

# Mount the static files for the frontend UI
static_dir = os.path.join(os.path.dirname(__file__), "static")
if os.path.exists(static_dir):
    app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")

if __name__ == "__main__":
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
