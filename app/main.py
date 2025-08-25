import os
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, HTMLResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv
import google.generativeai as genai

# ✅ Load .env file
load_dotenv()

# ✅ Get Gemini API key
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("❌ GEMINI_API_KEY is missing in .env file!")

# ✅ Configure Gemini API
genai.configure(api_key=api_key)

# ✅ Create FastAPI app
app = FastAPI()

# ✅ Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ✅ Mount static files (index.html)
app.mount("/web", StaticFiles(directory="web"), name="web")

# ✅ Default route → Serve index.html
@app.get("/", response_class=HTMLResponse)
async def home():
    return FileResponse("web/index.html")

# ✅ Chat API endpoint
@app.post("/chat")
async def chat(request: Request):
    data = await request.json()
    user_message = data.get("message", "")

    if not user_message.strip():
        return JSONResponse(content={"reply": "Please type something 😄"})

    try:
        # ✅ Use the correct Gemini model
        model = genai.GenerativeModel("models/gemini-1.5-flash")  # <-- IMPORTANT FIX ✅

        response = model.generate_content(user_message)
        reply = response.text

        return JSONResponse(content={"reply": reply})

    except Exception as e:
        return JSONResponse(content={"reply": f"❌ Error: {str(e)}"})
