from fastapi import FastAPI
from api.routes import router

app = FastAPI(
    title="Airport AI System",
    description="Face Recognition + RAG Decision System",
    version="1.0.0",
)

# Register routes
app.include_router(router)


@app.get("/")
def health_check():
    return {"status": "OK", "message": "Airport AI System running"}
