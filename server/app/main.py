from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.config import Settings, get_settings
from app.logging_setup import configure_logging


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(settings.log_level)
    app.state.settings = settings
    yield


app = FastAPI(
    title="PaperCut",
    description="K12 试卷题目识别与切题框服务",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/v1/health")
async def health():
    return {"status": "ok", "model_loaded": False}
