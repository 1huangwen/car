from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from ..config import get_settings

from .api import router


app = FastAPI(title="Vehicle Interaction Mock API", version="0.1.0")
cors_origins = [origin.strip() for origin in get_settings().cors_origins.split(",") if origin.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(router)
