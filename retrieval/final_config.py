from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

from common import REPO_ROOT

_ENV_FILE = REPO_ROOT / ".env"
if _ENV_FILE.exists():
    load_dotenv(_ENV_FILE)


def _get_path(name: str, default: str) -> Path:
    value = os.getenv(name, default).strip()
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def _get_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _get_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _get_bool(name: str, default: bool) -> bool:
    value = os.getenv(name, "1" if default else "0").strip().lower()
    return value in {"1", "true", "yes", "on"}


DATASET_DIR = _get_path("FINAL_DATASET_DIR", "data/dataset/images")
METADATA_PATH = _get_path("FINAL_METADATA_PATH", "metadata/metadata.json")
CACHE_DIR = _get_path("FINAL_CACHE_DIR", "data/cache/final_retrieval")
PARSE_CACHE = CACHE_DIR / "parsed_queries_crowdfix100.jsonl"
DET_CACHE = CACHE_DIR / "det_boxes_crowdfix100_yolo26x.json"
CROP_CACHE = CACHE_DIR / "person_crop_combined_yolo26x.npz"
SIGLIP_PATH = _get_path("FINAL_SIGLIP_PATH", "models/siglip2-so400m-patch16-256")
YOLO_PATH = _get_path("FINAL_YOLO_PATH", "models/yolo26x.pt")
PARSER_MODEL = _get_path("FINAL_PARSER_MODEL", "models/Qwen-4B/Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf")
LLAMA_SERVER_EXE = _get_path("FINAL_LLAMA_SERVER_EXE", "llama.cpp/llama-server.exe")
LLAMA_HOST = os.getenv("FINAL_LLAMA_HOST", "127.0.0.1").strip() or "127.0.0.1"
LLAMA_PORT = _get_int("FINAL_LLAMA_PORT", 8081)
LLAMA_CTX = _get_int("FINAL_LLAMA_CTX", 2048)
LLAMA_N_GPU_LAYERS = _get_int("FINAL_LLAMA_N_GPU_LAYERS", 99)
LLAMA_THREADS = _get_int("FINAL_LLAMA_THREADS", 6)
LLAMA_BATCH = _get_int("FINAL_LLAMA_BATCH", 512)
LLAMA_TIMEOUT = _get_int("FINAL_LLAMA_TIMEOUT", 120)
EMBED_DEVICE = os.getenv("FINAL_EMBED_DEVICE", "cuda").strip() or "cuda"
COUNT_TOLERANCE = _get_int("FINAL_COUNT_TOLERANCE", 1)
CROWD_ALPHA = _get_float("FINAL_CROWD_ALPHA", 1.0)
BM25_WEIGHT = _get_float("FINAL_BM25_WEIGHT", 0.10)
COUNT_BONUS = _get_float("FINAL_COUNT_BONUS", 0.01)
NEIGHBOR_SPAN = _get_int("FINAL_NEIGHBOR_SPAN", 0)
BM25_FIELDS = os.getenv("FINAL_BM25_FIELDS", "all").strip() or "all"
BM25_QUERY_SOURCE = os.getenv("FINAL_BM25_QUERY_SOURCE", "both").strip() or "both"
USE_META_BOXES = _get_bool("FINAL_USE_META_BOXES", True)
META_IOU = _get_float("FINAL_META_IOU", 0.5)
TOP_K_RESULTS = _get_int("FINAL_TOP_K_RESULTS", 20)
IMAGE_EXT = ".jpg"


def normalize_image_id(value: object) -> str:
    text = str(value).strip()
    prefix = "day1_Kitchen_"
    if text.lower().startswith(prefix.lower()):
        text = text[len(prefix):]
    return Path(text).stem


def filename_of(image_id: object) -> str:
    return normalize_image_id(image_id) + IMAGE_EXT
