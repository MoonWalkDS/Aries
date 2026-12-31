"""Local llama.cpp settings for the parser from AI.zip."""
import os
from pathlib import Path

RUNTIME_DIR = Path(__file__).resolve().parents[2] / ".cache" / "ai-parser"
PARSER_MODEL = Path(os.environ.get("ARIES_SLM_MODEL", RUNTIME_DIR / "Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf"))
LLAMA_SERVER_EXE = Path(os.environ.get("ARIES_SLM_SERVER", RUNTIME_DIR / "llama.cpp" / "llama-server.exe"))
LLAMA_HOST = "127.0.0.1"
LLAMA_PORT = int(os.environ.get("ARIES_SLM_PORT", "8081"))
LLAMA_CTX = 2048
LLAMA_N_GPU_LAYERS = int(os.environ.get("ARIES_SLM_GPU_LAYERS", "0"))
LLAMA_THREADS = 6
LLAMA_BATCH = 512
LLAMA_TIMEOUT = 120
