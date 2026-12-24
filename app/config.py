"""Settings. Everything can be changed with an environment variable."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PDF_DIR = ROOT / "data" / "pdfs"
INDEX_DIR = Path(os.getenv("INDEX_DIR", ROOT / "data" / "index"))
MODEL_CACHE = Path(os.getenv("MODEL_CACHE", ROOT / ".cache" / "models"))
os.environ.setdefault("HF_HOME", str(MODEL_CACHE / "hf"))  # keep downloads in this folder

API_PORT = int(os.getenv("API_PORT", "5110"))

# Search
EMBED_MODEL = "BAAI/bge-small-en-v1.5"  # small, runs on a CPU, 384 numbers per text
CHUNK_WORDS = 180
OVERLAP_WORDS = 40
TOP_K = 8         # passages given to the language model
CANDIDATES = 20   # passages each search hands to the hybrid merge
RRF_K = 60        # usual constant for reciprocal rank fusion

# Language model: "mock" (no key, not a real model) or "nvidia"
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "mock")
LLM_MODEL = os.getenv("LLM_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://integrate.api.nvidia.com/v1")
# US dollars per million tokens. 0 means "not set", so cost_usd stays 0.
PRICE_IN = float(os.getenv("LLM_PRICE_IN", "0"))
PRICE_OUT = float(os.getenv("LLM_PRICE_OUT", "0"))
