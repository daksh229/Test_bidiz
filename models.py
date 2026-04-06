import os
import time

from logger_config import get_logger
from config import GGUF_REPO

logger = get_logger("models")

# ── Optional imports (fail gracefully) ────────────────────────────────────────
try:
    from llama_cpp import Llama
    LLAMA_CPP_IMPORT_ERROR = None
except Exception as e:
    Llama = None
    LLAMA_CPP_IMPORT_ERROR = e

try:
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    TRANSFORMERS_IMPORT_ERROR = None
except Exception as e:
    torch = None
    AutoTokenizer = None
    AutoModelForCausalLM = None
    TRANSFORMERS_IMPORT_ERROR = e

try:
    from transformers import BioGptTokenizer, BioGptForCausalLM
    BIOGPT_IMPORT_ERROR = None
except Exception as e:
    BioGptTokenizer = None
    BioGptForCausalLM = None
    BIOGPT_IMPORT_ERROR = e


# ─────────────────────────────────────────────────────────────────────────────
# GGUF FILE LISTING
# ─────────────────────────────────────────────────────────────────────────────
def list_gguf_files(repo_id=GGUF_REPO, hf_token=None):
    """Return sorted list of .gguf filenames from a HuggingFace repo."""
    logger.debug("Fetching GGUF file list from HF repo: %s", repo_id)
    try:
        from huggingface_hub import list_repo_files
        token_arg = hf_token.strip() if hf_token and hf_token.strip() else None
        files = sorted([
            f for f in list_repo_files(repo_id, token=token_arg)
            if f.endswith(".gguf") and "mmproj" not in f.lower()
        ])
        logger.info("Found %d GGUF files in %s", len(files), repo_id)
        return files
    except Exception as exc:
        logger.warning("Could not fetch GGUF file list: %s", exc)
        return []


# ─────────────────────────────────────────────────────────────────────────────
# GGUF MODEL LOADING
# ─────────────────────────────────────────────────────────────────────────────
def load_gguf_model(repo_id, filename, hf_token=None, n_gpu_layers=-1):
    """Download and load a GGUF model via llama-cpp-python."""
    if Llama is None:
        raise ImportError(f"llama-cpp-python not installed: {LLAMA_CPP_IMPORT_ERROR}")

    from huggingface_hub import hf_hub_download, login
    token_arg = hf_token.strip() if hf_token and hf_token.strip() else None
    if token_arg:
        login(token=token_arg)

    logger.info("Downloading GGUF: %s / %s", repo_id, filename)
    t0 = time.perf_counter()
    local_path = hf_hub_download(repo_id=repo_id, filename=filename, token=token_arg)
    size_gb = os.path.getsize(local_path) / (1024 ** 3)
    logger.info("GGUF file ready: %.2f GB at %s", size_gb, local_path)

    gpu_tag = f"GPU ({n_gpu_layers} layers)" if n_gpu_layers != 0 else "CPU only"
    logger.info("Loading GGUF into llama-cpp — %s", gpu_tag)

    llm = Llama(
        model_path=local_path,
        n_ctx=4096,
        n_gpu_layers=n_gpu_layers,
        verbose=False,
    )
    elapsed = time.perf_counter() - t0
    logger.info("GGUF model loaded in %.1fs | %.2f GB | %s | ctx 4096", elapsed, size_gb, gpu_tag)

    if torch is not None and torch.cuda.is_available() and n_gpu_layers != 0:
        vram_used  = torch.cuda.memory_allocated() / 1e9
        vram_total = torch.cuda.get_device_properties(0).total_memory / 1e9
        logger.info("VRAM after GGUF load: %.2f GB / %.1f GB total (%s)",
                    vram_used, vram_total, torch.cuda.get_device_name(0))

    load_mode = f"{filename}  |  {size_gb:.2f} GB  |  {gpu_tag}  |  ctx 4096"
    return llm, size_gb, load_mode


# ─────────────────────────────────────────────────────────────────────────────
# ORIGINAL MEDGEMMA TRANSFORMERS LOADING
# ─────────────────────────────────────────────────────────────────────────────
def load_medgemma_model(hf_token=None):
    """Load google/medgemma-4b-it via Transformers in bfloat16 on GPU."""
    if AutoTokenizer is None or AutoModelForCausalLM is None:
        raise ImportError(
            f"transformers/torch not available: {TRANSFORMERS_IMPORT_ERROR}"
        )

    from huggingface_hub import login
    token_arg = hf_token.strip() if hf_token and hf_token.strip() else None
    if token_arg:
        login(token=token_arg)

    model_id = "google/medgemma-4b-it"
    logger.info("Loading tokenizer: %s", model_id)
    tokenizer = AutoTokenizer.from_pretrained(
        model_id, token=token_arg, trust_remote_code=True
    )

    t0 = time.perf_counter()
    if torch.cuda.is_available():
        gpu_name  = torch.cuda.get_device_name(0)
        free_gb   = torch.cuda.mem_get_info(0)[0] / 1e9
        total_gb  = torch.cuda.mem_get_info(0)[1] / 1e9
        logger.info("GPU detected: %s | %.1f / %.1f GB free", gpu_name, free_gb, total_gb)
        logger.info("Loading %s in bfloat16 on GPU …", model_id)

        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            token=token_arg,
            trust_remote_code=True,
        )
        elapsed = time.perf_counter() - t0
        vram_used  = torch.cuda.memory_allocated() / 1e9
        vram_total = torch.cuda.get_device_properties(0).total_memory / 1e9
        device_tag = (
            f"GPU bfloat16 | {gpu_name} "
            f"| {vram_used:.1f}/{vram_total:.1f} GB used"
        )
        logger.info("Model loaded in %.1fs | VRAM: %.2f / %.1f GB | %s",
                    elapsed, vram_used, vram_total, gpu_name)
    else:
        logger.warning("No CUDA GPU detected — loading on CPU (will be slow)")
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            device_map="cpu",
            torch_dtype=torch.float32,
            token=token_arg,
            trust_remote_code=True,
        )
        elapsed = time.perf_counter() - t0
        device_tag = "CPU float32"
        logger.info("Model loaded in %.1fs on CPU", elapsed)

    model.eval()
    load_mode = f"google/medgemma-4b-it  |  Transformers 5.x  |  {device_tag}"
    return model, tokenizer, load_mode


# ─────────────────────────────────────────────────────────────────────────────
# BIOGPT MODEL LOADING
# ─────────────────────────────────────────────────────────────────────────────
def load_biogpt_model(model_id):
    """Load a Microsoft BioGPT model on CPU (float32)."""
    if BioGptTokenizer is None or BioGptForCausalLM is None:
        raise ImportError(
            f"transformers BioGPT classes not available: {BIOGPT_IMPORT_ERROR}"
        )

    logger.info("Loading BioGPT tokenizer: %s", model_id)
    tokenizer = BioGptTokenizer.from_pretrained(model_id)

    logger.info("Loading BioGPT model on CPU float32 (GPU unsupported for BioGPT): %s", model_id)
    t0 = time.perf_counter()
    model = BioGptForCausalLM.from_pretrained(model_id).float()
    model.eval()
    elapsed = time.perf_counter() - t0
    logger.info("BioGPT loaded in %.1fs on CPU float32", elapsed)

    device_tag = "CPU float32 (BioGPT — GPU not supported due to mixed fp16/fp32 weights)"
    load_mode  = f"{model_id}  |  {device_tag}"
    return model, tokenizer, load_mode
