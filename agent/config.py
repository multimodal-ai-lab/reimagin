import os

# set up the agent
MAX_REPLY = 20

# ---------------------------------------------------------------------------
# Credentials
# ---------------------------------------------------------------------------
# All API keys are read from the environment. Nothing is hardcoded here.
# Export the keys you need before running, e.g.:
#     export OPENAI_API_KEY=...
#     export GEMINI_API_KEY=...
#     export FAL_API_KEY=...          # only for fal-ai/... image models
#     export OPENROUTER_API_KEY=...   # only for OpenRouter (e.g. Qwen) models
os.environ["AUTOGEN_USE_DOCKER"] = "False"

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
FAL_API_KEY = os.environ.get("FAL_API_KEY") or os.environ.get("FAL_KEY") or ""
if FAL_API_KEY:
    # fal-client reads FAL_KEY
    os.environ.setdefault("FAL_KEY", FAL_API_KEY)
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")

# ---------------------------------------------------------------------------
# Model configuration (overridable via environment or --model / --image-model)
# ---------------------------------------------------------------------------
# Reasoning MLLM. Provider is inferred automatically from the name:
#   Gemini:     "gemini-3.1-pro-preview", "gemini-3-pro-preview"
#   OpenAI:     "gpt-5"
#   OpenRouter: "provider/model-name", e.g. "qwen/qwen3.5-27b"
MODEL_NAME = os.environ.get("MODEL_NAME", "gemini-3.1-pro-preview")

# Image generation / editing model. Provider is inferred automatically:
#   Gemini: "gemini-3-pro-image-preview"
#   fal.ai: "fal-ai/flux-2/edit" (FLUX.2 [dev]), "fal-ai/qwen-image-edit-2511"
IMAGE_MODEL = os.environ.get("IMAGE_MODEL") or os.environ.get("GEMINI_IMAGE_MODEL") or "gemini-3-pro-image-preview"


# Build llm_config based on the model name (provider is inferred automatically)
def _build_llm_config():
    """Build llm_config based on MODEL_NAME. Provider is automatically inferred.

    Provider detection rules:
      - starts with "gemini-"        → Google Gemini API
      - starts with "gpt-" or contains "openai" → OpenAI API
      - contains "/"                 → OpenRouter API  (e.g. "qwen/qwen3.5-27b")
    """
    model_name = MODEL_NAME

    # Infer provider from model name
    if model_name.startswith("gemini-"):
        provider = "gemini"
    elif model_name.startswith("gpt-") or "openai" in model_name.lower():
        provider = "openai"
    elif "/" in model_name:
        provider = "openrouter"
    else:
        raise ValueError(
            f"Cannot infer provider from model name '{model_name}'. "
            "Model name should start with 'gemini-', start with 'gpt-', or use "
            "'provider/model-name' format for OpenRouter."
        )

    if provider == "gemini":
        config_dict = {
            "api_type": "google",
            "model": model_name,
            "api_key": GEMINI_API_KEY,
            "safety_settings": [
                {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
                {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
                {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
                {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"}
            ]
        }
    elif provider == "openai":
        config_dict = {
            "model": model_name,
            "api_key": os.environ.get("OPENAI_API_KEY"),
        }
    elif provider == "openrouter":
        config_dict = {
            "model": model_name,
            "api_key": OPENROUTER_API_KEY,
            "base_url": "https://openrouter.ai/api/v1",
        }

    return {"cache_seed": None, "config_list": [config_dict]}

# Build the llm_config
llm_config = _build_llm_config()

# Vision-expert (Visual Sketchpad baseline) server addresses.
# Override via env if the experts run on another host/port.
SOM_ADDRESS = os.environ.get("SOM_ADDRESS", "http://localhost:8080/")
GROUNDING_DINO_ADDRESS = os.environ.get("GROUNDING_DINO_ADDRESS", "http://localhost:8081/")
DEPTH_ANYTHING_ADDRESS = os.environ.get("DEPTH_ANYTHING_ADDRESS", "http://localhost:8082/")
WAN_FLF2V_SERVER_ADDRESS = os.environ.get("WAN_FLF2V_SERVER_ADDRESS", "http://localhost:7860/")
