import gc
import torch
from diffusers import AutoPipelineForText2Image
from transformers import AutoModelForImageTextToText, AutoProcessor

VLM_LLM_MODEL_ID = "Qwen/Qwen3.5-2B"
IMAGE_MODEL_ID = "stabilityai/sdxl-turbo"

_vlm_model = None
_vlm_processor = None
_sd_pipe = None


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    print("WARNING: CUDA GPU not detected! In Colab, go to Runtime -> Change runtime type -> T4 GPU.")
    return "cpu"


def get_qwen_vlm():
    """Loads and caches Qwen/Qwen3.5-2B (~4.5 GB VRAM) for both text planning and image judging."""
    global _vlm_model, _vlm_processor
    if _vlm_model is None or _vlm_processor is None:
        device = get_device()
        dtype = torch.float16 if device == "cuda" else torch.float32
        print(f"Loading {VLM_LLM_MODEL_ID} onto {device} ({dtype})...")
        _vlm_processor = AutoProcessor.from_pretrained(VLM_LLM_MODEL_ID)
        _vlm_model = AutoModelForImageTextToText.from_pretrained(
            VLM_LLM_MODEL_ID,
            torch_dtype=dtype,
            device_map="auto" if device == "cuda" else None,
        )
        _vlm_model.eval()
    return _vlm_model, _vlm_processor


def get_sdxl_turbo():
    """Loads and caches stabilityai/sdxl-turbo (~6.9 GB VRAM) for 4-step local rendering."""
    global _sd_pipe
    if _sd_pipe is None:
        device = get_device()
        print(f"Loading {IMAGE_MODEL_ID} onto {device}...")
        if device == "cuda":
            _sd_pipe = AutoPipelineForText2Image.from_pretrained(
                IMAGE_MODEL_ID,
                torch_dtype=torch.float16,
                variant="fp16",
            ).to("cuda")
        else:
            _sd_pipe = AutoPipelineForText2Image.from_pretrained(
                IMAGE_MODEL_ID,
                torch_dtype=torch.float32,
            )
        _sd_pipe.set_progress_bar_config(disable=True)
    return _sd_pipe


def unload_all_models():
    """Frees GPU VRAM if needed."""
    global _vlm_model, _vlm_processor, _sd_pipe
    _vlm_model = None
    _vlm_processor = None
    _sd_pipe = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
