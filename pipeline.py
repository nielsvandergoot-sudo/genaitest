import json
import re
import torch
from PIL import Image
from models import get_device, get_qwen_vlm, get_sdxl_turbo
from prompts import (
    FEW_SHOT_GROUNDING,
    PLATING_MANIFESTO,
    STYLE_GUIDES,
    build_condition_a_prime_prompt,
    build_shared_prefix,
)


def _run_qwen_chat(messages: list[dict], max_new_tokens: int = 350, temperature: float = 0.3) -> str:
    """Runs local inference on Qwen/Qwen3.5-2B for either text-only or image+text prompts."""
    model, processor = get_qwen_vlm()
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0.0,
    }
    if temperature > 0.0:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = 0.9

    with torch.no_grad():
        output_ids = model.generate(**inputs, **gen_kwargs)

    generated_ids = output_ids[0][inputs["input_ids"].shape[-1]:]
    raw_text = processor.decode(generated_ids, skip_special_tokens=True).strip()
    raw_text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    if raw_text.startswith("```"):
        raw_text = raw_text.strip("`").removeprefix("json").strip()
    return raw_text


def _cap_prompt_to_clip_limit(prompt: str, max_tokens: int = 74) -> str:
    """Enforces SDXL-Turbo's 77-token CLIP limit without silent truncation warnings."""
    pipe = get_sdxl_turbo()
    tokenizer = pipe.tokenizer
    token_ids = tokenizer.encode(prompt, add_special_tokens=False)
    if len(token_ids) <= max_tokens:
        return prompt
    trimmed_ids = token_ids[:max_tokens]
    return tokenizer.decode(trimmed_ids, skip_special_tokens=True).strip()

def count_clip_tokens(prompt: str) -> int:
    tokenizer = get_sdxl_turbo().tokenizer
    return len(tokenizer.encode(prompt, add_special_tokens=False))

def generate_llm_plan(
    user_dish_input: str, style: str, plate_type: str, grounding: str = "manifesto"
) -> dict:
    """Condition B Planner: Translates casual dish text into compact spatial geometry under CLIP's 77-token cap."""
    style_desc = STYLE_GUIDES.get(style, STYLE_GUIDES["Minimalist Nordic"])
    knowledge_block = PLATING_MANIFESTO if grounding == "manifesto" else FEW_SHOT_GROUNDING

    system_prompt = (
        f"{knowledge_block}\n\n"
        "Convert the user's dish description into a JSON object with exactly 4 keys:\n"
        '1. "parsed_ingredients": concise comma-separated list of ONLY the user\'s actual ingredients.\n'
        '2. "spatial_features": list of 3 short spatial claims (e.g., ["protein off-center left", "vertical stack", "40% empty rim"]).\n'
                '3. "layout_phrase": an ULTRA-CONCISE 15-20 word description of exact spatial positions on the plate and negative space only. Do NOT mention lighting, do NOT repeat the ingredient list, and do NOT add unmentioned garnishes.\n'
        '4. "plating_steps": 3 concise numbered assembly steps for a home cook.\n'
        "Return ONLY valid JSON."
    )
    user_msg = f"Dish: {user_dish_input}\nStyle: {style} ({style_desc})\nPlate: {plate_type}"

    messages = [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {"role": "user", "content": [{"type": "text", "text": user_msg}]},
    ]

    raw_text = _run_qwen_chat(messages, max_new_tokens=360, temperature=0.3)

    try:
        match = re.search(r"\{.*\}", raw_text, flags=re.DOTALL)
        plan = json.loads(match.group(0) if match else raw_text)
        parsed_ing = str(plan.get("parsed_ingredients", user_dish_input)).strip()
        layout_phrase = str(plan.get("layout_phrase", "")).strip()
        raw_prompt = (
            f"{build_shared_prefix(user_dish_input, plate_type)} "
            f"{layout_phrase} {style_desc}."
        )
        plan["raw_prompt_tokens"] = count_clip_tokens(raw_prompt)
        plan["was_truncated"] = plan["raw_prompt_tokens"] > 74
        plan["image_prompt"] = _cap_prompt_to_clip_limit(raw_prompt, max_tokens=74)
        return plan
        fallback_prompt = _cap_prompt_to_clip_limit(
            build_condition_a_prime_prompt(user_dish_input, style, plate_type),
            max_tokens=74,
        )
        return {
            "parsed_ingredients": user_dish_input,
            "spatial_features": ["parse_fallback"],
            "image_prompt": fallback_prompt,
            "plating_steps": raw_text,
        }


def render_image(prompt: str, seed: int) -> Image.Image:
    """Renders a deterministic 512x512 image in 4 steps using local SDXL-Turbo."""
    pipe = get_sdxl_turbo()
    device = get_device()
    safe_prompt = _cap_prompt_to_clip_limit(prompt, max_tokens=74)
    generator = torch.Generator(device=device).manual_seed(seed)
    result = pipe(
        prompt=safe_prompt,
        num_inference_steps=4,
        guidance_scale=0.0,
        width=512,
        height=512,
        generator=generator,
    )
    return result.images[0]


def run_condition_c_critic(
    image_prompt: str, parsed_ingredients: str, base_seed: int, n_candidates: int = 3
) -> tuple[Image.Image, dict, list[dict]]:
    """Condition C (Plan + Critic): Generates N candidates across seeds and selects the top VLM-scored image."""
    from evaluator import score_plating_image

    candidates = []
    for i in range(n_candidates):
        cand_seed = base_seed + 1000 + (i * 100)
        img = render_image(image_prompt, seed=cand_seed)
        score_data = score_plating_image(parsed_ingredients, img)
        candidates.append({"seed": cand_seed, "image": img, "scores": score_data})

    best = max(candidates, key=lambda c: c["scores"].get("total_score", 0))
    all_scores = [{"seed": c["seed"], "scores": c["scores"]} for c in candidates]
    return best["image"], best["scores"], all_scores
