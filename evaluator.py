import json
import re
from PIL import Image
from pipeline import _run_qwen_chat


def score_plating_image(available_ingredients: str, generated_image: Image.Image) -> dict:
    """Strict local VLM-as-a-Judge calibrated around a 3/5 baseline to prevent score inflation."""
    prompt_text = (
        f"You are a strict culinary inspector auditing a generated food image against the user's ONLY allowed ingredients: [{available_ingredients}].\n\n"
        "First, inspect the image closely for ANY unmentioned herbs, green leaves, extra sauces, powders, or side items not in the allowed list.\n"
        "Use a strict grading scale where 3 is average and 5 is rare:\n"
        "- ingredient_fidelity (1-5): Start at 5. Subtract 2 points if ANY unmentioned garnish, herb, sauce, or extra food appears. Subtract 2 points if a listed ingredient is missing.\n"
        "- compositional_balance (1-5): Default is 3. Give 4 or 5 ONLY if at least 30% of the plate is clean empty negative space with deliberate height/focal grouping. Give 1-2 if crowded, flat, or messy.\n"
        "- reproducibility (1-5): Default is 3. Give 4 or 5 ONLY if a home cook could realistically plate this with standard kitchen spoons. Give 1-2 if it looks AI-warped, floating, or restaurant-tweezered.\n\n"
        "Return ONLY valid JSON with these exact keys:\n"
        '{"detected_extras": "<list any unmentioned items seen, or \'none\'>", '
        '"ingredient_fidelity": <int 1-5>, "compositional_balance": <int 1-5>, '
        '"reproducibility": <int 1-5>, "critique": "<1 critical sentence explaining deductions>"}'
    )

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": generated_image},
                {"type": "text", "text": prompt_text},
            ],
        }
    ]

    raw = _run_qwen_chat(messages, max_new_tokens=190, temperature=0.0)

    try:
        match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        data = json.loads(match.group(0) if match else raw)
        fid = max(1, min(5, int(data.get("ingredient_fidelity", 3))))
        bal = max(1, min(5, int(data.get("compositional_balance", 3))))
        rep = max(1, min(5, int(data.get("reproducibility", 3))))
        data["ingredient_fidelity"] = fid
        data["compositional_balance"] = bal
        data["reproducibility"] = rep
        data["total_score"] = fid + bal + rep
        return data
    except Exception:
        return {
            "detected_extras": "unknown",
            "ingredient_fidelity": 0,
            "compositional_balance": 0,
            "reproducibility": 0,
            "total_score": 0,
            "critique": f"Parse fallback: {raw[:120]}",
        }
