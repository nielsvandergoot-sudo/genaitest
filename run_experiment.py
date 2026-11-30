import itertools
import json
import os
import random
from evaluator import score_plating_image
from models import IMAGE_MODEL_ID, VLM_LLM_MODEL_ID
from pipeline import generate_llm_plan, render_image, run_condition_c_critic
from prompts import (
    BENCHMARK_DISHES,
    build_condition_a_prime_prompt,
    build_condition_a_prompt,
)

DATASET_DIR = "dataset"
IMAGES_DIR = os.path.join(DATASET_DIR, "images")
LOG_FILE = os.path.join(DATASET_DIR, "experiment_records.jsonl")
PAIRS_FILE = os.path.join(DATASET_DIR, "pairwise_study_tasks.json")
DEFAULT_SEEDS = [42, 108, 256]


def load_completed_keys() -> set[str]:
    completed = set()
    if not os.path.exists(LOG_FILE):
        return completed
    with open(LOG_FILE, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            completed.add(f"{rec['dish_id']}_{rec['grounding']}_{rec['condition']}_{rec['seed']}")
    return completed


def append_record(record: dict):
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_batch(
    dishes: list[dict] = BENCHMARK_DISHES,
    seeds: list[int] = DEFAULT_SEEDS,
    grounding: str = "manifesto",
):
    os.makedirs(IMAGES_DIR, exist_ok=True)
    completed = load_completed_keys()
    print(f"Starting/resuming batch ({grounding}). Already completed: {len(completed)} records.")

    for dish in dishes:
        d_id = dish["id"]
        text = dish["text"]
        style = dish["style"]
        plate = dish["plate"]

        plan = generate_llm_plan(text, style, plate, grounding=grounding)
        parsed_ing = plan.get("parsed_ingredients", text)

        for seed in seeds:
            conditions = {
                "A_naive": build_condition_a_prompt(text),
                "A_prime_matched": build_condition_a_prime_prompt(text, style, plate),
                "B_llm_plan": plan["image_prompt"],
                "C_plan_critic": plan["image_prompt"],
            }

            for cond_name, prompt_str in conditions.items():
                key = f"{d_id}_{grounding}_{cond_name}_{seed}"
                if key in completed:
                    continue

                print(f"Generating {key}...")
                img_filename = f"{key}.png"
                img_path = os.path.join(IMAGES_DIR, img_filename)

                if cond_name == "C_plan_critic":
                    best_img, best_score, all_cand_scores = run_condition_c_critic(
                        prompt_str, parsed_ing, base_seed=seed, n_candidates=3
                    )
                    best_img.save(img_path)
                    vlm_score = best_score
                    extra = {"candidate_scores": all_cand_scores}
                else:
                    img = render_image(prompt_str, seed=seed)
                    img.save(img_path)
                    vlm_score = score_plating_image(parsed_ing, img)
                    extra = {}

                record = {
                    "dish_id": d_id,
                    "dish_text": text,
                    "parsed_ingredients": parsed_ing,
                    "style": style,
                    "plate": plate,
                    "grounding": grounding,
                    "condition": cond_name,
                    "seed": seed,
                    "prompt_used": prompt_str,
                    "planned_spatial_features": (
                        plan.get("spatial_features", [])
                        if cond_name in ("B_llm_plan", "C_plan_critic")
                        else []
                    ),
                    "plating_steps": (
                        plan.get("plating_steps", "")
                        if cond_name in ("B_llm_plan", "C_plan_critic")
                        else ""
                    ),
                    "image_path": img_filename,
                    "vlm_scores": vlm_score,
                    "models": {"vlm_llm": VLM_LLM_MODEL_ID, "image": IMAGE_MODEL_ID},
                    **extra,
                }
                append_record(record)
                completed.add(key)

    build_pairwise_tasks()


def build_pairwise_tasks():
    """Creates randomized, blinded (Left vs. Right) image pairs per dish & seed for human evaluation."""
    if not os.path.exists(LOG_FILE):
        return
    with open(LOG_FILE, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f]

    grouped = {}
    for r in records:
        grouped.setdefault((r["dish_id"], r["grounding"], r["seed"]), []).append(r)

    rng = random.Random(2026)
    tasks = []
    for (d_id, grounding, seed), items in sorted(grouped.items()):
        for left, right in itertools.combinations(items, 2):
            if rng.random() < 0.5:
                left, right = right, left
            tasks.append(
                {
                    "pair_id": f"{d_id}_{grounding}_s{seed}_{left['condition']}_vs_{right['condition']}",
                    "dish_id": d_id,
                    "grounding": grounding,
                    "seed": seed,
                    "ingredients": left["parsed_ingredients"],
                    "style": left["style"],
                    "left_image": left["image_path"],
                    "left_condition": left["condition"],
                    "right_image": right["image_path"],
                    "right_condition": right["condition"],
                }
            )

    with open(PAIRS_FILE, "w", encoding="utf-8") as f:
        json.dump(tasks, f, indent=2)
    print(f"Exported {len(tasks)} blinded pairwise comparison tasks to {PAIRS_FILE}.")


if __name__ == "__main__":
    run_batch()
