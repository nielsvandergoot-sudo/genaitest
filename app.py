import gradio as gr
from evaluator import score_plating_image
from pipeline import generate_llm_plan, render_image, run_condition_c_critic
from prompts import (
    BENCHMARK_DISHES,
    PLATE_OPTIONS,
    STYLE_GUIDES,
    build_condition_a_prime_prompt,
)

DEMO_EXAMPLES = [
    [d["text"], d["style"], d["plate"], "manifesto", 42] for d in BENCHMARK_DISHES[:4]
]


def format_score(score_dict: dict) -> str:
    return (
        f"Extras: {score_dict.get('detected_extras', 'none')} | "
        f"Fidelity: {score_dict.get('ingredient_fidelity', 0)}/5 | "
        f"Balance: {score_dict.get('compositional_balance', 0)}/5 | "
        f"Repro: {score_dict.get('reproducibility', 0)}/5 "
        f"(Total: {score_dict.get('total_score', 0)}/15)\n"
        f"Critique: {score_dict.get('critique', '')}"
    )


def run_demo_comparison(dish_text, style, plate_type, grounding, seed):
    if not dish_text or not dish_text.strip():
        raise gr.Error("Please enter a dish description or list of ingredients.")

    seed = int(seed)
    clean_text = dish_text.strip()

    # Condition A': Matched Control (Template only, no LLM planning)
    a_prime_prompt = build_condition_a_prime_prompt(clean_text, style, plate_type)
    a_prime_img = render_image(a_prime_prompt, seed=seed)
    a_prime_score = score_plating_image(clean_text, a_prime_img)

    # Condition B: LLM Spatial Plan
    plan = generate_llm_plan(clean_text, style, plate_type, grounding=grounding)
    parsed_ing = plan.get("parsed_ingredients", clean_text)
    b_prompt = plan.get("image_prompt", a_prime_prompt)
    b_img = render_image(b_prompt, seed=seed)
    b_score = score_plating_image(parsed_ing, b_img)

    # Condition C: Plan + Critic (Best of N=3 seeds)
    c_img, c_score, _ = run_condition_c_critic(
        b_prompt, parsed_ing, base_seed=seed, n_candidates=3
    )

    spatial_claims = "\n".join(f"- {feat}" for feat in plan.get("spatial_features", []))
    steps_md = (
        f"**Parsed Ingredients:** {parsed_ing}\n\n"
        f"**LLM Planned Spatial Features (Check if rendered!):**\n{spatial_claims}\n\n"
        f"**Home-Cook Assembly Steps:**\n{plan.get('plating_steps', '')}"
    )

    return (
        a_prime_img,
        format_score(a_prime_score),
        b_img,
        format_score(b_score),
        c_img,
        format_score(c_score),
        steps_md,
        f"--- Condition A' (Matched Control) ---\n{a_prime_prompt}\n\n--- Condition B/C (LLM Spatial Plan) ---\n{b_prompt}",
    )


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="AI Creative Plating Assistant (Local Colab Edition)") as demo:
        gr.Markdown(
            "# AI Creative Plating Assistant — Hybrid Research Demo\n"
            "**Research Question:** *Does explicit LLM spatial planning improve plating beyond prompt specificity alone ($A'$ vs. $B$), "
            "and does a VLM critic loop ($C$) improve output quality?*"
        )

        with gr.Row():
            with gr.Column(scale=1):
                dish_input = gr.Textbox(
                    label="1. Describe Your Dish / Ingredients",
                    placeholder="e.g., Pan-seared salmon fillet, creamy mashed potatoes, steamed green beans, lemon wedge",
                    lines=3,
                )
                style_dd = gr.Dropdown(
                    choices=list(STYLE_GUIDES.keys()),
                    value="Minimalist Nordic",
                    label="2. Plating Aesthetic",
                )
                plate_dd = gr.Dropdown(
                    choices=PLATE_OPTIONS,
                    value=PLATE_OPTIONS[0],
                    label="3. Plate / Vessel",
                )
                grounding_radio = gr.Radio(
                    choices=["manifesto", "few_shot"],
                    value="manifesto",
                    label="4. Planner Knowledge Source",
                )
                seed_num = gr.Number(value=42, precision=0, label="5. Random Seed")
                run_btn = gr.Button("Generate & Compare Conditions", variant="primary")

                gr.Examples(
                    examples=DEMO_EXAMPLES,
                    inputs=[dish_input, style_dd, plate_dd, grounding_radio, seed_num],
                    label="Benchmark Example Dishes",
                )

            with gr.Column(scale=2):
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("### Condition A': Matched Control\n*(Template specificity only — No LLM planning)*")
                        out_a_prime = gr.Image(label="Condition A' Output")
                        eval_a_prime = gr.Textbox(label="VLM Judge Score (A')", lines=3, interactive=False)
                    with gr.Column():
                        gr.Markdown("### Condition B: LLM Spatial Plan\n*(Manifesto / Few-Shot spatial layout)*")
                        out_b = gr.Image(label="Condition B Output")
                        eval_b = gr.Textbox(label="VLM Judge Score (B)", lines=3, interactive=False)
                    with gr.Column():
                        gr.Markdown("### Condition C: Plan + Critic\n*(Best of N=3 candidates ranked by VLM)*")
                        out_c = gr.Image(label="Condition C Output")
                        eval_c = gr.Textbox(label="VLM Judge Score (C)", lines=3, interactive=False)

                with gr.Tabs():
                    with gr.Tab("Spatial Plan & Home-Cook Instructions"):
                        steps_output = gr.Markdown()
                    with gr.Tab("Prompt Comparison Inspector"):
                        prompt_inspector = gr.Textbox(label="Constructed Prompts", lines=6, interactive=False)

        run_btn.click(
            fn=run_demo_comparison,
            inputs=[dish_input, style_dd, plate_dd, grounding_radio, seed_num],
            outputs=[
                out_a_prime,
                eval_a_prime,
                out_b,
                eval_b,
                out_c,
                eval_c,
                steps_output,
                prompt_inspector,
            ],
        )

    return demo


if __name__ == "__main__":
    app = build_demo()
    app.launch(share=True)
