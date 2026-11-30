# genaitest
# AI Creative Plating Assistant

Local Google Colab GPU pipeline evaluating whether explicit LLM spatial layout planning (`Qwen/Qwen3.5-2B`) and a VLM-as-a-Judge critic loop improve culinary plating image generation (`stabilityai/sdxl-turbo`) beyond prompt specificity alone ($A$ vs. $A'$ vs. $B$ vs. $C$).

## Repository Structure

```text
ai-creative-plating/
├── .gitignore                  # Excludes IDE files, venvs, __pycache__, and zip archives
├── requirements.txt            # PyTorch, Transformers, Diffusers, Gradio, Pandas, SciPy
├── prompts.py                  # Conditions A & A', Manifesto vs. Few-Shot grounding, 10 benchmark dishes
├── models.py                   # Local GPU model loader & VRAM cache (Qwen3.5-2B + SDXL-Turbo)
├── pipeline.py                 # LLM Spatial Planner, CLIP 74-token cap, SDXL-Turbo renderer & Critic loop
├── evaluator.py                # Strict VLM-as-a-Judge calibrated around a 3/5 baseline
├── run_experiment.py           # Resumable batch runner + blinded pairwise study task exporter
├── app.py                      # Interactive 3-column Gradio demo
├── rater_instructions.md       # Blinded human pairwise evaluation protocol
└── dataset/                    # Auto-created output folder (images/, JSONL logs, pairwise JSON)
