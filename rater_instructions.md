# Human Pairwise Evaluation Instructions

Review randomized, blinded pairs of plated food images generated for the same dish (`dataset/pairwise_study_tasks.json`).

For each pair (**Left Image** vs. **Right Image**):

1. **Overall Plating Preference (Required):** Which plate is better composed and more visually appealing?
   - [ ] Left
   - [ ] Right
   - [ ] Tie

2. **Ingredient Faithfulness (Required):** Which plate uses *only* the listed ingredients without hallucinating extra garnishes, sauces, or sides?
   - [ ] Left
   - [ ] Right
   - [ ] Both equally faithful
   - [ ] Neither

3. **Spatial Feature Check (Required):** Does the preferred plate actually show clear negative space (30–40% empty plate) and intentional height/focal placement?
   - [ ] Yes
   - [ ] Partially
   - [ ] No (looks like a flat/generic heap)

4. **Failure Tag for Losing Image (Optional):**
   - [ ] Hallucinated extra food
   - [ ] Overcrowded / no negative space
   - [ ] Physically unrealistic
   - [ ] Ignored style/plate type
