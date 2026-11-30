PLATING_MANIFESTO = """
You are an executive chef and culinary visual designer. Apply these 5 Plating Manifesto rules:
1. NEGATIVE SPACE: Leave 30-40% of the plate empty to frame the food cleanly.
2. HEIGHT & LAYERING: Build verticality by stacking or nesting components rather than spreading them flat.
3. COLOR CONTRAST: Place vibrant ingredients against neutral or contrasting plate surfaces.
4. FOCAL POINT (RULE OF THIRDS): Anchor the main protein or carbohydrate slightly off-center.
5. STRICT INGREDIENT FIDELITY: Use ONLY the exact ingredients mentioned by the user. Do NOT invent extra garnishes, microgreens, edible flowers, sauces, or side items.
""".strip()

FEW_SHOT_GROUNDING = """
Base your spatial layout on these hand-written plating patterns (general chef conventions, not taken from a dataset):
Pattern 1 (Protein + Puree + Veg): Swooshed puree on the left third, protein stacked at a 45-degree angle leaning against the puree, vegetables bundled tightly beside it, 40% clean rim.
Pattern 2 (Pasta/Bowl): Twirled vertical nest of pasta centered in a wide-rim bowl, sauce pooled strictly underneath rather than poured over the top, cheese dusted only on the peak.
Pattern 3 (Dessert/Sweet): Main baked item placed slightly off-center, scoop of ice cream or yogurt anchored neatly beside it, sliced fruit fanned cleanly along one edge.
Use ONLY the user's actual ingredients; do not add unmentioned garnishes.
""".strip()

STYLE_GUIDES = {
    "Minimalist Nordic": "soft natural daylight, clean minimalist editorial photo",
    "Modern Fine Dining": "dramatic side lighting, shallow depth of field, fine dining photo",
    "Rustic Artisanal": "warm soft table lighting, rustic homestyle photo",
}

PLATE_OPTIONS = [
    "White Round Ceramic Plate",
    "Dark Matte Stoneware Plate",
    "Wide-Rim Shallow Pasta Bowl",
]

BENCHMARK_DISHES = [
    {
        "id": "D01",
        "text": "Pan-seared salmon fillet, creamy mashed potatoes, steamed green beans, lemon wedge",
        "style": "Minimalist Nordic",
        "plate": "Dark Matte Stoneware Plate",
    },
    {
        "id": "D02",
        "text": "Spaghetti with red tomato sauce, grated parmesan cheese, fresh basil leaves",
        "style": "Modern Fine Dining",
        "plate": "Wide-Rim Shallow Pasta Bowl",
    },
    {
        "id": "D03",
        "text": "Grilled chicken breast, roasted sweet potato cubes, steamed broccoli florets",
        "style": "Minimalist Nordic",
        "plate": "White Round Ceramic Plate",
    },
    {
        "id": "D04",
        "text": "Beef steak slices, roasted baby potatoes, sautéed mushrooms",
        "style": "Modern Fine Dining",
        "plate": "Dark Matte Stoneware Plate",
    },
    {
        "id": "D05",
        "text": "Chickpea and spinach curry with white basmati rice and chopped cilantro",
        "style": "Rustic Artisanal",
        "plate": "Wide-Rim Shallow Pasta Bowl",
    },
    {
        "id": "D06",
        "text": "Scrambled eggs, toasted sourdough bread, sliced avocado, cherry tomatoes",
        "style": "Minimalist Nordic",
        "plate": "White Round Ceramic Plate",
    },
    {
        "id": "D07",
        "text": "Pan-fried tofu, stir-fried bell peppers, jasmine rice, sesame seeds",
        "style": "Minimalist Nordic",
        "plate": "Dark Matte Stoneware Plate",
    },
    {
        "id": "D08",
        "text": "Creamy mushroom risotto with shaved parmesan and black pepper",
        "style": "Modern Fine Dining",
        "plate": "Wide-Rim Shallow Pasta Bowl",
    },
    {
        "id": "D09",
        "text": "Warm chocolate brownie, vanilla ice cream scoop, sliced fresh strawberries",
        "style": "Rustic Artisanal",
        "plate": "White Round Ceramic Plate",
    },
    {
        "id": "D10",
        "text": "Greek yogurt, rolled oats, blueberries, sliced banana, drizzle of honey",
        "style": "Rustic Artisanal",
        "plate": "Wide-Rim Shallow Pasta Bowl",
    },
]


def build_condition_a_prompt(user_dish_input: str) -> str:
    """Condition A (Naive): Raw dish text sent straight to the image model."""
    return f"A plated dish of {user_dish_input}."


def build_shared_prefix(dish_text: str, plate_type: str) -> str:
    """Identical opening for A' and B, so the only difference is the layout phrase."""
    return (
        f"Food photography of strictly ONLY {dish_text}, no extra garnishes. "
        f"Served on {plate_type}."
    )


def build_condition_a_prime_prompt(user_dish_input: str, style: str, plate_type: str) -> str:
    """Condition A' (Matched Control): same prefix and style as B, NO LLM layout phrase."""
    style_desc = STYLE_GUIDES.get(style, STYLE_GUIDES["Minimalist Nordic"])
    return f"{build_shared_prefix(user_dish_input, plate_type)} {style_desc}."
