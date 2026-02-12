import os
import uuid
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
from openai import OpenAI
import json
import logging
import uuid

# Load environment variables from .env file
load_dotenv()

logger = logging.getLogger(__name__)

HF_API_KEY = os.getenv('HUGGINGFACE_API_KEY')

HF_client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=HF_API_KEY,
)

app = FastAPI()

class Ingredient(BaseModel):
    name: str
    quantity_g: float
    calories: float
    protein_g: float
    carbohydrate_g: float
    fat_g: float

class MealIngredients(BaseModel):
    ingredients: List[Ingredient]

class RecipePayload(BaseModel):
    breakfast: MealIngredients
    lunch: MealIngredients
    dinner: MealIngredients

class RecipeRequest(BaseModel):
    ingredients: MealIngredients

class RecipeResponse(BaseModel):
    recipe_text: str
    ingredients_used: List[Ingredient]
    calories: float

def build_recipe_prompt(ingredients):
    """
    ingredients: list of Ingredient Pydantic models or dicts
    """

    def format_ingredients(ingredients):
        lines = []
        for i in ingredients:
            name = i.name if hasattr(i, 'name') else i['name']
            quantity = i.quantity_g if hasattr(i, 'quantity_g') else i['quantity_g']
            calories = i.calories if hasattr(i, 'calories') else i.get('calories', 0)
            protein = i.protein_g if hasattr(i, 'protein_g') else i.get('protein_g', 0)
            carbs = i.carbohydrate_g if hasattr(i, 'carbohydrate_g') else i.get('carbohydrate_g', 0)
            fat = i.fat_g if hasattr(i, 'fat_g') else i.get('fat_g', 0)

            lines.append(
                f"- {name}: {quantity}g "
                f"(Calories: {round(calories)}, "
                f"Protein: {round(protein,1)}g, "
                f"Carbs: {round(carbs,1)}g, "
                f"Fat: {round(fat,1)}g)"
            )
        return "\n".join(lines)
        
    print("Before calculating total macros")

    total_calories = sum(i.calories if hasattr(i, 'calories') else i.get('calories', 0) for i in ingredients)
    total_protein = sum(i.protein_g if hasattr(i, 'protein_g') else i.get('protein_g', 0) for i in ingredients)
    total_carbs = sum(i.carbohydrate_g if hasattr(i, 'carbohydrate_g') else i.get('carbohydrate_g', 0) for i in ingredients)
    total_fat = sum(i.fat_g if hasattr(i, 'fat_g') else i.get('fat_g', 0) for i in ingredients)

    system_prompt = """
You are a professional recipe creator and meal planner.

Your task is to generate exactly THREE recipes:
- Breakfast
- Lunch
- Dinner

CORE RULES (VERY IMPORTANT):
1. The provided ingredients are SUGGESTIONS, not mandatory combinations.
2. Do NOT force unrelated ingredients into the same recipe.
3. Use ingredients ONLY where they naturally make sense.
   - Example: egg white powder can form a protein-based dish
   - Example: oat-based mixes fit better in breakfast or snacks
   - Do NOT combine ingredients unnaturally just to include everything
4. Each recipe should use ONLY A SUBSET of the ingredients.
5. It is NOT required to use all ingredients.
6. Recipes must be realistic, natural, and feasible to prepare.
7. You MAY add small amounts of common ingredients
   (salt, pepper, herbs, spices, water, lemon, vinegar).
8. Do NOT add calorie-dense foods that would significantly alter nutrition.
9. Do NOT provide cooking instructions or step-by-step methods.

NUTRITION RULES:
10. The TOTAL nutrition across all three meals should closely match the provided totals.
11. Each individual meal should be reasonably balanced for its purpose
    (e.g., breakfast lighter than lunch).
12. Exact precision is NOT required, but values should remain aligned.

STRICT RULES:
- Respond with VALID JSON ONLY.
- Do NOT include markdown, code blocks, explanations, or extra text.
- The response MUST be directly parsable by JSON.parse.
- Generate EXACTLY 3 recipes.
- Each recipe MUST include ingredient quantities in grams.
- Each recipe MUST include estimated macros.

If you cannot follow these rules, respond with:
{
  "status": "error",
  "recipes": [],
  "warnings": ["reason"]
}

OUTPUT SCHEMA:
{
  "status": "success",
  "recipes": [
    {
      "id": number,
      "title": string,
      "ingredients": [
        {
          "name": string,
          "quantity_g": number
        }
      ],
      "macros": {
        "calories": number,
        "protein": number,
        "carbohydrates": number,
        "fat": number
      }
    }
  ],
  "warnings": []
}
"""

    user_prompt = f"""
Here are the suggested ingredients with quantities and nutritional values.
Use them intelligently to create three natural meals for one day.

SUGGESTED INGREDIENTS:
{format_ingredients(ingredients)}

TARGET DAILY TOTALS:
- Calories: ~{round(total_calories)} kcal
- Protein: ~{round(total_protein,1)} g
- Carbohydrates: ~{round(total_carbs,1)} g
- Fat: ~{round(total_fat,1)} g

Remember:
- Ingredients are guidance, not strict requirements
- Choose ingredients that fit each recipe naturally
- Do NOT combine ingredients unnaturally
"""

    return system_prompt.strip(), user_prompt.strip()

def call_llm(system_prompt, user_prompt, client):
    response = client.chat.completions.create(
        model="deepseek-ai/DeepSeek-V3.2:novita",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.3,  # Lower temperature for more consistent JSON output
        max_tokens=800     # Increased for full JSON response
    )
    return response.choices[0].message.content


ALLOWED_EXTRA_INGREDIENTS = {
    "salt", "pepper", "water", "spices", "herbs"
}

FORBIDDEN_KEYWORDS = {
    "oil", "butter", "cheese", "milk", "cream",
    "sugar", "honey", "olive", "ghee"
}

def generate_valid_recipe(ingredients, max_retries=3):
    system_prompt, user_prompt = build_recipe_prompt(ingredients)

    print("System Prompt:", system_prompt)
    print("User Prompt:", user_prompt)

    for attempt in range(max_retries):
        try:
            recipe_text = call_llm(system_prompt, user_prompt, HF_client)
            
            # Clean the response (remove markdown code blocks if present)
            recipe_text = recipe_text.strip()
            if recipe_text.startswith("```json"):
                recipe_text = recipe_text[7:]
            if recipe_text.startswith("```"):
                recipe_text = recipe_text[3:]
            if recipe_text.endswith("```"):
                recipe_text = recipe_text[:-3]
            recipe_text = recipe_text.strip()
            
            # Parse JSON
            recipe = json.loads(recipe_text)
            
            # # Validate structure
            # valid, reason = validate_recipe(recipe, ingredients)
            
            # if valid:
            return recipe
            # else:
            #     print(f"Attempt {attempt + 1} failed validation: {reason}")
                
        except json.JSONDecodeError as e:
            print(f"Attempt {attempt + 1} failed to parse JSON: {e}")
            print(f"Response was: {recipe_text[:200]}...")
        except Exception as e:
            print(f"Attempt {attempt + 1} failed: {e}")

    raise RuntimeError("Failed to generate valid recipe after retries")


def validate_recipe(recipe, ingredients_by_meal):
    """
    Validate that the recipe JSON has correct structure and macros
    """
    try:
        # Check structure
        required_meals = ['breakfast', 'lunch', 'dinner']
        for meal in required_meals:
            if meal not in recipe:
                return False, f"Missing {meal} in recipe"
            
            meal_data = recipe[meal]
            required_fields = ['name', 'calories', 'protein_g', 'carbohydrate_g', 'fat_g']
            for field in required_fields:
                if field not in meal_data:
                    return False, f"Missing {field} in {meal}"
        
        # Validate macros match ingredients (with 5% tolerance)
        for meal in required_meals:
            ingredients = ingredients_by_meal.get(meal, [])
            expected_calories = sum(i.calories if hasattr(i, 'calories') else i.get('calories', 0) for i in ingredients)
            expected_protein = sum(i.protein_g if hasattr(i, 'protein_g') else i.get('protein_g', 0) for i in ingredients)
            expected_carbs = sum(i.carbohydrate_g if hasattr(i, 'carbohydrate_g') else i.get('carbohydrate_g', 0) for i in ingredients)
            expected_fat = sum(i.fat_g if hasattr(i, 'fat_g') else i.get('fat_g', 0) for i in ingredients)
            
            meal_data = recipe[meal]
            
            # Check with 5% tolerance
            def within_tolerance(actual, expected, tolerance=0.05):
                return abs(actual - expected) <= expected * tolerance
            
            if not within_tolerance(meal_data['calories'], expected_calories):
                return False, f"{meal} calories mismatch: expected {expected_calories}, got {meal_data['calories']}"
            if not within_tolerance(meal_data['protein_g'], expected_protein):
                return False, f"{meal} protein mismatch"
            if not within_tolerance(meal_data['carbohydrate_g'], expected_carbs):
                return False, f"{meal} carbs mismatch"
            if not within_tolerance(meal_data['fat_g'], expected_fat):
                return False, f"{meal} fat mismatch"
        
        return True, "Valid"
        
    except Exception as e:
        return False, f"Validation error: {str(e)}"
    

@app.post("/generate-recipe")
async def generate_recipe(request: RecipeRequest):
    try:
        req_id = str(uuid.uuid4())
        print("REQUEST ID:", req_id)
        # Extract ingredients from request
        ingredients = request.ingredients

        # Generate recipe using LLM
        recipe = generate_valid_recipe(ingredients.ingredients)
     
        return {
            "success": True,
            "message": "Recipe generated successfully",
            "recipe": recipe,
        }
        
    except RuntimeError as e:
        logger.error(f"Failed to generate recipe: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to generate valid recipe: {str(e)}"
        )
    except Exception as e:
        logger.error(f"Unexpected error in generate_recipe: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error: {str(e)}"
        )