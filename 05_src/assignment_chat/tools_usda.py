"""
tools_usda.py
=============
Service 1: API call to USDA FoodData Central.
Returns natural-language nutritional info for a given food item.
No API key registration required (uses DEMO_KEY).
"""

import requests
import json
from langchain.tools import tool
from utils.logger import get_logger

_logs = get_logger(__name__)

USDA_API_URL = "https://api.nal.usda.gov/fdc/v1/foods/search"
DEMO_KEY     = "DEMO_KEY"   # Free, no registration needed; 30 req/min


def _fetch_food_data(food_name: str, max_results: int = 1) -> list[dict]:
    """Call USDA FoodData Central and return raw food items."""
    params = {
        "query":    food_name,
        "pageSize": max_results,
        "api_key":  DEMO_KEY,
        "dataType": ["SR Legacy", "Foundation"]   # most reliable data types
    }
    try:
        response = requests.get(USDA_API_URL, params=params, timeout=10)
        response.raise_for_status()
        data  = response.json()
        foods = data.get("foods", [])
        _logs.debug(f"USDA returned {len(foods)} results for '{food_name}'")
        return foods
    except requests.exceptions.RequestException as e:
        _logs.error(f"USDA API error: {e}")
        return []


def _format_nutrients(food: dict) -> str:
    """Convert raw USDA food data into a readable natural-language summary."""
    name        = food.get("description", "Unknown food")
    food_nutrients = food.get("foodNutrients", [])

    # Key nutrients we care about (USDA nutrient IDs)
    wanted = {
        "Energy":              ("Calories",        "kcal"),
        "Protein":             ("Protein",         "g"),
        "Total lipid (fat)":   ("Total Fat",       "g"),
        "Carbohydrate, by difference": ("Carbohydrates", "g"),
        "Fiber, total dietary":("Dietary Fiber",   "g"),
        "Sugars, total including NLEA": ("Total Sugars", "g"),
        "Sodium, Na":          ("Sodium",          "mg"),
        "Calcium, Ca":         ("Calcium",         "mg"),
        "Iron, Fe":            ("Iron",            "mg"),
        "Vitamin C, total ascorbic acid": ("Vitamin C",  "mg"),
    }

    found = {}
    for n in food_nutrients:
        nutrient_name = n.get("nutrientName", "")
        if nutrient_name in wanted:
            label, unit = wanted[nutrient_name]
            value = n.get("value", 0)
            found[label] = f"{value} {unit}"

    if not found:
        return f"I found '{name}' in the USDA database but nutrient data was limited."

    lines = [f"**{name}** (per 100g serving)\n"]
    for label, value in found.items():
        lines.append(f"- {label}: {value}")

    return "\n".join(lines)


@tool
def get_food_nutrition(food_name: str) -> str:
    """
    Look up the nutritional information for a specific food item using the
    USDA FoodData Central database. Use this when the user asks about
    calories, macros, vitamins, minerals, or nutrient content of a food.

    Args:
        food_name: The name of the food to look up (e.g. 'chicken breast',
                   'brown rice', 'avocado', 'whole milk').

    Returns:
        A natural-language summary of the food's key nutritional values.
    """
    _logs.info(f"Looking up USDA nutrition data for: {food_name}")
    if not food_name or not food_name.strip():
        return "Please specify a food name to look up nutritional information."
    foods = _fetch_food_data(food_name, max_results=1)

    if not foods:
        return (
            f"I couldn't find '{food_name}' in the USDA database right now. "
            "Try a more general name (e.g. 'chicken' instead of 'grilled chicken breast')."
        )

    return _format_nutrients(foods[0])
