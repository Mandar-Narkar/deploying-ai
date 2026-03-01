"""
tools_calculator.py
===================
Service 3: Function calling tools for personalised nutrition calculations.
Uses the Mifflin-St Jeor equation (scientific standard) for BMR,
then applies an activity multiplier to get TDEE (total daily energy expenditure).
"""

from langchain.tools import tool
from utils.logger import get_logger

_logs = get_logger(__name__)

# Activity level multipliers (Mifflin-St Jeor standard)
ACTIVITY_MULTIPLIERS = {
    "sedentary":    1.2,    # Little or no exercise
    "light":        1.375,  # Light exercise 1-3 days/week
    "moderate":     1.55,   # Moderate exercise 3-5 days/week
    "active":       1.725,  # Hard exercise 6-7 days/week
    "very active":  1.9     # Very hard exercise or physical job
}


@tool
def calculate_daily_calories(
    weight_kg: float,
    height_cm: float,
    age: int,
    sex: str,
    activity_level: str = "moderate"
) -> str:
    """
    Calculate a person's estimated daily calorie needs using the
    Mifflin-St Jeor equation. Use this when the user asks how many
    calories they need per day, wants to know their TDEE, or asks
    for a personalised calorie target.

    Args:
        weight_kg:      Body weight in kilograms.
        height_cm:      Height in centimetres.
        age:            Age in years.
        sex:            Biological sex: 'male' or 'female'.
        activity_level: One of: 'sedentary', 'light', 'moderate',
                        'active', 'very active'. Defaults to 'moderate'.

    Returns:
        A natural-language summary of daily calorie needs and macro targets.
    """
    _logs.info(f"Calculating calories: {weight_kg}kg, {height_cm}cm, {age}y, {sex}, {activity_level}")

    sex = sex.lower().strip()
    activity_level = activity_level.lower().strip()

    # Validate sex
    if sex not in ("male", "female"):
        return "Please specify sex as 'male' or 'female' for an accurate calculation."

    # Validate activity level — fuzzy match
    matched_level = None
    for level in ACTIVITY_MULTIPLIERS:
        if level in activity_level:
            matched_level = level
            break
    if matched_level is None:
        matched_level = "moderate"

    # Mifflin-St Jeor BMR
    if sex == "male":
        bmr = (10 * weight_kg) + (6.25 * height_cm) - (5 * age) + 5
    else:
        bmr = (10 * weight_kg) + (6.25 * height_cm) - (5 * age) - 161

    multiplier = ACTIVITY_MULTIPLIERS[matched_level]
    tdee       = bmr * multiplier

    # Macro targets based on standard dietary guidelines
    protein_g  = round(weight_kg * 1.6)        # 1.6g/kg is evidence-based
    fat_g      = round((tdee * 0.25) / 9)      # 25% of calories from fat
    carb_g     = round((tdee - (protein_g * 4) - (fat_g * 9)) / 4)

    result = (
        f"**Your Estimated Daily Nutrition Needs**\n\n"
        f"Based on your stats ({weight_kg}kg, {height_cm}cm, {age} years old, "
        f"{sex}, {matched_level} activity level):\n\n"
        f"- **Daily Calories (TDEE):** {tdee:.0f} kcal\n"
        f"- **Protein:** {protein_g}g/day\n"
        f"- **Fat:** {fat_g}g/day\n"
        f"- **Carbohydrates:** {carb_g}g/day\n\n"
        f"*These are estimates based on the Mifflin-St Jeor equation. "
        f"Consult a registered dietitian for personalised medical advice.*"
    )
    return result


@tool
def calculate_bmi(weight_kg: float, height_cm: float) -> str:
    """
    Calculate Body Mass Index (BMI) and explain what it means nutritionally.
    Use this when the user asks about their BMI or healthy weight range.

    Args:
        weight_kg:  Body weight in kilograms.
        height_cm:  Height in centimetres.

    Returns:
        BMI value, category, and healthy weight range.
    """
    _logs.info(f"Calculating BMI: {weight_kg}kg, {height_cm}cm")

    height_m = height_cm / 100
    bmi      = weight_kg / (height_m ** 2)

    if bmi < 18.5:
        category = "Underweight"
        note = "Consider speaking with a dietitian about healthy weight gain strategies."
    elif bmi < 25:
        category = "Healthy Weight"
        note = "Great! Maintaining a balanced diet and regular activity is key."
    elif bmi < 30:
        category = "Overweight"
        note = "Moderate dietary changes and increased activity can help."
    else:
        category = "Obese"
        note = "A registered dietitian can help create a safe, sustainable plan."

    # Healthy weight range for this height
    low_healthy  = round(18.5 * (height_m ** 2), 1)
    high_healthy = round(24.9 * (height_m ** 2), 1)

    result = (
        f"**BMI Result**\n\n"
        f"- **BMI:** {bmi:.1f}\n"
        f"- **Category:** {category}\n"
        f"- **Healthy weight range for your height:** {low_healthy}–{high_healthy} kg\n\n"
        f"{note}\n\n"
        f"*BMI is a screening tool, not a diagnostic measure. It does not account "
        f"for muscle mass, age, or body composition.*"
    )
    return result
