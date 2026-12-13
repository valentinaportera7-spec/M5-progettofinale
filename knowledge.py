
import json
import os


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATABASE_PATH = os.path.join(BASE_DIR, "knowledge_base.json")


def load_knowledge():
    """Carica il database alimentare."""
    with open(DATABASE_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def get_food_info(food_label):
    """Restituisce le informazioni di un alimento."""
    database = load_knowledge()
    return database.get(food_label)


def get_all_foods():
    """Restituisce tutti i piatti disponibili."""
    database = load_knowledge()
    return list(database.keys())


def display_food_info(food_label):
    """Mostra le informazioni di un piatto."""

    food = get_food_info(food_label)

    if food is None:
        print("Piatto non presente nel database.")
        return

    print("\n--- INFORMAZIONI NUTRIZIONALI ---")
    print("Piatto:", food["name_it"])
    print("Ingredienti:", ", ".join(food["ingredients"]))
    print("Calorie per 100g:", food["calories_per_100g"], "kcal")
    print("Descrizione:", food["description"])


if __name__ == "__main__":
    print("Database ChefBot caricato!")

    for food in get_all_foods():
        display_food_info(food)
