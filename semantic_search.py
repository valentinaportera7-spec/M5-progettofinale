
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from knowledge import load_knowledge


# Modello per trasformare le frasi in vettori numerici
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

_model = None
_food_embeddings = None
_food_labels = None


def load_semantic_model():
    """Carica il modello linguistico una sola volta."""
    global _model

    if _model is None:
        print("Caricamento modello semantico...")
        _model = SentenceTransformer(MODEL_NAME)

    return _model


def prepare_food_embeddings():
    """Crea gli embeddings dei piatti presenti nel database."""
    global _food_embeddings, _food_labels

    if _food_embeddings is not None:
        return

    database = load_knowledge()
    _food_labels = list(database.keys())

    descriptions = []

    for label in _food_labels:
        food = database[label]

        text = (
            food["name_it"] + ". " +
            food["description"] + ". Ingredienti: " +
            ", ".join(food["ingredients"])
        )

        descriptions.append(text)

    model = load_semantic_model()

    _food_embeddings = model.encode(
        descriptions,
        convert_to_numpy=True
    )


def search_food(query, top_k=3):
    """Cerca i piatti più pertinenti a una richiesta."""

    prepare_food_embeddings()

    model = load_semantic_model()

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True
    )

    similarities = cosine_similarity(
        query_embedding,
        _food_embeddings
    )[0]

    results = []

    best_indices = similarities.argsort()[::-1][:top_k]

    for index in best_indices:
        results.append({
            "label": _food_labels[index],
            "similarity": float(similarities[index])
        })

    return results


if __name__ == "__main__":

    user_query = input(
        "Che tipo di piatto stai cercando? "
    )

    results = search_food(user_query)

    print("\n--- RISULTATI CHEFBOT ---")

    for result in results:
        print(
            result["label"],
            "- Similarità:",
            round(result["similarity"], 3)
        )
