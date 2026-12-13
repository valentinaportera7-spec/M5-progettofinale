
import os
import json
import streamlit as st
import tensorflow as tf
import numpy as np

from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from knowledge import get_food_info
from semantic_search import search_food


# ==========================================
# 1. CONFIGURAZIONE
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "chefbot_model.keras"
)

CLASSES_PATH = os.path.join(
    BASE_DIR, "models", "classes.json"
)


st.set_page_config(
    page_title="ChefBot",
    page_icon="🍽️",
    layout="centered"
)


# ==========================================
# 2. CARICAMENTO MODELLO
# ==========================================

@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):
        return None

    return tf.keras.models.load_model(MODEL_PATH)


@st.cache_data
def load_classes():

    if not os.path.exists(CLASSES_PATH):
        return []

    with open(CLASSES_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


# ==========================================
# 3. RICONOSCIMENTO IMMAGINI
# ==========================================

def predict_food(image, model, classes):

    image = image.convert("RGB")
    image = image.resize((160, 160))

    image_array = np.array(image, dtype=np.float32)
    image_array = preprocess_input(image_array)

    image_array = np.expand_dims(image_array, axis=0)

    predictions = model.predict(image_array, verbose=0)[0]

    # Individua le 3 categorie con punteggio più alto
    top_3_indices = np.argsort(predictions)[-3:][::-1]

    top_3 = [
        {
            "piatto": classes[i],
            "confidenza": float(predictions[i]) * 100
        }
        for i in top_3_indices
    ]

    # Individua la categoria principale
    predicted_index = int(np.argmax(predictions))

    label = classes[predicted_index]
    confidence = float(predictions[predicted_index])

    return label, confidence, top_3


# ==========================================
# 4. INTERFACCIA PRINCIPALE
# ==========================================

def main():

    st.title("🍽️ ChefBot")

    st.subheader("Il tuo assistente intelligente per il cibo")

    st.write(
        "Carica una fotografia di un piatto oppure "
        "descrivi cosa vorresti mangiare."
    )

    st.divider()

    # Riconoscimento fotografico

    st.header("📸 Riconosci un piatto")

    uploaded_file = st.file_uploader(
        "Carica una fotografia",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file)

        st.image(
            image,
            caption="Immagine caricata",
            use_container_width=True
        )

        model = load_model()
        classes = load_classes()

        if model is None or not classes:

            st.warning(
                "Il modello non è ancora disponibile. "
                "Completa prima l'addestramento."
            )

        else:

            if st.button("Riconosci il piatto"):

                label, confidence, top_3 = predict_food(
                    image, model, classes
                )

                food = get_food_info(label)

                st.success(
                    f"Piatto riconosciuto: {food['name_it']}"
                )

                st.metric(
                    "Confidenza del modello",
                    f"{confidence * 100:.1f}%"
                )

                # Visualizzazione delle 3 previsioni

                st.subheader("Le 3 previsioni più probabili")

                for item in top_3:
                    st.write(
                        f"**{item['piatto']}** — "
                        f"{item['confidenza']:.1f}%"
                    )

                # Informazioni nutrizionali

                st.write("**Ingredienti:**")
                st.write(", ".join(food["ingredients"]))

                st.write("**Calorie per 100 g:**")
                st.write(f"{food['calories_per_100g']} kcal")

                st.write("**Descrizione:**")
                st.write(food["description"])

    st.divider()

    # ==========================================
    # 5. RICERCA SEMANTICA
    # ==========================================

    st.header("🔎 Cerca un piatto")

    query = st.text_input(
        "Che cosa ti piacerebbe mangiare?",
        placeholder="Esempio: vorrei qualcosa di dolce..."
    )

    if st.button("Cerca"):

        if query.strip():

            with st.spinner("Sto cercando i piatti..."):

                try:
                    results = search_food(query)

                    st.subheader("Risultati della ricerca")

                    for result in results:

                        food = get_food_info(result["label"])

                        st.write(
                            f"### {food['name_it']}"
                        )

                        st.write(food["description"])

                        st.write(
                            f"Similarità: "
                            f"{result['similarity']:.2f}"
                        )

                        st.divider()

                except Exception as error:

                    st.error(
                        f"Errore durante la ricerca: {error}"
                    )

        else:

            st.warning("Inserisci una descrizione.")


if __name__ == "__main__":
    main()
