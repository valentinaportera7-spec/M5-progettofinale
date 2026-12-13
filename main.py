
import os
import sys
import subprocess


def main():

    # Cartella principale del progetto
    base_dir = os.path.dirname(os.path.abspath(__file__))

    # File dell'interfaccia
    app_path = os.path.join(base_dir, "app.py")

    # Verifica che l'interfaccia esista
    if not os.path.exists(app_path):
        print("Errore: il file app.py non è stato trovato.")
        return

    print("=" * 40)
    print("          WELCOME TO CHEFBOT")
    print("=" * 40)
    print("Avvio dell'assistente intelligente...")
    print("Preparazione dell'interfaccia grafica...")

    # Avvio dell'applicazione Streamlit
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        app_path
    ]

    try:
        subprocess.run(command, cwd=base_dir, check=True)

    except FileNotFoundError:
        print("Errore: Python non è stato trovato.")

    except subprocess.CalledProcessError as error:
        print("Errore durante l'avvio di ChefBot:", error)


if __name__ == "__main__":
    main()
