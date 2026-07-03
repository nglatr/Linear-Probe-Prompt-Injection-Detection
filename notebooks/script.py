import os
import nbformat

def fix_notebook_widgets():
    # Pobierz wszystkie pliki .ipynb w bieżącym folderze
    notebook_files = [f for f in os.listdir('.') if f.endswith('.ipynb')]
    
    if not notebook_files:
        print("Nie znaleziono żadnych plików .ipynb w tym folderze.")
        return

    print(f"Znaleziono {len(notebook_files)} plików do sprawdzenia...\n")

    for file_name in notebook_files:
        try:
            # Wczytaj notebook przy użyciu nbformat
            with open(file_name, 'r', encoding='utf-8') as f:
                nb = nbformat.read(f, as_version=4)
            
            # Sprawdź, czy klucz 'widgets' istnieje w metadanych i go usuń
            if 'widgets' in nb.metadata:
                del nb.metadata['widgets']
                
                # Zapisz poprawiony plik z powrotem na dysk
                with open(file_name, 'w', encoding='utf-8') as f:
                    nbformat.write(nb, f)
                print(f"✓ Naprawiono: {file_name} (usunięto błędne metadane widgetów)")
            else:
                print(f"• Pominięto: {file_name} (plik nie zawierał sekcji 'widgets')")
                
        except Exception as e:
            print(f"✗ Błąd podczas przetwarzania pliku {file_name}: {e}")

if __name__ == "__main__":
    fix_notebook_widgets()