import sys
import os
import time


class Colors:
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    BOLD = '\033[1m'
    END = '\033[0m'

def resource_path(relative_path):
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)

def main():
    try:
        # --- INITIALIZATION ---
        print(f"{Colors.BOLD}Initializing system...{Colors.END}", flush=True)
        time.sleep(1)

        print(f"Loading AI libraries (pandas, sklearn)...", end="", flush=True)
        import pandas as pd
        from sklearn.ensemble import RandomForestClassifier
        time.sleep(1)
        print(f" [{Colors.GREEN}DONE{Colors.END}]", flush=True)

        # --- DATA LOADING ---
        csv_file = resource_path('data.csv')
        print(f"Reading dataset from {os.path.basename(csv_file)}...", end="", flush=True)
        
        if not os.path.exists(csv_file):
            raise FileNotFoundError(f"Файл {csv_file} не найден!")

        df = pd.read_csv(csv_file)
        X = df[['Height', 'Weight', 'Shoe size']].values
        y = df['Gender'].map({'M': 'male', 'F': 'female'}).values
        time.sleep(1)
        print(f" [{Colors.GREEN}DONE{Colors.END}] ({len(df)} samples)", flush=True)

        # --- MODEL TRAINING ---
        print(f"Training Random Forest model...", end="", flush=True)
        clf = RandomForestClassifier(n_estimators=100)
        clf = clf.fit(X, y)
        time.sleep(1)
        print(f" [{Colors.BLUE}READY{Colors.END}]", flush=True)

        # --- USER INTERFACE ---
        print("\n" + f"{Colors.HEADER}{Colors.BOLD}" + "-"*30)
        print("   HUMAN PARAMETER ENTRY")
        print("-" * 30 + f"{Colors.END}")
        
        h = float(input(f"{Colors.BOLD}Height (cm): {Colors.END}"))
        w = float(input(f"{Colors.BOLD}Weight (kg): {Colors.END}"))
        s = float(input(f"{Colors.BOLD}Shoe Size (EU): {Colors.END}"))
        user_data = [[h, w, s]]

        # --- PREDICTION ---
        print(f"\n{Colors.YELLOW}Processing prediction...{Colors.END}", end="", flush=True)
        time.sleep(1)
        
        prediction = clf.predict(user_data)
        probability = clf.predict_proba(user_data)
        
        class_idx = list(clf.classes_).index(prediction[0])
        confidence = probability[0][class_idx] * 100

        res_color = Colors.BLUE if prediction[0] == 'male' else Colors.HEADER

        print("\n" + res_color + "="*30)
        print(f"RESULT: {prediction[0].upper()}")
        print(f"CONFIDENCE: {confidence:.1f}%")
        print("="*30 + Colors.END)

    except Exception as e:
        print(f"\n{Colors.RED}{Colors.BOLD}CRITICAL ERROR:{Colors.END} {Colors.RED}{e}{Colors.END}")
    
    finally:
        print(f"\n{Colors.YELLOW}Press ENTER to exit...{Colors.END}")
        input()

if __name__ == "__main__":
    main()