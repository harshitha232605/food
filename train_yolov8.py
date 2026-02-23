import os
import yaml
from ultralytics import YOLO
import argparse
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt


# =========================
# YOUR 30 CLASSES
# =========================
CLASS_NAMES = [
    "apple", "banana", "blue berry", "bread", "brinjal", "butter",
    "cabbage", "capsicum", "carrot", "cheese", "chicken", "chocolate",
    "corn", "cucumber", "egg", "flour", "fresh cream", "ginger",
    "green beans", "green chilly", "green leaves", "lemon", "meat",
    "milk", "mushroom", "potato", "shrimp", "stawberry",
    "sweet potato", "tomato"
]


# =========================
# TRAIN FUNCTION
# =========================
def train_yolov8(data_yaml, epochs=100, imgsz=640, batch_size=16,
                 weights='yolov8n.pt',
                 project='Fridge_to_Recipe',
                 name='exp',
                 device='cpu'):

    if not os.path.exists(data_yaml):
        raise FileNotFoundError(f"data.yaml not found at {data_yaml}")

    print("\n📦 Classes:")
    for i, cls in enumerate(CLASS_NAMES):
        print(f"{i}: {cls}")

    model = YOLO(weights)

    print("\n🚀 Starting Training...\n")

    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch_size,
        project=project,
        name=name,
        device=device,
        save=True,
        exist_ok=True,
        verbose=True
    )

    print("\n✅ Training Completed!")

    # =========================
    # GET ACTUAL SAVE DIRECTORY
    # =========================
    save_dir = Path(results.save_dir)
    print(f"\n📁 Training files saved at: {save_dir}")

    best_model_path = save_dir / "weights" / "best.pt"
    last_model_path = save_dir / "weights" / "last.pt"

    # =========================
    # CHECK MODEL FILES
    # =========================
    if best_model_path.exists():
        print(f"\n🎯 Best model saved at: {best_model_path}")
    else:
        print("\n⚠️ best.pt not found!")

    if last_model_path.exists():
        print(f"📌 Last model saved at: {last_model_path}")

    # =========================
    # FIND METRICS FILE
    # =========================
    results_csv = save_dir / "results.csv"
    results_xls = save_dir / "metrics_plots" / "training_metrics.xls"

    if results_csv.exists():
        df = pd.read_csv(results_csv)
        print("\n📊 Using results.csv for graphs")

    elif results_xls.exists():
        df = pd.read_excel(results_xls)
        print("\n📊 Using training_metrics.xls for graphs")

    else:
        print("\n⚠️ No metrics file found. Graph not generated.")
        return results

    # =========================
    # GENERATE GRAPHS
    # =========================
    plt.figure(figsize=(12, 8))

    for column in df.columns:
        if "map" in column.lower() or "precision" in column.lower() or "recall" in column.lower():
            plt.plot(df[column], label=column)

    plt.title("Training Metrics")
    plt.xlabel("Epoch")
    plt.ylabel("Score")
    plt.legend()
    plt.grid()

    graph_path = save_dir / "training_graph.png"
    plt.savefig(graph_path)
    plt.close()

    print(f"📈 Graph saved at: {graph_path}")

    return results


# =========================
# ANALYZE FUNCTION
# =========================
def analyze(project='Fridge_to_Recipe', name='exp'):

    save_dir = Path(project) / name
    print(f"\n📁 Checking folder: {save_dir}")

    results_csv = save_dir / "results.csv"
    results_xls = save_dir / "metrics_plots" / "training_metrics.xls"

    if results_csv.exists():
        df = pd.read_csv(results_csv)
    elif results_xls.exists():
        df = pd.read_excel(results_xls)
    else:
        print("❌ No metrics file found!")
        return

    print("\n📊 Best Results Summary:\n")

    for column in df.columns:
        if "map" in column.lower():
            print(f"Best {column}: {df[column].max():.4f}")
        if "precision" in column.lower():
            print(f"Best {column}: {df[column].max():.4f}")
        if "recall" in column.lower():
            print(f"Best {column}: {df[column].max():.4f}")


# =========================
# MAIN
# =========================
if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument('--data-yaml', type=str, default="./Dataset/data.yaml")
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--img-size', type=int, default=640)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--weights', type=str, default='yolov8n.pt')
    parser.add_argument('--project', type=str, default='Fridge_to_Recipe')
    parser.add_argument('--name', type=str, default='exp')
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--analyze', action='store_true')

    args = parser.parse_args()

    if args.analyze:
        analyze(args.project, args.name)
    else:
        train_yolov8(
            data_yaml=args.data_yaml,
            epochs=args.epochs,
            imgsz=args.img_size,
            batch_size=args.batch_size,
            weights=args.weights,
            project=args.project,
            name=args.name,
            device=args.device
        )
