import os
import json
import pickle
import torch
import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
import matplotlib.pyplot as plt

from args import get_args
from datasets import LungDataset
from torch.utils.data import DataLoader
from models import MyModel


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def plot_confusion_matrix(cm, classes, save_path):
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion Matrix")
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)

    thresh = cm.max() / 2.
    for i, row in enumerate(cm):
        for j, val in enumerate(row):
            plt.text(j, i, format(val, "d"),
                     horizontalalignment="center",
                     color="white" if val > thresh else "black")

    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def evaluate_fold(fold, args, test_df):
    print(f"\n=== Evaluating fold {fold} ===")

    # Load session info
    session_file = os.path.join(args.out_dir, f"session_fold_{fold}.pkl")
    if not os.path.exists(session_file):
        print(f"Skipping fold {fold}, no session file found.")
        return None

    with open(session_file, "rb") as f:
        session_info = pickle.load(f)

    best_model_path = session_info["model_path"]
    print("Loading model:", best_model_path)

    # Load model
    model = MyModel(args.backbone).to(device)
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    model.eval()

    # Prepare test dataset
    test_dataset = LungDataset(test_df)
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    all_preds = []
    all_targets = []

    # Evaluation loop
    with torch.no_grad():
        for batch in test_loader:
            imgs = batch["img"].to(device)
            labels = batch["label"].to(device)

            outputs = model(imgs)
            preds = torch.argmax(outputs, dim=1)

            all_preds.append(preds.cpu())
            all_targets.append(labels.cpu())

    all_preds = torch.cat(all_preds).numpy()
    all_targets = torch.cat(all_targets).numpy()

    # Metrics
    acc = accuracy_score(all_targets, all_preds)
    ba = balanced_accuracy_score(all_targets, all_preds)
    precision = precision_score(all_targets, all_preds, average="macro")
    recall = recall_score(all_targets, all_preds, average="macro")
    f1_macro = f1_score(all_targets, all_preds, average="macro")
    f1_per_class = f1_score(all_targets, all_preds, average=None)

    cm = confusion_matrix(all_targets, all_preds)

    # Save confusion matrix image
    cm_path = os.path.join(args.out_dir, f"fold_{fold}_confusion_matrix.png")
    plot_confusion_matrix(
        cm,
        classes=["lung_n", "lung_aca", "lung_scc"],
        save_path=cm_path
    )

    return {
        "fold": fold,
        "model_path": best_model_path,
        "accuracy": acc,
        "balanced_accuracy": ba,
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1_macro,
        "f1_per_class": f1_per_class.tolist(),
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_path": cm_path
    }


def main():
    args = get_args()

    # Load test CSV
    test_csv_path = os.path.join(args.csv_dir, "test.csv")
    test_df = pd.read_csv(test_csv_path)

    results = []

    for fold in range(5):
        fold_result = evaluate_fold(fold, args, test_df)
        if fold_result:
            results.append(fold_result)

    # Save results summary
    summary_csv = os.path.join(args.out_dir, "evaluation_summary.csv")
    summary_df = pd.DataFrame(results)
    summary_df.to_csv(summary_csv, index=False)

    # Save info sheet
    info_json = os.path.join(args.out_dir, "evaluation_info.json")
    with open(info_json, "w") as f:
        json.dump(results, f, indent=4)

    print("\nEvaluation complete.")
    print("Summary saved to:", summary_csv)
    print("Info sheet saved to:", info_json)


if __name__ == "__main__":
    main()