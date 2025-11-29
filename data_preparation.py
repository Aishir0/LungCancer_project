import os
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold

class_map = {
    'lung_n': 0,
    'lung_aca': 1,
    'lung_scc': 2
}

metadata = pd.DataFrame(columns=["Name", "Path", "Label"])

main_dir = r"data/lung"
'''
for folder_name, label in class_map.items():
    folder_path = os.path.join(main_dir, folder_name)
    for image in os.listdir(folder_path):
        image_path = os.path.join(folder_path, image)
        metadata = metadata._append({
            "Name": image,
            "Path": image_path,
            "Label": label
        }, ignore_index=True)

metadata.to_csv("metadata.csv", index=False)
'''

metadata = pd.read_csv("metadata.csv")

train_val_data, test_data = train_test_split(metadata, test_size=0.2,
                                             stratify=metadata["Label"])

skf = StratifiedKFold(n_splits=5, shuffle=True)

os.makedirs("data/CSVs", exist_ok=True)
test_data.to_csv("data/CSVs/test.csv", index=False)

for fold, (train_idx, val_idx) in enumerate(skf.split(train_val_data, train_val_data["Label"])):
    train_fold = train_val_data.iloc[train_idx]
    val_fold = train_val_data.iloc[val_idx]

    train_fold.to_csv(f"data/CSVs/fold_{fold}_train.csv", index=False)
    val_fold.to_csv(f"data/CSVs/fold_{fold}_val.csv", index=False)
