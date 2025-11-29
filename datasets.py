from torch.utils.data import Dataset
import torch
import numpy as np
import cv2

def read_image(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to load image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Resizing
    img = cv2.resize(img, (224, 224))

    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))
    return img

class LungDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        img = read_image(self.dataset['Path'].iloc[index])
        label = self.dataset['Label'].iloc[index]
        img = torch.from_numpy(img)

        return {
            'img': img,
            'label': torch.tensor(label, dtype=torch.long)
        }