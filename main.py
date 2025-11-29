from args import get_args
import torch
import os
import pandas as pd
from datasets import LungDataset
from torch.utils.data import DataLoader
from models import MyModel
from trainer import train_model

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def main():
    # 1. We need some arguments
    args = get_args()

    # 2. Iterate among the folds
    for fold in range(5):
        print('Training fold: ', fold)

        train_set = pd.read_csv(os.path.join(args.csv_dir, 'fold_{}_train.csv'.format(str(fold))))
        val_set = pd.read_csv(os.path.join(args.csv_dir, 'fold_{}_val.csv'.format(str(fold))))

        # 3. Preparing datasets
        train_dataset = LungDataset(train_set)
        val_dataset = LungDataset(val_set)

        # 4. Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                                  num_workers=0, pin_memory=torch.cuda.is_available())
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                                num_workers=0, pin_memory=torch.cuda.is_available())

        # 5. Initializing the model
        model = MyModel(args.backbone).to(device)

        # 6. Train the model
        train_model(model, train_loader, val_loader, fold)


if __name__ == '__main__':
    main()