from lib.model import SimpleNN
from lib.preprocess import KWheatDataSet1

from torch.utils.data import DataLoader, Subset
import torch
import torch.optim as optim
import torch.nn as nn

from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score, r2_score

dataSet = KWheatDataSet1('./input/K-wheat_S562.vcf', './input/phenotype.txt', 'HD18')
print(dataSet[0][0].shape, dataSet[0][1].shape)


kfold = KFold(n_splits=5, shuffle=True)
results = {}
for fold, (train_idx, val_idx) in enumerate(kfold.split(dataSet)):
    print(f'FOLD {fold}')
    print('--------------------------------')

    # Sample elements randomly from a given list of indices, without replacement.
    train_subsampler = Subset(dataSet, train_idx)
    val_subsampler = Subset(dataSet, val_idx)

    # Define data loaders for training and validation
    train_loader = DataLoader(train_subsampler, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_subsampler, batch_size=16, shuffle=False)

    # Initialize the model, loss function, and optimizer
    model = SimpleNN()
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(3):
        model.train()
        for batchIDX, batch in enumerate(train_loader):
            inputs, targets = batch

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            #print(batchIDX, loss.item())
            #print(inputs.shape, targets.shape)
        # Validation loop
        model.eval()
        val_loss = 0.0
        y_true = []
        y_pred = []
        with torch.no_grad():
            for batch in val_loader:
                inputs, targets = batch
                
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                val_loss += loss.item()
                y_true.extend(targets.numpy())
                y_pred.extend(outputs.numpy())
        
        val_loss /= len(val_loader)
        r2 = r2_score(y_true, y_pred)
        print(f'Epoch {epoch+1}, Val Loss: {val_loss}, R2 Score: {r2}')
        
    results[fold] = (val_loss, r2)
    torch.save({'model': model,}, f'./save/model_{fold}.pt')