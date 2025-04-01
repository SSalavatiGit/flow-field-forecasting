import time

import numpy as np
import torch
import torch.nn as nn


def train_autoencoder(model, train_loader, val_loader, optimizer, epochs=100000,
                      patience=200, checkpoint_path='cae.pth', device='cpu'):
    """Reconstruction training with early stopping on the validation loss.

    The best model (lowest validation loss) is saved to checkpoint_path.
    Returns a dict with the loss history.
    """
    criterion = nn.MSELoss()
    history = {'train_loss': [], 'val_loss': []}
    best_val_loss = float('inf')
    impatience = 0

    start = time.time()
    for epoch in range(epochs):
        model.train()
        epoch_loss = []
        for batch in train_loader:
            batch = batch.to(device)

            optimizer.zero_grad()
            out = model(batch)
            loss = criterion(out, batch)
            loss.backward()
            optimizer.step()

            epoch_loss.append(loss.item())

        model.eval()
        with torch.no_grad():
            val_losses = []
            for batch in val_loader:
                batch = batch.to(device)
                val_losses.append(criterion(model(batch), batch).item())
        val_loss = float(np.mean(val_losses))

        history['train_loss'].append(float(np.mean(epoch_loss)))
        history['val_loss'].append(val_loss)

        print('Epoch {}: train {:.9f}, val {:.9f}'.format(
            epoch + 1, history['train_loss'][-1], val_loss))

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            impatience = 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            impatience += 1
            if impatience >= patience:
                print('Early stopping after {} epochs without improvement.'.format(epoch + 1))
                break

    print('Training took {:.1f} s'.format(time.time() - start))
    return history


def train_transformer(model, X_train, y_train, X_test, y_test, optimizer, epochs=10000,
                      batch_size=100, patience=100, checkpoint_path='transformer.pth',
                      device='cpu'):
    """Next-step prediction training for the latent transformer."""
    criterion = nn.MSELoss()
    history = {'train_loss': [], 'test_loss': []}
    min_test_loss = float('inf')
    impatience = 0

    for epoch in range(epochs):
        model.train()
        for i in range(0, len(X_train), batch_size):
            inputs = X_train[i:i + batch_size].to(device)
            targets = y_train[i:i + batch_size].to(device)

            output = model(inputs)
            loss = criterion(output, targets)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            test_losses = []
            for i in range(0, len(X_test), batch_size):
                inputs = X_test[i:i + batch_size].to(device)
                targets = y_test[i:i + batch_size].to(device)
                test_losses.append(criterion(model(inputs), targets).item())
        test_loss = float(np.mean(test_losses))

        history['train_loss'].append(loss.item())
        history['test_loss'].append(test_loss)

        print('Epoch [{}/{}], train {:.7f}, test {:.7f}'.format(
            epoch + 1, epochs, loss.item(), test_loss))

        if test_loss < min_test_loss:
            min_test_loss = test_loss
            impatience = 0
            torch.save({'epoch': epoch,
                        'train_loss': loss.item(),
                        'test_loss': test_loss,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict()},
                       checkpoint_path)
        else:
            impatience += 1
            if impatience >= patience:
                print('Early stopping after {} epochs without improvement.'.format(patience))
                break

    return history
