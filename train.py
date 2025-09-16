import os
from pathlib import Path
import time
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
import matplotlib.pyplot as plt
from torch.cuda.amp import autocast, GradScaler

from data.dataloader import load_seedling_dataset
from models.nas import NASController
from impactx.loss import IMPACTXLoss

def train_model(model, train_loader, val_loader,
                num_epochs=50, use_impactx=False,
                device='cuda', model_name='model',
                save_dir='result',
                impactx_k_interval: int = 4,
                impactx_lambda: float = 0.01,
                use_amp: bool = True,
                clip_grad_norm: float = 1.0):
    """
    Train a model with or without IMPACTX
    
    Args:
        model: Model to train
        train_loader: DataLoader for training data
        val_loader: DataLoader for validation data
        num_epochs: Number of epochs to train for
        use_impactx: Whether to use IMPACTX loss
        device: Device to train on ('cuda' or 'cpu')
        model_name: Name for saving the model
        save_dir: Directory to save results
        
    Returns:
        Trained model and training history
    """
    # Create save directory if it doesn't exist
    os.makedirs(save_dir, exist_ok=True)
    
    # Initialize loss and optimizer
    criterion = nn.CrossEntropyLoss()
    if use_impactx:
        # Lighter weight and periodic attribution for stability/speed
        impactx_criterion = IMPACTXLoss(
            model,
            criterion,
            attribution_method='gradcam',
            lambda_impact=impactx_lambda,
            k_interval=impactx_k_interval,
        )
    # Lower LR for IMPACTX runs
    lr = 1e-5 if use_impactx else 1e-4
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scaler = GradScaler(enabled=use_amp and (str(device).startswith('cuda')))
    
    # For early stopping
    best_val_acc = 0.0
    patience = 5
    patience_counter = 0
    
    # For tracking metrics
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
        'val_f1': [],
        'impactx_loss': [] if use_impactx else None
    }
    
    # Training loop
    for epoch in range(num_epochs):
        print(f"Epoch {epoch+1}/{num_epochs}")
        print('-' * 10)
        
        # Training phase
        model.train()
        running_loss = 0.0
        running_base_loss = 0.0
        running_impactx_loss = 0.0
        running_corrects = 0
        total = 0
        
        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            # Zero the parameter gradients
            optimizer.zero_grad()
            
            # Forward pass
            if scaler.is_enabled():
                with autocast():
                    outputs = model(inputs)
                    # Compute loss
                    if use_impactx:
                        loss, base_loss, impactx_loss = impactx_criterion(outputs, labels, inputs)
                    else:
                        loss = criterion(outputs, labels)
            else:
                outputs = model(inputs)
                if use_impactx:
                    loss, base_loss, impactx_loss = impactx_criterion(outputs, labels, inputs)
                else:
                    loss = criterion(outputs, labels)
            
            # Backward pass and optimize
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                if use_impactx and clip_grad_norm is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if use_impactx and clip_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
                optimizer.step()

            if use_impactx:
                running_base_loss += base_loss.item() * inputs.size(0)
                running_impactx_loss += impactx_loss.item() * inputs.size(0)
            
            # Statistics
            running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            running_corrects += torch.sum(preds == labels).item()
            total += labels.size(0)
        
        # Calculate training metrics
        epoch_loss = running_loss / len(train_loader.dataset)
        epoch_acc = running_corrects / total
        
        print(f'Training Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')
        
        # Store training metrics
        history['train_loss'].append(epoch_loss)
        history['train_acc'].append(epoch_acc)
        if use_impactx:
            epoch_impactx_loss = running_impactx_loss / len(train_loader.dataset)
            history['impactx_loss'].append(epoch_impactx_loss)
            print(f'Base Loss: {running_base_loss / len(train_loader.dataset):.4f} '
                  f'IMPACTX Loss: {epoch_impactx_loss:.4f}')
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_corrects = 0
        total = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)
                
                # Forward pass
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                # Statistics
                val_loss += loss.item() * inputs.size(0)
                _, preds = torch.max(outputs, 1)
                val_corrects += torch.sum(preds == labels).item()
                total += labels.size(0)
                
                # Store predictions and labels for F1 score
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        # Calculate validation metrics
        epoch_val_loss = val_loss / len(val_loader.dataset)
        epoch_val_acc = val_corrects / total
        epoch_val_f1 = f1_score(all_labels, all_preds, average='weighted')
        
        print(f'Validation Loss: {epoch_val_loss:.4f} Acc: {epoch_val_acc:.4f} F1: {epoch_val_f1:.4f}')
        
        # Store validation metrics
        history['val_loss'].append(epoch_val_loss)
        history['val_acc'].append(epoch_val_acc)
        history['val_f1'].append(epoch_val_f1)
        
        # Check for early stopping
        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            patience_counter = 0
            
            # Save the model
            model_path = os.path.join(save_dir, f'{model_name}{"_impactx" if use_impactx else ""}_best.pth')
            torch.save(model.state_dict(), model_path)
            print(f'Model saved to {model_path}')
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f'Early stopping triggered after {epoch+1} epochs')
                break
                
        print()
    
    # Save training history
    history_path = os.path.join(save_dir, f'{model_name}{"_impactx" if use_impactx else ""}_history.npy')
    np.save(history_path, history)
    
    # Plot training curves
    plot_training_curves(history, model_name, use_impactx, save_dir)
    
    # Load best model
    model_path = os.path.join(save_dir, f'{model_name}{"_impactx" if use_impactx else ""}_best.pth')
    model.load_state_dict(torch.load(model_path, map_location=device))
    
    return model, history

def plot_training_curves(history, model_name, use_impactx, save_dir):
    """Plot and save training curves"""
    plt.figure(figsize=(12, 4))
    
    # Plot accuracy
    plt.subplot(1, 2, 1)
    plt.plot(history['train_acc'], label='Train Accuracy')
    plt.plot(history['val_acc'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    # Plot loss
    plt.subplot(1, 2, 2)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Validation Loss')
    if use_impactx and history['impactx_loss'] is not None:
        plt.plot(history['impactx_loss'], label='IMPACTX Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'{model_name}{"_impactx" if use_impactx else ""}_curves.png'))
    plt.close()

def main():
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load dataset
    # Use repository-local dataset path (handles Windows paths and spaces)
    repo_root = Path(__file__).resolve().parent
    data_dir = repo_root / 'seedling dataset'
    train_loader, val_loader, test_loader, num_classes, class_names = load_seedling_dataset(data_dir)
    print(f"Dataset loaded with {num_classes} classes: {class_names}")
    
    # Perform architecture search
    nas_controller = NASController(num_classes, device)
    architectures = nas_controller.search(train_loader, val_loader, search_epochs=5)
    
    # Create results directory
    os.makedirs('result', exist_ok=True)
    
    # Train each discovered architecture with and without IMPACTX
    for name, model in architectures:
        print(f"\nTraining {name} without IMPACTX")
        model_without_impactx, _ = train_model(
            model, train_loader, val_loader,
            use_impactx=False, device=device,
            model_name=name
        )
        
        print(f"\nTraining {name} with IMPACTX")
        # Create a new instance of the model for training with IMPACTX
        model_with_impactx = type(model)(num_classes).to(device)
        model_with_impactx.load_state_dict(model.state_dict())  # Copy weights
        model_with_impactx, _ = train_model(
            model_with_impactx, train_loader, val_loader,
            use_impactx=True, device=device,
            model_name=name,
            impactx_k_interval=4,
            impactx_lambda=0.01,
            use_amp=True,
            clip_grad_norm=1.0,
        )

if __name__ == "__main__":
    main()