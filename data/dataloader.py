import os
import os
import torch
import numpy as np
from torchvision import datasets
from torch.utils.data import DataLoader, random_split
from .preprocessing import get_transforms

def load_seedling_dataset(data_dir, batch_size=32):
    """
    Load the Seedling dataset and create train, val, and test dataloaders
    
    Args:
        data_dir: Path to the dataset
        batch_size: Batch size for dataloaders
    
    Returns:
        train_loader, val_loader, test_loader: DataLoader objects
        num_classes: Number of classes in the dataset
        class_names: List of class names
    """
    # Load dataset with training transforms
    train_transform = get_transforms(train=True)
    val_transform = get_transforms(train=False)
    
    # Ensure path is a string (handles pathlib.Path and spaces in folder names)
    data_dir = str(data_dir)
    full_dataset = datasets.ImageFolder(root=data_dir, transform=train_transform)
    
    # Get class names
    class_names = full_dataset.classes
    num_classes = len(class_names)
    
    # Calculate splits
    total_size = len(full_dataset)
    train_size = int(0.7 * total_size)
    val_size = int(0.15 * total_size) 
    test_size = total_size - train_size - val_size
    
    # Split dataset
    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset, 
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    # Apply correct transforms to validation and test sets
    val_dataset.dataset.transform = val_transform
    test_dataset.dataset.transform = val_transform
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0 if os.name == 'nt' else 4,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0 if os.name == 'nt' else 4,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0 if os.name == 'nt' else 4,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader, num_classes, class_names