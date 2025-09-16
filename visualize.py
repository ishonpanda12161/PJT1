import os
from pathlib import Path
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import torchvision.transforms as transforms
from torchvision.utils import make_grid

from data.dataloader import load_seedling_dataset
from impactx.attribution import GradCAM, IntegratedGradients

def visualize_attributions(model, test_loader, device, class_names, model_name, 
                           num_images_per_class=10, save_dir='result/visualizations'):
    """
    Visualize attributions (heatmaps) for model predictions
    
    Args:
        model: Model to visualize
        test_loader: DataLoader for test data
        device: Device to run on ('cuda' or 'cpu')
        class_names: List of class names
        model_name: Name of the model (for saving results)
        num_images_per_class: Number of images to visualize per class
        save_dir: Directory to save visualizations
    """
    # Create save directory if it doesn't exist
    os.makedirs(save_dir, exist_ok=True)
    
    # Set model to evaluation mode
    model.eval()
    
    # Initialize attribution methods
    gradcam = GradCAM(model)
    ig = IntegratedGradients(model)
    
    # Collect images per class
    class_images = {i: [] for i in range(len(class_names))}
    class_counts = {i: 0 for i in range(len(class_names))}
    
    # Collect images
    for inputs, labels in test_loader:
        for img, label in zip(inputs, labels):
            label_idx = label.item()
            if class_counts[label_idx] < num_images_per_class:
                class_images[label_idx].append(img.unsqueeze(0))
                class_counts[label_idx] += 1
        
        # Check if we have enough images for each class
        if all(count >= num_images_per_class for count in class_counts.values()):
            break
    
    # Process each class
    for class_idx, images in class_images.items():
        if not images:
            continue
            
        print(f"Generating visualizations for class {class_names[class_idx]}")
        
        # Create figure for this class
        fig, axs = plt.subplots(len(images), 3, figsize=(12, len(images) * 4))
        
        for i, img_tensor in enumerate(images):
            img_tensor = img_tensor.to(device)
            
            # Get model prediction
            with torch.no_grad():
                output = model(img_tensor)
                pred = torch.argmax(output, dim=1).item()
                prob = torch.softmax(output, dim=1)[0, pred].item()
            
            # Generate attribution maps
            gradcam_map = gradcam.attribute(img_tensor, target_class=torch.tensor([class_idx]).to(device))
            ig_map = ig.attribute(img_tensor, target_class=torch.tensor([class_idx]).to(device))
            
            # Denormalize image for display
            mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            img_display = img_tensor.cpu() * std + mean
            img_display = img_display.squeeze().permute(1, 2, 0).numpy()
            img_display = np.clip(img_display, 0, 1)
            
            # Get attribution maps for display
            gradcam_display = gradcam_map.squeeze().cpu().numpy()
            ig_display = ig_map.squeeze().cpu().numpy()
            
            # Display images
            if len(images) == 1:
                ax_row = axs
            else:
                ax_row = axs[i]
            
            # Original image
            ax_row[0].imshow(img_display)
            ax_row[0].set_title(f"Original: {class_names[class_idx]}\nPredicted: {class_names[pred]} ({prob:.2f})")
            ax_row[0].axis('off')
            
            # Grad-CAM
            ax_row[1].imshow(img_display)
            ax_row[1].imshow(gradcam_display, cmap='jet', alpha=0.5)
            ax_row[1].set_title("Grad-CAM")
            ax_row[1].axis('off')
            
            # Integrated Gradients
            ax_row[2].imshow(img_display)
            ax_row[2].imshow(ig_display, cmap='jet', alpha=0.5)
            ax_row[2].set_title("Integrated Gradients")
            ax_row[2].axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'{model_name}_class_{class_names[class_idx]}.png'))
        plt.close(fig)

def compare_attributions(standard_model, impactx_model, test_loader, device, class_names, 
                         model_base_name, num_images=10, save_dir='result/comparisons'):
    """
    Compare attributions between standard and IMPACTX models
    
    Args:
        standard_model: Model trained without IMPACTX
        impactx_model: Model trained with IMPACTX
        test_loader: DataLoader for test data
        device: Device to run on ('cuda' or 'cpu')
        class_names: List of class names
        model_base_name: Base name of the model
        num_images: Number of images to compare
        save_dir: Directory to save comparisons
    """
    # Create save directory if it doesn't exist
    os.makedirs(save_dir, exist_ok=True)
    
    # Set models to evaluation mode
    standard_model.eval()
    impactx_model.eval()
    
    # Initialize attribution methods
    std_gradcam = GradCAM(standard_model)
    imp_gradcam = GradCAM(impactx_model)
    
    # Collect random correct predictions
    correct_images = []
    correct_labels = []
    
    # Get some test images
    for inputs, labels in test_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        
        # Get predictions from both models
        with torch.no_grad():
            std_output = standard_model(inputs)
            imp_output = impactx_model(inputs)
            std_preds = torch.argmax(std_output, dim=1)
            imp_preds = torch.argmax(imp_output, dim=1)
        
        # Find images that both models predict correctly
        correct_mask = (std_preds == labels) & (imp_preds == labels)
        
        if correct_mask.any():
            correct_indices = torch.where(correct_mask)[0]
            for idx in correct_indices:
                correct_images.append(inputs[idx].unsqueeze(0))
                correct_labels.append(labels[idx].item())
                
                if len(correct_images) >= num_images:
                    break
        
        if len(correct_images) >= num_images:
            break
    
    # Create comparison visualizations
    for i, (img_tensor, label) in enumerate(zip(correct_images, correct_labels)):
        # Get attribution maps
        std_map = std_gradcam.attribute(img_tensor, target_class=torch.tensor([label]).to(device))
        imp_map = imp_gradcam.attribute(img_tensor, target_class=torch.tensor([label]).to(device))
        
        # Denormalize image for display
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        img_display = img_tensor.cpu() * std + mean
        img_display = img_display.squeeze().permute(1, 2, 0).numpy()
        img_display = np.clip(img_display, 0, 1)
        
        # Get attribution maps for display
        std_display = std_map.squeeze().cpu().numpy()
        imp_display = imp_map.squeeze().cpu().numpy()
        
        # Create figure
        fig, axs = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original image
        axs[0].imshow(img_display)
        axs[0].set_title(f"Original: {class_names[label]}")
        axs[0].axis('off')
        
        # Standard model attribution
        axs[1].imshow(img_display)
        axs[1].imshow(std_display, cmap='jet', alpha=0.5)
        axs[1].set_title("Standard Model Attribution")
        axs[1].axis('off')
        
        # IMPACTX model attribution
        axs[2].imshow(img_display)
        axs[2].imshow(imp_display, cmap='jet', alpha=0.5)
        axs[2].set_title("IMPACTX Model Attribution")
        axs[2].axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'{model_base_name}_comparison_{i}.png'))
        plt.close(fig)

def main():
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load dataset
    repo_root = Path(__file__).resolve().parent
    data_dir = repo_root / 'seedling dataset'
    _, _, test_loader, num_classes, class_names = load_seedling_dataset(data_dir)
    
    # Create results directory
    os.makedirs('result/visualizations', exist_ok=True)
    os.makedirs('result/comparisons', exist_ok=True)
    
    # List of models to visualize (update with your models)
    model_variants = ['NAS_Best', 'NAS_CNN', 'NAS_Hybrid']
    
    # Visualize attributions for each model
    for model_name in model_variants:
        for use_impactx in [False, True]:
            suffix = "_impactx" if use_impactx else ""
            full_name = f"{model_name}{suffix}"
            
            # Load model
            model_path = os.path.join('result', f'{model_name}{suffix}_best.pth')
            
            # Import dynamically to avoid circular imports
            from models.nas import SearchableModel
            model = SearchableModel(num_classes).to(device)
            model.load_state_dict(torch.load(model_path, map_location=device))
            
            # Visualize attributions
            print(f"\nVisualizing attributions for {full_name}")
            visualize_attributions(model, test_loader, device, class_names, full_name)
    
    # Compare attributions between standard and IMPACTX models
    for model_name in model_variants:
        # Load standard model
        std_model_path = os.path.join('result', f'{model_name}_best.pth')
        from models.nas import SearchableModel
        std_model = SearchableModel(num_classes).to(device)
        std_model.load_state_dict(torch.load(std_model_path, map_location=device))
        
        # Load IMPACTX model
        imp_model_path = os.path.join('result', f'{model_name}_impactx_best.pth')
        imp_model = SearchableModel(num_classes).to(device)
        imp_model.load_state_dict(torch.load(imp_model_path, map_location=device))
        
        # Compare attributions
        print(f"\nComparing attributions for {model_name}")
        compare_attributions(std_model, imp_model, test_loader, device, class_names, model_name)

if __name__ == "__main__":
    main()