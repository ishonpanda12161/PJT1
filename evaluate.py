import os
from pathlib import Path
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score, accuracy_score

from data.dataloader import load_seedling_dataset
from impactx.attribution import GradCAM, IntegratedGradients

def evaluate_model(model, test_loader, device, class_names, model_name, save_dir='result'):
    """
    Evaluate a model on the test set
    
    Args:
        model: Model to evaluate
        test_loader: DataLoader for test data
        device: Device to evaluate on ('cuda' or 'cpu')
        class_names: List of class names
        model_name: Name of the model (for saving results)
        save_dir: Directory to save results
        
    Returns:
        Dictionary of evaluation metrics
    """
    # Create save directory if it doesn't exist
    os.makedirs(save_dir, exist_ok=True)
    
    # Set model to evaluation mode
    model.eval()
    
    # Track metrics
    all_preds = []
    all_labels = []
    
    # Evaluate
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            # Forward pass
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            
            # Store predictions and labels
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
    recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
    f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
    
    # Generate classification report
    report = classification_report(all_labels, all_preds, target_names=class_names, zero_division=0)
    
    # Generate confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    
    # Print results
    print(f"Evaluation results for {model_name}:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print("\nClassification Report:")
    print(report)
    
    # Save metrics to CSV
    metrics = {
        'Model': model_name,
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1': f1
    }
    
    metrics_df = pd.DataFrame([metrics])
    metrics_path = os.path.join(save_dir, f'{model_name}_metrics.csv')
    metrics_df.to_csv(metrics_path, index=False)
    
    # Save classification report
    report_path = os.path.join(save_dir, f'{model_name}_classification_report.txt')
    with open(report_path, 'w') as f:
        f.write(report)
    
    # Plot confusion matrix
    plt.figure(figsize=(10, 8))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title(f'Confusion Matrix - {model_name}')
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45)
    plt.yticks(tick_marks, class_names)
    
    # Add labels to each cell
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                     horizontalalignment="center",
                     color="white" if cm[i, j] > thresh else "black")
    
    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.savefig(os.path.join(save_dir, f'{model_name}_confusion_matrix.png'))
    plt.close()
    
    return metrics

def main():
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load dataset
    repo_root = Path(__file__).resolve().parent
    data_dir = repo_root / 'seedling dataset'
    _, _, test_loader, num_classes, class_names = load_seedling_dataset(data_dir)
    
    # Create results directory
    os.makedirs('result', exist_ok=True)
    
    # List of models to evaluate (update with your models)
    model_variants = ['NAS_Best', 'NAS_CNN', 'NAS_Hybrid']
    
    # Results collector
    all_metrics = []
    
    # Evaluate each model with and without IMPACTX
    for model_name in model_variants:
        for use_impactx in [False, True]:
            suffix = "_impactx" if use_impactx else ""
            full_name = f"{model_name}{suffix}"
            
            # Load model
            model_path = os.path.join('result', f'{model_name}{suffix}_best.pth')
            
            # Import dynamically from models.nas to avoid circular imports
            from models.nas import SearchableModel
            model = SearchableModel(num_classes).to(device)
            model.load_state_dict(torch.load(model_path, map_location=device))
            
            # Evaluate model
            print(f"\nEvaluating {full_name}")
            metrics = evaluate_model(model, test_loader, device, class_names, full_name)
            
            # Add to metrics collection
            all_metrics.append(metrics)
    
    # Combine all metrics into a single CSV
    all_metrics_df = pd.DataFrame(all_metrics)
    all_metrics_df.to_csv(os.path.join('result', 'all_models_metrics.csv'), index=False)
    
    # Generate comparison plots
    plot_model_comparisons(all_metrics_df)

def plot_model_comparisons(metrics_df):
    """Generate comparison plots between models"""
    # Create figure
    plt.figure(figsize=(14, 8))
    
    # Get model names
    models = metrics_df['Model'].tolist()
    
    # Group metrics for better visualization
    standard_models = [m for m in models if "_impactx" not in m]
    impactx_models = [m for m in models if "_impactx" in m]
    
    # Plot accuracy comparison
    plt.subplot(2, 2, 1)
    std_acc = metrics_df[metrics_df['Model'].isin(standard_models)]['Accuracy'].tolist()
    imp_acc = metrics_df[metrics_df['Model'].isin(impactx_models)]['Accuracy'].tolist()
    x = np.arange(len(standard_models))
    width = 0.35
    plt.bar(x - width/2, std_acc, width, label='Standard')
    plt.bar(x + width/2, imp_acc, width, label='IMPACTX')
    plt.xticks(x, [m.replace('_impactx', '') for m in standard_models])
    plt.title('Accuracy Comparison')
    plt.legend()
    
    # Plot F1 comparison
    plt.subplot(2, 2, 2)
    std_f1 = metrics_df[metrics_df['Model'].isin(standard_models)]['F1'].tolist()
    imp_f1 = metrics_df[metrics_df['Model'].isin(impactx_models)]['F1'].tolist()
    plt.bar(x - width/2, std_f1, width, label='Standard')
    plt.bar(x + width/2, imp_f1, width, label='IMPACTX')
    plt.xticks(x, [m.replace('_impactx', '') for m in standard_models])
    plt.title('F1 Score Comparison')
    plt.legend()
    
    # Plot precision comparison
    plt.subplot(2, 2, 3)
    std_prec = metrics_df[metrics_df['Model'].isin(standard_models)]['Precision'].tolist()
    imp_prec = metrics_df[metrics_df['Model'].isin(impactx_models)]['Precision'].tolist()
    plt.bar(x - width/2, std_prec, width, label='Standard')
    plt.bar(x + width/2, imp_prec, width, label='IMPACTX')
    plt.xticks(x, [m.replace('_impactx', '') for m in standard_models])
    plt.title('Precision Comparison')
    plt.legend()
    
    # Plot recall comparison
    plt.subplot(2, 2, 4)
    std_rec = metrics_df[metrics_df['Model'].isin(standard_models)]['Recall'].tolist()
    imp_rec = metrics_df[metrics_df['Model'].isin(impactx_models)]['Recall'].tolist()
    plt.bar(x - width/2, std_rec, width, label='Standard')
    plt.bar(x + width/2, imp_rec, width, label='IMPACTX')
    plt.xticks(x, [m.replace('_impactx', '') for m in standard_models])
    plt.title('Recall Comparison')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join('result', 'model_comparison.png'))
    plt.close()

if __name__ == "__main__":
    main()