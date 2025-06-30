import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from torch.utils.data import DataLoader
from torchvision import transforms
import pandas as pd
from tqdm import tqdm
import sys

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.vit_action import ViTActionClassifier
from dataset import VideoDataset

class ModelEvaluator:
    def __init__(self, model_path='checkpoints/best_model.pth'):
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location='cpu')
        
        # Get model parameters
        self.classes = checkpoint['classes']
        self.num_frames = checkpoint['num_frames']
        self.num_classes = len(self.classes)
        self.accuracy = checkpoint['accuracy']
        self.epoch = checkpoint['epoch']
        
        # Initialize model
        self.model = ViTActionClassifier(
            num_classes=self.num_classes,
            num_frames=self.num_frames,
            pretrained=False
        )
        
        # Load model weights
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.model.eval()
        
        # Setup transforms
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        print(f"Model loaded successfully!")
        print(f"Classes: {len(self.classes)}")
        print(f"Best accuracy: {self.accuracy:.2f}%")
        print(f"Best epoch: {self.epoch}")
        print(f"Device: {self.device}")
    
    def evaluate_model(self, data_root='data'):
        """Evaluate model on validation set"""
        # Create validation dataset
        val_dataset = VideoDataset(
            root_dir=os.path.join(data_root, 'val'),
            classes=self.classes,
            num_frames=self.num_frames,
            transform=self.transform
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=8,
            shuffle=False,
            num_workers=0
        )
        
        print(f"Evaluating on {len(val_dataset)} validation samples...")
        
        all_predictions = []
        all_labels = []
        all_probabilities = []
        
        with torch.no_grad():
            for frames, labels in tqdm(val_loader, desc="Evaluating"):
                frames = frames.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(frames)
                probabilities = torch.softmax(outputs, dim=1)
                _, predicted = outputs.max(1)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
        
        return all_predictions, all_labels, all_probabilities
    
    def generate_classification_report(self, predictions, labels):
        """Generate detailed classification report"""
        report = classification_report(
            labels, predictions, 
            target_names=self.classes,
            output_dict=True
        )
        
        # Convert to DataFrame for better visualization
        df_report = pd.DataFrame(report).transpose()
        
        # Save to CSV
        df_report.to_csv('results/classification_report.csv')
        
        # Print summary
        print("\n" + "="*60)
        print("CLASSIFICATION REPORT")
        print("="*60)
        print(classification_report(labels, predictions, target_names=self.classes))
        
        return df_report
    
    def plot_confusion_matrix(self, predictions, labels):
        """Plot confusion matrix"""
        cm = confusion_matrix(labels, predictions)
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.classes, yticklabels=self.classes)
        plt.title('Confusion Matrix - Action Recognition Model')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig('results/confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return cm
    
    def plot_class_accuracy(self, predictions, labels):
        """Plot accuracy per class"""
        cm = confusion_matrix(labels, predictions)
        class_accuracy = cm.diagonal() / cm.sum(axis=1)
        
        plt.figure(figsize=(15, 8))
        bars = plt.bar(range(len(self.classes)), class_accuracy)
        plt.title('Accuracy per Action Class')
        plt.xlabel('Action Classes')
        plt.ylabel('Accuracy')
        plt.xticks(range(len(self.classes)), self.classes, rotation=45, ha='right')
        plt.ylim(0, 1)
        
        # Add value labels on bars
        for i, bar in enumerate(bars):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{height:.2f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig('results/class_accuracy.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return class_accuracy
    
    def plot_top_predictions(self, predictions, labels, probabilities):
        """Plot top 5 predictions for each class"""
        # Get top 5 most confident predictions per class
        top_predictions = {}
        
        for class_idx in range(self.num_classes):
            class_mask = np.array(labels) == class_idx
            if np.sum(class_mask) > 0:
                class_probs = np.array(probabilities)[class_mask]
                class_preds = np.array(predictions)[class_mask]
                
                # Get indices of top 5 most confident correct predictions
                correct_mask = class_preds == class_idx
                if np.sum(correct_mask) > 0:
                    correct_probs = class_probs[correct_mask]
                    top_indices = np.argsort(correct_probs[:, class_idx])[-5:]
                    top_predictions[self.classes[class_idx]] = correct_probs[top_indices, class_idx]
        
        # Plot
        fig, axes = plt.subplots(5, 5, figsize=(20, 16))
        fig.suptitle('Top 5 Most Confident Predictions per Class', fontsize=16)
        
        for i, (class_name, confidences) in enumerate(top_predictions.items()):
            row = i // 5
            col = i % 5
            
            axes[row, col].bar(range(len(confidences)), confidences)
            axes[row, col].set_title(f'{class_name}\nAvg: {np.mean(confidences):.3f}')
            axes[row, col].set_ylim(0, 1)
            axes[row, col].set_xticks(range(len(confidences)))
            axes[row, col].set_xticklabels([f'Top {j+1}' for j in range(len(confidences))])
        
        plt.tight_layout()
        plt.savefig('results/top_predictions.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def generate_summary_report(self, predictions, labels, class_accuracy):
        """Generate a summary report"""
        overall_accuracy = accuracy_score(labels, predictions)
        
        summary = {
            'Overall Accuracy': f"{overall_accuracy:.2%}",
            'Best Epoch': self.epoch,
            'Total Classes': self.num_classes,
            'Validation Samples': len(labels),
            'Best Performing Class': self.classes[np.argmax(class_accuracy)],
            'Worst Performing Class': self.classes[np.argmin(class_accuracy)],
            'Average Class Accuracy': f"{np.mean(class_accuracy):.2%}",
            'Model Parameters': "85,817,881",
            'Training Device': str(self.device)
        }
        
        # Save summary
        with open('results/summary_report.txt', 'w') as f:
            f.write("ACTION RECOGNITION MODEL - SUMMARY REPORT\n")
            f.write("="*50 + "\n\n")
            for key, value in summary.items():
                f.write(f"{key}: {value}\n")
        
        # Print summary
        print("\n" + "="*50)
        print("SUMMARY REPORT")
        print("="*50)
        for key, value in summary.items():
            print(f"{key}: {value}")
        
        return summary

def main():
    # Create results directory
    os.makedirs('results', exist_ok=True)
    
    # Initialize evaluator
    evaluator = ModelEvaluator()
    
    # Evaluate model
    predictions, labels, probabilities = evaluator.evaluate_model()
    
    # Generate reports and plots
    print("\nGenerating analysis reports...")
    
    # Classification report
    df_report = evaluator.generate_classification_report(predictions, labels)
    
    # Confusion matrix
    cm = evaluator.plot_confusion_matrix(predictions, labels)
    
    # Class accuracy
    class_accuracy = evaluator.plot_class_accuracy(predictions, labels)
    
    # Top predictions
    evaluator.plot_top_predictions(predictions, labels, probabilities)
    
    # Summary report
    summary = evaluator.generate_summary_report(predictions, labels, class_accuracy)
    
    print(f"\n✅ Analysis complete! Check the 'results/' folder for all files.")
    print(f"📊 Files generated:")
    print(f"   - results/classification_report.csv")
    print(f"   - results/confusion_matrix.png")
    print(f"   - results/class_accuracy.png")
    print(f"   - results/top_predictions.png")
    print(f"   - results/summary_report.txt")

if __name__ == '__main__':
    main() 