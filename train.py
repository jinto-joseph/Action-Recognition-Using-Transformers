import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report
import sys

# Add current directory to path to import our modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.vit_action import ViTActionClassifier
from dataset import VideoDataset

class ActionRecognitionTrainer:
    def __init__(self, data_root="data", num_frames=8, batch_size=8, num_epochs=50, 
                 learning_rate=1e-4, device=None):
        self.data_root = data_root
        self.num_frames = num_frames
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.learning_rate = learning_rate
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Get class names from train directory
        self.classes = self._get_classes()
        self.num_classes = len(self.classes)
        
        print(f"Found {self.num_classes} classes: {self.classes}")
        print(f"Using device: {self.device}")
        
        # Setup data transforms
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Setup datasets and dataloaders
        self._setup_data()
        
        # Setup model, optimizer, and loss
        self._setup_model()
        
        # Training history
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
        
    def _get_classes(self):
        """Get class names from train directory"""
        train_dir = os.path.join(self.data_root, "train")
        if not os.path.exists(train_dir):
            raise ValueError(f"Train directory not found: {train_dir}")
        
        classes = [d for d in os.listdir(train_dir) 
                  if os.path.isdir(os.path.join(train_dir, d))]
        classes.sort()
        return classes
    
    def _setup_data(self):
        """Setup train and validation datasets and dataloaders"""
        train_dir = os.path.join(self.data_root, "train")
        val_dir = os.path.join(self.data_root, "val")
        
        # Create datasets
        self.train_dataset = VideoDataset(
            root_dir=train_dir,
            classes=self.classes,
            num_frames=self.num_frames,
            transform=self.transform
        )
        
        self.val_dataset = VideoDataset(
            root_dir=val_dir,
            classes=self.classes,
            num_frames=self.num_frames,
            transform=self.transform
        )
        
        # Create dataloaders
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=True
        )
        
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=True
        )
        
        print(f"Train samples: {len(self.train_dataset)}")
        print(f"Val samples: {len(self.val_dataset)}")
    
    def _setup_model(self):
        """Setup model, optimizer, and loss function"""
        self.model = ViTActionClassifier(
            num_classes=self.num_classes,
            num_frames=self.num_frames,
            pretrained=False
        ).to(self.device)
        
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=1e-4
        )
        
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=self.num_epochs
        )
        
        self.criterion = nn.CrossEntropyLoss()
        
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
    
    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc="Training")
        for batch_idx, (frames, labels) in enumerate(pbar):
            frames = frames.to(self.device)  # [B, T, C, H, W]
            labels = labels.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(frames)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Acc': f'{100.*correct/total:.2f}%'
            })
        
        avg_loss = total_loss / len(self.train_loader)
        accuracy = 100. * correct / total
        
        self.train_losses.append(avg_loss)
        self.train_accuracies.append(accuracy)
        
        return avg_loss, accuracy
    
    def validate_epoch(self):
        """Validate for one epoch"""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc="Validation")
            for frames, labels in pbar:
                frames = frames.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(frames)
                loss = self.criterion(outputs, labels)
                
                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                
                pbar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'Acc': f'{100.*correct/total:.2f}%'
                })
        
        avg_loss = total_loss / len(self.val_loader)
        accuracy = 100. * correct / total
        
        self.val_losses.append(avg_loss)
        self.val_accuracies.append(accuracy)
        
        return avg_loss, accuracy, all_predictions, all_labels
    
    def save_model(self, epoch, accuracy, is_best=False):
        """Save model checkpoint"""
        os.makedirs("checkpoints", exist_ok=True)
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'accuracy': accuracy,
            'classes': self.classes,
            'num_frames': self.num_frames
        }
        
        # Save latest checkpoint
        torch.save(checkpoint, "checkpoints/latest_model.pth")
        
        # Save best model
        if is_best:
            torch.save(checkpoint, "checkpoints/best_model.pth")
            print(f"New best model saved with accuracy: {accuracy:.2f}%")
    
    def plot_training_history(self):
        """Plot training and validation curves"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Loss plot
        ax1.plot(self.train_losses, label='Train Loss')
        ax1.plot(self.val_losses, label='Val Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Accuracy plot
        ax2.plot(self.train_accuracies, label='Train Accuracy')
        ax2.plot(self.val_accuracies, label='Val Accuracy')
        ax2.set_title('Training and Validation Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def train(self):
        """Main training loop"""
        print("Starting training...")
        best_accuracy = 0
        
        for epoch in range(self.num_epochs):
            print(f"\nEpoch {epoch+1}/{self.num_epochs}")
            print("-" * 50)
            
            # Training
            train_loss, train_acc = self.train_epoch()
            
            # Validation
            val_loss, val_acc, predictions, labels = self.validate_epoch()
            
            # Learning rate scheduling
            self.scheduler.step()
            
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
            print(f"Learning Rate: {self.scheduler.get_last_lr()[0]:.6f}")
            
            # Save model
            is_best = val_acc > best_accuracy
            if is_best:
                best_accuracy = val_acc
            
            self.save_model(epoch, val_acc, is_best)
            
            # Print classification report every 10 epochs
            if (epoch + 1) % 10 == 0:
                print("\nClassification Report:")
                print(classification_report(labels, predictions, target_names=self.classes))
        
        print(f"\nTraining completed! Best validation accuracy: {best_accuracy:.2f}%")
        
        # Plot training history
        self.plot_training_history()
        
        return best_accuracy

def main():
    # Training configuration optimized for RTX 3050 6GB
    config = {
        'data_root': 'data',
        'num_frames': 8,
        'batch_size': 8,  # Reduced for 6GB GPU memory (was 16)
        'num_epochs': 30,
        'learning_rate': 1e-4
    }
    
    # Create trainer and start training
    trainer = ActionRecognitionTrainer(**config)
    best_accuracy = trainer.train()
    
    print(f"\n🎉 Training completed successfully!")
    print(f"Best validation accuracy: {best_accuracy:.2f}%")
    print(f"Model saved in 'checkpoints/' directory")

if __name__ == '__main__':
    main() 