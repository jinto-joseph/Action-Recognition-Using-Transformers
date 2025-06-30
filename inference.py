import os
import torch
import cv2
import numpy as np
from torchvision import transforms
import argparse
from models.vit_action import ViTActionClassifier

class ActionPredictor:
    def __init__(self, model_path, num_frames=8):
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location='cpu')
        
        # Get model parameters
        self.classes = checkpoint['classes']
        self.num_frames = checkpoint['num_frames']
        self.num_classes = len(self.classes)
        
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
        print(f"Classes: {self.classes}")
        print(f"Device: {self.device}")
    
    def predict_video(self, video_path):
        """Predict action from video file"""
        # Load and process video
        frames = self._load_frames(video_path)
        
        # Apply transforms
        frames = [self.transform(frame) for frame in frames]
        frames = torch.stack(frames).unsqueeze(0)  # Add batch dimension
        
        # Predict
        with torch.no_grad():
            frames = frames.to(self.device)
            outputs = self.model(frames)
            probabilities = torch.softmax(outputs, dim=1)
            predicted_class = int(torch.argmax(outputs, dim=1).item())
            confidence = probabilities[0][predicted_class].item()
        
        return {
            'predicted_class': self.classes[predicted_class],
            'confidence': confidence,
            'probabilities': probabilities[0].cpu().numpy()
        }
    
    def _load_frames(self, video_path):
        """Load frames from video"""
        cap = cv2.VideoCapture(video_path)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Sample frames
        indices = self._sample_indices(frame_count)
        frames = []
        
        for i in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ret, frame = cap.read()
            if not ret:
                # If frame read fails, use the last successful frame
                frame = frames[-1] if frames else np.zeros((224, 224, 3), dtype=np.uint8)
            
            # Convert BGR to RGB
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = transforms.ToPILImage()(frame)
            frames.append(frame)
        
        cap.release()
        return frames
    
    def _sample_indices(self, num_frames_total):
        """Sample frame indices"""
        if num_frames_total < self.num_frames:
            return [i % num_frames_total for i in range(self.num_frames)]
        else:
            interval = num_frames_total // self.num_frames
            return [int(i * interval) for i in range(self.num_frames)]
    
    def print_prediction(self, prediction):
        """Print prediction results"""
        print(f"\n🎯 Prediction Results:")
        print(f"Predicted Action: {prediction['predicted_class']}")
        print(f"Confidence: {prediction['confidence']:.2%}")
        
        print(f"\nTop 5 Predictions:")
        # Get top 5 predictions
        top_indices = np.argsort(prediction['probabilities'])[-5:][::-1]
        for i, idx in enumerate(top_indices):
            print(f"{i+1}. {self.classes[idx]}: {prediction['probabilities'][idx]:.2%}")

def main():
    parser = argparse.ArgumentParser(description='Action Recognition Inference')
    parser.add_argument('--model', type=str, default='checkpoints/best_model.pth',
                       help='Path to trained model checkpoint')
    parser.add_argument('--video', type=str, required=True,
                       help='Path to video file for prediction')
    
    args = parser.parse_args()
    
    # Check if model exists
    if not os.path.exists(args.model):
        print(f"Error: Model file not found: {args.model}")
        print("Please train the model first using: python train.py")
        return
    
    # Check if video exists
    if not os.path.exists(args.video):
        print(f"Error: Video file not found: {args.video}")
        return
    
    # Initialize predictor
    predictor = ActionPredictor(args.model)
    
    # Make prediction
    prediction = predictor.predict_video(args.video)
    
    # Print results
    predictor.print_prediction(prediction)

if __name__ == '__main__':
    main() 
