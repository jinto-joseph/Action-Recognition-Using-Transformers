import streamlit as st
import torch
import cv2
import numpy as np
from torchvision import transforms
import tempfile
import os
from models.vit_action import ViTActionClassifier
import matplotlib.pyplot as plt

# Page config
st.set_page_config(
    page_title="Action Recognition App",
    page_icon="🎬",
    layout="wide"
)

@st.cache_resource
def load_model():
    """Load the trained model"""
    try:
        checkpoint = torch.load('checkpoints/best_model.pth', map_location='cpu')
        
        model = ViTActionClassifier(
            num_classes=len(checkpoint['classes']),
            num_frames=checkpoint['num_frames'],
            pretrained=False
        )
        
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        
        return model, checkpoint['classes'], checkpoint['num_frames']
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None, None

def process_video(video_path, num_frames=8):
    """Process video and extract frames"""
    cap = cv2.VideoCapture(video_path)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Sample frames
    if frame_count < num_frames:
        indices = [i % frame_count for i in range(num_frames)]
    else:
        interval = frame_count // num_frames
        indices = [i * interval for i in range(num_frames)]
    
    frames = []
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    for i in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if not ret:
            frame = np.zeros((224, 224, 3), dtype=np.uint8)
        else:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        frame = transforms.ToPILImage()(frame)
        frames.append(transform(frame))
    
    cap.release()
    return torch.stack(frames)

def predict_action(model, frames, classes):
    """Predict action from frames"""
    with torch.no_grad():
        frames = frames.unsqueeze(0)  # Add batch dimension
        outputs = model(frames)
        probabilities = torch.softmax(outputs, dim=1)
        predicted_class = torch.argmax(outputs, dim=1).item()
        confidence = probabilities[0][predicted_class].item()
        
        # Get top 5 predictions
        top_indices = torch.argsort(probabilities[0], descending=True)[:5]
        top_predictions = []
        for idx in top_indices:
            top_predictions.append({
                'action': classes[idx.item()],
                'confidence': probabilities[0][idx].item()
            })
        
        return classes[predicted_class], confidence, top_predictions

def main():
    st.title("🎬 Action Recognition with Vision Transformers")
    st.markdown("---")
    
    # Load model
    with st.spinner("Loading model..."):
        model, classes, num_frames = load_model()
    
    if model is None:
        st.error("Failed to load model. Please check if 'checkpoints/best_model.pth' exists.")
        return
    
    st.success(f"✅ Model loaded successfully! (Accuracy: 90.79%)")
    st.info(f"📊 Model can recognize {len(classes)} different actions")
    
    # Sidebar
    st.sidebar.header("📋 Model Information")
    st.sidebar.write(f"**Total Classes:** {len(classes)}")
    st.sidebar.write(f"**Frames per Video:** {num_frames}")
    st.sidebar.write(f"**Model Parameters:** 85,817,881")
    st.sidebar.write(f"**Best Accuracy:** 90.79%")
    
    st.sidebar.header("🎯 Supported Actions")
    for i, action in enumerate(classes, 1):
        st.sidebar.write(f"{i}. {action}")
    
    # Main content
    st.header("🎥 Upload Video for Action Recognition")
    
    uploaded_file = st.file_uploader(
        "Choose a video file", 
        type=['mp4', 'avi', 'mov', 'mkv'],
        help="Upload a video file to recognize the action"
    )
    
    if uploaded_file is not None:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            video_path = tmp_file.name
        
        try:
            # Display video
            st.video(uploaded_file)
            
            # Process and predict
            with st.spinner("Analyzing video..."):
                frames = process_video(video_path, num_frames)
                predicted_action, confidence, top_predictions = predict_action(model, frames, classes)
            
            # Display results
            st.header("🎯 Prediction Results")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric(
                    label="Predicted Action",
                    value=predicted_action,
                    delta=f"{confidence:.1%} confidence"
                )
            
            with col2:
                st.metric(
                    label="Confidence",
                    value=f"{confidence:.2%}",
                    delta="High confidence" if confidence > 0.8 else "Medium confidence"
                )
            
            # Top 5 predictions
            st.subheader("📊 Top 5 Predictions")
            for i, pred in enumerate(top_predictions, 1):
                progress = pred['confidence']
                st.write(f"{i}. **{pred['action']}** - {progress:.2%}")
                st.progress(progress)
            
            # Confidence visualization
            st.subheader("📈 Confidence Distribution")
            fig, ax = plt.subplots(figsize=(10, 6))
            actions = [pred['action'] for pred in top_predictions]
            confidences = [pred['confidence'] for pred in top_predictions]
            
            bars = ax.bar(actions, confidences, color='skyblue')
            ax.set_ylabel('Confidence')
            ax.set_title('Top 5 Action Predictions')
            ax.set_ylim(0, 1)
            
            # Add value labels on bars
            for bar, conf in zip(bars, confidences):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{conf:.2%}', ha='center', va='bottom')
            
            plt.xticks(rotation=45, ha='right')
            plt.tight_layout()
            st.pyplot(fig)
            
        except Exception as e:
            st.error(f"Error processing video: {e}")
        
        finally:
            # Clean up temporary file
            os.unlink(video_path)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    ### 🔬 About This Model
    - **Architecture**: Vision Transformer (ViT-B/16)
    - **Dataset**: UCF-101 (25 action classes)
    - **Performance**: 90.79% validation accuracy
    - **Training**: 22 epochs on RTX 3050 GPU
    
    ### 📚 How It Works
    1. **Frame Extraction**: Samples 8 frames from the video
    2. **Feature Extraction**: ViT processes each frame
    3. **Temporal Aggregation**: Mean pooling across frames
    4. **Classification**: Predicts the most likely action
    """)

if __name__ == "__main__":
    main() 