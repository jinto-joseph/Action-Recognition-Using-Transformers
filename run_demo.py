import os
import torch
import gradio as gr
import numpy as np
import cv2
try:
    from decord import VideoReader, cpu
except ImportError:
    print("Error: decord module not installed. Run 'pip install decord'.")
    exit(1)

# --- Model Imports ---
try:
    from models.vit_action import ViTActionClassifier
except ImportError:
    print("Error: vit_action.py not found in models/.")
    exit(1)
from transformers import TimesformerForVideoClassification, VideoMAEForVideoClassification, AutoImageProcessor


# --- Basic Setup ---
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# --- Load Label Maps (Required for converting model output to text) ---
data_dir = "archive/train"
try:
    labels = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])
except FileNotFoundError:
    print(f"Error: Directory {data_dir} not found. Label maps cannot be created.")
    exit(1)

# Label map for TimeSformer and VideoMAE (101 classes)
label_map = {label: idx for idx, label in enumerate(labels)}
idx_to_label = {idx: label for label, idx in label_map.items()}
print(f"Found {len(labels)} classes for TimeSformer/VideoMAE.")

# Label map for the custom ViT model (25 classes)
vit_num_classes = 25
vit_labels = labels[:vit_num_classes]
vit_label_map = {label: idx for idx, label in enumerate(vit_labels)}
vit_idx_to_label = {idx: label for label, idx in vit_label_map.items()}
print(f"Using {vit_num_classes} classes for ViT.")


def load_models():
    """Load the trained models for inference."""
    models = {}
    processors = {}
    print("\nLoading models...")

    # Load TimeSformer
    try:
        timesformer_processor = AutoImageProcessor.from_pretrained("facebook/timesformer-base-finetuned-k400")
        timesformer = TimesformerForVideoClassification.from_pretrained("facebook/timesformer-base-finetuned-k400")
        timesformer.classifier = torch.nn.Linear(timesformer.classifier.in_features, len(label_map))
        if os.path.exists("timesformer_best.pth"):
            timesformer.load_state_dict(torch.load("timesformer_best.pth", map_location=device))
        timesformer.eval()
        timesformer = timesformer.to(device)
        models['TimeSformer'] = timesformer
        processors['TimeSformer'] = timesformer_processor
        print("✓ TimeSformer loaded successfully")
    except Exception as e:
        print(f"✗ Error loading TimeSformer: {e}")

    # Load VideoMAE
    try:
        videomae_processor = AutoImageProcessor.from_pretrained("MCG-NJU/videomae-base-finetuned-kinetics")
        videomae = VideoMAEForVideoClassification.from_pretrained("MCG-NJU/videomae-base-finetuned-kinetics")
        videomae.classifier = torch.nn.Linear(videomae.classifier.in_features, len(label_map))
        if os.path.exists("videomae_best.pth"):
            videomae.load_state_dict(torch.load("videomae_best.pth", map_location=device))
        videomae.eval()
        videomae = videomae.to(device)
        models['VideoMAE'] = videomae
        processors['VideoMAE'] = videomae_processor
        print("✓ VideoMAE loaded successfully")
    except Exception as e:
        print(f"✗ Error loading VideoMAE: {e}")

    # Load Custom ViT
    try:
        vit = ViTActionClassifier(num_classes=vit_num_classes, num_frames=16, pretrained=False)
        if os.path.exists("checkpoints/best_model.pth"):
            checkpoint = torch.load("checkpoints/best_model.pth", map_location=device)
            vit.load_state_dict(checkpoint['model_state_dict'])
        vit.eval()
        vit = vit.to(device)
        models['ViT'] = vit
        processors['ViT'] = None  # ViT has custom preprocessing
        print("✓ ViT loaded successfully")
    except Exception as e:
        print(f"✗ Error loading ViT: {e}")

    return models, processors

def sample_frames(video_path, num_frames=16):
    """Sample frames uniformly from a video file."""
    try:
        vr = VideoReader(video_path, ctx=cpu(0))
        frame_count = len(vr)
        if frame_count < num_frames:
            indices = np.arange(frame_count)
            indices = np.tile(indices, (num_frames // frame_count) + 1)[:num_frames]
            indices = np.sort(indices)
        else:
            indices = np.linspace(0, frame_count - 1, num_frames).astype(int)

        frames = vr.get_batch(indices).asnumpy()
        return frames
    except Exception as e:
        print(f"Error reading video {video_path}: {e}")
        return None

def predict_action(video_path, model_name, models, processors):
    """Predict a single action using a specified model."""
    if models.get(model_name) is None:
        return f"Model {model_name} is not available."

    model = models[model_name]
    processor = processors.get(model_name)

    frames = sample_frames(video_path, num_frames=16)
    if frames is None:
        return f"Error: Could not read frames from the video."

    # Preprocess frames based on model requirements
    try:
        if model_name in ['TimeSformer', 'VideoMAE']:
            # --- START OF FIX ---
            # The processor already outputs the correct [B, T, C, H, W] format.
            # The previous code had an unnecessary .permute() call which caused the error.
            inputs = processor(list(frames), return_tensors="pt")["pixel_values"].to(device)
            # --- END OF FIX ---
        else:  # Custom ViT preprocessing
            resized_frames = [cv2.resize(frame, (224, 224)) for frame in frames]
            tensor_frames = torch.tensor(np.stack(resized_frames)).float() / 255.0
            tensor_frames = tensor_frames.permute(0, 3, 1, 2)  # [T, C, H, W]
            inputs = tensor_frames.unsqueeze(0).to(device) # [1, T, C, H, W]
    except Exception as e:
        return f"Error during preprocessing for {model_name}: {e}"

    # Perform inference
    with torch.no_grad():
        outputs = model(inputs)
        logits = outputs.logits if hasattr(outputs, 'logits') else outputs
        confidence = torch.softmax(logits, dim=1).max().item()
        pred_idx = logits.argmax(dim=1).item()

    label_dict = vit_idx_to_label if model_name == 'ViT' else idx_to_label
    predicted_label = label_dict.get(pred_idx, "Unknown Action")

    return f"Predicted Action: **{predicted_label}**\nConfidence: **{confidence:.2%}**"

def predict_all_models(video_path, models, processors):
    """Create formatted output for all available models."""
    if not video_path:
        return "Please upload a video first."

    results = []
    for model_name in ['TimeSformer', 'VideoMAE', 'ViT']:
        if models.get(model_name) is not None:
            prediction = predict_action(video_path, model_name, models, processors)
            results.append(f"### {model_name}\n{prediction}")
        else:
            results.append(f"### {model_name}\nModel not available.")
    return "\n\n---\n\n".join(results)


def main():
    """Main function to load models and launch the Gradio app."""
    models, processors = load_models()

    print("\nLaunching Gradio Demo...")
    with gr.Blocks(title="Action Recognition Demo", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 🎬 Action Recognition Demo")
        gr.Markdown("Upload a video to predict the action using TimeSformer, VideoMAE, or a custom ViT model.")

        with gr.Row():
            with gr.Column(scale=1):
                video_input = gr.Video(label="Upload Video File")
                model_dropdown = gr.Dropdown(
                    choices=["All Models", "TimeSformer", "VideoMAE", "ViT"],
                    value="All Models",
                    label="Select Model"
                )
                predict_btn = gr.Button("Predict Action", variant="primary")

            with gr.Column(scale=2):
                output_text = gr.Markdown(label="Prediction Results", value="### Results will appear here...")

        def gradio_interface(video_path, model_choice):
            if not video_path:
                return "Please upload a video first."
            if model_choice == "All Models":
                return predict_all_models(video_path, models, processors)
            else:
                result = predict_action(video_path, model_choice, models, processors)
                return f"### {model_choice}\n{result}"

        predict_btn.click(fn=gradio_interface, inputs=[video_input, model_dropdown], outputs=output_text)

        gr.Markdown("""
        ---
        #### Model Details:
        - **TimeSformer & VideoMAE**: Fine-tuned on all 101 classes of the UCF-101 dataset. The video you uploaded of a person on a horse should be correctly identified as **HorseRiding**.
        - **ViT**: A custom Vision Transformer trained on a **25-class subset** of UCF-101. Its predictions are limited to these specific classes.
        """)

    demo.launch()

if __name__ == "__main__":
    main()