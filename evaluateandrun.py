# FILE: evaluate_and_run_final_demo.py

import os
import torch
from torch.utils.data import DataLoader
import gradio as gr
import numpy as np
import cv2
from tqdm import tqdm
from sklearn.metrics import confusion_matrix, accuracy_score, precision_recall_fscore_support
import matplotlib.pyplot as plt
import seaborn as sns
import torch.nn.functional as F
import logging

# --- Suppress unnecessary warnings for a cleaner presentation ---
logging.getLogger('matplotlib.font_manager').disabled = True
import warnings
warnings.filterwarnings("ignore", category=UserWarning)


# --- Import local modules ---
try:
    from decord import VideoReader, cpu
except ImportError: print("Error: decord not installed."); exit(1)
try:
    from ucf101_dataset import UCF101Dataset
except ImportError: print("Error: ucf101_dataset.py not found."); exit(1)
# ViT model is no longer needed for this script
# try:
#     from models.vit_action import ViTActionClassifier
# except ImportError: print("Error: vit_action.py not found."); exit(1)
from transformers import TimesformerForVideoClassification, VideoMAEForVideoClassification, AutoImageProcessor


# --- Basic Setup ---
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# --- Load Label Maps ---
data_dir = "archive/train"
try:
    labels = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])
    label_map = {label: idx for idx, label in enumerate(labels)}
    idx_to_label = {idx: label for label, idx in label_map.items()}
    print(f"Found {len(labels)} classes.")
except Exception as e:
    print(f"Error loading labels: {e}"); exit(1)

# --- Utility and Model Loading Functions ---
def custom_collate_fn(batch):
    batch = [(f, l) for f, l in batch if f is not None and f is not None]
    if not batch: return None, None
    frames, labels_data = zip(*batch)
    return torch.stack(frames), torch.tensor(labels_data, dtype=torch.long)

def load_models():
    models, processors = {}, {}
    print("\nLoading models...")
    try:
        p = AutoImageProcessor.from_pretrained("facebook/timesformer-base-finetuned-k400")
        m = TimesformerForVideoClassification.from_pretrained("facebook/timesformer-base-finetuned-k400")
        m.classifier = torch.nn.Linear(m.classifier.in_features, len(label_map))
        if os.path.exists("timesformer_best.pth"): m.load_state_dict(torch.load("timesformer_best.pth", map_location=device))
        models['TimeSformer'], processors['TimeSformer'] = m.to(device).eval(), p; print("✓ TimeSformer loaded")
    except Exception as e: print(f"✗ TimeSformer Error: {e}")
    try:
        p = AutoImageProcessor.from_pretrained("MCG-NJU/videomae-base-finetuned-kinetics")
        m = VideoMAEForVideoClassification.from_pretrained("MCG-NJU/videomae-base-finetuned-kinetics")
        m.classifier = torch.nn.Linear(m.classifier.in_features, len(label_map))
        if os.path.exists("videomae_best.pth"): m.load_state_dict(torch.load("videomae_best.pth", map_location=device))
        models['VideoMAE'], processors['VideoMAE'] = m.to(device).eval(), p; print("✓ VideoMAE loaded")
    except Exception as e: print(f"✗ VideoMAE Error: {e}")
    
    # --- ViT Loading Block Removed ---

    return models, processors

# --- Plotting Functions (Unchanged) ---
def plot_confusion_matrix_figure(cm, class_labels):
    fig, ax = plt.subplots(figsize=(18, 16))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_labels, yticklabels=class_labels, ax=ax)
    ax.set_title("Confusion Matrix", fontsize=20)
    ax.set_xlabel("Predicted", fontsize=16); ax.set_ylabel("Actual", fontsize=16)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    fig.tight_layout(); return fig

def plot_accuracy_per_class_figure(cm, class_labels):
    per_class_accuracy = cm.diagonal() / np.maximum(cm.sum(axis=1), 1)
    fig, ax = plt.subplots(figsize=(20, 8))
    ax.bar(class_labels, per_class_accuracy)
    ax.set_title("Accuracy per Action Class", fontsize=20)
    ax.set_xlabel("Action Classes", fontsize=16); ax.set_ylabel("Accuracy", fontsize=16)
    for i, v in enumerate(per_class_accuracy): ax.text(i, v + 0.01, f"{v:.2f}", ha='center')
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    fig.tight_layout(); return fig

# --- Evaluation and Inference Logic ---
def evaluate_model(model, test_loader, model_name):
    model.eval()
    all_preds, all_labels_list, all_logits_list = [], [], []
    with torch.no_grad():
        for frames, labels_batch in tqdm(test_loader, desc=f"Evaluating {model_name}"):
            if frames is None: continue
            frames, labels_batch = frames.to(device), labels_batch.to(device)
            frames = frames.permute(0, 2, 1, 3, 4)
            outputs = model(frames)
            logits = outputs.logits
            all_logits_list.extend(logits.cpu().numpy())
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels_list.extend(labels_batch.cpu().numpy())
    num_unique_labels = len(np.unique(all_labels_list))
    if num_unique_labels == 0: return 0,0,0,0,np.array([]),np.array([]),np.array([])
    acc = accuracy_score(all_labels_list, all_preds)
    prec, rec, f1, _ = precision_recall_fscore_support(all_labels_list, all_preds, average='weighted', zero_division=0)
    cm = confusion_matrix(all_labels_list, all_preds, labels=np.arange(num_unique_labels))
    return acc, prec, rec, f1, cm

def predict_action(video_path, model_name, models, processors):
    if models.get(model_name) is None: return "Model not available."
    model, processor = models[model_name], processors.get(model_name)
    try:
        vr = VideoReader(video_path, ctx=cpu(0)); indices = np.linspace(0, len(vr) - 1, 16).astype(int)
        frames = vr.get_batch(indices).asnumpy()
    except Exception as e: return f"Error reading video: {e}"
    try:
        inputs = processor(list(frames), return_tensors="pt")["pixel_values"].to(device)
    except Exception as e: return f"Error preprocessing: {e}"
    with torch.no_grad():
        logits = model(inputs).logits
        conf = torch.softmax(logits, dim=1).max().item()
        pred_idx = logits.argmax(dim=1).item()
    return f"Predicted Action: **{idx_to_label.get(pred_idx, 'Unknown')}**\nConfidence: **{conf:.2%}**"

# --- Main Application ---
def main():
    models, processors = load_models()
    evaluation_results = {}
    print("\n--- Starting Model Evaluation ---")
    try:
        test_dir = "archive/test"
        # --- ViT DataLoader Removed ---
        transformer_loader = DataLoader(UCF101Dataset(test_dir, label_map, 16, processors.get('TimeSformer')), 8, False, collate_fn=custom_collate_fn, num_workers=0)
    except Exception as e: print(f"Could not load dataset. Skipping evaluation. Error: {e}"); transformer_loader = None
    if transformer_loader:
        # --- ViT Removed From Evaluation Loop ---
        for name in ['TimeSformer', 'VideoMAE']:
            if models.get(name) is None: continue
            
            acc, prec, rec, f1, cm = evaluate_model(models[name], transformer_loader, name)
            
            print(f"\n--- {name} Results ---\nAccuracy: {acc:.4f}, Precision: {prec:.4f}, Recall: {rec:.4f}, F1-Score: {f1:.4f}")
            evaluation_results[name] = {
                "summary": f"Accuracy: {acc:.4f}\nPrecision: {prec:.4f}\nRecall: {rec:.4f}\nF1-Score: {f1:.4f}",
                "cm_plot": plot_confusion_matrix_figure(cm, labels),
                "acc_plot": plot_accuracy_per_class_figure(cm, labels),
            }
    print("\n--- Evaluation Complete. Launching Gradio Dashboard... ---")
    with gr.Blocks(title="Action Recognition Dashboard", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 🎬 Action Recognition Dashboard")
        with gr.Tabs():
            # --- ViT Removed From UI Loop ---
            for model_name in ['TimeSformer', 'VideoMAE']:
                if model_name not in models: continue
                with gr.TabItem(label=model_name):
                    with gr.Tabs():
                        with gr.TabItem("Live Prediction"):
                            with gr.Row():
                                video_input = gr.Video(label="Upload Video File")
                                output_text = gr.Markdown("### Results will appear here...")
                            predict_btn = gr.Button("Predict Action", variant="primary")
                            predict_btn.click(lambda video: predict_action(video, model_name, models, processors), video_input, output_text)
                        if model_name in evaluation_results:
                            with gr.TabItem("Performance Metrics"):
                                gr.Textbox(value=evaluation_results[model_name]["summary"], label="Summary", interactive=False)
                                with gr.Row():
                                    gr.Plot(evaluation_results[model_name]["cm_plot"], label="Confusion Matrix")
                                    gr.Plot(evaluation_results[model_name]["acc_plot"], label="Per-Class Accuracy")
    demo.launch()

if __name__ == "__main__":
    main()