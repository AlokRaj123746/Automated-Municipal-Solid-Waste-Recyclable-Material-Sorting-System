"""
Gradio Web Application for Automated Municipal Solid Waste Classification
and Intelligent Recycling Recommendation System
"""

import os
import sys
from datetime import datetime
from pathlib import Path
from PIL import Image
import gradio as gr
import pandas as pd

# Add src to path
current_dir = Path(__file__).resolve().parent
if str(current_dir) not in sys.path:
    sys.path.insert(0, str(current_dir))

from src.predict import WastePredictor
from src.recommendations import DISPOSAL_RULES

# Initialize default predictor (will lazily switch on user request)
MODEL_NAME_MAP = {
    "EfficientNet-B0 (Recommended)": "efficientnet_b0",
    "MobileNetV2 (Lightweight Edge)": "mobilenet_v2",
    "Custom CNN (Baseline)": "custom_cnn"
}

predictor_cache = {}

def get_cached_predictor(model_label: str) -> WastePredictor:
    model_key = MODEL_NAME_MAP.get(model_label, "efficientnet_b0")
    if model_key not in predictor_cache:
        predictor_cache[model_key] = WastePredictor(
            model_name=model_key,
            project_root=str(current_dir)
        )
    return predictor_cache[model_key]

# Session prediction history
history_records = []

def classify_and_recommend(image, model_choice, confidence_threshold):
    if image is None:
        return (
            "### ⚠️ Please upload an image first.",
            "N/A",
            "N/A",
            {},
            "### No image provided.\nPlease upload or drag-and-drop a waste image to classify.",
            pd.DataFrame(history_records)
        )
    
    try:
        predictor = get_cached_predictor(model_choice)
        res = predictor.predict(image, confidence_threshold=confidence_threshold)
    except Exception as e:
        return (
            f"### ❌ Error during classification: {str(e)}",
            "Error",
            "0.0%",
            {},
            f"**Error Details:** {str(e)}",
            pd.DataFrame(history_records)
        )
        
    pred_class = res["predicted_class"]
    confidence_pct = res["confidence_pct"]
    rec = res["recommendation"]
    is_low_conf = res["is_low_confidence"]
    
    # Format Status Banner
    if is_low_conf:
        status_html = (
            f"<div style='background-color: #FFF3CD; color: #856404; padding: 12px; border-radius: 8px; border: 1px solid #FFEEBA;'>"
            f"<strong>⚠️ LOW CONFIDENCE WARNING ({confidence_pct}% &lt; {confidence_threshold*100:.0f}% threshold)</strong><br>"
            f"Automated certainty is low. Please manually inspect the item and cross-reference municipal rules before disposal."
            f"</div>"
        )
    else:
        status_html = (
            f"<div style='background-color: #D4EDDA; color: #155724; padding: 12px; border-radius: 8px; border: 1px solid #C3E6CB;'>"
            f"<strong>✅ HIGH CERTAINTY PREDICTION ({confidence_pct}%)</strong><br>"
            f"Classification verified above the {confidence_threshold*100:.0f}% safety threshold."
            f"</div>"
        )
        
    # Format Recommendation Markdown
    prep_steps_md = "\n".join([f"- {step}" for step in rec['preparation_steps']])
    rec_md = f"""
### ♻️ {rec['title']}
- **Recyclability Stream:** `{rec['recyclability_status']}`
- **Designated Bin / Drop-off:** `{rec['bin_color_guidance']}`

#### 📌 Recommended Action
{rec['recommended_action']}

#### 🛠️ Preparation & Pre-Sorting Steps
{prep_steps_md}

#### ⚠️ Contamination & Safety Hazards
> {rec['contamination_warnings']}

---
*Disclaimer: Local municipal recycling capabilities vary. Always consult your regional solid waste management authority.*
"""

    # Update history log
    timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    history_records.append({
        "Timestamp": timestamp_str,
        "Model": model_choice.split(" ")[0],
        "Predicted Class": pred_class,
        "Confidence (%)": f"{confidence_pct}%",
        "Threshold Status": "Low Confidence" if is_low_conf else "Valid"
    })
    
    history_df = pd.DataFrame(history_records).tail(10) # Keep latest 10
    
    return (
        status_html,
        pred_class.upper(),
        f"{confidence_pct}%",
        res["probabilities"],
        rec_md,
        history_df
    )

def build_gradio_app():
    # Gather sample images for examples
    sample_images = []
    sample_dir = current_dir / "dataset" / "garbage_classification"
    if sample_dir.exists():
        example_classes = ["battery", "cardboard", "clothes", "metal", "plastic", "green-glass"]
        for c in example_classes:
            c_dir = sample_dir / c
            if c_dir.exists():
                imgs = list(c_dir.glob("*.jpg"))
                if imgs:
                    sample_images.append([str(imgs[0]), "EfficientNet-B0 (Recommended)", 0.50])
                    
    with gr.Blocks(title="Waste Sorting & Recycling AI") as demo:
        gr.Markdown(
            """
            # ♻️ Automated Municipal Solid Waste Classification & Intelligent Recycling System
            ### *Deep Learning Computer Vision for Circular Economy and Sustainability*
            """
        )
        gr.Markdown(
            "Upload an image of municipal solid waste to identify its material category across **12 classes** "
            "and receive actionable recycling, hazard mitigation, and disposal recommendations."
        )
        
        with gr.Tabs():
            with gr.TabItem("🔍 Live Waste Classification & Advice"):
                with gr.Row():
                    # Left Column: Inputs & Controls
                    with gr.Column(scale=1):
                        image_input = gr.Image(type="pil", label="Upload or Capture Waste Image")
                        
                        model_dropdown = gr.Dropdown(
                            choices=list(MODEL_NAME_MAP.keys()),
                            value="EfficientNet-B0 (Recommended)",
                            label="Deep Learning Model Architecture",
                            info="Select model to compare inference and representations."
                        )
                        
                        threshold_slider = gr.Slider(
                            minimum=0.10,
                            maximum=0.95,
                            value=0.50,
                            step=0.05,
                            label="Confidence Safety Threshold",
                            info="Predictions below this score trigger a low-confidence safety warning."
                        )
                        
                        with gr.Row():
                            classify_btn = gr.Button("🚀 Classify Waste Item", variant="primary")
                            clear_btn = gr.Button("🔄 Clear Input")
                            
                    # Right Column: Outputs
                    with gr.Column(scale=1):
                        status_box = gr.HTML(label="Status")
                        
                        with gr.Row():
                            pred_class_box = gr.Textbox(label="Predicted Class", interactive=False)
                            confidence_box = gr.Textbox(label="Confidence", interactive=False)
                            
                        prob_chart = gr.Label(num_top_classes=6, label="Top Class Probabilities")
                        rec_box = gr.Markdown(label="Recycling & Disposal Guidance")
                        
                # Example gallery
                if sample_images:
                    gr.Markdown("### 📸 Quick Test Examples (Click to Load)")
                    gr.Examples(
                        examples=sample_images,
                        inputs=[image_input, model_dropdown, threshold_slider],
                        label="Sample Dataset Items",
                        cache_examples=False
                    )
                    
            with gr.TabItem("📋 Prediction History & Audit Log"):
                gr.Markdown("### Real-Time Session Audit Trail")
                history_table = gr.DataFrame(
                    headers=["Timestamp", "Model", "Predicted Class", "Confidence (%)", "Threshold Status"],
                    interactive=False,
                    label="Recent Predictions"
                )
                
            with gr.TabItem("ℹ️ Categories & Guidelines"):
                gr.Markdown(
                    """
                    ### 12 Target Municipal Solid Waste Categories
                    1. **Battery:** Primary & rechargeable batteries (Strict hazardous stream).
                    2. **Biological:** Organic, food, and yard biodegradable residuals.
                    3. **Brown-Glass:** Amber glass beverage and pharmaceutical containers.
                    4. **Cardboard:** Clean corrugated shipping and packaging boxes.
                    5. **Clothes:** Wearable textiles, apparel, and fabric pieces.
                    6. **Green-Glass:** Green wine and beverage bottles.
                    7. **Metal:** Aluminum and tin cans, foil trays, and metal lids.
                    8. **Paper:** Clean printed sheets, newspapers, and magazines.
                    9. **Plastic:** Recyclable rigid containers (PET, HDPE, PP).
                    10. **Shoes:** Footwear, sneakers, and leather/rubber shoes.
                    11. **Trash:** Non-recyclable composite municipal residuals.
                    12. **White-Glass:** Clear flint glass jars and containers.
                    
                    ---
                    ### ⚠️ Zero-Leakage & Safety Protocols
                    - **Contamination Rule:** Food grease, liquids, and dirty adhesives render paper and plastics non-recyclable.
                    - **E-Waste Rule:** Batteries must never enter compactor trucks due to explosive fire risks.
                    - **Human-in-the-Loop:** Predictions under the selected confidence threshold require manual human inspection.
                    """
                )

        # Wire events
        classify_btn.click(
            fn=classify_and_recommend,
            inputs=[image_input, model_dropdown, threshold_slider],
            outputs=[status_box, pred_class_box, confidence_box, prob_chart, rec_box, history_table]
        )
        
        clear_btn.click(
            fn=lambda: (None, "", "", {}, "", pd.DataFrame(history_records)),
            inputs=None,
            outputs=[image_input, pred_class_box, confidence_box, prob_chart, rec_box, history_table]
        )
        
    return demo

if __name__ == "__main__":
    demo = build_gradio_app()
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False, theme=gr.themes.Soft())
