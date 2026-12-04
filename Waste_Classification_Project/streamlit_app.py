"""
BinWise: AI Waste Sorting - Streamlit Web Application
Replicates the modern, professional UI design:
- Clean mint-tinted background
- Top navigation bar with logo and nav links
- Centered 'Classify Your Waste' hero section
- Two distinct white cards: 'Capture or Upload' and 'Analysis Results'
- Toggle between File Upload and Live Camera
- Detailed contamination, bin guidance, and environmental impact breakdown
- Probability visualization across all 12 classes
- Model selection and confidence safety thresholding
"""

import html
import sys
import time
from pathlib import Path
from PIL import Image, ImageOps
import streamlit as st
import pandas as pd

# Ensure src path is accessible
current_dir = Path(__file__).resolve().parent
if (current_dir / "Waste_Classification_Project").exists():
    current_dir = current_dir / "Waste_Classification_Project"
if str(current_dir) not in sys.path:
    sys.path.insert(0, str(current_dir))

from src.predict import WastePredictor
from src.recommendations import DISPOSAL_RULES, get_disposal_recommendation

# Page Configuration
st.set_page_config(
    page_title="Automated Municipal Solid Waste Sorting System",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS matching the reference UI design
st.markdown("""
<style>
    /* Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    /* Global reset and background */
    html, body, [data-testid="stAppViewContainer"] {
        font-family: 'Inter', sans-serif;
        background-color: #EBF8EE !important;
        color: #1E293B;
    }
    
    [data-testid="stHeader"] {
        background-color: transparent !important;
    }
    
    /* Top Navbar */
    .binwise-navbar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 16px 36px;
        background: #FFFFFF;
        border-radius: 20px;
        margin-bottom: 28px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.03);
    }
    
    .nav-brand {
        display: flex;
        align-items: center;
        gap: 16px;
    }
    
    .nav-brand-logo {
        font-size: 42px;
        color: #16A34A;
        line-height: 1;
    }
    
    .nav-brand-text h1 {
        margin: 0;
        font-size: 22px;
        font-weight: 800;
        color: #0F172A;
        letter-spacing: -0.5px;
        line-height: 1.25;
    }
    
    .nav-brand-text p {
        margin: 4px 0 0 0;
        font-size: 13px;
        font-weight: 700;
        color: #15803D;
        text-transform: uppercase;
        letter-spacing: 0.6px;
    }
    
    .nav-links {
        display: flex;
        align-items: center;
        gap: 28px;
    }
    
    .nav-link {
        font-size: 14px;
        font-weight: 600;
        color: #475569;
        text-decoration: none;
        transition: color 0.2s ease;
    }
    
    .nav-link:hover {
        color: #16A34A;
    }
    
    .nav-link-active {
        color: #16A34A;
        font-weight: 700;
    }
    
    .nav-icon-badge {
        width: 36px;
        height: 36px;
        border-radius: 50%;
        background: #334155;
        color: white;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 16px;
        cursor: pointer;
    }

    /* Hero section */
    .hero-container {
        text-align: center;
        margin-top: 10px;
        margin-bottom: 35px;
    }
    
    .hero-title {
        font-size: 42px;
        font-weight: 800;
        color: #0F172A;
        margin-bottom: 8px;
        letter-spacing: -0.8px;
    }
    
    .hero-subtitle {
        font-size: 16px;
        color: #64748B;
        font-weight: 500;
        margin-bottom: 0;
    }
    
    /* Main Cards */
    .st-key-capture_card,
    .st-key-results_card {
        background: #FFFFFF;
        border-radius: 20px;
        padding: 24px 28px;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.04), 0 8px 10px -6px rgba(0, 0, 0, 0.02);
        border: 1px solid rgba(226, 232, 240, 0.8) !important;
        min-height: 520px;
    }

    /* Segmented-style pill radio inside Capture Card */
    .st-key-capture_card [data-testid="stRadio"] > div[role="radiogroup"] {
        display: inline-flex;
        flex-direction: row;
        gap: 6px;
        background: #F1F5F9;
        padding: 4px;
        border-radius: 12px;
        border: 1px solid #E2E8F0;
    }

    .st-key-capture_card [data-testid="stRadio"] > div[role="radiogroup"] label {
        background: transparent;
        border-radius: 8px;
        padding: 6px 14px;
        margin: 0;
        cursor: pointer;
        transition: all 0.15s ease;
    }

    .st-key-capture_card [data-testid="stRadio"] > div[role="radiogroup"] label[data-checked="true"],
    .st-key-capture_card [data-testid="stRadio"] > div[role="radiogroup"] label:has(input:checked) {
        background: #FFFFFF;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08);
        font-weight: 600;
        color: #15803D;
    }

    .st-key-capture_card [data-testid="stRadio"] > div[role="radiogroup"] label > div:first-child {
        display: none;
    }
    
    .card-header-title {
        font-size: 20px;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 16px;
    }

    /* Result step cards */
    .step-item {
        display: flex;
        align-items: center;
        gap: 16px;
        margin-bottom: 18px;
    }
    
    .step-number {
        width: 28px;
        height: 28px;
        border-radius: 50%;
        background-color: #DCFCE7;
        color: #15803D;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 13px;
        font-weight: 700;
        flex-shrink: 0;
    }
    
    .step-text {
        font-size: 14px;
        font-weight: 500;
        color: #334155;
    }

    /* Prediction Result Styling */
    .result-badge {
        display: inline-flex;
        align-items: center;
        padding: 6px 16px;
        border-radius: 9999px;
        font-size: 13px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .badge-success {
        background: #DCFCE7;
        color: #15803D;
    }
    
    .badge-warning {
        background: #FEF3C7;
        color: #B45309;
    }
    
    .badge-danger {
        background: #FEE2E2;
        color: #B91C1C;
    }

    .category-title {
        font-size: 28px;
        font-weight: 800;
        color: #0F172A;
        margin-top: 12px;
        margin-bottom: 4px;
        text-transform: capitalize;
    }
    
    .confidence-meter {
        font-size: 14px;
        color: #475569;
        margin-bottom: 18px;
    }
    
    .guidance-box {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 18px;
        margin-top: 15px;
        margin-bottom: 15px;
    }
    
    .guidance-box h4 {
        margin: 0 0 8px 0;
        font-size: 15px;
        font-weight: 700;
        color: #1E293B;
    }
    
    .guidance-box p {
        margin: 0;
        font-size: 13.5px;
        color: #475569;
        line-height: 1.5;
    }

    .warning-box {
        background: #FFFBEB;
        border: 1px solid #FDE68A;
        border-radius: 14px;
        padding: 16px;
        margin-top: 15px;
    }
    
    .warning-box h4 {
        margin: 0 0 6px 0;
        font-size: 14px;
        font-weight: 700;
        color: #92400E;
    }
    
    .warning-box p {
        margin: 0;
        font-size: 13px;
        color: #78350F;
        line-height: 1.45;
    }

    /* Environmental Impact Box */
    .impact-box {
        background: linear-gradient(135deg, #16A34A 0%, #15803D 100%);
        color: white;
        border-radius: 14px;
        padding: 18px;
        margin-top: 16px;
    }
    
    .impact-box h4 {
        margin: 0 0 6px 0;
        font-size: 15px;
        font-weight: 700;
        color: white;
    }
    
    .impact-box p {
        margin: 0;
        font-size: 13px;
        color: #DCFCE7;
        line-height: 1.45;
    }

    /* Clean Streamlit file uploader override */
    [data-testid="stFileUploader"] {
        border: 2px dashed #CBD5E1;
        border-radius: 16px;
        padding: 20px 10px;
        background: #F8FAFC;
        transition: all 0.2s ease;
    }
    
    [data-testid="stFileUploader"]:hover {
        border-color: #16A34A;
        background: #F0FDF4;
    }
</style>
""", unsafe_allow_html=True)

# Cache predictors for smooth high-speed inference
@st.cache_resource
def load_predictor(model_name: str):
    return WastePredictor(model_name=model_name, project_root=str(current_dir))


def load_pil_image(source) -> Image.Image:
    """Safely open an image, apply EXIF orientation, and copy into memory."""
    with Image.open(source) as img:
        return ImageOps.exif_transpose(img).copy()


CHAMPION_MODEL_LABEL = "MobileNetV2 (Champion - 89.3% Acc)"
MODEL_OPTIONS = [
    CHAMPION_MODEL_LABEL,
    "EfficientNet-B0 (Transfer Learning - 88.2% Acc)",
    "Custom CNN (From-Scratch Baseline - 29.7% Acc)",
]


def switch_to_champion_model():
    """Callback to switch both active_model and the sidebar selectbox key."""
    st.session_state["active_model"] = CHAMPION_MODEL_LABEL
    st.session_state["model_selector"] = CHAMPION_MODEL_LABEL


def select_sample(sample_path: str):
    """Select a sample gallery item and clear previous upload/camera state."""
    st.session_state["active_sample"] = sample_path
    st.session_state["uploader_version"] += 1
    st.session_state["camera_version"] += 1


def clear_sample():
    """Clear the active sample image."""
    st.session_state["active_sample"] = None

# Environmental impact mapping for each category
ENVIRONMENTAL_IMPACT = {
    "battery": "Prevented heavy metal groundwater toxicity (lead/cadmium) and mitigated high-temperature landfill fires.",
    "biological": "Diverted methane-producing organics from landfill into nutrient-dense compost for regenerative soil.",
    "brown-glass": "Saved 30% kiln melting energy and reduced raw soda ash extraction through closed-loop cullet recycling.",
    "cardboard": "Conserved 17 mature trees and 7,000 gallons of water per ton of corrugated packaging recycled.",
    "clothes": "Reduced synthetic microfiber microplastic leaching and prolonged high-carbon textile life cycle.",
    "green-glass": "Eliminated carbon dioxide emissions from virgin silica melting and conserved industrial glass flux.",
    "metal": "Reduced bauxite mining impact and saved 95% of electrical energy required to produce virgin aluminum.",
    "paper": "Conserved 60% pulping water and avoided 1 metric ton of greenhouse gas emissions per ton of clean fiber.",
    "plastic": "Diverted persistent petroleum-based polymers from marine ecosystems and reduced fossil fuel cracking demand.",
    "shoes": "Spared composite rubber and EVA foam from 1,000-year landfill decomposition cycles.",
    "trash": "Ensured controlled municipal containment and prevented illegal open burning and hazardous fly-ash release.",
    "white-glass": "Provided pure clear cullet for infinite container remanufacturing with zero quality degradation."
}

# --- Top Navigation Bar ---
st.markdown("""<div class="binwise-navbar">
    <div class="nav-brand">
        <div class="nav-brand-logo">♻️</div>
        <div class="nav-brand-text">
            <h1>Automated Municipal Solid Waste & Recyclable Material Sorting System</h1>
            <p>Intelligent Waste Classification & Recycling Recommendation System Using Deep Learning</p>
        </div>
    </div>
    <div class="nav-links">
        <a class="nav-link nav-link-active" href="#">Home</a>
        <a class="nav-link" href="#about">About</a>
        <div class="nav-icon-badge" title="Save / Bookmark">🔖</div>
    </div>
</div>""", unsafe_allow_html=True)

# --- Hero Section ---
st.markdown("""
<div class="hero-container">
    <div class="hero-title">Classify Your Waste</div>
    <div class="hero-subtitle">Upload or capture an image to get AI-powered disposal recommendations</div>
</div>
""", unsafe_allow_html=True)

# --- Session State Management ---
if "active_model" not in st.session_state or st.session_state["active_model"] not in MODEL_OPTIONS:
    st.session_state["active_model"] = CHAMPION_MODEL_LABEL
if "model_selector" not in st.session_state or st.session_state["model_selector"] not in MODEL_OPTIONS:
    st.session_state["model_selector"] = st.session_state["active_model"]
if "active_sample" not in st.session_state:
    st.session_state["active_sample"] = None
if "uploader_version" not in st.session_state:
    st.session_state["uploader_version"] = 0
if "camera_version" not in st.session_state:
    st.session_state["camera_version"] = 0

# --- Sidebar Controls ---
with st.sidebar:
    st.markdown("### ⚙️ System Controls")

    model_choice = st.selectbox(
        "🧠 Deep Learning Architecture",
        MODEL_OPTIONS,
        key="model_selector"
    )
    st.session_state["active_model"] = model_choice
    
    # Map label to internal model key
    if "MobileNetV2" in model_choice:
        active_model_key = "mobilenet_v2"
        st.success("🏆 Champion model active. Highest Macro F1 (0.8549) and 89.3% test accuracy.")
    elif "EfficientNet" in model_choice:
        active_model_key = "efficientnet_b0"
        st.info("⚡ Transfer learning active. 88.2% test accuracy.")
    else:
        active_model_key = "custom_cnn"
        st.warning("⚠️ From-scratch research baseline (29.7% test accuracy). May misclassify items. Use MobileNetV2 or EfficientNet-B0 for accurate production sorting.")
        
    confidence_threshold = st.slider(
        "🛡️ Safety Confidence Threshold",
        min_value=0.10,
        max_value=0.95,
        value=0.50,
        step=0.05,
        help="Predictions below this score trigger a low-confidence safety warning requiring human inspection."
    )
    
    st.markdown("---")
    st.markdown("### 📸 Quick Test Gallery")
    st.caption("Click any sample item below to test classification:")
    
    sample_dir = current_dir / "dataset" / "garbage_classification"
    if not sample_dir.exists():
        root_sample_dir = Path(__file__).resolve().parent / "garbage_classification"
        if root_sample_dir.exists():
            sample_dir = root_sample_dir

    sample_categories = ["battery", "cardboard", "plastic", "green-glass", "metal", "biological"]
    
    # Curated, unambiguous, high-confidence benchmark samples
    CURATED_SAMPLES = {
        "battery": "battery10.jpg",
        "cardboard": "cardboard126.jpg",
        "plastic": "plastic106.jpg",
        "green-glass": "green-glass128.jpg",
        "metal": "metal138.jpg",
        "biological": "biological139.jpg"
    }

    # Automatically migrate any legacy/ambiguous sample in session state to curated benchmark sample
    if st.session_state.get("active_sample"):
        current_sample_name = Path(st.session_state["active_sample"]).name
        if current_sample_name == "metal1.jpg":
            st.session_state["active_sample"] = str(sample_dir / "metal" / "metal138.jpg")
        elif current_sample_name == "battery1.jpg":
            st.session_state["active_sample"] = str(sample_dir / "battery" / "battery10.jpg")
    
    cols_s = st.columns(2)
    for idx, cat in enumerate(sample_categories):
        cat_dir = sample_dir / cat
        if cat_dir.exists():
            curated_file = cat_dir / CURATED_SAMPLES.get(cat, "")
            if curated_file.exists():
                sample_target = str(curated_file)
            else:
                imgs = list(cat_dir.glob("*.jpg"))
                sample_target = str(imgs[0]) if imgs else None
                
            if sample_target:
                cols_s[idx % 2].button(
                    f"🔍 {cat.capitalize()}",
                    key=f"quick_{cat}",
                    width="stretch",
                    on_click=select_sample,
                    args=(sample_target,),
                )

    st.markdown("---")
    st.markdown("### 📊 Dataset Reference")
    st.markdown("""
    - **Dataset:** 12 Classes (15,515 images)
    - **Champion Model:** MobileNetV2
    - **Inference Latency:** ~22 ms / image
    - **Validation Accuracy:** 92.8%
    """)

# Load active predictor
try:
    predictor = load_predictor(active_model_key)
except Exception as exc:
    st.error(f"❌ Failed to load model `{active_model_key}`: {exc}")
    st.stop()

# --- Main 2-Card Layout ---
col_left, col_right = st.columns([1, 1], gap="large")

# Container variables
image_to_process = None

# Left Card: Capture or Upload
with col_left:
    with st.container(border=True, key="capture_card"):
        st.markdown('<div class="card-header-title">Capture or Upload</div>', unsafe_allow_html=True)

        input_mode = st.radio(
            "Input Mode",
            options=["📤 Upload", "📷 Camera"],
            horizontal=True,
            label_visibility="collapsed",
            key="input_mode_radio",
        )
        st.caption("💡 **Tip:** Center on **one waste item** at a time for highest classification certainty (90%+ accuracy).")

        if input_mode == "📤 Upload":
            uploaded_file = st.file_uploader(
                "Click or drag to upload an image",
                type=["jpg", "jpeg", "png"],
                help="Supports JPG, PNG, JPEG formats",
                label_visibility="visible",
                key=f"uploader_{st.session_state['uploader_version']}",
            )
            if uploaded_file is not None:
                st.session_state["active_sample"] = None
                try:
                    image_to_process = load_pil_image(uploaded_file)
                    st.image(image_to_process, caption="Uploaded Image Preview", width="stretch")
                except Exception as exc:
                    st.error(f"❌ Could not read uploaded image: {exc}")
        else:
            camera_file = st.camera_input(
                "Capture an item with your webcam",
                key=f"camera_{st.session_state['camera_version']}",
            )
            if camera_file is not None:
                st.session_state["active_sample"] = None
                try:
                    image_to_process = load_pil_image(camera_file)
                    st.image(image_to_process, caption="Captured Image Preview", width="stretch")
                except Exception as exc:
                    st.error(f"❌ Could not read captured image: {exc}")

        # Sample image from gallery
        if image_to_process is None and st.session_state["active_sample"] is not None:
            sample_path = Path(st.session_state["active_sample"])
            if sample_path.exists():
                try:
                    image_to_process = load_pil_image(sample_path)
                    st.info(f"Loaded sample image: **{sample_path.name}** (from `{sample_path.parent.name}` category)")
                    st.image(image_to_process, caption=f"Active Sample: {sample_path.name}", width="stretch")
                    st.button(
                        "🗑️ Clear Sample",
                        key="clear_sample_btn",
                        width="stretch",
                        on_click=clear_sample,
                    )
                except Exception as exc:
                    st.error(f"❌ Could not load sample image `{sample_path.name}`: {exc}")
            else:
                st.warning(f"⚠️ Sample image not found: `{sample_path}`")
                st.session_state["active_sample"] = None

# Right Card: Analysis Results
with col_right:
    with st.container(border=True, key="results_card"):
        st.markdown('<div class="card-header-title">Analysis Results</div>', unsafe_allow_html=True)

        if image_to_process is None:
            st.markdown("""
<div style="text-align: center; padding: 60px 20px;">
    <div style="font-size: 64px; margin-bottom: 16px;">♻️</div>
    <div style="font-size: 18px; font-weight: 700; color: #334155; margin-bottom: 8px;">
        Upload or capture an image to get started
    </div>
    <p style="font-size: 14px; color: #64748B; max-width: 340px; margin: 0 auto; line-height: 1.5;">
        Upload a photo or capture an item on the left to receive AI-powered classification and recycling recommendations.
    </p>
</div>
""", unsafe_allow_html=True)
        else:
            res = None
            latency_ms = 0.0
            try:
                with st.spinner("🤖 Analyzing waste material with deep neural network..."):
                    start_t = time.time()
                    res = predictor.predict(image_to_process, confidence_threshold=confidence_threshold)
                    latency_ms = (time.time() - start_t) * 1000.0
            except Exception as exc:
                st.error(f"❌ Inference failed: {exc}")

            if res is not None:
                top_class = res["predicted_class"]
                conf_pct = res["confidence_pct"]
                is_low_conf = res["is_low_confidence"]
                rec = res["recommendation"]
                probs = res["probabilities"]

                # Callout if Custom CNN baseline is active
                if active_model_key == "custom_cnn":
                    st.warning("⚠️ **Notice: 'Custom CNN' Baseline Active.** The Custom CNN is a non-pretrained model trained from scratch with only 29.7% baseline accuracy, which explains any misclassifications. For accurate real-world classification, switch to MobileNetV2 (Champion).")
                    st.button(
                        "⚡ Switch to MobileNetV2 Champion (89.3% Accuracy)",
                        key="switch_to_mobilenet_btn",
                        type="primary",
                        width="stretch",
                        on_click=switch_to_champion_model,
                    )

                # Classification Header & Badges
                badge_class = "badge-warning" if is_low_conf else "badge-success"
                badge_icon = "⚠️ Low Confidence" if is_low_conf else "✅ Confident Match"

                st.markdown(f"""<div style="display: flex; justify-content: space-between; align-items: center;">
    <span class="result-badge {badge_class}">{badge_icon} ({conf_pct}%)</span>
    <span style="font-size: 12px; color: #64748B; font-weight: 600;">Latency: {latency_ms:.1f}ms</span>
</div>
<div class="category-title">{html.escape(rec['title'])}</div>
<div class="confidence-meter">
    Model: <strong>{html.escape(active_model_key.upper())}</strong> | Designated Bin: <strong>{html.escape(rec['bin_color_guidance'])}</strong>
</div>""", unsafe_allow_html=True)

                # Progress bar of confidence
                st.progress(min(1.0, max(0.0, float(conf_pct) / 100.0)))

                # Action Guidance
                st.markdown(f"""<div class="guidance-box">
    <h4>📌 Recommended Disposal Action</h4>
    <p>{html.escape(rec['recommended_action'])}</p>
</div>""", unsafe_allow_html=True)

                # Preparation Steps
                st.markdown("**🛠️ Preparation Checklist:**")
                for step in rec["preparation_steps"]:
                    st.markdown(f"- {step}")

                # Contamination Warnings
                st.markdown(f"""<div class="warning-box">
    <h4>⚠️ Contamination & Safety Notice</h4>
    <p>{html.escape(rec['contamination_warnings'])}</p>
</div>""", unsafe_allow_html=True)

                # Environmental Impact Box
                impact_text = ENVIRONMENTAL_IMPACT.get(top_class, "Promoted circular resource recovery and avoided raw virgin extraction.")
                st.markdown(f"""<div class="impact-box">
    <h4>🌱 Environmental Impact</h4>
    <p>{html.escape(impact_text)}</p>
</div>""", unsafe_allow_html=True)

                # Expandable Probability Distribution
                with st.expander("📊 View All 12-Class Probability Scores", expanded=False):
                    chart_df = pd.DataFrame({
                        "Category": list(probs.keys()),
                        "Probability (%)": [round(v * 100, 2) for v in probs.values()]
                    }).sort_values(by="Probability (%)", ascending=False)

                    st.bar_chart(
                        chart_df.set_index("Category"),
                        horizontal=True,
                        color="#16A34A",
                        sort="-Probability (%)",
                    )

# --- Bottom Section: About and Architecture Overview ---
st.markdown("<div id='about' style='margin-top: 45px;'></div>", unsafe_allow_html=True)
with st.expander("ℹ️ About Waste Sorting & Deep Learning Pipeline Architecture", expanded=False):
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.markdown("#### 12 Municipal Classes")
        st.markdown("""
        - **E-Waste:** Battery
        - **Fibers:** Cardboard, Paper, Clothes, Shoes
        - **Rigid Packaging:** Metal, Plastic
        - **Glass Types:** Brown, Green, White Glass
        - **Residuals:** Biological, General Trash
        """)
    with col_b:
        st.markdown("#### Preprocessing & Regularization")
        st.markdown("""
        - **Zero Leakage:** SHA-256 and pHash grouping
        - **Class-Weighted Loss:** 8.77x imbalance handling
        - **MixUp & CutMix:** Soft-label augmentation
        - **AdamW:** Cosine Annealing LR scheduling
        """)
    with col_c:
        st.markdown("#### Model Performance")
        st.markdown("""
        - **MobileNetV2 (Champion):** 89.32% Accuracy
        - **EfficientNet-B0:** 88.16% Accuracy
        - **Custom CNN (Baseline):** 29.74% Accuracy
        - **Edge Deployment Ready:** 22 ms inference
        """)
