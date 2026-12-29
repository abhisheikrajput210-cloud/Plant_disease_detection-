import streamlit as st
from PIL import Image
import time

from src.predict import load_artifacts, predict_disease

# ──────────────────────────────────────────────────────────────
# Page configuration
# ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="LeafGuard · Plant Disease Detection",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────
# Theme-aware CSS (works in both Light & Dark mode)
# ──────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* ---------- General ---------- */
    .main .block-container {
        padding-top: 1.8rem;
        padding-bottom: 3rem;
        max-width: 1180px;
    }

    h1, h2, h3 {
        letter-spacing: -0.02em;
    }

    /* ---------- Metric cards (theme aware) ---------- */
    div[data-testid="stMetric"] {
        background: rgba(34, 197, 94, 0.08);
        border: 1px solid rgba(34, 197, 94, 0.25);
        border-radius: 14px;
        padding: 18px 20px;
    }

    /* Dark mode – stronger contrast */
    [data-theme="dark"] div[data-testid="stMetric"] {
        background: rgba(34, 197, 94, 0.12);
        border: 1px solid rgba(34, 197, 94, 0.35);
    }

    div[data-testid="stMetric"] label {
        font-weight: 600 !important;
        opacity: 0.85;
    }

    /* ---------- Sidebar ---------- */
    section[data-testid="stSidebar"] {
        border-right: 1px solid rgba(128, 128, 128, 0.2);
    }

    /* ---------- File uploader ---------- */
    [data-testid="stFileUploader"] {
        border: 2px dashed rgba(34, 197, 94, 0.45);
        border-radius: 14px;
        padding: 0.8rem;
        background: rgba(34, 197, 94, 0.05);
    }

    [data-theme="dark"] [data-testid="stFileUploader"] {
        background: rgba(34, 197, 94, 0.08);
        border-color: rgba(34, 197, 94, 0.4);
    }

    /* ---------- Progress bars ---------- */
    .stProgress > div > div > div > div {
        background-color: #22c55e;
    }

    /* ---------- Recommendation badges ---------- */
    .badge {
        display: inline-block;
        padding: 0.3rem 0.9rem;
        border-radius: 9999px;
        font-size: 0.82rem;
        font-weight: 600;
        margin-bottom: 0.6rem;
    }
    .badge-healthy {
        background: rgba(34, 197, 94, 0.18);
        color: #4ade80;
        border: 1px solid rgba(34, 197, 94, 0.35);
    }
    .badge-diseased {
        background: rgba(239, 68, 68, 0.18);
        color: #f87171;
        border: 1px solid rgba(239, 68, 68, 0.35);
    }

    /* Light mode overrides for badges */
    [data-theme="light"] .badge-healthy {
        background: #dcfce7;
        color: #166534;
        border-color: #86efac;
    }
    [data-theme="light"] .badge-diseased {
        background: #fee2e2;
        color: #991b1b;
        border-color: #fca5a5;
    }

    /* ---------- Info / tip boxes ---------- */
    .info-box {
        border-radius: 12px;
        padding: 1rem 1.25rem;
        margin: 0.8rem 0;
        border-left: 4px solid #22c55e;
        background: rgba(34, 197, 94, 0.08);
    }

    /* ---------- Footer ---------- */
    .footer {
        text-align: center;
        opacity: 0.55;
        font-size: 0.82rem;
        margin-top: 2.8rem;
        padding-top: 1.2rem;
        border-top: 1px solid rgba(128, 128, 128, 0.25);
    }

    /* ---------- Clean table in sidebar ---------- */
    .sidebar-table td, .sidebar-table th {
        padding: 0.35rem 0.5rem;
        font-size: 0.88rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ──────────────────────────────────────────────────────────────
# Model loading (cached)
# ──────────────────────────────────────────────────────────────
@st.cache_resource
def get_model_and_classes():
    return load_artifacts()


# ──────────────────────────────────────────────────────────────
# Disease knowledge base
# ──────────────────────────────────────────────────────────────
DISEASE_INFO = {
    "Pepper__bell___Bacterial_spot": {
        "crop": "Pepper (Bell)",
        "status": "Diseased",
        "description": "Bacterial spot causes dark, water-soaked lesions on leaves and fruit. It thrives in warm, wet conditions.",
        "actions": [
            "Remove and destroy infected leaves/plants",
            "Avoid overhead watering",
            "Apply copper-based bactericides early",
            "Rotate crops and use disease-free seed",
        ],
    },
    "Pepper__bell___healthy": {
        "crop": "Pepper (Bell)",
        "status": "Healthy",
        "description": "No disease symptoms detected. The leaf appears healthy.",
        "actions": [
            "Continue regular monitoring",
            "Maintain good airflow and balanced fertilization",
            "Water at the base to keep foliage dry",
        ],
    },
    "Potato___Early_blight": {
        "crop": "Potato",
        "status": "Diseased",
        "description": "Early blight produces concentric target-like spots on older leaves and can reduce yield significantly.",
        "actions": [
            "Remove lower infected leaves",
            "Apply fungicides containing chlorothalonil or mancozeb",
            "Ensure adequate spacing and nitrogen balance",
            "Practice crop rotation",
        ],
    },
    "Potato___Late_blight": {
        "crop": "Potato",
        "status": "Diseased",
        "description": "Late blight is a highly destructive disease causing rapid leaf collapse and tuber rot. Act quickly.",
        "actions": [
            "Remove and destroy all infected plant material immediately",
            "Apply systemic fungicides (e.g. metalaxyl) promptly",
            "Avoid working in wet fields",
            "Hill soil around plants to protect tubers",
        ],
    },
    "Potato___healthy": {
        "crop": "Potato",
        "status": "Healthy",
        "description": "The potato leaf shows no signs of disease.",
        "actions": [
            "Monitor regularly, especially during humid weather",
            "Maintain proper plant spacing",
            "Use certified disease-free seed potatoes",
        ],
    },
    "Tomato___Bacterial_spot": {
        "crop": "Tomato",
        "status": "Diseased",
        "description": "Bacterial spot leads to small, dark, greasy-looking spots that can coalesce and cause defoliation.",
        "actions": [
            "Remove infected leaves",
            "Apply copper sprays",
            "Avoid working plants when wet",
            "Use disease-free transplants",
        ],
    },
    "Tomato___Early_blight": {
        "crop": "Tomato",
        "status": "Diseased",
        "description": "Early blight shows dark concentric rings on lower leaves and can spread upward, reducing fruit production.",
        "actions": [
            "Prune lower leaves for better airflow",
            "Mulch to prevent soil splash",
            "Apply fungicides at first sign",
            "Rotate crops yearly",
        ],
    },
    "Tomato___Late_blight": {
        "crop": "Tomato",
        "status": "Diseased",
        "description": "Late blight causes large, water-soaked lesions and white fungal growth. It can destroy a crop in days.",
        "actions": [
            "Destroy infected plants immediately",
            "Apply protectant + systemic fungicides",
            "Improve air circulation",
            "Avoid overhead irrigation",
        ],
    },
    "Tomato___Leaf_Mold": {
        "crop": "Tomato",
        "status": "Diseased",
        "description": "Leaf mold appears as pale green or yellow spots on upper leaf surfaces with olive-green mold underneath.",
        "actions": [
            "Increase greenhouse ventilation",
            "Reduce humidity",
            "Remove heavily infected leaves",
            "Use resistant varieties when possible",
        ],
    },
    "Tomato___Septoria_leaf_spot": {
        "crop": "Tomato",
        "status": "Diseased",
        "description": "Septoria produces numerous small circular spots with dark borders and light centers, often starting on lower leaves.",
        "actions": [
            "Remove lower infected foliage",
            "Mulch soil surface",
            "Apply fungicides containing chlorothalonil",
            "Avoid wetting foliage",
        ],
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "crop": "Tomato",
        "status": "Diseased",
        "description": "Two-spotted spider mites cause stippling, yellowing, and fine webbing on the undersides of leaves.",
        "actions": [
            "Spray underside of leaves with water or insecticidal soap",
            "Introduce predatory mites if available",
            "Avoid broad-spectrum insecticides that kill beneficials",
            "Keep plants well-watered to reduce stress",
        ],
    },
    "Tomato___Target_Spot": {
        "crop": "Tomato",
        "status": "Diseased",
        "description": "Target spot shows circular lesions with concentric rings, similar to early blight but often more aggressive.",
        "actions": [
            "Remove infected leaves",
            "Improve air flow and reduce leaf wetness",
            "Apply appropriate fungicides",
            "Practice crop rotation",
        ],
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "crop": "Tomato",
        "status": "Diseased",
        "description": "TYLCV causes upward curling, yellowing of leaf margins, and stunted growth. It is transmitted by whiteflies.",
        "actions": [
            "Control whiteflies with sticky traps or insecticides",
            "Remove and destroy infected plants",
            "Use virus-resistant cultivars",
            "Reflective mulches can reduce whitefly landing",
        ],
    },
    "Tomato___Tomato_mosaic_virus": {
        "crop": "Tomato",
        "status": "Diseased",
        "description": "Mosaic virus produces mottled light/dark green patterns, leaf distortion, and reduced fruit quality.",
        "actions": [
            "Remove infected plants promptly",
            "Disinfect tools and hands between plants",
            "Control aphids (possible vectors)",
            "Use resistant varieties and certified seed",
        ],
    },
    "Tomato___healthy": {
        "crop": "Tomato",
        "status": "Healthy",
        "description": "No disease symptoms detected on this tomato leaf.",
        "actions": [
            "Continue regular scouting",
            "Maintain balanced nutrition and watering",
            "Ensure good air circulation around plants",
        ],
    },
}


def get_disease_info(label: str) -> dict:
    if label in DISEASE_INFO:
        return DISEASE_INFO[label]

    is_healthy = "healthy" in label.lower()
    return {
        "crop": "Unknown",
        "status": "Healthy" if is_healthy else "Diseased",
        "description": "Detailed information for this class is not available yet.",
        "actions": [
            "Consult a local agricultural extension service",
            "Monitor the plant closely",
            "Isolate if disease is suspected",
        ],
    }


def clean_label(label: str) -> str:
    """Make class names more readable."""
    return (
        label.replace("___", " · ")
        .replace("__", " ")
        .replace("_", " ")
        .strip()
    )


# ──────────────────────────────────────────────────────────────
# Main App
# ──────────────────────────────────────────────────────────────
def main():
    # ── Header ────────────────────────────────────────────────
    st.title("🌿 LeafGuard")
    st.markdown(
        """
        **AI-powered plant disease detection** for Pepper, Potato & Tomato leaves.  
        Upload a clear leaf photo to get an instant diagnosis, confidence score,  
        Grad-CAM attention map, and recommended actions.
        """
    )

    # ── Sidebar ───────────────────────────────────────────────
    with st.sidebar:
        st.header("⚙️ Settings")
        show_gradcam = st.toggle("Show Grad-CAM Heatmap", value=True)

        confidence_threshold = st.slider(
            "Confidence Alert Threshold",
            min_value=0.50,
            max_value=0.99,
            value=0.75,
            step=0.01,
            help="Show a warning if the top prediction confidence is below this value.",
        )

        st.divider()
        st.subheader("📊 Model Info")
        st.markdown(
            """
            | Metric | Value |
            |--------|-------|
            | **Architecture** | MobileNetV2 (Fine-tuned) |
            | **Classes** | 15 |
            | **Crops** | Pepper · Potato · Tomato |
            | **Test Accuracy** | 93.28% |
            | **Macro F1** | 0.9229 |
            """
        )

        st.divider()
        st.subheader("📋 How to use")
        st.markdown(
            """
            1. Take a **clear, well-lit** photo of a single leaf  
            2. Prefer natural lighting + plain background  
            3. Avoid blurry or heavily shadowed images  
            4. Upload **JPG / PNG** and wait for analysis  
            """
        )

        st.divider()
        st.caption("Built with Streamlit · MobileNetV2 · Grad-CAM")

    # ── Load model ────────────────────────────────────────────
    try:
        model, class_names = get_model_and_classes()
    except FileNotFoundError as e:
        st.error(f"❌ Model artifacts missing: {e}")
        st.info("Please ensure the model weights and class labels are present.")
        st.stop()
    except Exception as e:
        st.error(f"❌ Failed to load model: {e}")
        st.stop()

    # ── File uploader ─────────────────────────────────────────
    uploaded_file = st.file_uploader(
        "Upload a plant leaf image",
        type=["jpg", "jpeg", "png"],
        help="Supported formats: JPG, JPEG, PNG",
    )

    if uploaded_file is None:
        st.info("👆 Upload a clear leaf photo to begin diagnosis.")
        with st.expander("💡 Tips for best results"):
            st.markdown(
                """
                - Capture the **entire leaf** with good focus  
                - Prefer **daylight** or bright indoor lighting  
                - Avoid extreme close-ups that cut off the leaf edge  
                - One leaf per photo works best  
                """
            )
        return

    # ── Load image ────────────────────────────────────────────
    try:
        image = Image.open(uploaded_file).convert("RGB")
    except Exception as e:
        st.error(f"Could not open image: {e}")
        return

    # ── Prediction ────────────────────────────────────────────
    with st.spinner("🔍 Analyzing leaf image…"):
        start = time.perf_counter()
        result = predict_disease(
            image,
            model,
            class_names,
            include_gradcam=show_gradcam,
        )
        latency_ms = result.get("latency_ms", (time.perf_counter() - start) * 1000)

    label = result["label"]
    confidence = result["confidence"]
    is_healthy = result.get("is_healthy", "healthy" in label.lower())
    info = get_disease_info(label)

    # ── Metrics ───────────────────────────────────────────────
    st.markdown("### Diagnosis Summary")
    m1, m2, m3, m4 = st.columns(4)

    with m1:
        st.metric("Prediction", clean_label(label))
    with m2:
        st.metric("Confidence", f"{confidence * 100:.1f}%")
    with m3:
        st.metric("Latency", f"{latency_ms:.0f} ms")
    with m4:
        st.metric("Status", "Healthy ✅" if is_healthy else "Diseased ⚠️")

    if confidence < confidence_threshold:
        st.warning(
            f"⚠️ Confidence is below the **{confidence_threshold*100:.0f}%** threshold. "
            "Consider retaking the photo under better lighting or from a different angle."
        )

    st.divider()

    # ── Images ────────────────────────────────────────────────
    if show_gradcam and result.get("gradcam_overlay") is not None:
        col1, col2 = st.columns(2, gap="large")
        with col1:
            st.subheader("Uploaded Leaf")
            st.image(image, use_container_width=True)
        with col2:
            st.subheader("Grad-CAM Attention")
            st.image(result["gradcam_overlay"], use_container_width=True)
            st.caption("Red / yellow regions = areas the model focused on most")
    else:
        st.subheader("Uploaded Leaf")
        st.image(image, width=440)

    st.divider()

    # ── Recommendation + Top-3 ────────────────────────────────
    left, right = st.columns([1.55, 1], gap="large")

    with left:
        st.subheader("Recommended Actions")
        badge_cls = "badge-healthy" if is_healthy else "badge-diseased"
        st.markdown(
            f'<span class="badge {badge_cls}">{info["status"]} · {info["crop"]}</span>',
            unsafe_allow_html=True,
        )
        st.markdown(f"**{info['description']}**")
        st.markdown("**What you should do:**")
        for action in info["actions"]:
            st.markdown(f"- {action}")

        if result.get("recommendation"):
            st.markdown("---")
            if is_healthy:
                st.success(result["recommendation"])
            else:
                st.warning(result["recommendation"])

    with right:
        st.subheader("Top-3 Predictions")
        top3 = result.get("top3", [])
        if not top3:
            st.write("No ranking available.")
        else:
            for i, item in enumerate(top3, 1):
                pct = item["confidence"] * 100
                st.markdown(f"**{i}. {clean_label(item['label'])}**")
                st.progress(min(max(item["confidence"], 0.0), 1.0))
                st.caption(f"{pct:.2f}%")

    # ── Footer ────────────────────────────────────────────────
    st.markdown(
        """
        <div class="footer">
            LeafGuard · Plant Disease Detection · MobileNetV2 · Grad-CAM<br>
            For educational & research purposes. Always consult local experts for critical decisions.
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()