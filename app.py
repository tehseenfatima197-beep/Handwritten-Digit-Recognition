
import os
import numpy as np
from PIL import Image
import streamlit as st
from streamlit_drawable_canvas import st_canvas
import matplotlib.pyplot as plt

# TensorFlow
try:
    import tensorflow as tf
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Digit Recognizer",
    page_icon="✍️",
    layout="centered",
    initial_sidebar_state="collapsed",
)


# --------------------------------------------------
# CUSTOM CSS - ORIGINAL PURPLE UI
# --------------------------------------------------

st.markdown(
    """
    <style>

    .stApp {
        background: linear-gradient(
            135deg,
            #6a2ca0 0%,
            #5b46b8 55%,
            #5658c7 100%
        );
        color: #ffffff;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }

    #MainMenu {visibility: hidden;}
    header {visibility: hidden;}
    footer {visibility: hidden;}

    .block-container {
        padding-top: 2.2rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 820px !important;
    }

    .app-title {
        text-align: center;
        font-size: 2.3rem;
        font-weight: 700;
        color: #ffffff;
        margin-bottom: 0.25rem;
        letter-spacing: -0.3px;
    }

    .app-subtitle {
        text-align: center;
        font-size: 1.05rem;
        color: rgba(255, 255, 255, 0.92);
        margin-bottom: 2rem;
    }

    .main-pill-card {
        background-color: #ffffff;
        color: #111111;
        border-radius: 999px;
        padding: 22px 38px;
        box-shadow: 0 18px 40px rgba(18, 10, 48, 0.35);
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 22px;
        margin: 0 auto 22px auto;
    }

    .draw-label, .pred-label {
        font-size: 1.35rem;
        font-weight: 700;
        color: #111111;
        white-space: nowrap;
    }

    .prediction-box {
        width: 112px;
        height: 112px;
        border: 2px dashed #222222;
        border-radius: 4px;
        background-color: #ffffff;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        line-height: 1.05;
    }

    .pred-digit {
        font-size: 2.9rem;
        font-weight: 800;
        color: #111111;
    }

    .pred-conf {
        font-size: 0.95rem;
        font-weight: 700;
        color: #2e8b3c;
        margin-top: 4px;
        text-align: center;
    }

    div.stButton > button {
        width: 145px;
        height: 44px;
        border: none !important;
        border-radius: 7px !important;
        color: #ffffff !important;
        font-weight: 700 !important;
        font-size: 1.05rem !important;
        cursor: pointer;
        transition: transform 0.12s ease, opacity 0.15s ease;
    }

    div.stButton > button:hover {
        transform: translateY(-1px);
        opacity: 0.95;
    }

    .action-col div.stButton:nth-of-type(1) > button {
        background: linear-gradient(
            90deg,
            #32d5f5 0%,
            #6c63ff 100%
        ) !important;
        margin-bottom: 8px;
    }

    .action-col div.stButton:nth-of-type(2) > button {
        background: linear-gradient(
            90deg,
            #35d0f2 0%,
            #7367f0 100%
        ) !important;
    }

    div[data-testid="stExpander"] {
        background-color: #ffffff !important;
        color: #111111 !important;
        border-radius: 28px !important;
        border: none !important;
        box-shadow: 0 14px 32px rgba(18, 10, 48, 0.28);
        max-width: 440px;
        margin: 0 auto !important;
        overflow: hidden;
    }

    div[data-testid="stExpander"] summary {
        color: #111111 !important;
        font-weight: 700 !important;
        justify-content: center !important;
        padding: 10px 24px !important;
    }

    div[data-testid="stExpander"] div[data-testid="stExpanderDetails"] {
        background-color: #ffffff !important;
        color: #111111 !important;
        padding: 10px 20px 18px 20px !important;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

@st.cache_resource
def load_digit_model():

    model_path = "handwritten_digit_model.keras"

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            "handwritten_digit_model.keras not found!"
        )

    model = tf.keras.models.load_model(model_path)

    return model


# --------------------------------------------------
# IMAGE PREPROCESSING
# --------------------------------------------------

def preprocess_canvas_image(image_data):

    # Convert canvas image into grayscale
    img = Image.fromarray(
        image_data.astype("uint8")
    ).convert("L")

    # White digit on black background
    img = img.point(
        lambda p: 255 if p > 40 else 0
    )

    # Find digit boundaries
    bbox = img.getbbox()

    if bbox is None:
        return np.zeros(
            (1, 28, 28, 1),
            dtype=np.float32
        )

    # Crop the digit
    img = img.crop(bbox)

    # Resize while preserving aspect ratio
    img.thumbnail(
        (20, 20),
        Image.Resampling.LANCZOS
    )

    # Create black 28x28 image
    final_img = Image.new(
        "L",
        (28, 28),
        0
    )

    # Place digit in center
    x = (28 - img.width) // 2
    y = (28 - img.height) // 2

    final_img.paste(img, (x, y))

    # Center using center of mass
    arr = np.array(
        final_img,
        dtype=np.float32
    )

    total = arr.sum()

    if total > 0:

        rows, cols = np.indices(arr.shape)

        center_y = (rows * arr).sum() / total
        center_x = (cols * arr).sum() / total

        shift_y = int(round(13.5 - center_y))
        shift_x = int(round(13.5 - center_x))

        shifted = np.zeros_like(arr)

        src_y1 = max(0, -shift_y)
        src_y2 = min(28, 28 - shift_y)

        src_x1 = max(0, -shift_x)
        src_x2 = min(28, 28 - shift_x)

        dst_y1 = max(0, shift_y)
        dst_y2 = min(28, 28 + shift_y)

        dst_x1 = max(0, shift_x)
        dst_x2 = min(28, 28 + shift_x)

        shifted[
            dst_y1:dst_y2,
            dst_x1:dst_x2
        ] = arr[
            src_y1:src_y2,
            src_x1:src_x2
        ]

        arr = shifted

    # Normalize
    arr = arr / 255.0

    return arr.reshape(
        1, 28, 28, 1
    )


# --------------------------------------------------
# PREDICTION FUNCTION WITH VALIDATION
# --------------------------------------------------

def predict_digit(model, image_data):

    empty_probs = np.zeros(
        10,
        dtype=np.float32
    )

    if image_data is None:
        return "-", "", empty_probs

    # Check blank canvas
    gray = np.array(
        Image.fromarray(
            image_data.astype("uint8")
        ).convert("L")
    )

    if np.count_nonzero(gray > 40) < 5:
        return "-", "", empty_probs

    # Preprocess image
    x = preprocess_canvas_image(image_data)

    # Model prediction
    probs = model.predict(
        x,
        verbose=0
    )[0]

    probs = np.asarray(
        probs,
        dtype=np.float32
    )

    if probs.shape != (10,):
        raise ValueError(
            "Model must return 10 digit probabilities."
        )

    # Highest and second-highest probabilities
    sorted_probs = np.sort(probs)

    highest = float(sorted_probs[-1])
    second_highest = float(sorted_probs[-2])

    confidence = highest * 100

    margin = (
        highest - second_highest
    ) * 100

    # Validation thresholds
    MIN_CONFIDENCE = 80.0
    MIN_MARGIN = 20.0

    # Reject uncertain predictions
    if (
        confidence < MIN_CONFIDENCE
        or margin < MIN_MARGIN
    ):

        return (
            "?",
            "Unclear drawing",
            probs
        )

    # Accept prediction
    digit = int(np.argmax(probs))

    return (
        str(digit),
        f"{confidence:.1f}%",
        probs
    )


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "canvas_key" not in st.session_state:
    st.session_state.canvas_key = 0

if "pred_digit" not in st.session_state:
    st.session_state.pred_digit = "-"

if "pred_conf" not in st.session_state:
    st.session_state.pred_conf = ""

if "probs" not in st.session_state:
    st.session_state.probs = np.zeros(
        10,
        dtype=np.float32
    )


# --------------------------------------------------
# MODEL INITIALIZATION
# --------------------------------------------------

if not TF_AVAILABLE:
    st.error("TensorFlow is not installed.")
    st.stop()

try:
    model = load_digit_model()

except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown(
    '<div class="app-title">Digit Recognizer</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="app-subtitle">Try below!</div>',
    unsafe_allow_html=True
)


# --------------------------------------------------
# MAIN WHITE PILL CARD
# --------------------------------------------------

st.markdown(
    """
    <style>

    div[data-testid="stHorizontalBlock"]:has(.card-marker) {
        background-color: #ffffff;
        border-radius: 999px;
        padding: 18px 32px;
        box-shadow: 0 18px 40px rgba(18, 10, 48, 0.35);
        align-items: center;
        max-width: 760px;
        margin: 0 auto 22px auto;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


col_draw_lbl, col_canvas, col_btns, col_pred_lbl, col_pred_box = st.columns(
    [1.3, 1.5, 1.6, 1.3, 1.3],
    vertical_alignment="center"
)


# DRAW LABEL
with col_draw_lbl:

    st.markdown(
        '<span class="card-marker"></span>'
        '<div class="draw-label">Draw<br>a digit:</div>',
        unsafe_allow_html=True
    )


# DRAWING CANVAS
with col_canvas:

    canvas_result = st_canvas(
        fill_color="rgba(255, 255, 255, 1.0)",
        stroke_width=14,
        stroke_color="#FFFFFF",
        background_color="#000000",
        height=116,
        width=116,
        drawing_mode="freedraw",
        key=f"canvas_{st.session_state.canvas_key}",
        return_image_data=True,
    )


# BUTTONS
with col_btns:

    st.markdown(
        '<div class="action-col">',
        unsafe_allow_html=True
    )

    predict_clicked = st.button(
        "Predict",
        key="btn_predict"
    )

    clear_clicked = st.button(
        "Clear",
        key="btn_clear"
    )

    st.markdown(
        "</div>",
        unsafe_allow_html=True
    )


# PREDICTION ACTION
if predict_clicked:

    img_data = (
        canvas_result.image_data
        if canvas_result is not None
        else None
    )

    try:

        d_str, c_str, probs = predict_digit(
            model,
            img_data
        )

        st.session_state.pred_digit = d_str
        st.session_state.pred_conf = c_str
        st.session_state.probs = probs

    except Exception as e:

        st.error(
            f"Prediction error: {e}"
        )


# CLEAR ACTION
if clear_clicked:

    st.session_state.canvas_key += 1

    st.session_state.pred_digit = "-"
    st.session_state.pred_conf = ""

    st.session_state.probs = np.zeros(
        10,
        dtype=np.float32
    )

    st.rerun()


# PREDICTION LABEL
with col_pred_lbl:

    st.markdown(
        '<div class="pred-label">Prediction:</div>',
        unsafe_allow_html=True
    )


# PREDICTION RESULT BOX
with col_pred_box:

    confidence_html = ""

    if st.session_state.pred_digit not in ["-", "?"]:

        confidence_html = f"""
        <div class="pred-conf">
            {st.session_state.pred_conf}
        </div>
        """

    elif st.session_state.pred_digit == "?":

        confidence_html = """
        <div class="pred-conf">
            Unclear drawing
        </div>
        """

    st.markdown(
        f"""
        <div class="prediction-box">
            <div class="pred-digit">
                {st.session_state.pred_digit}
            </div>

            {confidence_html}

        </div>
        """,
        unsafe_allow_html=True
    )


# --------------------------------------------------
# STATISTICS GRAPH
# --------------------------------------------------

with st.expander(
    "📊 Statistics Graph",
    expanded=False
):

    digits = [
        str(i) for i in range(10)
    ]

    values = (
        st.session_state.probs * 100.0
    )

    fig, ax = plt.subplots(
        figsize=(5.2, 2.5)
    )

    bars = ax.bar(
        digits,
        values,
        color="#6c63ff",
        edgecolor="none",
        width=0.58
    )

    ax.set_ylim(0, 100)

    ax.set_xlabel(
        "Digit",
        fontsize=9,
        fontweight="bold",
        color="#222222"
    )

    ax.set_ylabel(
        "Confidence (%)",
        fontsize=9,
        fontweight="bold",
        color="#222222"
    )

    ax.set_title(
        "Class Probability Distribution",
        fontsize=10,
        fontweight="bold",
        color="#111111"
    )

    ax.tick_params(
        axis="both",
        labelsize=8,
        colors="#222222"
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    for bar, val in zip(bars, values):

        if val >= 2:

            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 2,
                f"{val:.0f}%",
                ha="center",
                va="bottom",
                fontsize=7,
                fontweight="bold",
                color="#222222"
            )

    st.pyplot(
        fig,
        use_container_width=True
    )

    plt.close(fig)
