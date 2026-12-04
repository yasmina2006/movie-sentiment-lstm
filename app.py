import streamlit as st

from src.predict import load_artifacts, predict_review

st.set_page_config(page_title="IMDb Movie Rating Predictor (LSTM)", page_icon="🎬", layout="centered")

st.title("🎬 Movie Review Rating Predictor (LSTM)")
st.caption("AIML102 Team Project — Predicting 1.0 to 10.0 Star Ratings from Raw Reviews")

SAMPLES = {
    "Custom review (type your own)": "",
    "Positive sample (~9/10)": (
        "An unforgettable masterpiece with breathtaking cinematography, sharp writing, "
        "and deeply moving performances from the entire cast. Easily the best film of the year."
    ),
    "Mixed sample (~5.5/10)": (
        "The visuals and soundtrack were impressive, and the lead actor tried his best, "
        "but the second half dragged badly and the ending felt rushed and predictable."
    ),
    "Negative sample (~2/10)": (
        "A complete waste of two hours. Wooden acting, incoherent plot holes, and terrible "
        "dialogue made it nearly impossible to finish watching."
    ),
}


@st.cache_resource
def get_model_and_vocab():
    return load_artifacts()


try:
    model, vocab, device = get_model_and_vocab()
except FileNotFoundError as err:
    st.error(str(err))
    st.stop()

preset = st.selectbox("Choose a sample review or write your own:", list(SAMPLES.keys()))
review_text = st.text_area(
    "Movie Review Text:",
    value=SAMPLES[preset],
    height=180,
    placeholder="Paste or type a movie review here...",
)

if st.button("Predict Rating", type="primary"):
    if not review_text.strip():
        st.warning("Please enter a movie review first.")
    else:
        rating, label = predict_review(review_text, model, vocab, device)
        col1, col2 = st.columns(2)
        col1.metric("Predicted Rating", f"{rating} / 10.0")
        col2.metric("Overall Sentiment", label)
        st.progress(min(max((rating - 1.0) / 9.0, 0.0), 1.0))
