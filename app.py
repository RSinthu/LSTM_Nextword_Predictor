"""Streamlit app for the Shakespeare next-word predictor.

Run with:  streamlit run app.py
"""
import numpy as np
import streamlit as st

from predict import NextWordPredictor

st.set_page_config(page_title="Shakespeare Next-Word Predictor", page_icon="🪶")


@st.cache_resource(show_spinner="Loading model...")
def load_predictor():
    return NextWordPredictor.load()


predictor = load_predictor()


def append_word(word):
    """Button callback: add a suggested word to the text box."""
    st.session_state.text = f"{st.session_state.text.rstrip()} {word}".strip()


def use_generated():
    st.session_state.text = st.session_state.generated


if "text" not in st.session_state:
    st.session_state.text = "to be or not to"

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("About the model")
    st.markdown(
        f"""
An LSTM trained on three Shakespeare plays from the NLTK Gutenberg corpus:
*Hamlet*, *Macbeth* and *Julius Caesar*.

- Vocabulary: **{predictor.vocab_size:,} words** (words seen 3+ times in training)
- Context: the last **{predictor.seq_len} words** you type
- Test set: **10.0%** top-1, **24.4%** top-5 accuracy
  (always guessing the most common words: 5.1% / 15.8%)

The texts use original spellings, so the model knows
*haue*, *vpon* and *selfe* rather than *have*, *upon* and *self*.
"""
    )

# ---------------------------------------------------------------- main
st.title("🪶 Shakespeare Next-Word Predictor")
st.write("Type the start of a sentence and pick one of the suggested next words.")

st.text_input("Your text", key="text", placeholder="e.g. my lord i")
text = st.session_state.text

if text.strip():
    unknown = predictor.unknown_words(text)
    if unknown:
        st.caption(f"Words the model doesn't know (ignored): {', '.join(unknown)}")

    st.subheader("Next word")
    suggestions = predictor.predict_next_words(text, k=5)
    for col, (word, prob) in zip(st.columns(len(suggestions)), suggestions):
        col.button(f"{word}  ·  {prob:.0%}", key=f"suggest_{word}",
                   on_click=append_word, args=(word,), width="stretch")
    st.caption("Click a word to add it to your text.")
else:
    st.info("Type a few words to get suggestions.")

st.divider()

# ---------------------------------------------------------------- generation
st.subheader("Continue the text")
c1, c2 = st.columns(2)
n_words = c1.slider("Words to generate", 1, 30, 12)
temperature = c2.slider(
    "Creativity (temperature)", 0.0, 1.5, 0.7, 0.1,
    help="0 = always the most likely word (tends to repeat). "
         "Around 0.7 reads best. Higher = more surprising, less coherent.",
)
seed = st.number_input("Random seed (same seed = same result)", min_value=0, value=42, step=1)

if st.button("Generate", type="primary", disabled=not text.strip()):
    st.session_state.generated = predictor.generate_text(
        text, n_words=n_words, temperature=temperature, rng=np.random.default_rng(int(seed))
    )

if st.session_state.get("generated"):
    st.markdown(f"> {st.session_state.generated}")
    st.button("Use this as my text", on_click=use_generated)
