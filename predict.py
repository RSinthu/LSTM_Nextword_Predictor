"""Load the trained next-word LSTM and make predictions.

Used by the Streamlit app (app.py), and can be run on its own:

    python predict.py "to be or not to"
"""
from pathlib import Path
import sys

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import text_to_word_sequence, tokenizer_from_json

HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "LSTM_Nextword_Predictor.keras"
TOKENIZER_PATH = HERE / "tokenizer.json"


class NextWordPredictor:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.seq_len = model.input_shape[1]                      # words of context
        self.vocab_size = tokenizer.num_words - 2                # minus padding and <OOV>
        self.oov_id = tokenizer.word_index[tokenizer.oov_token]
        self.special_ids = [0, self.oov_id]                      # never suggested

    @classmethod
    def load(cls, model_path=MODEL_PATH, tokenizer_path=TOKENIZER_PATH):
        model = tf.keras.models.load_model(model_path)
        tokenizer = tokenizer_from_json(Path(tokenizer_path).read_text(encoding="utf-8"))
        return cls(model, tokenizer)

    def next_word_probs(self, text):
        """Probability of every vocabulary word coming next after `text`."""
        ids = self.tokenizer.texts_to_sequences([text])[0][-self.seq_len:]
        x = pad_sequences([ids], maxlen=self.seq_len, padding="pre")
        probs = self.model(x, training=False).numpy()[0].astype("float64")
        probs[self.special_ids] = 0.0
        return probs

    def predict_next_words(self, text, k=5):
        """Top-k next-word suggestions for `text`, as (word, probability) pairs."""
        probs = self.next_word_probs(text)
        top = probs.argsort()[::-1][:k]
        return [(self.tokenizer.index_word[i], float(probs[i])) for i in top]

    def generate_text(self, seed_text, n_words=10, temperature=0.8, rng=None):
        """Continue `seed_text` by `n_words` words. temperature=0 means always take the top word."""
        rng = rng if rng is not None else np.random.default_rng()
        words = seed_text.lower().split()
        for _ in range(n_words):
            probs = self.next_word_probs(" ".join(words))
            if temperature == 0:
                next_id = int(probs.argmax())
            else:
                logits = np.log(probs + 1e-12) / temperature
                p = np.exp(logits - logits.max())
                p[self.special_ids] = 0.0
                next_id = int(rng.choice(len(p), p=p / p.sum()))
            words.append(self.tokenizer.index_word[next_id])
        return " ".join(words)

    def unknown_words(self, text):
        """Words in `text` the model doesn't know (they are treated as <OOV>)."""
        return [w for w in text_to_word_sequence(text)
                if self.tokenizer.texts_to_sequences([w])[0] == [self.oov_id]]


if __name__ == "__main__":
    phrase = " ".join(sys.argv[1:]) or "to be or not to"
    predictor = NextWordPredictor.load()
    print(f"{phrase!r} ->")
    for word, prob in predictor.predict_next_words(phrase):
        print(f"  {word:12s} {prob:.1%}")
    unknown = predictor.unknown_words(phrase)
    if unknown:
        print(f"unknown words: {', '.join(unknown)}")
