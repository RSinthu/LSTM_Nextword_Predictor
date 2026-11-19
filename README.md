# Shakespeare Next-Word Predictor (LSTM)

An LSTM language model that suggests the next word as you type, trained on three Shakespeare
plays (*Hamlet*, *Macbeth*, *Julius Caesar*) from the NLTK Gutenberg corpus. It comes with a
Streamlit app that shows the top-5 suggestions and can continue your text.

![App screenshot](docs/app_screenshot.png)

## Results

Scored on a held-out test set (5,402 predictions from text the model never saw):

| | Top-1 accuracy | Top-5 accuracy |
|---|---|---|
| **LSTM** | **10.0%** | **24.4%** |
| Baseline: always suggest the most common words (*the, and, to, i, of*) | 5.1% | 15.8% |

Test perplexity is 218 over a 1,887-word vocabulary. Top-5 matters most for a suggestion app:
the right word is among the five suggestions about one time in four.

Example suggestions:

| Input | Top-5 suggestions |
|---|---|
| my lord i | haue, am, will, do, know |
| i will | not, be, haue, know, you |
| what is the | king, matter, man, world, time |
| is this a dagger which i see before | me, you, the, him, thee |

## Project structure

| File | What it is |
|---|---|
| `LSTM.ipynb` | Training notebook: data cleaning, split, model, training, evaluation, saving |
| `predict.py` | `NextWordPredictor`: loads the saved model and makes predictions (also a command-line tool) |
| `app.py` | Streamlit app |
| `LSTM_Nextword_Predictor.keras` | Trained model |
| `tokenizer.json` | Tokenizer (vocabulary) used by the model |
| `requirements.txt` | Pinned dependencies |

## Setup

Requires **Python 3.10–3.13** (TensorFlow 2.20 does not support Python 3.14 yet).

```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

On macOS/Linux, activate with `source venv/bin/activate`.

## Run the app

```powershell
streamlit run app.py
```

Then open http://localhost:8501. Type a phrase, click a suggested word to add it, or use
**Continue the text** to generate several words. The *temperature* slider controls how
adventurous the generated text is: 0 always takes the most likely word (and tends to repeat),
around 0.7 reads best.

## Predict from the command line

```powershell
python predict.py "my lord i"
```

```
'my lord i' ->
  haue         11.2%
  am           7.7%
  will         7.1%
  do           4.0%
  know         3.1%
```

Or from Python:

```python
from predict import NextWordPredictor

predictor = NextWordPredictor.load()
predictor.predict_next_words("to be or not to", k=5)   # [('the', 0.076), ('be', 0.067), ...]
predictor.generate_text("the king", n_words=12, temperature=0.7)
```

## Retrain the model

Open `LSTM.ipynb` and run all cells (Jupyter or VS Code). Training takes about 5 minutes on
a CPU; random seeds are fixed, so you get the same model. The last cells overwrite
`LSTM_Nextword_Predictor.keras` and `tokenizer.json` and check that the saved files reload correctly.

## How it works

1. **Clean the text.** The Gutenberg plays include speaker tags (`Ham.`, `1.Murth.`) and stage
   directions (`Enter Ghost.`, `Exeunt.`). These are removed so the model learns only the
   spoken lines.
2. **Split without leakage.** The text is cut into blocks of 20 lines, and whole blocks go to
   train (80%), validation (10%) or test (10%), so no sentence is split between training and evaluation.
3. **Build samples.** A sliding window over each block: up to 13 previous words → next word.
   Words seen fewer than 3 times in training become `<OOV>` (unknown); samples whose target
   is `<OOV>` are dropped.
4. **Model.** Embedding (100) → Dropout → LSTM (150) → Dropout → Dense softmax over the
   vocabulary. Trained with sparse categorical cross-entropy and Adam, with early stopping on
   validation loss.

The first version of this model overfit badly (51% train vs. 4% validation accuracy, validation
loss rising from the first epoch). Cleaning the data, splitting it properly, shrinking the model
and using early stopping fixed that: train and validation scores now stay close.

## Limitations

- **Small corpus.** About 63,000 words of text, so suggestions are mostly common words and grammar
  (*the, my, haue, not*) rather than the exact word Shakespeare used.
- **Original spellings.** The texts use 1600s spellings: *haue*, *vpon*, *selfe*. Modern spellings
  like *have* are mostly unknown to the model.
- **Limited vocabulary.** Only 1,887 words; rarer words (e.g. *ears* in "lend me your ears")
  can never be suggested.
- **Greedy generation repeats itself** ("the king of the king of the king"); use a temperature
  around 0.7.

## Ideas for improvement

- Normalize old spellings (*haue* → *have*, *vpon* → *upon*) so variants count as one word.
- Train on more text, e.g. the full Shakespeare canon from Project Gutenberg.
- Try a larger model or pretrained word embeddings once there is more data.
