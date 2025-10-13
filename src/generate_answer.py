from functools import lru_cache
from transformers import BartForConditionalGeneration, BartTokenizer

MODEL_NAME = "facebook/bart-large-cnn"

@lru_cache(maxsize=1)
def _load_tokenizer():
    return BartTokenizer.from_pretrained(MODEL_NAME)

@lru_cache(maxsize=1)
def _load_model():
    return BartForConditionalGeneration.from_pretrained(MODEL_NAME)

def answer_with_context(context, question):
    tokenizer = _load_tokenizer()
    model = _load_model()
    prompt = f"Context: {context}\n\nQuestion: {question}\n\nAnswer:"
    inputs = tokenizer([prompt], return_tensors="pt", max_length=1024, truncation=True)
    output_ids = model.generate(**inputs, max_length=200, num_beams=4)
    return tokenizer.decode(output_ids[0], skip_special_tokens=True)
