from transformers import BartForConditionalGeneration, BartTokenizer

model_name = "facebook/bart-large-cnn"
tokenizer = BartTokenizer.from_pretrained(model_name)
model = BartForConditionalGeneration.from_pretrained(model_name)

def answer_with_context(context, question):
    prompt = f"Context: {context}\n\nQuestion: {question}\n\nAnswer:"
    inputs = tokenizer([prompt], return_tensors="pt", max_length=1024, truncation=True)
    output_ids = model.generate(**inputs, max_length=200, num_beams=4)
    return tokenizer.decode(output_ids[0], skip_special_tokens=True)
