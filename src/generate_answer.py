from functools import lru_cache
from transformers import BartForConditionalGeneration, BartTokenizer
import torch

MODEL_NAME = "facebook/bart-large-cnn"

@lru_cache(maxsize=1)
def _load_tokenizer():
    try:
        return BartTokenizer.from_pretrained(MODEL_NAME, local_files_only=False)
    except Exception:
        # Fallback to a smaller model if BART fails
        return BartTokenizer.from_pretrained("facebook/bart-base")

@lru_cache(maxsize=1)
def _load_model():
    try:
        # Force CPU usage and proper weight loading
        model = BartForConditionalGeneration.from_pretrained(
            MODEL_NAME, 
            torch_dtype=torch.float32,
            device_map=None,
            local_files_only=False
        )
        model.eval()
        return model
    except Exception as e:
        print(f"Failed to load BART-large, trying BART-base: {e}")
        # Fallback to smaller model
        model = BartForConditionalGeneration.from_pretrained(
            "facebook/bart-base",
            torch_dtype=torch.float32,
            device_map=None
        )
        model.eval()
        return model

def answer_with_context(context, question):
    try:
        tokenizer = _load_tokenizer()
        model = _load_model()
        
        # Ensure we have some context
        if not context or len(context.strip()) == 0:
            return "No relevant context found to answer the question."
        
        prompt = f"Context: {context}\n\nQuestion: {question}\n\nAnswer:"
        
        # Tokenize with proper error handling
        inputs = tokenizer(
            [prompt], 
            return_tensors="pt", 
            max_length=1024, 
            truncation=True,
            padding=True
        )
        
        # Generate with error handling
        with torch.no_grad():
            output_ids = model.generate(
                **inputs, 
                max_length=200, 
                num_beams=2,  # Reduced for stability
                do_sample=False,
                early_stopping=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
        
        # Decode the response
        response = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        
        # Clean up the response (remove the prompt part)
        if "Answer:" in response:
            response = response.split("Answer:")[-1].strip()
        
        return response if response else "Unable to generate a meaningful answer."
        
    except Exception as e:
        print(f"Error in answer generation: {e}")
        return f"Error generating answer: {str(e)}"
