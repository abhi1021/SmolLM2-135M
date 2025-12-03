import gradio as gr
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from model import CustomSmolLM, ModelConfig
import os

from huggingface_hub import hf_hub_download

# Configuration
DEVICE = "cpu" # Spaces usually run on CPU unless GPU is requested
# We will host the heavy model weights in a separate Model Repository
MODEL_REPO_ID = "agileabhi/SmolLM2-135M-Mode"
MODEL_FILENAME = "model.pt" # Using the stripped version

print("Downloading model weights from Hub...")
try:
    MODEL_PATH = hf_hub_download(repo_id=MODEL_REPO_ID, filename=MODEL_FILENAME)
    print(f"✅ Model downloaded to {MODEL_PATH}")
except Exception as e:
    print(f"⚠️ Could not download model: {e}")
    MODEL_PATH = "model.pt" # Fallback to local

print("Loading model and tokenizer...")
tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")

config = ModelConfig()
model = CustomSmolLM(config)

# Load weights
if os.path.exists(MODEL_PATH):
    state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict)
    print("✅ Model weights loaded successfully")
else:
    print(f"⚠️ Warning: {MODEL_PATH} not found. Running with random weights.")

model.to(DEVICE)
model.eval()

def generate_text(prompt, max_length=50, temperature=0.8):
    try:
        if not prompt:
            return "Please enter a prompt."
        
        # Ensure inputs are correct types
        max_length = int(max_length)
        temperature = float(temperature)
        
        print(f"Generating: prompt='{prompt}', max_length={max_length}, temp={temperature}")
        
        input_ids = tokenizer.encode(prompt, return_tensors='pt').to(DEVICE)
        
        with torch.no_grad():
            for i in range(max_length):
                outputs = model(input_ids)
                logits = outputs['logits']
                
                # Get next token logits
                next_token_logits = logits[:, -1, :] / temperature
                
                # Sample next token
                probs = F.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                
                # Append to sequence
                input_ids = torch.cat([input_ids, next_token], dim=1)
                
                # Stop if we hit end of sequence
                if tokenizer.eos_token_id is not None and next_token.item() == tokenizer.eos_token_id:
                    break
        
        return tokenizer.decode(input_ids[0], skip_special_tokens=True)
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return f"Error during generation: {str(e)}"

# Gradio Interface
with gr.Blocks(title="SmolLM2-135M Dissecting Demo") as demo:
    gr.Markdown("# SmolLM2-135M Dissecting Demo")
    gr.Markdown("A custom implementation of SmolLM2-135M trained from scratch. Enter a prompt to see what it generates!")
    
    with gr.Row():
        with gr.Column():
            prompt_input = gr.Textbox(lines=2, placeholder="Enter your prompt here...", label="Prompt")
            with gr.Row():
                max_len_input = gr.Slider(minimum=10, maximum=200, value=50, step=10, label="Max Length")
                temp_input = gr.Slider(minimum=0.1, maximum=2.0, value=0.8, step=0.1, label="Temperature")
            generate_btn = gr.Button("Generate", variant="primary")
        
        with gr.Column():
            output_text = gr.Textbox(label="Generated Text", lines=10)
            
    generate_btn.click(
        fn=generate_text,
        inputs=[prompt_input, max_len_input, temp_input],
        outputs=output_text
    )
    
    # Add examples
    gr.Examples(
        examples=[
            ["The quick brown fox"],
            ["Once upon a time"],
            ["What is English"]
        ],
        inputs=prompt_input
    )

if __name__ == "__main__":
    demo.launch()
