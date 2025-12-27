import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel

# -----------------------------
# Step 1: Load trained model
# -----------------------------
model = GPT2LMHeadModel.from_pretrained("./name_variation_model")
tokenizer = GPT2Tokenizer.from_pretrained("./name_variation_model")

# -----------------------------
# Step 2: Function to generate variations
# -----------------------------
def generate_variations(name, max_variations=15):
    input_text = f"{name} => "
    inputs = tokenizer(input_text, return_tensors="pt")
    outputs = model.generate(
        **inputs,
        max_length=100,
        do_sample=True,
        top_k=50,
        top_p=0.95,
        temperature=0.7,
        num_return_sequences=1
    )
    result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    variations = result.split("=>")[1].strip().split(",")
    variations = [v.strip().capitalize() for v in variations][:max_variations]
    return variations

# -----------------------------
# Step 3: Test multiple names
# -----------------------------
test_names = ["James", "John", "Elizabeth"]
for name in test_names:
    vars = generate_variations(name)
    print(f"{name} variations: {vars}")
