# Install dependencies first:
# pip install torch transformers datasets accelerate

import torch
import json
from transformers import GPT2Tokenizer, GPT2LMHeadModel, Trainer, TrainingArguments, DataCollatorForLanguageModeling
from datasets import Dataset

# -----------------------------
# Step 1: Load Dataset from JSONL
# -----------------------------
def load_jsonl(filepath):
    data = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data

data = load_jsonl("names.jsonl")
print(f"Loaded {len(data)} name entries from names.jsonl")

# Convert to Hugging Face Dataset format
texts = [f"{d['prompt']} => {d['completion']}" for d in data]
dataset = Dataset.from_dict({"text": texts})

# -----------------------------
# Step 2: Load GPT-2 tokenizer
# -----------------------------
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token

def tokenize_function(example):
    return tokenizer(example["text"], truncation=True, padding="max_length", max_length=128)

tokenized_datasets = dataset.map(tokenize_function, batched=True)
tokenized_datasets.set_format(type='torch', columns=['input_ids', 'attention_mask'])

# -----------------------------
# Step 3: Load GPT-2 model
# -----------------------------
model = GPT2LMHeadModel.from_pretrained("gpt2")

# -----------------------------
# Step 4: Define Training
# -----------------------------
training_args = TrainingArguments(
    output_dir="./name_variation_model",
    overwrite_output_dir=True,
    num_train_epochs=30,
    per_device_train_batch_size=4,
    save_steps=500,
    save_total_limit=2,
    logging_steps=50,
    learning_rate=3e-5,
    weight_decay=0.01,
    warmup_steps=100,
)

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer, mlm=False
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets,
    data_collator=data_collator
)

# -----------------------------
# Step 5: Train
# -----------------------------
print("Starting training...")
trainer.train()
print("Training finished!")

# -----------------------------
# Step 6: Save Model
# -----------------------------
model.save_pretrained("./name_variation_model")
tokenizer.save_pretrained("./name_variation_model")
print("Model saved to './name_variation_model'")
