"""
QLoRA Fine-Tuning Script for LevelUp Workout Parser.
Designed to run on a GPU with >=12 GB VRAM (e.g., Google Colab free T4 GPU).
"""

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

# 1. Load your .jsonl train & validation datasets
dataset = load_dataset(
    "json",
    data_files={"train": "levelup_train.jsonl", "validation": "levelup_val.jsonl"},
)

# 2. Configure 4-bit Quantization (the "Q" in QLoRA)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

# 3. Load tokenizer and frozen 4-bit base model
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
)

# 4. Configure tiny trainable LoRA adapters ("sticky notes")
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    task_type="CAUSAL_LM",
)

# 5. Configure training settings
training_args = SFTConfig(
    output_dir="./levelup_lora",
    per_device_train_batch_size=4,
    gradient_accumulation_steps=2,
    num_train_epochs=5,
    learning_rate=2e-4,
    logging_steps=5,
    eval_strategy="epoch",
    fp16=True,
    report_to="none",
)

# 6. Train the model (only the LoRA adapters learn!)
trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["validation"],
    peft_config=lora_config,
)
trainer.train()

# 7. Save ONLY the trained LoRA adapter & tokenizer
trainer.model.save_pretrained("./levelup_adapter")
tokenizer.save_pretrained("./levelup_adapter")
print("Done! Saved fine-tuned LoRA adapter to ./levelup_adapter")

# 8. Test the fine-tuned model on an unseen exercise ("cable flyes")
test_messages = [
    {"role": "system", "content": "Extract the workout log into strict JSON with snake_case exercise name."},
    {"role": "user", "content": "did cable flyes 3*12 at 14kg, slept 6 hours, soreness 4"},
]

text_input = tokenizer.apply_chat_template(
    test_messages, tokenize=False, add_generation_prompt=True
)
inputs = tokenizer(text_input, return_tensors="pt").to("cuda")

trainer.model.eval()
with torch.no_grad():
    outputs = trainer.model.generate(**inputs, max_new_tokens=120, do_sample=False)

generated = outputs[0][inputs["input_ids"].shape[1]:]
print("\nFine-tuned Model Output:")
print(tokenizer.decode(generated, skip_special_tokens=True))
