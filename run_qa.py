
from pathlib import Path

import torch
from transformers import pipeline


# Path to the locally saved fine-tuned model
MODEL_DIR = Path(__file__).resolve().parent / "fine_tuned_model"

if not MODEL_DIR.exists():
    raise FileNotFoundError(f"Model directory not found: {MODEL_DIR}")


# Select GPU if available, otherwise CPU
device = 0 if torch.cuda.is_available() else -1

print("=" * 50)
print("Slovak Extractive Question Answering")
print("=" * 50)

if device == 0:
    print(f"Device: {torch.cuda.get_device_name(0)}")
else:
    print("Device: CPU")

print("Loading fine-tuned model...")

qa = pipeline(
    task="question-answering",
    model=str(MODEL_DIR),
    tokenizer=str(MODEL_DIR),
    device=device,
)

print("Model loaded successfully!")
print()


# Enter context
print("Enter your context.")
print("Finish entering the context with an empty line.")
print()

context_lines = []

while True:
    line = input()

    if not line.strip():
        break

    context_lines.append(line)

context = "\n".join(context_lines).strip()

if not context:
    raise ValueError("Context cannot be empty.")

print()
print("Context loaded.")
print("You can now ask questions.")
print("Type 'exit' to quit.")
print()


# Ask multiple questions about the same context
while True:
    question = input("Question: ").strip()

    if question.lower() in {"exit", "quit"}:
        print("Goodbye!")
        break

    if not question:
        continue

    result = qa(
        question=question,
        context=context,
        handle_impossible_answer=True,
        max_seq_len=384,
        doc_stride=128,
    )

    answer = result["answer"]
    score = result["score"]

    print()
    if answer:
        print(f"Answer: {answer}")
    else:
        print("Answer: No answer found in the context.")

    print(f"Score: {score:.4f}")
    print("-" * 50)

