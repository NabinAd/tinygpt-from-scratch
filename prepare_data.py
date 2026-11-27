from datasets import load_dataset
from itertools import islice
from pathlib import Path

dataset = load_dataset(
    "roneneldan/TinyStories",
    split="train",
    streaming=True
)

first_story = next(iter(dataset))
print("FIRST STORY:")
print(first_story["text"][:500])

Path("data").mkdir(exist_ok=True)

with open("data/sample.txt", "w", encoding="utf-8") as f:
    for story in islice(dataset, 1000):
        f.write(story["text"].strip() + "\n\n")

print("\nSaved 1000 stories to data/sample.txt")
