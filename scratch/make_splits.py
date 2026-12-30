from datasets import load_dataset

ds = load_dataset("stanfordnlp/imdb", split="train")

# First split: 80% train, 20% held out
first = ds.train_test_split(test_size=0.2, seed=42)
train = first["train"]

# Split the held-out 20% in half: 10% validation, 10% test
second = first["test"].train_test_split(test_size=0.5, seed=42)
val = second["train"]
test = second["test"]

print(f"Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")
