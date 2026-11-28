import os
from rag import retrieve

K = 4
TESTS = [
    ("What is multi-head attention?", "multi-head"),
    ("What is scaled dot-product attention?", "scaled"),
    ("Which optimizer was used for training?", "adam"),
    ("How does the model encode word positions?", "sine"),
    ("What regularization was used?", "dropout"),
    ("Which dataset was used for English-German translation?", "wmt"),
    ("What BLEU score did the model get on English-to-German?", "28.4"),
    ("How many parallel attention heads does the base model use?", "parallel attention"),
]

lines = []
hits = 0
for question, keyword in TESTS:
    found = any(keyword in s["text"].lower() for s in retrieve(question, K))
    hits += found
    lines.append(("PASS" if found else "FAIL") + " - " + question)

os.system("cls" if os.name == "nt" else "clear")   # wipe all the loading messages
print("Retrieval evaluation: Document Q&A Assistant\n")
print("\n".join(lines))
print(f"\nRetrieval hit rate @ {K}: {hits}/{len(TESTS)} = {hits / len(TESTS):.0%}")