import torch

from src.config import MAX_SEQ_LEN, PAD_IDX
from src.predict import load_artifacts
from src.preprocess import clean_and_tokenize, encode_review


def trace_review(text: str) -> None:
    model, vocab, device = load_artifacts()
    inv_vocab = {idx: word for word, idx in vocab.items()}

    # tokenization and vocabulary lookup
    tokens = clean_and_tokenize(text)
    ids = encode_review(text, vocab)
    mapped_words = [inv_vocab.get(i, "<UNK>") for i in ids[: len(tokens)]]

    print("=" * 65)
    print(f"RAW TEXT:    {text}")
    print(f"TOKENS ({len(tokens)}): {tokens}")
    print(f"VOCAB VIEW:  {mapped_words}")
    print(f"TOKEN IDS:   {ids[:len(tokens)]} + [{MAX_SEQ_LEN - len(tokens)} <PAD> zeros]")
    print("=" * 65)

    # embedding layer inspection
    input_tensor = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        embedded = model.embedding(input_tensor)
        print(f"\n[Layer 1: Embedding] Tensor shape: {tuple(embedded.shape)}")
        print(f"  -> First word '{tokens[0]}' vector (first 6 of 128 dims): "
              f"{[round(v, 3) for v in embedded[0, 0, :6].tolist()]}")
        print(f"  -> Padding token '<PAD>' vector (first 6 of 128 dims): "
              f"{[round(v, 3) for v in embedded[0, -1, :6].tolist()]}")

        # step-by-step word-by-word prediction drift
        print("\n[Layer 2 -> 4: Word-by-Word Rating Evolution]")
        for step in range(1, len(tokens) + 1):
            partial_ids = ids[:step]
            partial_tensor = torch.tensor([partial_ids], dtype=torch.long, device=device)
            score = model(partial_tensor).item()
            print(f"  After word {step:2d} ('{tokens[step-1]:<10}'): predicted rating = {score:.2f} / 10.0")

        # effect of the 237 trailing <PAD> tokens
        full_score = model(input_tensor).item()
        print(f"\n[After {MAX_SEQ_LEN - len(tokens)} trailing <PAD> zeros]: final rating = {full_score:.2f} / 10.0")
        print("=" * 65)


if __name__ == "__main__":
    sample = "At two-and-a-half hours, Sunrise on the Reaping’s runtime could have used some reaping of its own. The leggier second half isn’t as interesting as the Capitol’s blur of late-Rome decadence, bustling energy and political chicanery. But Sunrise on the Reaping is far stronger than so many fished-from-the-bin franchise revivals. The filmmaker has three other Hunger Games films on his CV, but none with this level of visual assurance (except for some dodgy CGI in the arena). And it’s more than just a join-the-dots origin tale for Harrelson’s boozily disillusioned but essentially noble Haymitch of the stories to come. The odds continue to be in this enduring franchise’s favour.   "
    trace_review(sample)
