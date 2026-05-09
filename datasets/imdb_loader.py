from datasets.common import load_text_label_csv


def load_imdb():
    return load_text_label_csv(
        "imdb.csv",
        text_candidates=["review", "text", "sentence", "content"],
        label_candidates=["label", "sentiment", "target"],
    )