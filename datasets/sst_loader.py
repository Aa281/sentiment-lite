from datasets.common import load_text_label_csv


def load_sst():
    return load_text_label_csv(
        "sst.csv",
        text_candidates=["sentence", "text", "phrase", "review", "content"],
        label_candidates=["label", "sentiment", "target"],
    )