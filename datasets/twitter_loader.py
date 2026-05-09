from datasets.common import load_text_label_csv


def load_twitter():
    return load_text_label_csv(
        "twitter.csv",
        text_candidates=["text", "tweet", "content", "review"],
        label_candidates=["label", "sentiment", "target"],
    )