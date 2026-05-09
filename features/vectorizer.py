from sklearn.feature_extraction.text import TfidfVectorizer


def build_vectorizer(
    max_features: int = 10000,
    ngram_range=(1, 2),
    min_df: int = 2,
    max_df: float = 0.9,
    sublinear_tf: bool = True,
) -> TfidfVectorizer:
    """构建适合轻量化部署的 TF-IDF 向量器。"""
    return TfidfVectorizer(
        max_features=max_features,
        stop_words="english",
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        sublinear_tf=sublinear_tf,
    )