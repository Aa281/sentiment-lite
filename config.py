from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent


CONFIG = {
    # 默认训练/演示数据集：imdb / sst / twitter
    "dataset": "sst",

    # 训练测试集划分比例
    "test_size": 0.2,

    # TF-IDF 特征维度
    "max_features": 10000,

    # n-gram 范围。商业 MVP 默认使用 unigram + bigram
    "ngram_range": (1, 2),

    # 随机种子
    "random_state": 42,

    # 本地目录
    "data_dir": BASE_DIR / "data",
    "model_dir": BASE_DIR / "saved_models",
    "history_dir": BASE_DIR / "data" / "history",
    "report_dir": BASE_DIR / "data" / "reports",
    "upload_dir": BASE_DIR / "data" / "uploads",
}