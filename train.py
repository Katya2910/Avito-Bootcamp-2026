import argparse
import gc
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import lightgbm as lgb

from features import FINAL_FEATURES, add_all_features
from metric import mean_ndcg_at_10

# lambdarank сравнивает объявления попарно внутри выдачи и напрямую
# оптимизирует ndcg - это ровно то, что измеряет соревнование
MODEL_PARAMS = {
    "objective": "lambdarank",
    "metric": "None",
    "label_gain": [0, 1, 1, 1],
    # метрика смотрит на первые 10 мест, но горизонт 30 даёт более плавные градиенты
    "lambdarank_truncation_level": 30,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 500,
    "feature_fraction": 0.7,
    "bagging_fraction": 1.0,
    "bagging_freq": 0,
    "num_threads": 14,
    "verbosity": -1,
}


def build_training_sets(ads):
    # lightgbm требует строки подряд внутри группы, поэтому сортируем по search_id
    ads = ads.sort_values("search_id").reset_index(drop=True)
    features = ads[FINAL_FEATURES].astype(np.float32)
    labels = ads["target"].to_numpy()
    group_sizes = ads.groupby("search_id", sort=True).size().to_numpy()
    return ads, features, labels, group_sizes


def run_validation():
    # разбиение по времени, как в соревновании: train раньше, контроль позже
    train = pd.read_csv("train.csv.gz")
    fit_part = train[train["day"] <= 3].copy()
    holdout_part = train[train["day"] == 4].copy()
    del train
    gc.collect()

    add_all_features(fit_part)
    # для контрольного дня TE берём только по дням 0-3, без подглядывания
    add_all_features(holdout_part, fit_ads=fit_part)

    fit_part, fit_features, fit_labels, fit_groups = build_training_sets(fit_part)
    holdout_part, holdout_features, holdout_labels, holdout_groups = build_training_sets(holdout_part)

    # сначала смотрим, что даёт просто сортировка по pctr
    pctr_scores = holdout_part.assign(score=holdout_part["pctr"])
    pctr_ndcg = mean_ndcg_at_10(pctr_scores, "score")
    print(f"pctr baseline ndcg@10: {pctr_ndcg:.6f}")

    train_dataset = lgb.Dataset(fit_features, label=fit_labels, group=fit_groups)
    valid_dataset = lgb.Dataset(holdout_features, label=holdout_labels, group=holdout_groups,
                                reference=train_dataset)

    def ndcg_metric(predictions, dataset):
        scored_holdout = holdout_part.assign(score=predictions)
        return "ndcg10", mean_ndcg_at_10(scored_holdout, "score"), True

    # ранняя остановка по нашей метрике
    model = lgb.train(
        MODEL_PARAMS,
        train_dataset,
        num_boost_round=3000,
        valid_sets=[valid_dataset],
        feval=ndcg_metric,
        callbacks=[lgb.early_stopping(300, first_metric_only=True)],
    )
    print(f"best iteration: {model.best_iteration}")
    print(f"model ndcg@10: {model.best_score['valid_0']['ndcg10']:.6f}")


def run_full(rounds, seeds):
    train = pd.read_csv("train.csv.gz")
    print(f"train: {train.shape}")
    add_all_features(train)

    sorted_train = train.sort_values("search_id").reset_index(drop=True)
    train_features = sorted_train[FINAL_FEATURES].astype(np.float32)
    train_labels = sorted_train["target"].to_numpy()
    group_sizes = sorted_train.groupby("search_id", sort=True).size().to_numpy()
    # для фичей теста от train нужны только эти колонки, остальное выкидываем
    # (иначе полный train не влезает в память вместе с тестом)
    slim_train = sorted_train[
        ["target", "item_id", "query", "location_id", "category", "log_price", "log_age"]
    ]
    del sorted_train, train
    gc.collect()

    test = pd.read_csv("test.csv.gz")
    print(f"test: {test.shape}")
    add_all_features(test, fit_ads=slim_train)
    test = test.sort_values("search_id").reset_index(drop=True)
    test_features = test[FINAL_FEATURES].astype(np.float32)

    train_dataset = lgb.Dataset(train_features, label=train_labels, group=group_sizes)
    # ансамбль: одиночные модели скачут на +-0.003, усреднение это убирает
    predictions = np.zeros(len(test), dtype=np.float64)
    for seed in seeds:
        params = dict(MODEL_PARAMS)
        params["seed"] = seed
        params["feature_fraction_seed"] = seed
        params["bagging_seed"] = seed
        params["data_random_seed"] = seed
        model = lgb.train(params, train_dataset, num_boost_round=rounds)
        predictions += model.predict(test_features)
        print(f"seed {seed} done")
    predictions /= len(seeds)

    test["score"] = predictions
    test[["search_id", "item_id", "score"]].to_csv("submission.csv", index=False)
    print("submission.csv written")

    # упаковываем ответ в формат шага проверки
    if os.path.exists("submission-top10.txt"):
        os.remove("submission-top10.txt")
    result = subprocess.run(
        [
            sys.executable,
            "pack_submission.py",
            "submission.csv",
            "--candidates",
            "test.csv.gz",
            "--output",
            "submission-top10.txt",
        ],
        capture_output=True,
        text=True,
    )
    print((result.stdout or result.stderr).strip())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["val", "full"], required=True)
    parser.add_argument("--rounds", type=int, default=110)
    parser.add_argument("--seeds", type=str, default="42,43,44,45,46")
    args = parser.parse_args()

    if args.mode == "val":
        run_validation()
    else:
        seeds = [int(seed) for seed in args.seeds.split(",")]
        run_full(args.rounds, seeds)


if __name__ == "__main__":
    main()
