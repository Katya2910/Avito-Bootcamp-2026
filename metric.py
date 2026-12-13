import numpy as np

# вклад позиции i равен 1/log2(i+1), позиции с 1 до 10
DISCOUNTS = 1.0 / np.log2(np.arange(2, 12))


def ndcg_at_10(targets, scores):
    # выдачи без действий не участвуют в метрике
    if (targets > 0).sum() == 0:
        return None
    order = np.argsort(-scores, kind="stable")
    top_count = min(10, len(targets))
    dcg = 0.0
    for position in range(top_count):
        index = order[position]
        dcg += targets[index] * DISCOUNTS[position]
    # идеальный порядок - просто отсортировать таргеты по убыванию
    ideal_targets = np.sort(targets)[::-1][:10]
    idcg = 0.0
    for position in range(len(ideal_targets)):
        idcg += ideal_targets[position] * DISCOUNTS[position]
    if idcg == 0:
        return None
    return dcg / idcg


def mean_ndcg_at_10(ads, score_column):
    # среднее по выдачам, где было хоть одно действие
    values = []
    for _, search_ads in ads.groupby("search_id", sort=False):
        targets = search_ads["target"].to_numpy()
        scores = search_ads[score_column].to_numpy()
        ndcg = ndcg_at_10(targets, scores)
        if ndcg is not None:
            values.append(ndcg)
    return float(np.mean(values))
