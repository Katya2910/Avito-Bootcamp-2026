import re

import numpy as np
import pandas as pd

# токены - это буквы и цифры, включая кириллицу
TOKEN_PATTERN = re.compile(r"[0-9a-zа-яё]+")

# итоговый список признаков, которые уходят в модель
FINAL_FEATURES = [
    "pctr",
    "log_price",
    "log_age",
    "category",
    "location_id",
    "day",
    "price_vs_user_median",
    "log_user_median_price",
    "user_known",
    "user_history_present",
    "log_user_views",
    "user_item_views_7d",
    "log_user_logcat_views",
    "user_item_hours_since_view",
    "user_logcat_view_share_7d",
    "user_logcat_hours_since_view",
    "user_saw_item",
    "user_saw_logcat",
    "search_size",
    "pctr_rank",
    "pctr_centered",
    "pctr_scaled",
    "price_rank",
    "price_centered",
    "price_scaled",
    "age_rank",
    "pctr_gap_to_best",
    "price_gap_to_median",
    "title_duplicates_in_search",
    "pctr_position",
    "relevance_rank",
    "trigram_relevance_rank",
    "cheapest_rank",
    "among_three_cheapest",
    "query_length",
    "title_length",
    "query_token_count",
    "title_token_count",
    "query_title_common_tokens",
    "query_title_overlap",
    "query_fully_in_title",
    "title_has_hidden_marker",
    "title_unique_tokens",
    "query_title_trigram_overlap",
    "query_title_trigram_jaccard",
    "item_target_encoding",
    "item_count",
    "query_target_encoding",
    "location_target_encoding",
    "price_gap_to_category",
    "age_gap_to_category",
]


def add_basic_features(ads):
    # цену и возраст логарифмируем - у цены хвост до миллиардов
    ads["log_price"] = np.log1p(ads["price"].astype(np.float64)).astype(np.float32)
    ads["log_age"] = np.log1p(ads["item_age_days"].astype(np.float64)).astype(np.float32)
    ads["log_user_views"] = np.log1p(ads["user_views_7d"].astype(np.float64)).astype(np.float32)
    ads["log_user_logcat_views"] = np.log1p(ads["user_logcat_views_7d"].astype(np.float64)).astype(np.float32)
    ads["log_user_median_price"] = np.log1p(ads["user_logcat_median_view_price_7d"].astype(np.float64)).astype(np.float32)
    # уже готовый логарифм отношения цены к медиане просмотров пользователя
    ads["price_vs_user_median"] = ads["price_vs_user_logcat_median_7d"].astype(np.float32)
    # пользователь уже смотрел это объявление / объявления этой категории
    ads["user_saw_item"] = (ads["user_item_views_7d"] > 0).astype(np.float32)
    ads["user_saw_logcat"] = ads["user_logcat_hours_since_view"].notna().astype(np.float32)


def tokenize(text):
    return TOKEN_PATTERN.findall(text)


def build_trigrams(text):
    # набор трёхсимвольных кусочков - грубая замена стеммеру для русской морфологии
    trigrams = set()
    for position in range(len(text) - 2):
        trigrams.add(text[position:position + 3])
    return frozenset(trigrams)


def add_text_features(ads, chunk_size=400000):
    queries = ads["query"].fillna("").str.lower()
    titles = ads["title"].fillna("").str.lower()
    ads["query_length"] = queries.str.len().astype(np.float32)
    ads["title_length"] = titles.str.len().astype(np.float32)
    # маркер [скрыто] - из заголовка удалили контактную информацию
    ads["title_has_hidden_marker"] = titles.str.contains("скрыто").astype(np.float32)

    total_rows = len(ads)
    # сначала готовим пустые массивы под результат
    column_data = {}
    column_data["query_token_count"] = np.empty(total_rows, dtype=np.float32)
    column_data["title_token_count"] = np.empty(total_rows, dtype=np.float32)
    column_data["query_title_common_tokens"] = np.empty(total_rows, dtype=np.float32)
    column_data["query_title_overlap"] = np.empty(total_rows, dtype=np.float32)
    column_data["query_fully_in_title"] = np.empty(total_rows, dtype=np.float32)
    column_data["title_unique_tokens"] = np.empty(total_rows, dtype=np.float32)
    column_data["query_title_trigram_overlap"] = np.empty(total_rows, dtype=np.float32)
    column_data["query_title_trigram_jaccard"] = np.empty(total_rows, dtype=np.float32)

    # токены и триграммы считаем кусками, иначе вся таблица не влезает в память
    for chunk_start in range(0, total_rows, chunk_size):
        chunk_end = min(chunk_start + chunk_size, total_rows)
        chunk_rows = chunk_end - chunk_start
        query_token_lists = queries.iloc[chunk_start:chunk_end].map(tokenize).to_numpy()
        title_token_lists = titles.iloc[chunk_start:chunk_end].map(tokenize).to_numpy()
        for row in range(chunk_rows):
            query_list = query_token_lists[row]
            title_list = title_token_lists[row]
            query_set = frozenset(query_list)
            title_set = frozenset(title_list)
            common_tokens = len(query_set & title_set)
            column_data["query_token_count"][chunk_start + row] = len(query_list)
            column_data["title_token_count"][chunk_start + row] = len(title_list)
            column_data["query_title_common_tokens"][chunk_start + row] = common_tokens
            # доля слов запроса, которые есть в заголовке
            if len(query_set) > 0:
                overlap = common_tokens / len(query_set)
            else:
                overlap = 0.0
            column_data["query_title_overlap"][chunk_start + row] = overlap
            if common_tokens == len(query_set):
                column_data["query_fully_in_title"][chunk_start + row] = 1.0
            else:
                column_data["query_fully_in_title"][chunk_start + row] = 0.0
            column_data["title_unique_tokens"][chunk_start + row] = len(title_set)
            # то же самое, но по триграммам - ловит разные формы слов
            query_text = " ".join(query_list)
            title_text = " ".join(title_list)
            query_trigrams = build_trigrams(query_text)
            title_trigrams = build_trigrams(title_text)
            common_trigrams = len(query_trigrams & title_trigrams)
            column_data["query_title_trigram_overlap"][chunk_start + row] = common_trigrams / max(len(query_trigrams), 1)
            union_trigrams = len(query_trigrams) + len(title_trigrams) - common_trigrams
            column_data["query_title_trigram_jaccard"][chunk_start + row] = common_trigrams / max(union_trigrams, 1)

    for column_name in column_data:
        ads[column_name] = column_data[column_name]


def build_target_encoding(ads, key_name, alpha):
    # сглаженное среднее таргета по ключу: (sum + a*mean) / (count + a)
    global_mean = ads["target"].mean()
    grouped = ads.groupby(key_name)["target"].agg(["sum", "count"])
    encoding = (grouped["sum"] + alpha * global_mean) / (grouped["count"] + alpha)
    return encoding.astype(np.float32), np.float32(global_mean)


def build_out_of_fold_encoding(ads, key_name, alpha, fold_count=5, seed=42):
    # TE считаем по фолдам из выдач, чтобы строка не подглядывала в свой таргет
    global_mean = ads["target"].mean()
    search_codes = pd.factorize(ads["search_id"])[0]
    random = np.random.RandomState(seed)
    fold_per_search = random.randint(0, fold_count, size=search_codes.max() + 1)
    row_folds = fold_per_search[search_codes]
    keys = ads[key_name].to_numpy()
    targets = ads["target"].to_numpy(np.float64)
    encoding = np.full(len(ads), global_mean, dtype=np.float32)
    for fold in range(fold_count):
        fit_mask = row_folds != fold
        apply_mask = row_folds == fold
        if fit_mask.sum() == 0 or apply_mask.sum() == 0:
            continue
        # кодируем текущий фолд по остальным четырём
        fit_keys = keys[fit_mask]
        fit_targets = targets[fit_mask]
        fit_frame = pd.DataFrame({"key": fit_keys, "target": fit_targets})
        grouped = fit_frame.groupby("key")["target"].agg(["sum", "count"])
        fold_encoding = (grouped["sum"] + alpha * global_mean) / (grouped["count"] + alpha)
        fold_encoding = fold_encoding.astype(np.float32)
        mapped = pd.Series(keys[apply_mask]).map(fold_encoding)
        mapped = mapped.fillna(np.float32(global_mean))
        encoding[apply_mask] = mapped.to_numpy(np.float32)
    return encoding


def add_target_encoding_features(ads, fit_ads=None):
    if fit_ads is None:
        # для train - out-of-fold, без утечки
        ads["item_target_encoding"] = build_out_of_fold_encoding(ads, "item_id", alpha=20.0)
        ads["query_target_encoding"] = build_out_of_fold_encoding(ads, "query", alpha=100.0)
        ads["location_target_encoding"] = build_out_of_fold_encoding(ads, "location_id", alpha=100.0)
        source_ads = ads
    else:
        # для val/test - просто средний таргет по train
        item_encoding, item_mean = build_target_encoding(fit_ads, "item_id", alpha=20.0)
        query_encoding, query_mean = build_target_encoding(fit_ads, "query", alpha=100.0)
        location_encoding, location_mean = build_target_encoding(fit_ads, "location_id", alpha=100.0)
        ads["item_target_encoding"] = ads["item_id"].map(item_encoding).fillna(item_mean).astype(np.float32)
        ads["query_target_encoding"] = ads["query"].map(query_encoding).fillna(query_mean).astype(np.float32)
        ads["location_target_encoding"] = ads["location_id"].map(location_encoding).fillna(location_mean).astype(np.float32)
        source_ads = fit_ads
    # сколько раз объявление встречалось - популярность
    item_counts = source_ads.groupby("item_id").size()
    ads["item_count"] = ads["item_id"].map(item_counts).fillna(0).astype(np.float32)


def add_category_context_features(ads, fit_ads):
    # насколько объявление дороже/старее типичного в своей категории
    category_price_medians = fit_ads.groupby("category")["log_price"].median()
    category_age_medians = fit_ads.groupby("category")["log_age"].median()
    overall_price_median = float(fit_ads["log_price"].median())
    overall_age_median = float(fit_ads["log_age"].median())
    ads["price_gap_to_category"] = (
        ads["log_price"] - ads["category"].map(category_price_medians).fillna(overall_price_median)
    ).astype(np.float32)
    ads["age_gap_to_category"] = (
        ads["log_age"] - ads["category"].map(category_age_medians).fillna(overall_age_median)
    ).astype(np.float32)


def add_search_group_features(ads):
    # покупатель сравнивает объявления внутри выдачи, поэтому главные фичи - ранги
    search_groups = ads.groupby("search_id", sort=False)
    ads["search_size"] = search_groups["pctr"].transform("size").astype(np.float32)
    ads["pctr_rank"] = search_groups["pctr"].rank(pct=True).astype(np.float32)
    ads["price_rank"] = search_groups["log_price"].rank(pct=True).astype(np.float32)
    ads["age_rank"] = search_groups["log_age"].rank(pct=True).astype(np.float32)
    ads["relevance_rank"] = search_groups["query_title_overlap"].rank(pct=True).astype(np.float32)
    ads["trigram_relevance_rank"] = search_groups["query_title_trigram_overlap"].rank(pct=True).astype(np.float32)
    ads["pctr_position"] = search_groups["pctr"].rank(method="min").astype(np.float32)
    ads["cheapest_rank"] = search_groups["log_price"].rank(method="min").astype(np.float32)
    ads["among_three_cheapest"] = (ads["cheapest_rank"] <= 3).astype(np.float32)
    search_pctr_mean = search_groups["pctr"].transform("mean")
    search_pctr_std = search_groups["pctr"].transform("std").fillna(0)
    search_price_mean = search_groups["log_price"].transform("mean")
    search_price_std = search_groups["log_price"].transform("std").fillna(0)
    search_pctr_max = search_groups["pctr"].transform("max")
    search_price_median = search_groups["log_price"].transform("median")
    ads["pctr_centered"] = (ads["pctr"] - search_pctr_mean).astype(np.float32)
    ads["pctr_scaled"] = ((ads["pctr"] - search_pctr_mean) / (search_pctr_std + 1e-6)).astype(np.float32)
    ads["price_centered"] = (ads["log_price"] - search_price_mean).astype(np.float32)
    ads["price_scaled"] = ((ads["log_price"] - search_price_mean) / (search_price_std + 1e-6)).astype(np.float32)
    ads["pctr_gap_to_best"] = (search_pctr_max - ads["pctr"]).astype(np.float32)
    ads["price_gap_to_median"] = (ads["log_price"] - search_price_median).astype(np.float32)
    # дубликаты: одинаковый заголовок внутри выдачи конкурирует сам с собой
    title_key = ads["title"].fillna("")
    ads["title_duplicates_in_search"] = ads.groupby(["search_id", title_key])["title"].transform("size").astype(np.float32)


def add_all_features(ads, fit_ads=None):
    add_basic_features(ads)
    add_text_features(ads)
    if fit_ads is None:
        add_target_encoding_features(ads)
        add_category_context_features(ads, ads)
    else:
        add_target_encoding_features(ads, fit_ads=fit_ads)
        add_category_context_features(ads, fit_ads)
    # групповые фичи идут последними: им нужны текстовые
    add_search_group_features(ads)
