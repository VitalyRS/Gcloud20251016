import warnings

warnings.filterwarnings('ignore', category=FutureWarning)

import pandas as pd
import numpy as np
import time
import logging
import random
from typing import List
from pathlib import Path
import requests
from pytrends.request import TrendReq
import datetime
import sys


# --- Расширенная настройка логирования ---
def setup_logging():
    """Настройка детализированного логирования"""
    # Создаем форматтер с более подробной информацией
    detailed_formatter = logging.Formatter(
        '%(asctime)s | %(levelname)-8s | %(funcName)-20s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # Настраиваем основной логгер
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)

    # Очищаем существующие хандлеры
    logger.handlers.clear()

    # Файловый хандлер
    file_handler = logging.FileHandler('bitcoin_analysis_detailed.log', encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(detailed_formatter)

    # Консольный хандлер
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(detailed_formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


logger = setup_logging()

# --- Конфигурация ---
CONFIG = {
    "output_dir": "bitcoin_prediction_data_optimized03",
    "google_keywords": [
        "bitcoin", "btc", "bitcoin crash", "bitcoin bubble", "bitcoin ban",
        "bitcoin regulation", "bitcoin etf", "bitcoin adoption", "bitcoin energy",
        "bitcoin mining", "bitcoin china", "bitcoin halving",
        "bitcoin india regulation", "blackrock bitcoin", "microstrategy bitcoin",
        "tesla bitcoin", "stock market bitcoin",
        "nasdaq bitcoin", "s&p500 bitcoin", "gold bitcoin", "digital gold",
        "bitcoin buy", "bitcoin sell", "bitcoin bullish", "bitcoin bearish"
    ],
    "api_limits": {
        "google_delay_seconds": 15,
        "max_retries": 5
    },
    # УЛУЧШЕННЫЙ ВЫБОР ЯКОРНОГО СЛОВА
    # Варианты (выберите один, раскомментировав):
    "anchor_word": "cryptocurrency",  # Лучший вариант - близкая тематика, умеренная популярность
    # "anchor_word": "blockchain",    # Альтернатива - тоже криптотематика
    # "anchor_word": "investment",    # Финансовая тематика, стабильная популярность
    # "anchor_word": "trading",       # Трейдинговая тематика
    # "anchor_word": "technology",    # Нейтральная IT-тематика
    "min_trend_threshold": 0.001,  # Уменьшен порог для захвата более слабых трендов
}


def log_system_info():
    """Логирование системной информации"""
    logger.info("=" * 80)
    logger.info("🔧 СИСТЕМНАЯ ИНФОРМАЦИЯ")
    logger.info(f"📅 Время запуска: {datetime.datetime.now()}")
    logger.info(f"🐍 Python версия: {sys.version}")
    logger.info(f"📊 Pandas версия: {pd.__version__}")
    logger.info(f"📝 Общее количество ключевых слов: {len(CONFIG['google_keywords'])}")
    logger.info(f"⚓ Якорное слово: {CONFIG['anchor_word']}")
    logger.info(f"⏱️ Задержка между запросами: {CONFIG['api_limits']['google_delay_seconds']} сек")
    logger.info(f"🔄 Максимум повторов: {CONFIG['api_limits']['max_retries']}")
    logger.info(f"🔬 Минимальный порог тренда: {CONFIG['min_trend_threshold']}")
    logger.info("=" * 80)


Path(CONFIG["output_dir"]).mkdir(exist_ok=True)


def _generate_date_chunks(start_date, end_date, days_per_chunk=180, overlap=7):
    logger.info(f"📅 Генерация чанков дат: {start_date} → {end_date}")
    logger.info(f"📏 Размер чанка: {days_per_chunk} дней, перекрытие: {overlap} дней")

    # Валидация параметров чанков
    if overlap >= days_per_chunk:
        logger.error(f"❌ Перекрытие ({overlap} дней) должно быть меньше размера чанка ({days_per_chunk} дней)")
        return []

    if overlap < 1:
        logger.warning(f"⚠️ Слишком маленькое перекрытие ({overlap} дней) - рекомендуется минимум 3-7 дней")
        logger.warning(f"⚠️ Это может привести к неточной нормализации на границах чанков")

    if days_per_chunk < 30:
        logger.error(f"❌ Размер чанка слишком мал ({days_per_chunk} дней) - минимум 30 дней")
        return []

    if days_per_chunk > 269:
        logger.warning(f"⚠️ Размер чанка ({days_per_chunk} дней) превышает ограничение Google Trends (~9 месяцев)")
        logger.warning(f"⚠️ Google Trends может вернуть недельные данные вместо дневных")

    start_date = pd.to_datetime(start_date)
    end_date = pd.to_datetime(end_date)

    # Проверяем корректность дат
    if start_date >= end_date:
        logger.error(f"❌ Некорректные даты: начало ({start_date.date()}) >= конца ({end_date.date()})")
        return []

    total_days = (end_date - start_date).days
    logger.info(f"📊 Общий период: {total_days} дней")

    chunks = []
    current_start = start_date
    chunk_num = 0

    while current_start < end_date:
        chunk_num += 1
        current_end = current_start + pd.Timedelta(days=days_per_chunk)

        # ИСПРАВЛЕНИЕ: если это последний чанк, устанавливаем end_date и прерываем цикл
        if current_end >= end_date:
            current_end = end_date
            chunks.append((current_start, current_end))
            days_in_chunk = (current_end - current_start).days
            logger.info(
                f"  📦 Чанк {chunk_num} (последний): {current_start.date()} → {current_end.date()} ({days_in_chunk} дней)")
            break

        chunks.append((current_start, current_end))
        days_in_chunk = (current_end - current_start).days
        logger.info(f"  📦 Чанк {chunk_num}: {current_start.date()} → {current_end.date()} ({days_in_chunk} дней)")

        # ИСПРАВЛЕНИЕ: проверяем, чтобы не создать бесконечный цикл
        next_start = current_end - pd.Timedelta(days=overlap)
        if next_start <= current_start:
            logger.warning(f"⚠️ Потенциальный бесконечный цикл предотвращен на чанке {chunk_num}")
            break
        current_start = next_start

    logger.info(f"✅ Создано {len(chunks)} чанков дат")

    # Дополнительная проверка
    if len(chunks) > 1000:
        logger.error(f"❌ Слишком много чанков ({len(chunks)}) - возможная ошибка в логике!")
        return []

    return chunks


class GoogleTrendsNormalizer:
    def __init__(self, anchor_word: str, delay: int = 20, max_retries: int = 5, raw_dir: Path = None):
        self.anchor_word = anchor_word
        self.delay = delay
        self.max_retries = max_retries
        self.raw_dir = raw_dir
        self.request_count = 0
        self.success_count = 0
        self.failed_count = 0

        logger.info("🔧 Инициализация GoogleTrendsNormalizer")
        logger.info(f"  ⚓ Якорное слово: {anchor_word}")
        logger.info(f"  ⏱️ Задержка: {delay} сек")
        logger.info(f"  🔄 Максимум повторов: {max_retries}")
        logger.info(f"  💾 Папка сырых данных: {raw_dir}")

        self.pytrends = TrendReq(
            hl='en-US',
            tz=360,
            requests_args={'headers': {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36'
            }}
        )
        logger.info("✅ GoogleTrendsNormalizer инициализирован")

    def test_anchor_word_suitability(self, test_keywords: List[str], timeframe: str = "2023-01-01 2023-12-31") -> dict:
        """
        Тестирует пригодность якорного слова для нормализации
        """
        logger.info(f"🧪 ТЕСТИРОВАНИЕ ЯКОРНОГО СЛОВА: {self.anchor_word}")

        try:
            # Тестируем якорь с несколькими bitcoin-терминами
            test_query = test_keywords[:3] + [self.anchor_word]
            logger.info(f"  🔍 Тестовые ключевые слова: {test_query}")
            logger.info(f"  📅 Тестовый период: {timeframe}")

            self.pytrends.build_payload(kw_list=test_query, timeframe=timeframe, geo='')
            df = self.pytrends.interest_over_time()

            if 'isPartial' in df.columns:
                df = df.drop(columns=['isPartial'])

            if df.empty:
                logger.warning(f"  ⚠️ Тестовый запрос вернул пустые данные")
                return {"suitable": False, "reason": "empty_data"}

            anchor_stats = df[self.anchor_word].describe()
            bitcoin_stats = []

            for kw in test_keywords[:3]:
                if kw in df.columns:
                    kw_stats = df[kw].describe()
                    bitcoin_stats.append(kw_stats)

                    logger.info(
                        f"    📊 {kw}: мин={kw_stats['min']:.1f}, макс={kw_stats['max']:.1f}, сред={kw_stats['mean']:.1f}")

            logger.info(
                f"    ⚓ {self.anchor_word}: мин={anchor_stats['min']:.1f}, макс={anchor_stats['max']:.1f}, сред={anchor_stats['mean']:.1f}")

            # Анализ пригодности
            anchor_mean = anchor_stats['mean']
            anchor_max = anchor_stats['max']

            if len(bitcoin_stats) > 0:
                bitcoin_mean_avg = sum(stats['mean'] for stats in bitcoin_stats) / len(bitcoin_stats)
                bitcoin_max_avg = sum(stats['max'] for stats in bitcoin_stats) / len(bitcoin_stats)

                # Коэффициенты для оценки
                mean_ratio = anchor_mean / max(bitcoin_mean_avg, 0.1)
                max_ratio = anchor_max / max(bitcoin_max_avg, 0.1)

                logger.info(f"    📏 Соотношения:")
                logger.info(f"      📊 Среднее (якорь/bitcoin): {mean_ratio:.2f}")
                logger.info(f"      📈 Максимум (якорь/bitcoin): {max_ratio:.2f}")

                # Критерии пригодности
                if mean_ratio > 20:  # Якорь слишком популярен
                    logger.warning(f"    ⚠️ ЯКОРЬ СЛИШКОМ ПОПУЛЯРЕН (соотношение {mean_ratio:.1f})")
                    return {
                        "suitable": False,
                        "reason": "too_popular",
                        "mean_ratio": mean_ratio,
                        "recommendation": "Выберите менее популярное якорное слово"
                    }
                elif mean_ratio < 0.1:  # Якорь слишком непопулярен (уменьшено для усиления чувствительности)
                    logger.warning(f"    ⚠️ ЯКОРЬ СЛИШКОМ НЕПОПУЛЯРЕН (соотношение {mean_ratio:.1f})")
                    return {
                        "suitable": False,
                        "reason": "too_unpopular",
                        "mean_ratio": mean_ratio,
                        "recommendation": "Выберите более популярное якорное слово"
                    }
                else:
                    logger.info(f"    ✅ ЯКОРЬ ПОДХОДИТ (соотношение {mean_ratio:.1f})")
                    return {
                        "suitable": True,
                        "mean_ratio": mean_ratio,
                        "quality_score": min(10, 10 / abs(np.log10(mean_ratio)))
                    }

            return {"suitable": False, "reason": "no_bitcoin_data"}

        except Exception as e:
            logger.error(f"    ❌ Ошибка тестирования якоря: {str(e)}")
            return {"suitable": False, "reason": "error", "error": str(e)}

    @staticmethod
    def suggest_best_anchor(test_keywords: List[str], candidate_anchors: List[str] = None) -> str:
        """
        Автоматически выбирает лучшее якорное слово
        """
        if candidate_anchors is None:
            candidate_anchors = [
                "cryptocurrency", "blockchain", "investment", "trading",
                "technology", "finance", "economy", "market", "digital",
                "bitcoin halving", "bitcoin etf", "bitcoin regulation"  # Добавлены менее популярные для усиления чувствительности
            ]

        logger.info("🎯 АВТОМАТИЧЕСКИЙ ВЫБОР ОПТИМАЛЬНОГО ЯКОРНОГО СЛОВА")
        logger.info(f"  🔍 Кандидаты: {candidate_anchors}")

        best_anchor = None
        best_score = 0
        results = {}

        for anchor in candidate_anchors:
            logger.info(f"  🧪 Тестируем якорь: {anchor}")
            normalizer = GoogleTrendsNormalizer(anchor, delay=5, max_retries=2)
            result = normalizer.test_anchor_word_suitability(test_keywords)
            results[anchor] = result

            if result.get("suitable", False):
                score = result.get("quality_score", 0)
                logger.info(f"    ✅ Подходит! Оценка: {score:.1f}")
                if score > best_score:
                    best_anchor = anchor
                    best_score = score
            else:
                reason = result.get("reason", "unknown")
                logger.info(f"    ❌ Не подходит: {reason}")

            # Задержка между тестами
            time.sleep(10)

        if best_anchor:
            logger.info(f"🏆 ЛУЧШИЙ ЯКОРЬ: {best_anchor} (оценка: {best_score:.1f})")
        else:
            logger.warning(f"⚠️ НИ ОДИН ЯКОРЬ НЕ ПОДОШЕЛ, используем 'cryptocurrency' по умолчанию")
            best_anchor = "cryptocurrency"

        return best_anchor

    def _log_request_stats(self):
        """Логирование статистики запросов"""
        total = self.success_count + self.failed_count
        if total > 0:
            success_rate = (self.success_count / total) * 100
            logger.info(
                f"📊 Статистика запросов: {self.success_count} успешных, {self.failed_count} неудачных ({success_rate:.1f}% успех)")

    def _fetch_trends_with_retry(self, keywords: List[str], timeframe: str, batch_num: int,
                                 chunk_idx: int) -> pd.DataFrame:
        self.request_count += 1

        logger.info(f"🔍 ЗАПРОС #{self.request_count}")
        logger.info(f"  📊 Группа: {batch_num}, Чанк: {chunk_idx + 1}")
        logger.info(f"  🔑 Ключевые слова: {keywords}")
        logger.info(f"  📅 Временной период: {timeframe}")

        for attempt in range(self.max_retries):
            attempt_start_time = time.time()
            logger.info(f"  🔄 Попытка {attempt + 1}/{self.max_retries}")

            try:
                logger.info(f"  📡 Отправка запроса к Google Trends API...")
                self.pytrends.build_payload(kw_list=keywords, timeframe=timeframe, geo='')

                logger.info(f"  📥 Получение данных...")
                df = self.pytrends.interest_over_time()

                request_time = time.time() - attempt_start_time
                logger.info(f"  ⏱️ Время запроса: {request_time:.2f} сек")

                if 'isPartial' in df.columns:
                    logger.info(f"  🔧 Удаляем столбец 'isPartial'")
                    df = df.drop(columns=['isPartial'])

                if df.empty:
                    logger.warning(f"  ⚠️ Получен пустой DataFrame!")
                    logger.warning(f"  📊 Размер DataFrame: {df.shape}")
                    self.failed_count += 1
                    return pd.DataFrame()

                logger.info(f"  ✅ Данные получены успешно!")
                logger.info(f"  📊 Размер DataFrame: {df.shape}")
                logger.info(f"  📅 Период данных: {df.index.min()} → {df.index.max()}")
                logger.info(f"  📈 Столбцы: {list(df.columns)}")

                # Логируем статистику по каждому ключевому слову
                for col in df.columns:
                    if col in keywords:
                        col_stats = df[col].describe()
                        logger.info(
                            f"    📊 {col}: мин={col_stats['min']:.1f}, макс={col_stats['max']:.1f}, сред={col_stats['mean']:.1f}")

                if self.raw_dir is not None:
                    raw_path = self.raw_dir / f"raw_batch{batch_num}_chunk{chunk_idx}.csv"
                    df.to_csv(raw_path)
                    logger.info(f"  💾 Сырые данные сохранены: {raw_path}")

                self.success_count += 1
                self._log_request_stats()
                return df

            except Exception as e:
                error_time = time.time() - attempt_start_time
                logger.error(f"  ❌ ОШИБКА (попытка {attempt + 1}, {error_time:.2f} сек): {str(e)}")

                if "429" in str(e) or "Too Many Requests" in str(e):
                    wait_time = (attempt + 1) * 60
                    logger.warning(f"  🚫 Превышен лимит запросов (429)!")
                    logger.warning(f"  ⏳ Ожидание {wait_time} секунд...")
                    time.sleep(wait_time)
                elif "400" in str(e):
                    logger.error(f"  🚫 Ошибка 400 - возможно неверные параметры запроса")
                    time.sleep(self.delay * 2)
                else:
                    logger.warning(f"  ⏳ Ожидание {self.delay} секунд перед повтором...")
                    time.sleep(self.delay)

        logger.error(f"  🚫 ВСЕ {self.max_retries} ПОПЫТОК НЕУДАЧНЫ!")
        self.failed_count += 1
        self._log_request_stats()
        return pd.DataFrame()

    def _normalize_chunk_with_preservation(self, current_df: pd.DataFrame, new_df: pd.DataFrame,
                                           keywords: List[str]) -> pd.DataFrame:
        """
        УЛУЧШЕННАЯ нормализация чанков с сохранением малых трендов
        """
        if current_df.empty:
            logger.info(f"  🔗 Первый чанк группы - используется как базовый")
            return new_df

        # Получаем значения якоря в точке соединения
        prev_anchor_val = current_df[self.anchor_word].iloc[-1]
        new_anchor_val = new_df[self.anchor_word].iloc[0]

        logger.info(f"  🔗 Сшивка чанков:")
        logger.info(f"    ⚓ Предыдущее значение якоря: {prev_anchor_val}")
        logger.info(f"    ⚓ Новое значение якоря: {new_anchor_val}")

        # Если якорь равен 0, используем альтернативный метод
        if new_anchor_val == 0:
            logger.warning(f"    ⚠️ Якорь равен 0 - используем альтернативную нормализацию")

            # Ищем среднее значение якоря в новом чанке (исключая нули)
            non_zero_anchor = new_df[self.anchor_word][new_df[self.anchor_word] > 0]
            if len(non_zero_anchor) > 0:
                avg_anchor = non_zero_anchor.mean()
                scaling_factor = prev_anchor_val / avg_anchor
                logger.info(f"    📏 Альтернативный коэффициент (через среднее): {scaling_factor:.4f}")
            else:
                # В крайнем случае используем медиану предыдущего чанка
                scaling_factor = prev_anchor_val / max(1, current_df[self.anchor_word].median())
                logger.info(f"    📏 Аварийный коэффициент (через медиану): {scaling_factor:.4f}")
        else:
            scaling_factor = prev_anchor_val / new_anchor_val
            logger.info(f"    📏 Коэффициент масштабирования: {scaling_factor:.4f}")

        # Создаем копию для масштабирования
        scaled_chunk_df = new_df.copy()

        # Масштабируем каждое ключевое слово с сохранением малых значений
        for col in keywords:
            if col in scaled_chunk_df.columns:
                original_values = scaled_chunk_df[col].copy()

                # Масштабируем все значения (включая нули)
                scaled_values = original_values * scaling_factor

                # КЛЮЧЕВОЕ УЛУЧШЕНИЕ: сохраняем относительные пропорции малых трендов
                # Если исходное значение было > 0, но стало < порога после масштабирования,
                # устанавливаем минимальный порог
                min_threshold = CONFIG["min_trend_threshold"]  # Уменьшен для слабых трендов

                # Применяем минимальный порог только к значениям, которые были > 0 изначально
                mask_was_positive = original_values > 0
                mask_became_too_small = scaled_values < min_threshold

                # Для значений, которые были положительными, но стали слишком маленькими,
                # устанавливаем минимальный порог с сохранением относительных пропорций
                combined_mask = mask_was_positive & mask_became_too_small
                if combined_mask.any():
                    # Находим минимальное ненулевое значение в исходных данных
                    min_original = original_values[original_values > 0].min()
                    if min_original > 0:
                        # Пропорциональное масштабирование для малых значений
                        proportion_factor = min_threshold / (min_original * scaling_factor)
                        scaled_values.loc[combined_mask] = original_values.loc[
                                                               combined_mask] * scaling_factor * proportion_factor

                scaled_chunk_df[col] = scaled_values

                old_stats = original_values.describe()
                new_stats = scaled_values.describe()

                logger.info(f"      📊 {col}:")
                logger.info(
                    f"        📈 До: мин={old_stats['min']:.2f}, макс={old_stats['max']:.2f}, сред={old_stats['mean']:.2f}")
                logger.info(
                    f"        📈 После: мин={new_stats['min']:.2f}, макс={new_stats['max']:.2f}, сред={new_stats['mean']:.2f}")

                # Проверяем, сколько малых трендов мы сохранили
                preserved_small = ((original_values > 0) & (scaled_values >= min_threshold)).sum()
                total_positive = (original_values > 0).sum()
                if total_positive > 0:
                    preservation_rate = preserved_small / total_positive * 100
                    logger.info(
                        f"        🛡️ Сохранено малых трендов: {preserved_small}/{total_positive} ({preservation_rate:.1f}%)")

        # Объединяем данные с учетом overlap
        old_size = len(current_df)

        # Находим зону перекрытия (overlap)
        overlap_start = scaled_chunk_df.index[0]
        overlap_end_idx = min(7, len(scaled_chunk_df))  # overlap=7 дней по умолчанию

        if overlap_start in current_df.index:
            # Есть перекрытие - усредняем значения в зоне перекрытия
            overlap_indices = scaled_chunk_df.index[:overlap_end_idx]
            overlap_indices = [idx for idx in overlap_indices if idx in current_df.index]

            if len(overlap_indices) > 0:
                logger.info(f"    🔗 Обнаружена зона перекрытия: {len(overlap_indices)} дней")
                # Усредняем значения в зоне перекрытия
                for idx in overlap_indices:
                    for col in keywords:
                        if col in current_df.columns and col in scaled_chunk_df.columns:
                            current_df.loc[idx, col] = (current_df.loc[idx, col] + scaled_chunk_df.loc[idx, col]) / 2

                # Добавляем только неперекрывающиеся данные
                non_overlap_data = scaled_chunk_df[~scaled_chunk_df.index.isin(current_df.index)]
                combined_df = pd.concat([current_df, non_overlap_data])
            else:
                # Нет реального перекрытия, просто склеиваем
                combined_df = pd.concat([current_df, scaled_chunk_df.iloc[1:]])
        else:
            # Нет перекрытия, просто склеиваем (исключаем первую строку во избежание дубликатов)
            combined_df = pd.concat([current_df, scaled_chunk_df.iloc[1:]])

        new_size = len(combined_df)
        logger.info(f"    📏 Размер после сшивки: {old_size} → {new_size} (+{new_size - old_size} строк)")

        return combined_df

    def get_normalized_trends(self, keywords: List[str], start_date: str, end_date: str) -> pd.DataFrame:
        logger.info("=" * 80)
        logger.info("📈 НАЧАЛО НОРМАЛИЗАЦИИ GOOGLE TRENDS С СОХРАНЕНИЕМ МАЛЫХ ТРЕНДОВ")
        logger.info("=" * 80)

        normalization_start_time = time.time()

        date_chunks = _generate_date_chunks(start_date, end_date, days_per_chunk=180)
        logger.info(f"📦 Создано {len(date_chunks)} временных чанков")

        all_normalized_data = {}
        keywords_to_process = [kw for kw in keywords if kw != self.anchor_word]
        logger.info(f"🔑 Обработка {len(keywords_to_process)} ключевых слов (исключая якорь '{self.anchor_word}')")

        total_batches = (len(keywords_to_process) + 3) // 4
        logger.info(f"👥 Разбиение на {total_batches} групп по 4 слова")

        total_requests_planned = total_batches * len(date_chunks)
        logger.info(f"📊 Планируется {total_requests_planned} запросов к API")

        estimated_time = total_requests_planned * (self.delay + 5) / 60  # +5 сек на сам запрос
        logger.info(f"⏱️ Примерное время выполнения: {estimated_time:.1f} минут")

        processed_requests = 0

        for i in range(0, len(keywords_to_process), 4):
            batch_num = (i // 4) + 1
            batch = keywords_to_process[i:i + 4]
            query_keywords = batch + [self.anchor_word]

            logger.info("=" * 60)
            logger.info(f"👥 ГРУППА {batch_num}/{total_batches}")
            logger.info(f"🔑 Ключевые слова: {batch}")
            logger.info(f"⚓ + якорь: {self.anchor_word}")
            logger.info("=" * 60)

            batch_start_time = time.time()
            stitched_batch_df = pd.DataFrame()

            for chunk_idx, (chunk_start, chunk_end) in enumerate(date_chunks):
                timeframe = f"{chunk_start.strftime('%Y-%m-%d')} {chunk_end.strftime('%Y-%m-%d')}"
                chunk_start_time = time.time()

                logger.info(f"📦 Чанк {chunk_idx + 1}/{len(date_chunks)}: {timeframe}")

                group_chunk_df = self._fetch_trends_with_retry(query_keywords, timeframe, batch_num, chunk_idx)

                chunk_time = time.time() - chunk_start_time
                processed_requests += 1

                # Прогресс
                progress_percent = (processed_requests / total_requests_planned) * 100
                elapsed_total = time.time() - normalization_start_time
                if processed_requests > 0:
                    eta_total = elapsed_total / processed_requests * (total_requests_planned - processed_requests)
                    logger.info(
                        f"  📊 Общий прогресс: {processed_requests}/{total_requests_planned} ({progress_percent:.1f}%)")
                    logger.info(f"  ⏱️ Осталось времени: ~{datetime.timedelta(seconds=int(eta_total))}")

                if group_chunk_df.empty or group_chunk_df.shape[0] < 2:
                    logger.warning(f"  ⚠️ Чанк пропущен (пустые/недостаточные данные)")
                    continue

                # УЛУЧШЕННАЯ логика сшивки с сохранением малых трендов
                stitched_batch_df = self._normalize_chunk_with_preservation(
                    stitched_batch_df, group_chunk_df, batch
                )

                # Задержка между запросами
                delay_time = self.delay + random.uniform(1, 5)
                logger.info(f"  ⏳ Задержка: {delay_time:.1f} секунд")
                time.sleep(delay_time)

            batch_time = time.time() - batch_start_time

            if stitched_batch_df.empty:
                logger.warning(f"⏭️ ГРУППА {batch_num} ПРОПУЩЕНА (нет данных)")
                logger.warning(f"⏱️ Время группы: {batch_time:.1f} секунд")
                continue

            # Финальная проверка и сохранение данных группы
            for keyword in batch:
                if keyword in stitched_batch_df.columns:
                    column_name = f"trend_{keyword.replace(' ', '_')}"
                    trend_data = stitched_batch_df[keyword]

                    # Дополнительная проверка на малые тренды
                    zero_count = (trend_data == 0).sum()
                    positive_count = (trend_data > 0).sum()
                    small_count = ((trend_data > 0) & (trend_data < CONFIG["min_trend_threshold"] * 10)).sum()  # Улучшено для слабых

                    logger.info(f"  🔍 Анализ тренда '{keyword}':")
                    logger.info(f"    🔢 Нулевых значений: {zero_count}")
                    logger.info(f"    📈 Положительных: {positive_count}")
                    logger.info(f"    🔬 Слабых (0 < x < {CONFIG['min_trend_threshold']*10:.2f}): {small_count}")

                    if small_count > 0:
                        logger.info(f"    ✅ Слабые тренды сохранены!")

                    all_normalized_data[column_name] = trend_data

                    stats = trend_data.describe()
                    logger.info(
                        f"    📊 Статистика: мин={stats['min']:.3f}, макс={stats['max']:.1f}, сред={stats['mean']:.3f}")
                else:
                    logger.warning(f"  ⚠️ Ключевое слово '{keyword}' отсутствует в данных!")

            logger.info(f"✅ ГРУППА {batch_num} ЗАВЕРШЕНА")
            logger.info(f"  📊 Итоговый размер: {len(stitched_batch_df)} строк")
            logger.info(f"  ⏱️ Время группы: {batch_time / 60:.1f} минут")
            logger.info(f"  📈 Добавлено столбцов: {len([kw for kw in batch if kw in stitched_batch_df.columns])}")

        total_time = time.time() - normalization_start_time

        if not all_normalized_data:
            logger.error("❌ НЕ УДАЛОСЬ ПОЛУЧИТЬ НОРМАЛИЗОВАННЫЕ ДАННЫЕ")
            logger.error(f"⏱️ Потрачено времени: {total_time / 60:.1f} минут")
            return pd.DataFrame()

        final_df = pd.DataFrame(all_normalized_data)
        final_df.index.name = 'date'

        # ФИНАЛЬНАЯ ПРОВЕРКА на малые тренды
        logger.info("=" * 60)
        logger.info("🔍 ФИНАЛЬНАЯ ПРОВЕРКА СЛАБЫХ ТРЕНДОВ")
        logger.info("=" * 60)

        total_small_trends = 0
        total_zero_trends = 0

        for col in final_df.columns:
            zero_count = (final_df[col] == 0).sum()
            small_count = ((final_df[col] > 0) & (final_df[col] < CONFIG["min_trend_threshold"] * 10)).sum()
            total_count = len(final_df[col])

            if small_count > 0 or zero_count < total_count * 0.9:  # Если не все значения нули
                keyword_name = col.replace('trend_', '').replace('_', ' ')
                logger.info(f"  📊 {keyword_name}:")
                logger.info(f"    🔢 Всего точек: {total_count}")
                logger.info(f"    ❌ Нулевых: {zero_count} ({zero_count / total_count * 100:.1f}%)")
                logger.info(f"    🔬 Слабых (0- {CONFIG['min_trend_threshold']*10:.2f}): {small_count} ({small_count / total_count * 100:.1f}%)")
                logger.info(f"    📈 Больших (> {CONFIG['min_trend_threshold']*10:.2f}): {total_count - zero_count - small_count}")

                total_small_trends += small_count
                total_zero_trends += zero_count

        logger.info(f"🛡️ ИТОГО СОХРАНЕНО СЛАБЫХ ТРЕНДОВ: {total_small_trends}")
        logger.info(f"❌ ИТОГО НУЛЕВЫХ ЗНАЧЕНИЙ: {total_zero_trends}")
        preservation_rate = total_small_trends / (total_small_trends + total_zero_trends) * 100 if (
                                                                                                               total_small_trends + total_zero_trends) > 0 else 0
        logger.info(f"📊 КОЭФФИЦИЕНТ СОХРАНЕНИЯ: {preservation_rate:.1f}%")

        logger.info("=" * 80)
        logger.info("✅ НОРМАЛИЗАЦИЯ С СОХРАНЕНИЕМ СЛАБЫХ ТРЕНДОВ ЗАВЕРШЕНА")
        logger.info(f"📊 Итоговый DataFrame: {final_df.shape}")
        logger.info(f"📅 Период данных: {final_df.index.min()} → {final_df.index.max()}")
        logger.info(f"📈 Столбцов с трендами: {len(final_df.columns)}")
        logger.info(f"⏱️ Общее время: {total_time / 60:.1f} минут")
        logger.info(f"📊 Успешных запросов: {self.success_count}/{self.request_count}")
        logger.info("=" * 80)

        return final_df


def get_bitcoin_price_data(start_date: str, end_date: str) -> pd.DataFrame:
    logger.info("=" * 80)
    logger.info("💰 ЗАГРУЗКА ЦЕН BITCOIN")
    logger.info("=" * 80)

    price_start_time = time.time()

    logger.info(f"📅 Период: {start_date} → {end_date}")
    logger.info(f"🏦 Источник: Binance API")
    logger.info(f"💱 Пара: BTCUSDT")
    logger.info(f"⏱️ Интервал: 1 день")

    try:
        url = "https://api.binance.com/api/v3/klines"
        start_ts = int(pd.Timestamp(start_date).timestamp() * 1000)
        end_ts = int(pd.Timestamp(end_date).timestamp() * 1000)

        logger.info(f"🔢 Start timestamp: {start_ts} ({pd.to_datetime(start_ts, unit='ms')})")
        logger.info(f"🔢 End timestamp: {end_ts} ({pd.to_datetime(end_ts, unit='ms')})")

        all_data = []
        request_num = 0

        while start_ts < end_ts:
            request_num += 1
            params = {
                "symbol": "BTCUSDT",
                "interval": "1d",
                "limit": 1000,
                "startTime": start_ts,
                "endTime": end_ts
            }

            request_start = time.time()
            logger.info(f"📥 Запрос #{request_num} к Binance API")
            logger.info(
                f"  📅 Период: {pd.to_datetime(start_ts, unit='ms').date()} → {pd.to_datetime(end_ts, unit='ms').date()}")

            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()

            request_time = time.time() - request_start
            logger.info(f"  ⏱️ Время запроса: {request_time:.2f} сек")
            logger.info(f"  📊 Статус ответа: {response.status_code}")

            data = response.json()
            if not data:
                logger.warning(f"  ⚠️ Пустой ответ от API")
                break

            logger.info(f"  📈 Получено свечей: {len(data)}")
            all_data.extend(data)

            last_time = data[-1][0]
            logger.info(f"  📅 Последняя дата: {pd.to_datetime(last_time, unit='ms').date()}")

            start_ts = last_time + 86400000  # +1 день в миллисекундах
            logger.info(f"  📊 Всего собрано свечей: {len(all_data)}")

            logger.info(f"  ⏳ Задержка 0.5 сек...")
            time.sleep(0.5)

        logger.info(f"✅ Загрузка с API завершена")
        logger.info(f"  📊 Всего свечей: {len(all_data)}")
        logger.info(f"  📥 Запросов к API: {request_num}")

        # Обработка данных
        logger.info(f"🔧 Обработка данных...")
        df = pd.DataFrame(all_data, columns=[
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "qav", "num_trades", "taker_base_vol",
            "taker_quote_vol", "ignore"
        ])

        logger.info(f"  📊 Исходный размер DataFrame: {df.shape}")

        df["date"] = pd.to_datetime(df["open_time"], unit="ms").dt.date
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date")

        logger.info(f"  📅 Период в данных: {df.index.min()} → {df.index.max()}")

        # Фильтрация по заданному периоду
        df = df.loc[start_date:end_date]
        logger.info(f"  📊 Размер после фильтрации: {df.shape}")

        df["btc_price_usd"] = df["close"].astype(float)

        # Статистика цен
        price_stats = df["btc_price_usd"].describe()
        logger.info(f"💰 Статистика цен BTC:")
        logger.info(f"  💵 Минимум: ${price_stats['min']:,.2f}")
        logger.info(f"  💵 Максимум: ${price_stats['max']:,.2f}")
        logger.info(f"  💵 Среднее: ${price_stats['mean']:,.2f}")
        logger.info(f"  💵 Медиана: ${price_stats['50%']:,.2f}")

        # Сохранение сырых данных
        raw_path = Path(CONFIG["output_dir"]) / "bitcoin_price_data_RAW.csv"
        df.to_csv(raw_path)
        logger.info(f"💾 Сырые данные сохранены: {raw_path}")

        price_time = time.time() - price_start_time
        logger.info("=" * 80)
        logger.info("✅ ЗАГРУЗКА ЦЕН ЗАВЕРШЕНА")
        logger.info(f"⏱️ Время загрузки: {price_time:.1f} секунд")
        logger.info(f"📊 Итоговый размер: {len(df)} строк")
        logger.info("=" * 80)

        return df[["btc_price_usd"]]

    except Exception as e:
        price_time = time.time() - price_start_time
        logger.error("❌ ОШИБКА ПРИ ЗАГРУЗКЕ ЦЕН")
        logger.error(f"  🚫 Ошибка: {str(e)}")
        logger.error(f"  ⏱️ Время до ошибки: {price_time:.1f} секунд")
        logger.error("=" * 80)
        return pd.DataFrame()


def main():
    log_system_info()

    logger.info("🚀 СТАРТ ПАЙПЛАЙНА АНАЛИЗА BITCOIN С УЛУЧШЕННОЙ НОРМАЛИЗАЦИЕЙ")
    main_start_time = time.time()

    # Получение дат от пользователя
    logger.info("📅 Запрос дат у пользователя...")
    try:
        # Значения по умолчанию - последний год
        default_end = datetime.datetime.now().date()
        default_start = (default_end - datetime.timedelta(days=365))

        start_input = input(f"Введите дату начала (YYYY-MM-DD) [по умолчанию: {default_start}]: ").strip()
        end_input = input(f"Введите дату конца (YYYY-MM-DD) [по умолчанию: {default_end}]: ").strip()

        # Используем значения по умолчанию, если пользователь ничего не ввел
        START_DATE = start_input if start_input else str(default_start)
        END_DATE = end_input if end_input else str(default_end)

        logger.info(f"📅 Выбранные даты: {START_DATE} → {END_DATE}")

        # Валидация дат
        start_dt = pd.to_datetime(START_DATE)
        end_dt = pd.to_datetime(END_DATE)

        if start_dt >= end_dt:
            logger.error("❌ Дата начала должна быть раньше даты конца!")
            return

        days_diff = (end_dt - start_dt).days
        logger.info(f"📅 Выбранный период: {START_DATE} → {END_DATE} ({days_diff} дней)")

        if days_diff > 1825:  # 5 лет
            logger.warning(f"⚠️ Большой период данных ({days_diff} дней) - обработка может занять много времени")

    except Exception as e:
        logger.error(f"❌ Ошибка в датах: {e}")
        return

    # Создание директорий
    output_dir = Path(CONFIG["output_dir"])
    raw_dir = output_dir / "raw"

    logger.info(f"📁 Создание директорий...")
    logger.info(f"  📁 Основная: {output_dir}")
    logger.info(f"  📁 Сырые данные: {raw_dir}")

    output_dir.mkdir(exist_ok=True)
    raw_dir.mkdir(exist_ok=True)

    # ШАГ 0: ТЕСТИРОВАНИЕ И ВЫБОР ЯКОРНОГО СЛОВА
    logger.info("=" * 80)
    logger.info("🧪 ШАГ 0: ПРОВЕРКА И ВЫБОР ОПТИМАЛЬНОГО ЯКОРНОГО СЛОВА")
    logger.info("=" * 80)

    current_anchor = CONFIG["anchor_word"]
    logger.info(f"🔍 Текущее якорное слово: {current_anchor}")

    # Предлагаем пользователю выбор
    user_choice = input(f"\nВыберите действие:\n"
                        f"1. Использовать текущее якорное слово '{current_anchor}'\n"
                        f"2. Автоматически найти лучшее якорное слово\n"
                        f"3. Выбрать из предустановленных вариантов\n"
                        f"Ваш выбор (1/2/3): ").strip()

    if user_choice == "2":
        logger.info("🤖 АВТОМАТИЧЕСКИЙ ПОИСК ЛУЧШЕГО ЯКОРЯ...")
        test_keywords = CONFIG["google_keywords"][:5]  # Берем первые 5 ключевых слов для теста
        optimal_anchor = GoogleTrendsNormalizer.suggest_best_anchor(test_keywords)
        CONFIG["anchor_word"] = optimal_anchor
        logger.info(f"✅ Выбран оптимальный якорь: {optimal_anchor}")

    elif user_choice == "3":
        logger.info("📋 ПРЕДУСТАНОВЛЕННЫЕ ВАРИАНТЫ ЯКОРНЫХ СЛОВ:")
        anchor_options = {
            "1": "cryptocurrency",
            "2": "blockchain",
            "3": "investment",
            "4": "trading",
            "5": "technology",
            "6": "finance",
            "7": "market",
            "8": "bitcoin halving",
            "9": "bitcoin etf",
            "10": "bitcoin regulation"
        }

        for key, anchor in anchor_options.items():
            print(f"  {key}. {anchor}")

        anchor_choice = input("Выберите номер якорного слова (1-10): ").strip()
        if anchor_choice in anchor_options:
            CONFIG["anchor_word"] = anchor_options[anchor_choice]
            logger.info(f"✅ Выбрано якорное слово: {CONFIG['anchor_word']}")
        else:
            logger.info(f"⚠️ Некорректный выбор, используется текущее: {current_anchor}")

    else:
        logger.info(f"✅ Используется текущее якорное слово: {current_anchor}")

    # Тестируем выбранное якорное слово
    logger.info(f"🧪 ТЕСТИРОВАНИЕ ЯКОРНОГО СЛОВА: {CONFIG['anchor_word']}")
    test_normalizer = GoogleTrendsNormalizer(CONFIG["anchor_word"], delay=5, max_retries=2)

    # Используем более короткий период для тестирования
    test_timeframe = f"{START_DATE} {min(pd.to_datetime(START_DATE) + pd.Timedelta(days=90), pd.to_datetime(END_DATE)).strftime('%Y-%m-%d')}"
    suitability = test_normalizer.test_anchor_word_suitability(CONFIG["google_keywords"][:3], test_timeframe)

    if not suitability.get("suitable", False):
        logger.warning("⚠️ ЯКОРНОЕ СЛОВО НЕ ОПТИМАЛЬНО!")
        reason = suitability.get("reason", "unknown")
        recommendation = suitability.get("recommendation", "Попробуйте другое слово")
        logger.warning(f"  📋 Причина: {reason}")
        logger.warning(f"  💡 Рекомендация: {recommendation}")

        continue_choice = input("\nПродолжить с этим якорным словом? (y/n): ").strip().lower()
        if continue_choice != 'y':
            logger.info("🔄 Перезапустите программу и выберите другое якорное слово")
            return
    else:
        quality_score = suitability.get("quality_score", 0)
        logger.info(f"✅ ЯКОРНОЕ СЛОВО ПОДХОДИТ! Оценка качества: {quality_score:.1f}/10")

    # Шаг 1: Загрузка трендов с улучшенной нормализацией
    trends_start_time = time.time()
    logger.info("=" * 80)
    logger.info("📈 ШАГ 1: ЗАГРУЗКА И НОРМАЛИЗАЦИЯ ТРЕНДОВ С СОХРАНЕНИЕМ СЛАБЫХ ЗНАЧЕНИЙ")
    logger.info("=" * 80)

    normalizer = GoogleTrendsNormalizer(
        anchor_word=CONFIG["anchor_word"],
        delay=CONFIG["api_limits"]["google_delay_seconds"],
        max_retries=CONFIG["api_limits"]["max_retries"],
        raw_dir=raw_dir
    )

    trends_df = normalizer.get_normalized_trends(CONFIG["google_keywords"], START_DATE, END_DATE)
    trends_time = time.time() - trends_start_time

    if trends_df.empty:
        logger.error("❌ НЕ УДАЛОСЬ ПОЛУЧИТЬ ТРЕНДЫ - ЗАВЕРШЕНИЕ")
        return

    # Создаем имя файла с якорным словом для отслеживания
    anchor_suffix = CONFIG["anchor_word"].replace(" ", "_")
    trends_filepath = output_dir / f"bitcoin_news_trends_NORMALIZED_anchor_{anchor_suffix}.csv"
    trends_df.to_csv(trends_filepath)
    logger.info(f"💾 Улучшенные нормализованные тренды сохранены: {trends_filepath}")
    logger.info(f"  📊 Размер файла: {trends_filepath.stat().st_size / 1024:.1f} KB")

    # Дополнительный анализ качества данных
    logger.info("🔍 АНАЛИЗ КАЧЕСТВА НОРМАЛИЗОВАННЫХ ДАННЫХ")
    quality_stats = {}
    for col in trends_df.columns:
        keyword = col.replace('trend_', '').replace('_', ' ')
        zero_count = (trends_df[col] == 0).sum()
        positive_count = (trends_df[col] > 0).sum()
        small_count = ((trends_df[col] > 0) & (trends_df[col] < CONFIG["min_trend_threshold"] * 10)).sum()
        total_count = len(trends_df[col])

        quality_stats[keyword] = {
            'total': total_count,
            'zeros': zero_count,
            'small_trends': small_count,
            'visible_trends': positive_count,
            'data_coverage': (positive_count / total_count * 100) if total_count > 0 else 0
        }

    # Сортируем по покрытию данных
    sorted_quality = sorted(quality_stats.items(), key=lambda x: x[1]['data_coverage'], reverse=True)

    logger.info("📊 ТОП-10 КЛЮЧЕВЫХ СЛОВ ПО ПОКРЫТИЮ ДАННЫХ:")
    for i, (keyword, stats) in enumerate(sorted_quality[:10], 1):
        logger.info(f"  {i:2d}. {keyword:<25} : {stats['data_coverage']:5.1f}% покрытие, "
                    f"{stats['small_trends']:3d} слабых трендов, {stats['zeros']:3d} нулей")

    # Подсчитываем общую эффективность сохранения малых трендов
    total_small_preserved = sum(stats['small_trends'] for stats in quality_stats.values())
    total_data_points = sum(stats['total'] for stats in quality_stats.values())
    small_trend_rate = (total_small_preserved / total_data_points * 100) if total_data_points > 0 else 0

    logger.info(f"🛡️ ОБЩАЯ СТАТИСТИКА СОХРАНЕНИЯ СЛАБЫХ ТРЕНДОВ:")
    logger.info(f"  📊 Всего слабых трендов сохранено: {total_small_preserved}")
    logger.info(f"  📈 Доля слабых трендов: {small_trend_rate:.2f}%")

    # Шаг 2: Загрузка цен
    price_start_time = time.time()
    logger.info("💰 ШАГ 2: ЗАГРУЗКА ЦЕН BITCOIN")

    price_df = get_bitcoin_price_data(START_DATE, END_DATE)
    price_time = time.time() - price_start_time

    if price_df.empty:
        logger.error("❌ НЕ УДАЛОСЬ ПОЛУЧИТЬ ЦЕНЫ - ЗАВЕРШЕНИЕ")
        return

    price_filepath = output_dir / "bitcoin_price_data.csv"
    price_df.to_csv(price_filepath)
    logger.info(f"💾 Цены сохранены: {price_filepath}")
    logger.info(f"  📊 Размер файла: {price_filepath.stat().st_size / 1024:.1f} KB")

    # Шаг 3: Объединение и анализ
    merge_start_time = time.time()
    logger.info("🔗 ШАГ 3: ОБЪЕДИНЕНИЕ ДАННЫХ И КОРРЕЛЯЦИОННЫЙ АНАЛИЗ")

    logger.info(f"📊 Размеры данных перед объединением:")
    logger.info(f"  💰 Цены BTC: {price_df.shape}")
    logger.info(f"  📈 Тренды: {trends_df.shape}")
    logger.info(f"  📅 Период цен: {price_df.index.min()} → {price_df.index.max()}")
    logger.info(f"  📅 Период трендов: {trends_df.index.min()} → {trends_df.index.max()}")

    merged_df = price_df.join(trends_df, how='inner')
    logger.info(f"🔗 Объединение выполнено (inner join)")
    logger.info(f"  📊 Размер после объединения: {merged_df.shape}")

    if merged_df.empty:
        logger.error("❌ ПОСЛЕ ОБЪЕДИНЕНИЯ НЕ ОСТАЛОСЬ ДАННЫХ")
        logger.error("  🔍 Проверьте пересечение дат между ценами и трендами")
        return

    if 'btc_price_usd' not in merged_df.columns:
        logger.error("❌ ОТСУТСТВУЕТ СТОЛБЕЦ С ЦЕНАМИ BTC")
        logger.error(f"  📊 Доступные столбцы: {list(merged_df.columns)}")
        return

    logger.info(f"✅ Объединенные данные готовы")
    logger.info(f"  📅 Период: {merged_df.index.min()} → {merged_df.index.max()}")
    logger.info(f"  📊 Столбцов: {len(merged_df.columns)}")
    logger.info(f"  📈 Столбцов с трендами: {len([col for col in merged_df.columns if col.startswith('trend_')])}")

    # Сохранение объединенных данных
    merged_filepath = output_dir / "bitcoin_merged_data_IMPROVED.csv"
    merged_df.to_csv(merged_filepath)
    logger.info(f"💾 Улучшенные объединенные данные сохранены: {merged_filepath}")

    # Корреляционный анализ с учетом малых трендов
    logger.info(f"📊 УЛУЧШЕННЫЙ КОРРЕЛЯЦИОННЫЙ АНАЛИЗ")
    correlation_start = time.time()

    logger.info(f"  🧮 Вычисление матрицы корреляций...")
    correlation_matrix = merged_df.corr()
    correlation_time = time.time() - correlation_start
    logger.info(f"  ⏱️ Время вычисления: {correlation_time:.2f} сек")

    full_corr_path = output_dir / "full_correlation_matrix_IMPROVED.csv"
    correlation_matrix.to_csv(full_corr_path)
    logger.info(f"💾 Улучшенная матрица корреляций сохранена: {full_corr_path}")
    logger.info(f"  📊 Размер матрицы: {correlation_matrix.shape}")

    # Анализ корреляций с ценой BTC
    logger.info(f"🎯 АНАЛИЗ КОРРЕЛЯЦИЙ С ЦЕНОЙ BTC (с сохранением слабых трендов)")
    price_correlation = correlation_matrix[['btc_price_usd']].drop(index=['btc_price_usd'])

    # Фильтруем только значимые корреляции (уменьшен порог для слабых)
    significant_correlations = price_correlation[abs(price_correlation['btc_price_usd']) > 0.03]
    logger.info(f"📊 Найдено {len(significant_correlations)} значимых корреляций (|r| > 0.03)")

    # Топ положительных корреляций
    top_positive = price_correlation.sort_values('btc_price_usd', ascending=False).head(15)
    logger.info(f"📈 ТОП-15 ПОЛОЖИТЕЛЬНЫХ КОРРЕЛЯЦИЙ:")
    for i, (trend, corr) in enumerate(top_positive.iterrows(), 1):
        trend_name = trend.replace('trend_', '').replace('_', ' ')
        # Добавляем информацию о покрытии данных
        coverage = quality_stats.get(trend_name, {}).get('data_coverage', 0)
        small_trends = quality_stats.get(trend_name, {}).get('small_trends', 0)
        logger.info(f"  {i:2d}. {trend_name:<25} : {corr.values[0]:+.4f} "
                    f"(покрытие: {coverage:.1f}%, слабых: {small_trends})")

    # Топ отрицательных корреляций
    top_negative = price_correlation.sort_values('btc_price_usd', ascending=True).head(15)
    logger.info(f"📉 ТОП-15 ОТРИЦАТЕЛЬНЫХ КОРРЕЛЯЦИЙ:")
    for i, (trend, corr) in enumerate(top_negative.iterrows(), 1):
        trend_name = trend.replace('trend_', '').replace('_', ' ')
        coverage = quality_stats.get(trend_name, {}).get('data_coverage', 0)
        small_trends = quality_stats.get(trend_name, {}).get('small_trends', 0)
        logger.info(f"  {i:2d}. {trend_name:<25} : {corr.values[0]:+.4f} "
                    f"(покрытие: {coverage:.1f}%, слабых: {small_trends})")

    # Сильные корреляции (|r| > 0.2)
    strong_correlations = price_correlation[abs(price_correlation['btc_price_usd']) > 0.2]
    logger.info(f"💪 СИЛЬНЫЕ КОРРЕЛЯЦИИ (|r| > 0.2): {len(strong_correlations)}")
    if not strong_correlations.empty:
        for trend, corr in strong_correlations.iterrows():
            trend_name = trend.replace('trend_', '').replace('_', ' ')
            coverage = quality_stats.get(trend_name, {}).get('data_coverage', 0)
            small_trends = quality_stats.get(trend_name, {}).get('small_trends', 0)
            logger.info(f"  🔥 {trend_name:<25} : {corr.values[0]:+.4f} "
                        f"(покрытие: {coverage:.1f}%, слабых: {small_trends})")
    else:
        logger.info(f"  ℹ️ Сильных корреляций не найдено")

    # Анализ эффективности сохранения малых трендов в корреляциях
    logger.info(f"🔬 АНАЛИЗ ВЛИЯНИЯ СЛАБЫХ ТРЕНДОВ НА КОРРЕЛЯЦИИ:")
    high_small_trend_keywords = [kw for kw, stats in quality_stats.items()
                                 if stats['small_trends'] > 10 and stats['data_coverage'] > 20]

    if high_small_trend_keywords:
        logger.info(f"📊 Ключевые слова с большим количеством слабых трендов:")
        for keyword in high_small_trend_keywords[:10]:
            trend_col = f"trend_{keyword.replace(' ', '_')}"
            if trend_col in price_correlation.index:
                corr_val = price_correlation.loc[trend_col, 'btc_price_usd']
                stats = quality_stats[keyword]
                logger.info(f"  🔬 {keyword:<25} : корр={corr_val:+.4f}, "
                            f"слабых={stats['small_trends']}, покр={stats['data_coverage']:.1f}%")

    # Сохранение корреляций с BTC
    btc_corr_path = output_dir / "btc_price_correlations_IMPROVED.csv"
    price_correlation.to_csv(btc_corr_path)
    logger.info(f"💾 Улучшенные корреляции с BTC сохранены: {btc_corr_path}")

    # Создание отчета о качестве данных
    quality_report_path = output_dir / "data_quality_report.csv"
    quality_df = pd.DataFrame.from_dict(quality_stats, orient='index')
    quality_df.to_csv(quality_report_path)
    logger.info(f"💾 Отчет о качестве данных сохранен: {quality_report_path}")

    # Шаг 4: Сравнение трендов по разным периодам (по годам для удобства сравнения)
    logger.info("=" * 80)
    logger.info("📊 ШАГ 4: СРАВНЕНИЕ ТРЕНДОВ И КОРРЕЛЯЦИЙ ПО РАЗНЫМ ПЕРИОДАМ (ПО ГОДАМ)")
    logger.info("=" * 80)

    start_year = merged_df.index.min().year
    end_year = merged_df.index.max().year
    yearly_correlations = {}

    for year in range(start_year, end_year + 1):
        year_start = f"{year}-01-01"
        year_end = f"{year}-12-31"
        year_df = merged_df.loc[year_start:year_end]

        if len(year_df) < 30:
            logger.warning(f"⚠️ Пропуск года {year}: недостаточно данных ({len(year_df)} строк)")
            continue

        logger.info(f"📅 Анализ периода: {year_start} → {year_end} ({len(year_df)} строк)")

        # Корреляции для этого периода
        year_corr_matrix = year_df.corr()
        year_price_corr = year_corr_matrix[['btc_price_usd']].drop(index=['btc_price_usd'])

        # Сохраняем для отчета
        yearly_correlations[year] = year_price_corr

        # Топ положительных
        top_pos = year_price_corr.sort_values('btc_price_usd', ascending=False).head(10)
        logger.info(f"📈 ТОП-10 ПОЛОЖИТЕЛЬНЫХ КОРРЕЛЯЦИЙ за {year}:")
        for i, (trend, corr) in enumerate(top_pos.iterrows(), 1):
            trend_name = trend.replace('trend_', '').replace('_', ' ')
            logger.info(f"  {i:2d}. {trend_name:<25} : {corr.values[0]:+.4f}")

        # Топ отрицательных
        top_neg = year_price_corr.sort_values('btc_price_usd', ascending=True).head(10)
        logger.info(f"📉 ТОП-10 ОТРИЦАТЕЛЬНЫХ КОРРЕЛЯЦИЙ за {year}:")
        for i, (trend, corr) in enumerate(top_neg.iterrows(), 1):
            trend_name = trend.replace('trend_', '').replace('_', ' ')
            logger.info(f"  {i:2d}. {trend_name:<25} : {corr.values[0]:+.4f}")

        # Анализ слабых трендов в периоде
        year_small_trends = 0
        for col in year_df.columns:
            if col.startswith('trend_'):
                small_count = ((year_df[col] > 0) & (year_df[col] < CONFIG["min_trend_threshold"] * 10)).sum()
                year_small_trends += small_count
        logger.info(f"🛡️ Слабых трендов в {year}: {year_small_trends}")

    # Сохранение годовых корреляций
    if yearly_correlations:
        yearly_corr_df = pd.concat(yearly_correlations, axis=1, keys=yearly_correlations.keys())
        yearly_corr_path = output_dir / "yearly_btc_price_correlations.csv"
        yearly_corr_df.to_csv(yearly_corr_path)
        logger.info(f"💾 Годовые корреляции сохранены: {yearly_corr_path}")

    # Общая статистика
    merge_time = time.time() - merge_start_time
    total_time = time.time() - main_start_time

    logger.info("=" * 80)
    logger.info("🏁 УЛУЧШЕННЫЙ ПАЙПЛАЙН ЗАВЕРШЕН УСПЕШНО!")
    logger.info("=" * 80)
    logger.info(f"⏱️ ВРЕМЕННАЯ СТАТИСТИКА:")
    logger.info(f"  📈 Загрузка трендов: {trends_time / 60:.1f} минут")
    logger.info(f"  💰 Загрузка цен: {price_time:.1f} секунд")
    logger.info(f"  🔗 Объединение и анализ: {merge_time:.1f} секунд")
    logger.info(f"  🚀 ОБЩЕЕ ВРЕМЯ: {total_time / 60:.1f} минут")

    logger.info(f"📊 ИТОГОВАЯ СТАТИСТИКА:")
    logger.info(f"  📅 Период анализа: {START_DATE} → {END_DATE} ({days_diff} дней)")
    logger.info(f"  💰 Строк с ценами: {len(price_df)}")
    logger.info(f"  📈 Строк с трендами: {len(trends_df)}")
    logger.info(f"  🔗 Строк после объединения: {len(merged_df)}")
    logger.info(f"  🔑 Анализировано ключевых слов: {len(CONFIG['google_keywords'])}")
    logger.info(f"  📊 Успешных API запросов: {normalizer.success_count}")
    logger.info(f"  ❌ Неудачных API запросов: {normalizer.failed_count}")
    logger.info(f"  🛡️ Сохранено слабых трендов: {total_small_preserved}")
    logger.info(f"  📈 Значимых корреляций: {len(significant_correlations)}")

    logger.info(f"💾 СОЗДАННЫЕ ФАЙЛЫ:")
    all_files = list(output_dir.glob("*.csv"))
    for file_path in sorted(all_files):
        size_kb = file_path.stat().st_size / 1024
        logger.info(f"  📄 {file_path.name:<45} ({size_kb:6.1f} KB)")

    logger.info("=" * 80)
    logger.info("✨ Улучшенные данные с сохранением слабых трендов готовы для анализа!")
    logger.info("🔬 Слабые тренды теперь лучше захватываются, добавлено сравнение по годам!")
    logger.info("=" * 80)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.warning("⚠️ Выполнение прервано пользователем (Ctrl+C)")
    except Exception as e:
        logger.error(f"❌ КРИТИЧЕСКАЯ ОШИБКА: {str(e)}")
        logger.error(f"📍 Тип ошибки: {type(e).__name__}")
        import traceback

        logger.error(f"📋 Трассировка:\n{traceback.format_exc()}")
    finally:
        logger.info("🔚 Завершение программы")