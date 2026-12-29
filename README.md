# Классификация видео HowTo100M по тексту и изображениям

Лабораторная работа № 2, вариант 8: кросс-модальное обучение «Текст + Изображения».
Выполнили студенты группы 434 Инякина М. А., Корзинин М. А.

Модель относит короткий видеоклип к одной из трёх категорий: `care` (уход и чистка), `cooking` (кулинария), `craft` (рукоделие). Она использует подпись клипа и 8 кадров из него.

**Результат:** accuracy 0,755 и macro-F1 0,755 на тестовой выборке из 98 клипов.

## Данные

Подписи взяты из [howto100m_captions_with_verb_nouns](https://huggingface.co/datasets/bpiyush/howto100m_captions_with_verb_nouns) (первый файл из шести, 303 045 строк), видео загружены с YouTube. Категория назначается по ключевым словам в подписи, списки слов находятся в `filter_subset.py`.

| Этап | Клипов | Видео | care | cooking | craft |
| --- | --- | --- | --- | --- | --- |
| Отбор по ключевым словам | 600 | 152 | 200 | 200 | 200 |
| После загрузки видео | 490 | 126 | 159 | 156 | 175 |
| После извлечения кадров | 487 | 125 | 158 | 156 | 173 |

## Установка

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch transformers open_clip_torch scikit-learn pandas pyarrow numpy opencv-python pillow tqdm matplotlib seaborn yt-dlp
```

Для загрузки видео также нужен [FFmpeg](https://ffmpeg.org/). GPU не обязателен.

## Запуск

### Только обучение

Готовые признаки лежат в `features/`, поэтому видео скачивать не нужно:

```bash
python train_classifier.py
```

Скрипт обучает три конфигурации (на CPU это занимает 1–2 минуты) и перезаписывает метрики и графики в `report_assets/`.

### Весь конвейер с нуля

Команды выполняются из корня проекта в таком порядке:

```bash
python download_captions.py       # подписи клипов
python filter_subset.py           # отбор 600 клипов по ключевым словам
python download_videos.py         # загрузка видео с YouTube
python clean_subset.py            # удаление клипов без видео
python extract_frames.py          # 8 кадров на клип
python extract_text_features.py   # признаки BERT
python extract_image_features.py  # признаки CLIP
python train_classifier.py        # обучение и оценка
```

При повторной загрузке набор доступных видео может измениться, тогда метрики будут отличаться от приведённых ниже. Перед полным перезапуском очистите `data/frames/`: уже существующие файлы кадров скрипт пропускает.

## Результаты

Метрики на тестовой выборке, усреднение macro:

| Конфигурация | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| Только текст | 0,7449 | 0,7498 | 0,7471 | 0,7471 |
| Только изображения | 0,6429 | 0,6310 | 0,6436 | 0,6319 |
| **Текст + изображения** | **0,7551** | **0,7575** | **0,7564** | **0,7552** |

| Матрица ошибок | Кривая обучения |
| --- | --- |
| ![Матрица ошибок модели «Текст + изображения»](report_assets/confusion_matrix_both.png) | ![Кривая обучения модели «Текст + изображения»](report_assets/training_curve_both.png) |

Графики остальных конфигураций находятся в `report_assets/`.

### Проверка устойчивости

`check_splits.py` проводит пятикратную кросс-валидацию с пятью повторами. Macro-F1, среднее ± стандартное отклонение:

| Конфигурация | Разбиение по клипам | Разбиение по видео |
| --- | --- | --- |
| Только текст | 0,728 ± 0,046 | 0,693 ± 0,049 |
| Только изображения | 0,674 ± 0,035 | 0,628 ± 0,053 |
| Текст + изображения | 0,760 ± 0,042 | 0,718 ± 0,045 |

### Выводы

- Две модальности вместе дают лучший средний результат, но преимущество над текстом невелико: один клип на тесте и 0,025–0,032 macro-F1 при кросс-валидации.
- Лучше всего распознаётся `cooking` (F1 = 0,80). Чаще всего путаются `care` и `craft`.
- На видео, которых не было в обучении, следует ожидать macro-F1 около 0,72.

## Ограничения

- **Разметка по ключевым словам неточна.** Слово ищется как часть строки: `pan` находится внутри `panel`, `cut` – внутри `cute`.
- **Преимущество текста частично заложено в разметке.** Метки назначены по словам из той же подписи, которую видит модель.
- **Основное разбиение сделано по клипам.** Клипы одного видео попадают и в обучение, и в тест, поэтому оценка завышена.
- **Выборка мала**, а отдельной валидационной выборки нет.

## Структура проекта

```text
├── data/
│   ├── subset_clips.csv            # 600 отобранных клипов
│   ├── subset_clips_clean.csv      # 490 клипов с доступными видео
│   └── failed_videos.csv           # недоступные видео
├── features/                       # признаки BERT (487 × 768) и CLIP (487 × 512)
├── report_assets/                  # метрики и графики
├── download_captions.py
├── filter_subset.py
├── download_videos.py
├── clean_subset.py
├── extract_frames.py
├── extract_text_features.py
├── extract_image_features.py
├── train_classifier.py
└── check_splits.py                 # кросс-валидация по клипам и по видео
```

Исходные видео, кадры и файл с подписями в репозиторий не входят: их создают скрипты конвейера.

## Источники

- Miech A. et al. [HowTo100M: Learning a Text-Video Embedding by Watching Hundred Million Narrated Video Clips](https://arxiv.org/abs/1906.03327). ICCV 2019.
- Devlin J. et al. [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://aclanthology.org/N19-1423/). NAACL 2019.
- Radford A. et al. [Learning Transferable Visual Models From Natural Language Supervision](https://proceedings.mlr.press/v139/radford21a.html). ICML 2021.
- Модели: [bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased), [CLIP ViT-B/32, LAION-2B](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K).
