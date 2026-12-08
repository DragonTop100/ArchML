# Межархитектурный линейный перенос весов

Исследование переноса классификатора между ResNet18 и ConvNeXt Base в обоих направлениях на Flickr Material Database (FMD). Сравниваются LWT-OLS, LWT-Ridge и LWT-Logits, обычное и кэшированное обучение линейной головы, а также Ridge Classifier. Все экстракторы заморожены и используют веса ImageNet-1K.

## Запуск

Запустите Jupyter из `WeightTransfer` и откройте [`notebooks/01_Linear_Weight_Transfer.ipynb`](notebooks/01_Linear_Weight_Transfer.ipynb):

```bash
uv run jupyter lab
```

Для последовательного выполнения с записью результатов в тот же ноутбук:

```bash
uv run jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=7200 notebooks/01_Linear_Weight_Transfer.ipynb
```

При первом запуске нужны доступ к архиву FMD и к весам torchvision. Настройки эксперимента находятся в начале ноутбука. Если видеопамяти недостаточно, уменьшите `BATCH_SIZE`. `FORCE_RETRAIN = True` принудительно переобучает Teacher; иначе совместимые checkpoints восстанавливают и веса, и измеренное время обучения.

FMD хранится в `data/`, модели с метаданными — в `checkpoints/`, графики — в `results/`. Признаки хранятся только в оперативной памяти. Таблицы метрик и выводы сохраняются в выполненном ноутбуке.
