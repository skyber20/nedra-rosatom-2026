# Две пары штриховок для DeepSeek V4.1 Flash

Проверка бинарного сравнения по двум чистым парам. Один кроп слоя с четырьмя целыми углами (`416×240`) сравнен с двумя нативными образцами родной легенды (`200×77`). Первый образец содержит те же углы, второй — горизонтальные штрихи. PNG записаны без метаданных. Ожидаемые ответы `yes` и `no`, координатно вырезанные изображения и хеш одного промпта зафиксированы в `runs/lithology-vlm-pairs/ground-truth.json` до отправки.

## Воспроизведение

Запуск рассчитан на каталог с подготовленными кропами, `ground-truth.json` и его контрольной суммой. Команда ниже создаёт новую папку и делает ещё два реальных запроса. Для уже записанного результата достаточно открыть `runs/lithology-vlm-pairs/results.json`. Ключ читается из существующего `.env` через проектный `Settings`.

```sh
export PYTHONPATH="$PWD/src"
PAIR_REPLAY=$(mktemp -d runs/lithology-vlm-pairs-replay.XXXXXX)
cp runs/lithology-vlm-pairs/{target.png,ref-01.png,ref-02.png,ground-truth.json,ground-truth.sha256} "$PAIR_REPLAY/"
/Users/skyber2/hacks/aviahack_2026/.venv/bin/python -B \
  -m benchmarks.lithology_vlm_pairs.run \
  --env-file /Users/skyber2/hacks/aviahack_2026/.env \
  --run-dir "$PAIR_REPLAY"
```

Обе пары проходят через проектный `VisionClient` с одинаковым промптом, `temperature=0` и `reasoning_effort="none"`. Рантайм делает по одному POST на пару. Оригинальные тела ответов после очистки и разобранные результаты лежат в `runs/lithology-vlm-pairs`.

## Результат

| Пара | Ожидание | Ответ | HTTP | Время запроса | Вход / выход |
| --- | --- | --- | ---: | ---: | ---: |
| Уголки и уголки | `yes` | `yes` | 200 | 0,746 с | 511 / 44 |
| Штрихи и уголки | `no` | `no` | 200 | 0,320 с | 511 / 37 |

Selectel Token Factory вернул `deepseek-v4-1-flash-1017` для запрошенного `deepseek-v4.1-flash-1017`. У обоих ответов по 392 токена изображений на входе и 0 токенов рассуждения на выходе. Модель сослалась на общие прямые углы в первой паре и на разницу между горизонтальными штрихами и углами во второй. Результат относится к двум визуально чистым примерам.

[Модель у провайдера](https://selectel.ru/blog/deepseek-v4-1-flash-token-factory/) · [Веса DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) · [Рецепт локального инференса vLLM](https://github.com/vllm-project/recipes/blob/main/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml)
