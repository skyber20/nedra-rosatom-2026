"""Build a standalone HTML report from the locked, measured experiment."""
import base64
import csv
import html
import json
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parent

def load(name):
    return json.loads((ROOT / name).read_text(encoding='utf-8'))

def esc(value):
    return html.escape(str(value))

def main():
    comparison = load('results/silty_comparison.json')
    verification = load('finetune_verification.json')
    lock = load('training/silty/selection_lock.json')
    specs = {s['id']: s for s in load('real_data/annotations.json')}
    models = comparison['models']
    names = {'old_val': 'Прежняя валидация', 'new_target_val': 'Новая валидация целевого класса', 'test': 'Прежний test', 'legacy_test': 'Прежний legacy_test'}
    parts = ['''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Дообучение YOLO: алевритистые пески</title><style>
body{font:16px/1.6 system-ui,sans-serif;max-width:1120px;margin:40px auto;padding:0 22px;color:#17283b;background:#f8fafc}
h1{font-size:30px;line-height:1.2}h2{font-size:23px;margin-top:34px}table{border-collapse:collapse;width:100%;background:white;margin:20px 0}
th,td{border:1px solid #d5dfe8;padding:9px;text-align:left}th{background:#e8eff5}code{overflow-wrap:anywhere;font-size:13px}
figure{margin:18px 0;padding:16px;background:white;border:1px solid #d5dfe8}img{max-width:100%;height:auto;min-width:320px;image-rendering:pixelated}
figcaption{font-size:14px;color:#4a586b}.notice{padding:18px;border-left:5px solid #d19b27;background:#fff3d4}.scroll{overflow-x:auto}.small{font-size:14px}
</style><h1>Дообучение YOLO на чистых фрагментах алевритистых песков</h1>
<p>Экспериментальная версия <strong>v4_clean_silty_finetune_03</strong>. Архитектура YOLO11n-cls; вход — фрагмент одного слоя с маской поддержки и идентификатором легенды. Каталог: 82 класса, 230 обозначений для 207 исходных позиций. Выделение полного слоя и поиск подошв остаются задачей геометрического алгоритма.</p>
<p class="notice"><strong>Веса действительно дообучены.</strong> Изменена одна строка классификатора и её смещение для «Пески алевритистые, слабосвязанные». Новая валидация улучшилась с 1/2 до 2/2; прежний test остался 2/6. Главная ошибка D049 не исправлена. Это проверенный экспериментальный вариант, а не доказательство роста точности на новых листах.</p>
<h2>Сравнение трёх вариантов</h2><p>«Только банк» добавляет новые реальные train-эталоны без изменения весов. Последний столбец использует тот же расширенный банк и выбранные дообученные веса. Так отделяется эффект обучения от расширения эталонов.</p>
<table><tr><th>Набор</th><th>Прежний вариант</th><th>Только банк</th><th>Банк + дообучение</th></tr>''']
    for group in ['old_val', 'new_target_val', 'test', 'legacy_test']:
        parts.append(f'<tr><td>{names[group]}</td>')
        for model in ['previous', 'bank_only', 'trained']:
            s = models[model]['summary'][group]
            parts.append(f'<td>{s["correct"]}/{s["total"]}</td>')
        parts.append('</tr>')
    parts.append('''</table><p>Обе валидационные группы использованы для выбора шага обучения. Это не независимая оценка. Test/legacy исключены из обновления весов, расширения банка и выбора шага; их результаты уже многократно просматривались. Проверка исходных символов легенд: 197/230 во всех трёх вариантах, без потери ни одного из прежних 197 верных ответов. Эти символы участвовали в replay-обучении и ограничении выбора, поэтому этот показатель тоже не является независимым.</p>
<h2>Что добавлено в данные</h2><p>41 исходный train-кроп из четырёх групп на четырёх страницах: часть 2, страницы 11, 39, 40; PDF 18108, страница 4. Перекрывающиеся кропы зависимы и не считаются 41 независимым геологическим примером. Добавлены 82 зависимых аугментированных представления только для обучения. Две новые val-области взяты из части 2, страниц 30 и 35. PDF 18118 в новое реальное обучение не добавлялся; знакомство модели с его легендой через прежние эталоны сохраняется.</p>
<table><tr><th>Часть данных</th><th>Активных областей</th><th>Исходных окон</th></tr><tr><td>train</td><td>79</td><td>619</td></tr><tr><td>val</td><td>11</td><td>128</td></tr><tr><td>test</td><td>6</td><td>62</td></tr><tr><td>legacy_test</td><td>6</td><td>85</td></tr><tr><td>Всего</td><td>102</td><td>894</td></tr></table>
<p>Дополнительно 11 областей остаются в карантине: всего в инвентаре 113. Банк: 7360 прежних эталонов легенд + 619 настоящих train-окон; отдельный исходный восьмиклассовый банк — 1476 записей. Val, test, legacy, quarantine и аугментации не добавлены в реальную часть банка. Разметка предварительная: сопоставление со знаками легенд, без подтверждения геологом.</p>
<h2>Примеры фактического входа</h2><p>Показаны исходные пиксели после маскирования: исключённые подписи и контакты закрашены белым. Маски задают внутреннюю поддержку, а не полную сегментацию слоя. Изображения в отчёте увеличены только для просмотра.</p>''')
    gallery = ROOT / 'results' / 'report_images'
    gallery.mkdir(exist_ok=True)
    def add_image(im, mask, ident, caption):
        clean = Image.new('RGB', im.size, 'white')
        clean.paste(im, mask=mask.convert('L'))
        dest = gallery / f'{ident}_masked.png'
        clean.save(dest)
        encoded = base64.b64encode(dest.read_bytes()).decode()
        parts.append(f'<figure><img alt="{esc(caption)}" src="data:image/png;base64,{encoded}"><figcaption>{esc(caption)}</figcaption></figure>')
    for parent in ['T11', 'T39', 'T40A', 'T4A']:
        path = ROOT / 'new_data' / 'review_parents' / f'{parent}.png'
        add_image(Image.open(path).convert('RGB'), Image.open(path.with_name(f'{parent}_mask.png')), parent,
                  f'TRAIN, родитель {parent}. Один из четырёх источников; его подкропы зависимы.')
    for ident in ['SILT_V30', 'SILT_V35', 'D049_18118_p018']:
        s = specs[ident]
        before = next(r for r in models['previous']['records'] if r['region'] == ident)
        after = next(r for r in models['trained']['records'] if r['region'] == ident)
        caption = f'{ident}: {before["result"]["candidate"]["name"]} → {after["result"]["candidate"]["name"]}. Разметка: {s["name"]}.'
        add_image(Image.open(ROOT / s['image']).convert('RGB'), Image.open(ROOT / s['mask']), ident, caption)
    parts.append('''<h2>Как работает дообучение</h2><p><code>stable_windows.py</code> извлекает окна в исходном масштабе по фиксированной сетке до 192×96 пикселей, затем помещает на белый холст. Маски исключают посторонние пиксели. <code>prepare_real.py</code> и runtime используют одну реализацию. Энкодер переводит окна в признаки; его параметры полностью заморожены. Поэтому тяжёлую часть достаточно выполнить один раз, а короткое обучение головы идёт на сохранённых признаках.</p>
<p><code>finetune_silty.py</code> сравнивает два варианта: обновление только целевой строки и обновление всей головы. Каждый проходит 80 шагов с проверкой каждые 5 шагов. Балансируются классы, источники и родительские группы; replay прежних примеров и KL-штраф удерживают прежние ответы. При выборе требуется сохранить 9/9 старой валидации и все ранее верные символы легенд. Выбран вариант одной строки на шаге 15; остальные 81 строка и энкодер побитово совпадают с исходными.</p>
<p>Первый прогон добавлял только оформление из части 2 и ухудшил два ранее верных символа легенды. Во втором добавлено оформление из PDF 18108 и явная защита исходных символов. Его результат принят. Первый прогон сохранён в <code>training/phase1/</code>; после итогового сравнения параметры не менялись.</p>
<p><code>source_baseline.py</code> восстанавливает прежние веса и банк для сравнения. <code>evaluate_silty.py</code> сравнивает три варианта после фиксации шага. <code>deploy_silty.py</code> подключает веса и пересобирает согласованный train-банк. <code>verify_finetune.py</code> повторяет все 23 контрольных случая через настоящий runtime, сравнивает классы и оценки с сохранённым расчётом. Выдаваемые оценки не являются калиброванной вероятностью правильности.</p>
<h2>Проверки и ограничения</h2><p>34 теста прошли: 19 проверок модели, новых данных и интеграции; 8 проверок масок; 7 проверок извлечения окон. Все 23 контрольных случая повторены через runtime. Подтверждены хеши, отсутствие точных дубликатов окон между split, train-only поддержка, неизменность энкодера и остальных строк. Отсутствие точных дубликатов не доказывает статистическую независимость: окна перекрываются, а полная история исходного обучения энкодера недоступна.</p>
<p>Все ответы по-прежнему <code>review_required=True</code>, <code>prediction=None</code>; смотрите <code>candidate</code> и top-3. Две новые val-страницы и четыре train-группы недостаточны для оценки обобщения. Уран, геометрические признаки и остальные 81 класс отдельно этим прогоном не подтверждены. Следующая полезная проверка — новые, ранее не рассматривавшиеся листы с разметкой специалиста.</p>''')
    parts.append(f'<p class="small">Checkpoint SHA256: <code>{lock["checkpoint_sha256"]}</code><br>Проверено runtime-случаев: {verification["runtime_cases_replayed"]}. Подробности: README.md, training/silty/, results/silty_comparison.json.</p>')
    parts.append('<h2>Все контрольные случаи</h2><div class="scroll"><table><tr><th>Область</th><th>Группа</th><th>Разметка</th><th>Прежний кандидат</th><th>После обучения</th><th>Верно</th></tr>')
    rows = []
    previous = {r['region']: r for r in models['previous']['records']}
    for row in models['trained']['records']:
        p = previous[row['region']]
        values = [row['region'], row['group'], row['target_name'], p['result']['candidate']['name'], row['result']['candidate']['name'], 'Да' if row['correct'] else 'Нет']
        rows.append(values)
        parts.append('<tr>' + ''.join(f'<td>{esc(v)}</td>' for v in values) + '</tr>')
    parts.append('</table></div></html>')
    (ROOT / 'silty_finetune_report.html').write_text(''.join(parts), encoding='utf-8')
    with (ROOT / 'results' / 'silty_comparison.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['region', 'group', 'target', 'previous_candidate', 'trained_candidate', 'correct'])
        writer.writerows(rows)
    print('Report and CSV ready.')

if __name__ == '__main__':
    main()
