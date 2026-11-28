"""Prepare external CAD examples and Russian GeoModel requests."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
from string import Formatter
from time import sleep
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from text_cad import CadProgram, build_response, canonical_program


DATASET = 'ricemonster/Text-to-CadQuery'
SOURCE_URL = f'https://huggingface.co/datasets/{DATASET}'
PAGES = {
    'train': [120, 11_040, 24_020, 38_520, 49_240, 65_800, 79_100, 95_310, 110_000, 126_500, 140_400, 152_240],
    'validation': [200, 3290, 6410],
    'test': [110, 3980, 7120],
}

TEMPLATES = {
    'flange': (
        'Построй фланец толщиной {thickness} мм.',
        'Сделай фланец на {bolt_count} крепёжных отверстий.',
        'Нужен фланец: внешний диаметр {outer_diameter} мм, толщина {thickness} мм.',
        'Смоделируй фланец. Сквозной проход диаметром {bore_diameter} мм, крепёжных отверстий {bolt_count}.',
        'У фланца толщина {thickness} мм, число отверстий {bolt_count}, наружный диаметр {outer_diameter} мм.',
        'Наружный диаметр фланца {outer_diameter} мм, диаметр центрального отверстия {bore_diameter} мм.',
    ),
    'pipe': (
        'Построй трубу длиной {length} мм.',
        'Сделай отрезок трубы со стенкой {wall} мм.',
        'Модель трубы: длина {length} мм, наружный диаметр {outer_diameter} мм.',
        'Дай полый трубный отрезок диаметром {outer_diameter} мм со стенкой {wall} мм.',
        'Труба со стенкой {wall} мм, наружным диаметром {outer_diameter} мм и длиной {length} мм.',
        'Нужна труба, длина {length} мм и толщина стенки {wall} мм.',
    ),
    'tank': (
        'Сделай открытый резервуар высотой {height} мм.',
        'Нужен цилиндрический бак с толщиной дна {bottom} мм.',
        'Резервуар: высота {height} мм, диаметр снаружи {outer_diameter} мм.',
        'Изобрази открытый бак с дном {bottom} мм и стенками {wall} мм.',
        'Высота резервуара {height} мм, толщина дна {bottom} мм, толщина стенки {wall} мм.',
        'Построй бак наружного диаметра {outer_diameter} мм со стенкой {wall} мм.',
    ),
    'geology': (
        'Построй геологический разрез с наклоном пластов {dip} градусов.',
        'Нужен блок пород, второй пласт толщиной {layer_2} мм.',
        'Геологический блок длиной {length} мм и шириной {width} мм.',
        'Задай толщины: алевролит {layer_1} мм, песчаник {layer_2} мм, глина {layer_3} мм.',
        'Собери три пласта с наклоном {dip} градусов. Толщина песчаника {layer_2} мм.',
        'Разрез трёх пластов шириной {width} мм, наклон {dip} градусов, верхняя глина {layer_3} мм.',
    ),
}

RANGES = {
    'flange': {
        'thickness': (6, 32), 'bolt_count': (3, 12), 'outer_diameter': (110, 180),
        'bore_diameter': (26, 68),
    },
    'pipe': {'length': (50, 250), 'wall': (2, 12), 'outer_diameter': (45, 110)},
    'tank': {'height': (65, 230), 'bottom': (3, 18), 'wall': (2, 10), 'outer_diameter': (64, 160)},
    'geology': {
        'dip': (-28, 28), 'layer_1': (7, 35), 'layer_2': (11, 44),
        'layer_3': (7, 33), 'length': (110, 250), 'width': (65, 150),
    },
}

HELD_OUT = {
    'flange': (
        ('Фланец нужен толщиной ровно 22 мм.', {'thickness': 22}),
        ('Сделай крепёжный фланец, в нём 7 отверстий под болты.', {'bolt_count': 7}),
        ('Хочу фланец 151 мм по наружному диаметру и 17 мм в толщину.',
         {'outer_diameter': 151, 'thickness': 17}),
        ('Для фланца задай диаметр прохода 46 мм и 9 отверстий под крепёж.',
         {'bore_diameter': 46, 'bolt_count': 9}),
    ),
    'pipe': (
        ('Сгенерируй модель трубы на 173 мм в длину.', {'length': 173}),
        ('Участок трубы должен иметь стенку толщиной 7 мм.', {'wall': 7}),
        ('У трубного сегмента внешние 82 мм в диаметре и 191 мм в длину.',
         {'outer_diameter': 82, 'length': 191}),
        ('Труба длиной 132 мм, стенку сделай 8 мм.', {'length': 132, 'wall': 8}),
    ),
    'tank': (
        ('Покажи открытый сверху бак высотой 147 мм.', {'height': 147}),
        ('Для модели бака заложи дно толщиной 11 мм.', {'bottom': 11}),
        ('Бак на 128 мм в диаметре снаружи, его высота 156 мм.',
         {'outer_diameter': 128, 'height': 156}),
        ('Сгенерируй резервуар, толщина его стенки 5 мм, дна 7 мм.', {'wall': 5, 'bottom': 7}),
    ),
    'geology': (
        ('Наклони слои в геологическом разрезе на 16 градусов.', {'dip': 16}),
        ('Сделай разрез пород и задай песчанику 29 мм вертикальной толщины.', {'layer_2': 29}),
        ('У геологического блока 211 мм в длину и 91 мм в ширину.',
         {'length': 211, 'width': 91}),
        ('Для геологии задай уклон минус: угол -14 градусов, глина толщиной 16 мм.',
         {'dip': -14, 'layer_3': 16}),
    ),
}


def fetch_page(split: str, offset: int) -> list[dict]:
    query = urlencode(dict(dataset=DATASET, config='default', split=split, offset=offset, length=100))
    request = Request(f'https://datasets-server.huggingface.co/rows?{query}', headers={'User-Agent': 'GeoModel-AI/1.0'})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=33) as response:
                return json.load(response)['rows']
        except (OSError, ValueError, KeyError):
            if attempt == 2:
                raise
            sleep(1 + attempt)
    raise AssertionError('unreachable')


def external_rows(split: str, limit: int, seen: set[str]) -> list[dict]:
    candidates = []
    with ThreadPoolExecutor(max_workers=5) as pool:
        pages = pool.map(lambda offset: fetch_page(split, offset), PAGES[split])
        for page in pages:
            candidates.extend(page)
    random.Random(1128).shuffle(candidates)
    rows = []
    for entry in candidates:
        sample = entry['row']
        prompt = sample['input'].strip()
        if not 15 < len(prompt) <= 1050:
            continue
        try:
            code = canonical_program(sample['output'])
            if len(code) > 850 or code in seen:
                continue
            CadProgram().build(code)
        except (SyntaxError, ValueError, TypeError, RuntimeError):
            continue
        seen.add(code)
        rows.append({
            'source': DATASET,
            'id': f"{split}:{entry['row_idx']}",
            'mode': 'cad',
            'input': prompt,
            'output': code,
        })
        if len(rows) == limit:
            return rows
    raise ValueError(f'Недостаточно проверенных записей {split}: {len(rows)} из {limit}.')


def preset_row(model: str, text: str, parameters: dict[str, int]) -> dict:
    answer = json.dumps({'model': model, 'parameters': parameters}, ensure_ascii=False, separators=(',', ':'))
    return {'source': 'GeoModel AI', 'mode': 'preset', 'input': text, 'output': answer}


def native_rows(count: int, rng: random.Random, seen: set[str]) -> list[dict]:
    rows = []
    for index in range(count):
        model = list(TEMPLATES)[index % len(TEMPLATES)]
        while True:
            template = rng.choice(TEMPLATES[model])
            keys = [key for _, key, _, _ in Formatter().parse(template) if key]
            parameters = {key: rng.randint(*RANGES[model][key]) for key in keys}
            text = template.format(**parameters)
            if text not in seen:
                break
        seen.add(text)
        rows.append(preset_row(model, text, parameters))
    return rows


def write_rows(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', encoding='utf-8') as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + '\n')
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description='Подготовить выборки для дообучения GeoModel AI.')
    parser.add_argument('--output', type=Path, default=Path('training/data'))
    parser.add_argument('--cad-train', type=int, default=256)
    parser.add_argument('--preset-train', type=int, default=384)
    args = parser.parse_args()
    if not 1 <= args.cad_train <= 480 or not 1 <= args.preset_train <= 640:
        parser.error('Выберите от 1 до 480 примеров CAD и от 1 до 640 запросов для пресетов.')
    args.output.mkdir(parents=True, exist_ok=True)
    rng = random.Random(1128)
    seen_code: set[str] = set()
    seen_text: set[str] = set()
    held_out = [
        preset_row(model, text, params)
        for model, samples in HELD_OUT.items()
        for text, params in samples
    ]
    for example in held_out:
        build_response('preset', example['output'])
    seen_text.update(example['input'] for example in held_out)

    # Reserve external test and validation geometry before selecting training examples.
    for split, limit, native in (
        ('test', 16, held_out),
        ('validation', 16, native_rows(16, rng, seen_text)),
        ('train', args.cad_train, native_rows(args.preset_train, rng, seen_text)),
    ):
        rows = external_rows(split, limit, seen_code) + native
        rng.shuffle(rows)
        write_rows(args.output / f'{split}.jsonl', rows)
        print(f'{split}: {limit} Text-to-CadQuery + {len(native)} GeoModel AI', flush=True)

    provenance = {
        'dataset': SOURCE_URL,
        'upstream': 'https://huggingface.co/datasets/SadilKhan/Text2CAD',
        'source_splits_preserved': True,
        'external_pages': PAGES,
        'seed': 1128,
        'study': 'Noncommercial GeoModel AI education experiment',
    }
    (args.output / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
