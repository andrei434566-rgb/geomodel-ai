"""Parse model output and build geometry from a limited set of operations."""

import ast
import json
from math import isfinite
import re

import cadquery as cq

from models import MODELS, Part


PROMPTS = {
    'cad': (
        'Write only a Python CadQuery program for the described 3D solid. '
        'Use import cadquery as cq, Workplane geometry, and assign the final solid to result.'
    ),
    'preset': (
        'Преобразуй запрос в JSON с ключами model и parameters. '
        'Допустимые модели и поля: flange (outer_diameter, bore_diameter, thickness, bolt_circle, '
        'bolt_diameter, bolt_count), pipe (outer_diameter, wall, length), '
        'tank (outer_diameter, height, wall, bottom), geology (length, width, layer_1, layer_2, layer_3, dip). '
        'Копируй заданные размеры в миллиметрах, наклон в градусах. '
        'Включай только размеры из запроса. Выведи только JSON.'
    ),
}

WORKPLANE_METHODS = {
    'center', 'moveTo', 'lineTo', 'hLine', 'vLine', 'threePointArc', 'radiusArc',
    'rect', 'circle', 'polyline', 'close', 'box', 'cylinder', 'extrude',
    'rotate', 'translate', 'union', 'cut', 'intersect', 'faces', 'workplane',
    'hole', 'cutThruAll', 'cutBlind', 'pushPoints',
}
CODE_LIMIT = 12_000


def messages(mode: str, description: str) -> list[dict[str, str]]:
    return [
        {'role': 'system', 'content': PROMPTS[mode]},
        {'role': 'user', 'content': description},
    ]


def strip_fence(text: str) -> str:
    text = text.strip()
    fenced = re.fullmatch(r'\x60{3}(?:python|json)?\s*\n(.*?)\n\x60{3}', text, re.DOTALL)
    return fenced[1].strip() if fenced else text


def read_preset(text: str) -> tuple[str, dict[str, int | float]]:
    spec = json.loads(strip_fence(text))
    if not isinstance(spec, dict) or set(spec) != {'model', 'parameters'}:
        raise ValueError('Ожидаются поля model и parameters.')
    name, parameters = spec['model'], spec['parameters']
    if not isinstance(name, str) or name not in MODELS or not isinstance(parameters, dict):
        raise ValueError('Неизвестная модель или неверный формат параметров.')
    for key, value in parameters.items():
        if key not in MODELS[name].parameters or type(value) not in (int, float):
            raise ValueError(f'Некорректный параметр {key}.')
        if not -10_000 <= value <= 10_000 or not isfinite(value):
            raise ValueError(f'Параметр {key} вне диапазона прототипа.')
        if type(MODELS[name].parameters[key].default) is int and type(value) is not int:
            raise ValueError(f'Параметр {key} должен быть целым числом.')
        if key == 'bolt_count' and value > 120:
            raise ValueError('Прототип поддерживает до 120 отверстий.')
    return name, parameters


def canonical_program(source: str) -> str:
    """Drop the reference dataset's file-writing footer."""
    tree = ast.parse(source)
    tree.body = [
        statement for statement in tree.body
        if not (
            isinstance(statement, ast.Expr)
            and isinstance(statement.value, ast.Call)
            and ast.unparse(statement.value.func) == 'cq.exporters.export'
        )
    ]
    return ast.unparse(tree)


class CadProgram:
    """Interpret geometric expressions while keeping all file I/O in GeoModel."""

    def __init__(self) -> None:
        self.objects: dict[str, cq.Workplane] = {}

    def expression(self, node: ast.expr):
        if isinstance(node, ast.Name) and node.id in self.objects:
            return self.objects[node.id]
        if isinstance(node, ast.Constant):
            value = node.value
            if type(value) in (int, float) and -10_000 <= value <= 10_000:
                return value
            if isinstance(value, str) and len(value) <= 40:
                return value
            if type(value) is bool:
                return value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            value = self.expression(node.operand)
            if type(value) in (int, float):
                return -value
        if isinstance(node, (ast.Tuple, ast.List)) and len(node.elts) <= 120:
            items = (self.expression(value) for value in node.elts)
            return tuple(items) if isinstance(node, ast.Tuple) else list(items)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            return self.call(node)
        raise ValueError(f'Операция {type(node).__name__} не поддерживается.')

    def call(self, node: ast.Call) -> cq.Workplane:
        function = node.func
        args = [self.expression(value) for value in node.args]
        if isinstance(function.value, ast.Name) and function.value.id == 'cq':
            if function.attr == 'Workplane' and not node.keywords and (
                not args or (len(args) == 1 and args[0] in ('XY', 'XZ', 'YZ', 'YX', 'ZX', 'ZY'))
            ):
                return cq.Workplane(*args)
            raise ValueError(f'Конструктор cq.{function.attr} не поддерживается.')

        if function.attr not in WORKPLANE_METHODS:
            raise ValueError(f'Операция {function.attr} не поддерживается.')
        plane = self.expression(function.value)
        if not isinstance(plane, cq.Workplane):
            raise ValueError('Операция требует объект CadQuery Workplane.')
        options = {}
        for option in node.keywords:
            if option.arg is None:
                raise ValueError('Распаковка аргументов не поддерживается.')
            options[option.arg] = self.expression(option.value)
        return getattr(plane, function.attr)(*args, **options)

    def build(self, code: str) -> list[Part]:
        source = strip_fence(code)
        if len(source) > CODE_LIMIT:
            raise ValueError('CAD-программа превышает допустимую длину.')
        tree = ast.parse(source)
        if sum(1 for _ in ast.walk(tree)) > 1800:
            raise ValueError('CAD-программа слишком сложна для прототипа.')
        for statement in tree.body:
            if isinstance(statement, ast.Import) and [
                (item.name, item.asname) for item in statement.names
            ] == [('cadquery', 'cq')]:
                continue
            if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
                raise ValueError('Допустимы только присваивания CAD-объектов и импорт CadQuery.')
            target = statement.targets[0]
            if not isinstance(target, ast.Name) or target.id == 'cq':
                raise ValueError('Некорректное имя CAD-объекта.')
            value = self.expression(statement.value)
            if not isinstance(value, cq.Workplane):
                raise ValueError('Ожидается объект CadQuery Workplane.')
            self.objects[target.id] = value

        if 'result' not in self.objects:
            raise ValueError('Программа должна присвоить итоговое тело переменной result.')
        solids = self.objects['result'].solids().vals()
        if not solids or len(solids) > 50 or any(not solid.isValid() for solid in solids):
            raise ValueError('Программа не построила корректное твёрдое тело.')
        return [
            Part(f'solid_{index}', f'Тело {index}', '#4281ae', solid)
            for index, solid in enumerate(solids, 1)
        ]


def build_response(mode: str, response: str) -> tuple[str, list[Part]]:
    try:
        if mode == 'preset':
            name, parameters = read_preset(response)
            return name, MODELS[name].build(**parameters)
        if mode == 'cad':
            return 'cad', CadProgram().build(response)
    except Exception as error:
        if type(error).__module__.startswith('OCP.'):
            raise ValueError(f'CadQuery отклонил операцию построения: {error}') from error
        raise
    raise ValueError(f'Неизвестный режим {mode}.')
