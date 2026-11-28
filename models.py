"""Параметры и построение твёрдых тел для GeoModel AI."""

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite, radians, sin, tan, pi

import cadquery as cq


@dataclass(frozen=True)
class Parameter:
    default: int | float
    description: str


@dataclass(frozen=True)
class Part:
    name: str
    label: str
    color: str
    shape: cq.Shape


@dataclass(frozen=True)
class Model:
    label: str
    parameters: dict[str, Parameter]
    builder: Callable[..., list[Part]]

    def build(self, **overrides: int | float) -> list[Part]:
        values = {name: parameter.default for name, parameter in self.parameters.items()}
        values.update(overrides)
        for name in self.parameters:
            value = values[name]
            if not isfinite(value):
                raise ValueError(f'Параметр {name} должен быть конечным числом.')
            if name != 'dip' and value <= 0:
                raise ValueError(f'Параметр {name} должен быть больше нуля.')

        parts = self.builder(**values)
        if any(not part.shape.isValid() or len(part.shape.Solids()) != 1 for part in parts):
            raise ValueError('Не удалось получить корректное твёрдое тело для каждой детали.')
        return parts


def flange(
    outer_diameter: float,
    bore_diameter: float,
    thickness: float,
    bolt_circle: float,
    bolt_diameter: float,
    bolt_count: int,
) -> list[Part]:
    outer_radius = outer_diameter / 2
    bore_radius = bore_diameter / 2
    bolt_radius = bolt_diameter / 2
    bolt_circle_radius = bolt_circle / 2

    if bore_radius >= outer_radius:
        raise ValueError('Диаметр прохода должен быть меньше наружного диаметра фланца.')
    if bolt_circle_radius - bolt_radius <= bore_radius or bolt_circle_radius + bolt_radius >= outer_radius:
        raise ValueError('Крепёжные отверстия должны целиком помещаться между проходом и краем фланца.')
    if bolt_count > 1 and bolt_diameter >= 2 * bolt_circle_radius * sin(pi / bolt_count):
        raise ValueError('Крепёжные отверстия пересекаются или касаются друг друга.')

    shape = (
        cq.Workplane('XY')
        .circle(outer_radius)
        .circle(bore_radius)
        .extrude(thickness)
        .faces('>Z')
        .workplane()
        .polarArray(bolt_circle_radius, 0, 360, bolt_count)
        .hole(bolt_diameter)
        .val()
    )
    return [Part('flange', 'Фланец', '#4281ae', shape)]


def pipe(outer_diameter: float, wall: float, length: float) -> list[Part]:
    radius = outer_diameter / 2
    if wall >= radius:
        raise ValueError('Стенка трубы должна быть тоньше её наружного радиуса.')

    shape = cq.Workplane('XY').circle(radius).circle(radius - wall).extrude(length).val()
    return [Part('pipe', 'Труба', '#258d90', shape)]


def tank(outer_diameter: float, height: float, wall: float, bottom: float) -> list[Part]:
    radius = outer_diameter / 2
    if wall >= radius:
        raise ValueError('Стенка резервуара должна быть тоньше его наружного радиуса.')
    if bottom >= height:
        raise ValueError('Дно резервуара должно быть тоньше его высоты.')

    shape = (
        cq.Workplane('XY')
        .circle(radius)
        .extrude(height)
        .faces('>Z')
        .workplane()
        .circle(radius - wall)
        .cutBlind(-(height - bottom))
        .val()
    )
    return [Part('tank', 'Резервуар', '#786fac', shape)]


def geology(
    length: float,
    width: float,
    layer_1: float,
    layer_2: float,
    layer_3: float,
    dip: float,
) -> list[Part]:
    if not -90 < dip < 90:
        raise ValueError('Угол наклона пластов должен быть между −90° и 90°.')

    half_length = length / 2
    rise = half_length * tan(radians(dip))
    base = 0.0
    parts = []
    layers = (
        ('siltstone', 'Алевролит', '#617d89', layer_1),
        ('sandstone', 'Песчаник', '#bd804e', layer_2),
        ('clay', 'Глина', '#d6aa6f', layer_3),
    )

    for name, label, color, thickness in layers:
        top = base + thickness
        profile = [
            (-half_length, base - rise),
            (half_length, base + rise),
            (half_length, top + rise),
            (-half_length, top - rise),
        ]
        shape = (
            cq.Workplane('XZ')
            .polyline(profile)
            .close()
            .extrude(width)
            .translate((0, width / 2, 0))
            .val()
        )
        parts.append(Part(name, label, color, shape))
        base = top
    return parts


MODELS = {
    'flange': Model(
        'Фланец',
        {
            'outer_diameter': Parameter(120.0, 'Наружный диаметр, мм'),
            'bore_diameter': Parameter(54.0, 'Диаметр прохода, мм'),
            'thickness': Parameter(14.0, 'Толщина фланца, мм'),
            'bolt_circle': Parameter(90.0, 'Диаметр окружности центров крепёжных отверстий, мм'),
            'bolt_diameter': Parameter(10.0, 'Диаметр крепёжного отверстия, мм'),
            'bolt_count': Parameter(8, 'Число крепёжных отверстий'),
        },
        flange,
    ),
    'pipe': Model(
        'Труба',
        {
            'outer_diameter': Parameter(60.0, 'Наружный диаметр, мм'),
            'wall': Parameter(5.0, 'Толщина стенки, мм'),
            'length': Parameter(140.0, 'Длина трубы, мм'),
        },
        pipe,
    ),
    'tank': Model(
        'Резервуар',
        {
            'outer_diameter': Parameter(96.0, 'Наружный диаметр, мм'),
            'height': Parameter(110.0, 'Высота резервуара, мм'),
            'wall': Parameter(4.0, 'Толщина стенки, мм'),
            'bottom': Parameter(6.0, 'Толщина дна, мм'),
        },
        tank,
    ),
    'geology': Model(
        'Геологический разрез',
        {
            'length': Parameter(160.0, 'Длина блока, мм'),
            'width': Parameter(100.0, 'Ширина блока, мм'),
            'layer_1': Parameter(18.0, 'Вертикальная толщина алевролита, мм'),
            'layer_2': Parameter(24.0, 'Вертикальная толщина песчаника, мм'),
            'layer_3': Parameter(14.0, 'Вертикальная толщина глины, мм'),
            'dip': Parameter(12.0, 'Наклон пластов вдоль X, градусы'),
        },
        geology,
    ),
}
