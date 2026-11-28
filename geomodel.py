"""Запуск построения, экспорта и 3D-просмотра."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import cadquery as cq
from OCP.IFSelect import IFSelect_RetDone

from models import MODELS, Part
from preview import write_preview


PROJECT = Path(__file__).resolve().parent


def export_model(name: str, parts: list[Part], directory: Path) -> None:
    step = str(directory / f'{name}.step')
    if len(parts) == 1:
        shape = parts[0].shape
        if shape.exportStep(step) != IFSelect_RetDone:
            raise OSError(f'Не удалось записать {name}.step.')
        if not shape.exportStl(str(directory / f'{name}.stl'), tolerance=0.05):
            raise OSError(f'Не удалось записать {name}.stl.')
        return

    assembly = cq.Assembly(name=name)
    for part in parts:
        rgb = [int(part.color[index:index + 2], 16) / 255 for index in (1, 3, 5)]
        assembly.add(part.shape, name=part.name, color=cq.Color(*rgb))
    assembly.export(step)


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='GeoModel AI — построение параметрических 3D-моделей.')
    commands = parser.add_subparsers(dest='model', required=True)

    demo = commands.add_parser('demo', help='Построить четыре модели с исходными размерами.')
    demo.add_argument('--output', type=Path, default=PROJECT / 'output' / 'demo', help='Папка результатов.')

    for name, model in MODELS.items():
        command = commands.add_parser(name, help=model.label, description=model.label)
        command.add_argument('--output', type=Path, default=PROJECT / 'output' / name, help='Папка результатов.')
        for key, parameter in model.parameters.items():
            command.add_argument(
                '--' + key.replace('_', '-'),
                type=type(parameter.default),
                default=parameter.default,
                help=f'{parameter.description} (исходное значение {parameter.default:g}).',
            )
    return parser


def main() -> None:
    parser = create_parser()
    options = vars(parser.parse_args())
    command = options.pop('model')
    output = options.pop('output').resolve()
    names = list(MODELS) if command == 'demo' else [command]
    try:
        models = {
            name: MODELS[name].build(**options)
            for name in names
        }
        output.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix='.geomodel-', dir=output) as temporary:
            staging = Path(temporary)
            for name, parts in models.items():
                export_model(name, parts, staging)
            write_preview(
                [(MODELS[name].label, parts) for name, parts in models.items()],
                staging / 'preview.html',
            )
            for path in sorted(staging.iterdir()):
                path.replace(output / path.name)
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f'Ошибка: {error}\n')

    print(f'Готово. Модели сохранены в {output}')
    print(f'3D-просмотр: {output / "preview.html"}')


if __name__ == '__main__':
    main()
