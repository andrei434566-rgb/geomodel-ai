"""Создание локального 3D-просмотра без подключения к сети."""

from pathlib import Path

import plotly.graph_objects as go

from models import Part


def mesh(part: Part, visible: bool, show_legend: bool) -> go.Mesh3d:
    vertices, triangles = part.shape.tessellate(0.1)
    x, y, z = zip(*(vertex.toTuple() for vertex in vertices))
    i, j, k = zip(*triangles)
    return go.Mesh3d(
        x=x, y=y, z=z,
        i=i, j=j, k=k,
        name=part.label,
        color=part.color,
        flatshading=True,
        lighting=dict(ambient=0.57, diffuse=0.81, roughness=0.74, specular=0.18),
        lightposition=dict(x=250, y=-500, z=450),
        hoverinfo='skip',
        showlegend=show_legend,
        visible=visible,
    )


def write_preview(
    models: list[tuple[str, list[Part]]], path: Path, *, embedded: bool = False,
) -> None:
    figure = go.Figure()
    groups = []
    for label, parts in models:
        start = len(figure.data)
        for part in parts:
            figure.add_trace(mesh(part, not groups, len(parts) > 1))
        groups.append((label, range(start, len(figure.data))))

    camera = dict(eye=dict(x=1.55, y=-1.65, z=1.25))
    aspect = dict(aspectmode='data')
    if embedded and len(models) == 1:
        boxes = [part.shape.BoundingBox() for part in models[0][1]]
        lengths = {
            axis_name: max(getattr(box, axis_name + 'max') for box in boxes)
            - min(getattr(box, axis_name + 'min') for box in boxes)
            for axis_name in 'xyz'
        }
        longest = max(lengths.values())
        aspect = dict(
            aspectmode='manual',
            aspectratio={axis_name: length / longest for axis_name, length in lengths.items()},
        )
        camera = dict(eye=dict(x=1.2, y=-1.28, z=1.0))
    axis = dict(backgroundcolor='#162532', gridcolor='#2b4051', zerolinecolor='#536878')
    margin = dict(l=12, r=12, t=18 if embedded else 55, b=12)
    figure.update_layout(
        paper_bgcolor='#101c28',
        font=dict(color='#d5e3ed', family='Segoe UI, sans-serif', size=13),
        margin=margin,
        scene=dict(
            **aspect,
            camera=camera,
            xaxis=dict(axis, title='X, мм'),
            yaxis=dict(axis, title='Y, мм'),
            zaxis=dict(axis, title='Z, мм'),
        ),
        legend=dict(x=0.99, y=0.98, xanchor='right', bgcolor='#101c28'),
    )
    if len(groups) == 1:
        if not embedded:
            figure.update_layout(title=dict(text=groups[0][0], x=0.025, font=dict(size=17)))
    else:
        reset_view = {
            'scene.camera': camera,
            'scene.xaxis.autorange': True,
            'scene.yaxis.autorange': True,
            'scene.zaxis.autorange': True,
        }
        buttons = [
            dict(
                label=label,
                method='update',
                args=[
                    {'visible': [index in indices for index in range(len(figure.data))]},
                    reset_view,
                ],
            )
            for label, indices in groups
        ]
        figure.update_layout(updatemenus=[dict(
            buttons=buttons,
            x=0.025, xanchor='left',
            y=1.015, yanchor='bottom',
            bgcolor='#e4eef5',
            bordercolor='#a6bbc8',
            font=dict(color='#142b3b'),
        )])

    graph = figure.to_html(
        full_html=False,
        include_plotlyjs=True,
        default_height='100%',
        config=dict(displaylogo=False, responsive=True, scrollZoom=True),
    )
    if embedded:
        path.write_text(f'''<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Трёхмерная модель</title>
  <style>html, body {{ height: 100%; margin: 0; background: #101c28; }} body > div {{ height: 100%; }}</style>
</head>
<body>{graph}</body>
</html>
''', encoding='utf-8')
        return

    document = f'''<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>GeoModel AI — 3D-просмотр</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; color: #e5eff6; background: #0a141e; font-family: "Segoe UI", sans-serif; }}
    main {{ min-height: 100vh; display: grid; grid-template-rows: auto 1fr; padding: 16px clamp(12px, 3vw, 44px) 24px; }}
    header {{ display: flex; align-items: baseline; gap: 4px 24px; flex-wrap: wrap; margin-bottom: 14px; }}
    h1 {{ margin: 0; font-size: 23px; font-weight: 650; }}
    p {{ margin: 0; color: #a8bdcc; font-size: 14px; }}
    section {{ min-width: 0; height: max(390px, calc(100vh - 92px)); background: #101c28; border: 1px solid #293c4c; border-radius: 10px; overflow: hidden; }}
    section > div {{ height: 100%; }}
    @media (max-width: 560px) {{ section {{ height: max(390px, calc(100vh - 126px)); }} }}
  </style>
</head>
<body>
  <main>
    <header>
      <h1>GeoModel AI</h1>
      <p>Перетащите модель для вращения. Используйте колесо мыши для приближения.</p>
    </header>
    <section aria-label="Трёхмерная модель">{graph}</section>
  </main>
</body>
</html>
'''
    path.write_text(document, encoding='utf-8')
