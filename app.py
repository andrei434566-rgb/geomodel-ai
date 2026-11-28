"""Локальный интерфейс для построения моделей GeoModel AI по описанию."""

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import Lock, Timer
import traceback
from uuid import uuid4
import webbrowser

from models import MODELS
from preview import write_preview
from text_cad import read_preset


ROOT = Path(__file__).resolve().parent
PAGE = ROOT / 'interface.html'
OUTPUT = ROOT / 'output' / 'ui'
MAX_DESCRIPTION = 1400
ARTIFACT = re.compile(r'/model/([0-9a-f]{32})/(preview\.html|[a-z_]+\.(?:step|stl))')


class Inference:
    def __init__(self) -> None:
        from training.model import MODEL, RUN, PeftModel, load_model, make_files, predictions

        adapter = RUN / 'adapter'
        if not (MODEL / 'model.safetensors').is_file() or not (adapter / 'adapter_model.safetensors').is_file():
            raise ValueError('В папке training отсутствуют веса модели или обученный адаптер.')

        base, self.tokenizer, self.device, _ = load_model(MODEL)
        self.model = PeftModel.from_pretrained(base, adapter).eval()
        self.predict = predictions
        self.export = make_files

    def generate(self, description: str, directory: Path) -> dict:
        answer, = self.predict(self.model, self.tokenizer, self.device, 'preset', [description])
        name, parameters = read_preset(answer)
        model = MODELS[name]
        parts = model.build(**parameters)
        self.export(name, parts, directory, embedded=True)

        prefix = f'/model/{directory.name}'
        files = {
            extension.upper(): f'{prefix}/{name}.{extension}'
            for extension in ('step', 'stl')
            if (directory / f'{name}.{extension}').is_file()
        }
        return {
            'label': model.label,
            'parameters': [
                {'label': field.description, 'value': parameters[key]}
                for key, field in model.parameters.items()
                if key in parameters
            ],
            'preview': f'{prefix}/preview.html',
            'files': files,
        }


class InterfaceServer(ThreadingHTTPServer):
    def __init__(self, port: int) -> None:
        super().__init__(('127.0.0.1', port), InterfaceHandler)
        self.inference: Inference | None = None
        self.generation = Lock()
        self.example = OUTPUT / 'example.html'
        OUTPUT.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix='.example-', dir=OUTPUT) as temp:
            example = Path(temp) / 'example.html'
            model = MODELS['geology']
            write_preview([(model.label, model.build())], example, embedded=True)
            example.replace(self.example)


class InterfaceHandler(BaseHTTPRequestHandler):
    server: InterfaceServer

    def reply(self, status: HTTPStatus, body: bytes, content_type: str, filename: str | None = None) -> None:
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Cache-Control', 'no-store')
        if filename:
            self.send_header('Content-Disposition', f'attachment; filename="{filename}"')
        try:
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def send_json(self, status: HTTPStatus, body: dict) -> None:
        self.reply(status, json.dumps(body, ensure_ascii=False).encode('utf-8'), 'application/json; charset=utf-8')

    def local_request(self) -> bool:
        address = f'127.0.0.1:{self.server.server_port}'
        origin = self.headers.get('Origin')
        if self.headers.get('Host') == address and origin in (None, f'http://{address}'):
            return True
        self.send_json(HTTPStatus.FORBIDDEN, {'error': 'Откройте локальный адрес GeoModel AI.'})
        return False

    def do_GET(self) -> None:
        if not self.local_request():
            return
        html = 'text/html; charset=utf-8'
        if self.path == '/':
            self.reply(HTTPStatus.OK, PAGE.read_bytes(), html)
            return
        if self.path == '/example':
            self.reply(HTTPStatus.OK, self.server.example.read_bytes(), html)
            return
        match = ARTIFACT.fullmatch(self.path)
        if match:
            identifier, filename = match.groups()
            file = OUTPUT / identifier / filename
            if file.is_file():
                is_preview = file.suffix == '.html'
                self.reply(
                    HTTPStatus.OK, file.read_bytes(), html if is_preview else 'application/octet-stream',
                    filename=None if is_preview else filename,
                )
                return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        if not self.local_request():
            return
        if self.path != '/generate':
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if self.headers.get_content_type() != 'application/json' or not 0 < length <= 16_384:
                raise ValueError
            payload = json.loads(self.rfile.read(length))
            description = payload.get('description') if isinstance(payload, dict) else None
            if not isinstance(description, str) or not 1 <= len(description.strip()) <= MAX_DESCRIPTION:
                raise ValueError
        except (ValueError, UnicodeError):
            self.send_json(HTTPStatus.BAD_REQUEST, {'error': 'Введите описание модели длиной до 1400 символов.'})
            return

        if not self.server.generation.acquire(blocking=False):
            self.send_json(HTTPStatus.CONFLICT, {'error': 'Идёт построение другого запроса. Дождитесь результата.'})
            return
        try:
            if self.server.inference is None:
                self.server.inference = Inference()
            result = self.server.inference.generate(description.strip(), OUTPUT / uuid4().hex)
        except (ValueError, SyntaxError, TypeError, RuntimeError) as error:
            message = str(error)
            if isinstance(error, json.JSONDecodeError):
                message = 'ИИ не распознал параметры. Укажите тип модели и нужные размеры.'
            self.send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {'error': message})
        except Exception:
            traceback.print_exc()
            self.send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {'error': 'Возникла ошибка при построении модели.'})
        else:
            self.send_json(HTTPStatus.OK, result)
        finally:
            self.server.generation.release()


def main() -> None:
    parser = argparse.ArgumentParser(description='Локальный интерфейс GeoModel AI')
    parser.add_argument('--no-browser', action='store_true', help='Запустить без открытия браузера.')
    parser.add_argument('--port', type=int, default=0, help='Порт локального сервера.')
    args = parser.parse_args()

    with InterfaceServer(args.port) as server:
        url = f'http://127.0.0.1:{server.server_port}/'
        print(f'GeoModel AI — {url}', flush=True)
        if not args.no_browser:
            opener = Timer(0.2, webbrowser.open, args=(url,))
            opener.daemon = True
            opener.start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
