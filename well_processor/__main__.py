import argparse
from pathlib import Path

from .pipeline import process_upload


def main():
    parser = argparse.ArgumentParser(description="Вырезка целых геологических разрезов с чертежа")
    commands = parser.add_subparsers(dest="command", required=True)
    upload = commands.add_parser("serve", help="Запустить форму загрузки и HTTP API")
    upload.add_argument("--host", default="127.0.0.1")
    upload.add_argument("--port", type=int, default=8765)
    upload.add_argument("--example", type=Path, help="Каталог обработанного листа для кнопки «Открыть пример»")
    extract = commands.add_parser("extract", help="Обработать лист из командной строки")
    extract.add_argument("input", type=Path)
    extract.add_argument("output", type=Path, help="Новый каталог для результата")
    extract.add_argument("--page", type=int, default=1)
    extract.add_argument("--no-wells", action="store_true", help="Сохранить только полные разрезы")
    args = parser.parse_args()
    if args.command == "serve":
        from .web import serve
        serve(args.host, args.port, args.example)
    else:
        result = process_upload(args.input, args.output, page=args.page, include_wells=not args.no_wells)
        print(f"Полных разрезов {len(result['sections'])}. Вырезок скважин {len(result['wells'])}. Каталог {args.output}")
        if result["warnings"]:
            print("Статус проверки", ", ".join(result["warnings"]))


if __name__ == "__main__":
    main()
