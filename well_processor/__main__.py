import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Вырезка целых геологических разрезов с чертежа")
    commands = parser.add_subparsers(dest="command", required=True)
    upload = commands.add_parser("serve", help="Запустить форму загрузки и HTTP API")
    upload.add_argument("--host", default="127.0.0.1")
    upload.add_argument("--port", type=int, default=8765)
    upload.add_argument("--example", type=Path, help="Каталог обработанного листа для кнопки «Открыть пример»")
    upload.add_argument("--env-file", type=Path, help="Настройки серверной VLM для выдачи Excel")
    upload.add_argument("--workflow-config", type=Path, help="JSON с путями весов, легендой и настройками VLM")
    upload.add_argument("--legacy", action="store_true", help="Только прежний просмотр нарезки")
    extract = commands.add_parser("extract", help="Обработать лист из командной строки")
    extract.add_argument("input", type=Path)
    extract.add_argument("output", type=Path, help="Новый каталог для результата")
    extract.add_argument("--page", type=int, default=1)
    extract.add_argument("--no-wells", action="store_true", help="Сохранить только полные разрезы")
    contacts = commands.add_parser("contacts", help="Найти кандидаты границ по разрезам из готового manifest.json")
    contacts.add_argument("input", type=Path, help="Каталог результата extract")
    contacts.add_argument("output", type=Path, help="Новый каталог для трасс и точек")
    contacts.add_argument("--checkpoint", type=Path, required=True, help="Веса модели пересечений из well_contacts")
    contacts.add_argument("--threshold", type=float, help="Порог опоры на границу (по умолчанию из весов)")
    contacts.add_argument("--threads", type=int, default=4)
    from .develop import register_parser, workbook_args
    workbook_args(commands.add_parser("workbook", help="Чертёж → скважины, породы и отметки в XLSX"))
    register_parser(commands.add_parser("develop", help="От чертежа к Excel и 3D"))
    args = parser.parse_args()
    if args.command in ("develop", "workbook"):
        try:
            args.action(args)
        except (ValueError, OSError) as error:
            parser.error(str(error))
    elif args.command == "serve":
        from .web import serve
        serve(args.host, args.port, args.example, env_file=args.env_file, workflow_config=args.workflow_config, legacy=args.legacy)
    elif args.command == "contacts":
        from .contacts import trace_extraction
        trace_extraction(args.input, args.output, args.checkpoint, threshold=args.threshold, threads=args.threads)
        print(f"Координаты пересечений: {args.output / 'contacts.json'}")
    else:
        from .pipeline import process_upload
        result = process_upload(args.input, args.output, page=args.page, include_wells=not args.no_wells)
        print(f"Полных разрезов {len(result['sections'])}. Вырезок скважин {len(result['wells'])}. Каталог {args.output}")
        if result["warnings"]:
            print("Статус проверки", ", ".join(result["warnings"]))


if __name__ == "__main__":
    main()
