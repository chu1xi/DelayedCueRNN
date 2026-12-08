"""Build the Chinese LaTeX report using local fonts and a XeTeX engine."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory


def main():
    report = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("tectonic", "xelatex"), default="tectonic")
    parser.add_argument("--regular", type=Path, help="Simplified Chinese regular font file")
    parser.add_argument("--bold", type=Path, help="Simplified Chinese bold font file")
    parser.add_argument("--output", type=Path, default=report / "main.pdf")
    parser.add_argument("--log", type=Path)
    parser.add_argument("--cached", action="store_true", help="Use Tectonic's local cache")
    parser.add_argument("--tex-search", type=Path, action="append", default=[])
    args = parser.parse_args()
    if shutil.which(args.engine) is None:
        parser.error(f"{args.engine} is missing from PATH")
    font_dir = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    regular = args.regular or font_dir / "msyh.ttc"
    bold = args.bold or font_dir / "msyhbd.ttc"
    if not regular.is_file() or not bold.is_file():
        parser.error("Provide local Simplified Chinese font files with --regular and --bold.")
    if args.engine != "tectonic" and (args.cached or args.tex_search):
        parser.error("--cached and --tex-search apply to Tectonic.")

    with TemporaryDirectory(prefix="delayedcue-tex-") as directory:
        build = Path(directory)
        for name in ("main.tex", "generated.tex", "timing-values.tex", "followup-values.tex",
                     "behavior-values.tex", "match-rt-values.tex", "direction-values.tex", "replication-values.tex",
                     "component-values.tex", "strategy-values.tex",
                     "references.bib", "course.bst"):
            shutil.copyfile(report / name, build / name)
        shutil.copytree(report / "figures", build / "figures")
        names = ("body-font" + regular.suffix.lower(), "bold-font" + bold.suffix.lower())
        for src, name in zip((regular, bold), names):
            shutil.copyfile(src, build / name)
        (build / "fontnames.tex").write_text(
            rf"\def\ChineseRegular{{{names[0]}}}" + "\n"
            + rf"\def\ChineseBold{{{names[1]}}}" + "\n", encoding="ascii"
        )
        env = os.environ.copy()
        if os.name == "nt" and "FONTCONFIG_FILE" not in env:
            fontconfig = build / "fonts.conf"
            fontconfig.write_text("<fontconfig></fontconfig>\n", encoding="ascii")
            env["FONTCONFIG_FILE"] = str(fontconfig)
        if args.engine == "tectonic":
            command = ["tectonic", "-X", "compile", "--keep-logs"]
            if args.cached:
                command.append("--only-cached")
            for path in args.tex_search:
                command.extend(("-Z", f"search-path={path.resolve()}"))
            command.append("main.tex")
            commands = [command]
        else:
            if not shutil.which("bibtex"):
                parser.error("BibTeX is missing from PATH")
            latex = ["xelatex", "-interaction=nonstopmode", "-halt-on-error",
                     "-no-shell-escape", "main.tex"]
            commands = [latex, ["bibtex", "main"], latex, latex]
        output = args.output.resolve()
        log = args.log.resolve() if args.log else None
        try:
            for command in commands:
                subprocess.run(command, cwd=build, env=env, check=True)
            shutil.copyfile(build / "main.pdf", output)
        finally:
            if log and (build / "main.log").exists():
                shutil.copyfile(build / "main.log", log)
    print(f"Compiled {output}")


if __name__ == "__main__":
    main()
