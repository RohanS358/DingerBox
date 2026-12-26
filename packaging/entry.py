"""Start of the packaged program. It also stands in for Python when llama.cpp's converter has to run, because users of the package may not have Python."""
import multiprocessing, os, runpy, sys

if __name__ == "__main__":
    multiprocessing.freeze_support()
    if sys.argv[1:2] == ["--run-converter"]:
        sys.argv = sys.argv[2:]; sys.path.insert(0, os.path.dirname(sys.argv[0])); runpy.run_path(sys.argv[0], run_name="__main__"); sys.exit(0)
    from dingerbox.cli import main
    sys.exit(main())
