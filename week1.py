"""兼容原有的第一周演示命令。"""
import sys
from a1.cli import main

if __name__ == "__main__":
    main(["week1", *sys.argv[1:]])
