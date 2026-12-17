import argparse
import os
import sys

def main():
    parser = argparse.ArgumentParser(
        prog='NLP-Project',
        description='This program scrapes twitter for tweets about NFL teams and then builds Word Vectors such that'
                    'We can perform vector math to esitmate teams on field performance',
        epilog='Text at the bottom of help, yuh',
        exit_on_error=True)

    parser.add_argument('')

if __name__ == '__main__':
    sys.exit(main())