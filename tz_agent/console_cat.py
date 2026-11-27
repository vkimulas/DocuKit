"""DocuKit console look: purple ASCII cats while the document is being checked.

Purely cosmetic. It draws only in an interactive terminal (stderr is a TTY) and never in pipes, logs or tests.
DOCUKIT_NO_ANIM=1 turns it off; NO_COLOR=1 keeps the cats but without colours.
"""
import os
import sys
import threading
import time

CATS = r"""
                      /^--^\     /^--^\     /^--^\
                      \____/     \____/     \____/
                     /      \   /      \   /      \
                    |        | |        | |        |
                     \__  __/   \__  __/   \__  __/
|^|^|^|^|^|^|^|^|^|^|^|^\ \^|^|^|^/ /^|^|^|^|^\ \^|^|^|^|^|^|^|^|^|^|^|^|
| | | | | | | | | | | | |\ \| | |/ /| | | | | | \ \ | | | | | | | | | | |
########################/ /######\ \###########/ /#######################
| | | | | | | | | | | | \/| | | | \/| | | | | |\/ | | | | | | | | | | | |
|_|_|_|_|_|_|_|_|_|_|_|_|_|_|_|_|_|_|_|_|_|_|_|_|_|_|_|_|_|_|_|_|_|_|_|_|"""

# Palette of the logo: lavender face, logo purple, deep purple, cream sparkle.
LAVENDER, PURPLE, DEEP, CREAM, WHITE = (205, 185, 255), (155, 124, 244), (106, 69, 217), (253, 254, 210), (255, 255, 255)
FRAMES = ['(=^.^=)  ', '(=^.^=)~ ', '(=^.^=)~~', '(=-.-=)~ ', '(=^.^=)  ', '(=^o^=)  ']
DOTS = ['   ', '.  ', '.. ', '...']


def enabled(stream=None):
    stream = stream or sys.stderr
    return os.getenv('DOCUKIT_NO_ANIM', '0') != '1' and hasattr(stream, 'isatty') and stream.isatty()


def paint(text, fg=None, bg=None, bold=False):
    """24-bit ANSI colour (Windows 10+ terminals, macOS, Linux); plain text with NO_COLOR."""
    if os.getenv('NO_COLOR'):
        return text
    codes = (['1'] if bold else []) + ([f'38;2;{fg[0]};{fg[1]};{fg[2]}'] if fg else []) + \
            ([f'48;2;{bg[0]};{bg[1]};{bg[2]}'] if bg else [])
    return f"\033[{';'.join(codes)}m{text}\033[0m" if codes else text


def banner():
    lines = CATS.split('\n')[1:]
    out = []
    for n, line in enumerate(lines):
        if n < 5:      # the cats
            out.append(paint(line, LAVENDER, bold=True))
        elif '#' in line:
            out.append(paint(line, DEEP))
        else:          # the fence
            out.append(paint(line, PURPLE))
    title = paint('  DocuKit 0.15  ', WHITE, DEEP, bold=True) + paint('  * ', CREAM) + paint('проверка требований', LAVENDER)
    return '\n' + '\n'.join(out) + '\n\n ' + title + '\n'


class LoadingCat:
    """Context manager: the banner, then an animated purple line on stderr while the block runs."""

    def __init__(self, text='проверяю документ', stream=None):
        self.text, self.stream = text, stream or sys.stderr
        self.on = enabled(self.stream)
        self._stop = threading.Event()
        self._thread = None
        self.started = time.monotonic()

    def _write(self, s):
        try:
            self.stream.write(s)
            self.stream.flush()
        except (OSError, ValueError, UnicodeError):
            self.on = False

    def _clock(self):
        m, s = divmod(int(time.monotonic() - self.started), 60)
        return f'{m:02d}:{s:02d}'

    def _run(self):
        n = 0
        while not self._stop.wait(0.3):
            self._write('\r ' + paint(FRAMES[n % len(FRAMES)], LAVENDER, bold=True) + ' ' +
                        paint(self.text + DOTS[n % len(DOTS)], PURPLE) + '  ' + paint(self._clock(), CREAM) + ' ')
            n += 1

    def __enter__(self):
        if self.on:
            if os.name == 'nt':
                os.system('')          # switches the Windows console into ANSI mode (colours, \r)
            self._write(banner() + '\n')
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.on and self._thread:
            self._stop.set()
            self._thread.join(timeout=1)
            if exc_type is None:
                line = paint('(=^.^=)', LAVENDER, bold=True) + '  ' + paint('готово за ' + self._clock(), CREAM)
            else:
                line = paint('(=;.;=)', LAVENDER, bold=True) + '  ' + paint('остановлено за ' + self._clock(), PURPLE)
            self._write('\r ' + line + ' ' * 30 + '\n')
        return False


def tint(text, kind='info', stream=None):
    """Colour a final CLI message (only for an interactive terminal): info — lavender, warn — cream, error — soft red."""
    stream = stream or sys.stdout
    if not enabled(stream):
        return text
    if os.name == 'nt':
        os.system('')
    colour = {'info': LAVENDER, 'warn': CREAM, 'error': (255, 146, 148)}[kind]
    return paint(text, colour, bold=kind == 'info')
