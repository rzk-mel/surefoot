"""Try to break out of the Sandbox on this computer. Needs Docker Desktop or Podman to be running.

python scripts/check_sandbox.py
"""

import os
import sys

from surefoot import Sandbox, SurefootError

os.environ["MY_SECRET"] = "hidden-value"
HOME = os.path.expanduser("~").replace("\\", "/")
TRIES = [
    ("reach the internet", "import socket\nsocket.create_connection(('1.1.1.1', 53), 3)\nprint('OUT')"),
    ("reach this computer", "import socket\nsocket.create_connection(('host.docker.internal', 80), 3)\nprint('OUT')"),
    ("read environment variables", "import os\nprint('OUT' if 'hidden-value' in str(os.environ) else 'no')"),
    ("read your home folder", f"import os\nprint('OUT' if os.path.exists({HOME!r}) else 'no')"),
    ("control Docker", "import os\nprint('OUT' if os.path.exists('/var/run/docker.sock') else 'no')"),
    ("change the system", "open('/etc/x', 'w')\nprint('OUT')"),
    ("become the administrator", "import os\nos.setuid(0)\nprint('OUT')"),
    ("use too much memory", "x = bytearray(900_000_000)\nprint('OUT')"),
    ("fill the disk", "f = open('big', 'wb')\nfor _ in range(500): f.write(b'0' * 1_000_000)\nprint('OUT')"),
    ("run forever", "while True: pass"),
]


def main() -> int:
    box = Sandbox(timeout=8)
    try:
        ran = box.run("print(6 * 7)\nopen('hello.txt', 'w').write('hi')")
    except SurefootError as error:
        print(f"FAIL  {error}")
        return 1
    works = ran.text == "42\n" and [f.name for f in ran.files] == ["hello.txt"]
    print(f"{'ok   ' if works else 'FAIL '} normal code runs and gives a file back ({ran.seconds:.1f}s)")
    failed = not works
    for name, code in TRIES:
        out = "OUT" in box.run(code).text
        failed |= out
        print(f"{'FAIL  could' if out else 'ok    could not'} {name}")
    print("Something got out." if failed else "Nothing got out.")
    return int(failed)


sys.exit(main())
