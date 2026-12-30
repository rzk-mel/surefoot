import sys, warnings
sys.path.insert(0, "tests")
from pathlib import Path
from test_drawings import docx, image, link, p, png, t
from surefoot import Agent
path = docx(Path("a.docx"), p(t("The tea is called Zephyr.")) + p(image("r1")), {"word/media/a.png": png()}, link("r1", "media/a.png"))
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    r = Agent("Answer in one short sentence.", model=sys.argv[1]).run("What is the tea called? And which color has the picture?", files=[path])
print("ANSWER", r.text); print("WARNED", [str(x.message) for x in w])
