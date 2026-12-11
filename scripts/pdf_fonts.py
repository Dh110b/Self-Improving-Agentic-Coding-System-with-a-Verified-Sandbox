"""Print font name, size and position of text lines on a PDF page (used to match the approved sample's layout)."""
import sys

import pymupdf

doc = pymupdf.open(sys.argv[1])
page = doc[int(sys.argv[2]) if len(sys.argv) > 2 else 0]
limit = float(sys.argv[3]) if len(sys.argv) > 3 else 330.0  # only print text above this y (points)
print("page size:", page.rect.width, "x", page.rect.height)
for block in page.get_text("dict")["blocks"]:
    for line in block.get("lines", []):
        for span in line["spans"]:
            if span["bbox"][1] > limit or not span["text"].strip():
                continue
            x0, y0, x1, y1 = span["bbox"]
            print(f"y={y0:6.1f} x={x0:6.1f}-{x1:6.1f} size={span['size']:5.2f} font={span['font']:<22} | {span['text'][:55]}")
