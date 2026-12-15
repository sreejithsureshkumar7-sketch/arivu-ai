"""Download REAL Tamil Wikipedia text and extract up to 1,000,000 real sentences.

Source: Wikimedia official dump (tawiki latest pages-articles), CC BY-SA.
This is real human-written data, unlike the synthetic template corpus.
Note: it is Tamil script; the current Arivu model is Tanglish (roman), so
training on this needs a new BPE tokenizer / model version.
"""
import bz2
import os
import re
import urllib.request
import xml.etree.ElementTree as ET

URL = "https://dumps.wikimedia.org/tawiki/latest/tawiki-latest-pages-articles.xml.bz2"
DUMP = "tawiki-latest-pages-articles.xml.bz2"
OUT = "corpus_real_tamil_1m.txt"
TARGET = 1_000_000

if not os.path.exists(DUMP):
    print("Downloading", URL, flush=True)
    urllib.request.urlretrieve(URL, DUMP)
print("Dump size MB:", round(os.path.getsize(DUMP) / 1e6, 1), flush=True)

NS = {"m": "http://www.mediawiki.org/xml/export-0.11/"}
sent_split = re.compile(r"(?<=[.!?।])\s+")
count = 0
seen = set()
with bz2.open(DUMP, "rb") as f, open(OUT, "w", encoding="utf-8") as out:
    context = ET.iterparse(f, events=("end",))
    for event, elem in context:
        if not elem.tag.endswith("}page"):
            continue
        ns_el = elem.find("m:ns", NS)
        text_el = elem.find(".//m:text", NS)
        if ns_el is not None and ns_el.text == "0" and text_el is not None and text_el.text:
            text = text_el.text
            # crude wiki markup cleanup
            text = re.sub(r"\{\{[^}]*\}\}", " ", text)
            text = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", text)
            text = re.sub(r"\[https?://\S+ ([^\]]*)\]", r"\1", text)
            text = re.sub(r"<[^>]+>", " ", text)
            text = re.sub(r"={2,}[^=]+={2,}", " ", text)
            text = re.sub(r"[*#;:|']+", " ", text)
            for sent in sent_split.split(text):
                sent = re.sub(r"\s+", " ", sent).strip()
                # keep real Tamil sentences of sane length
                if 20 <= len(sent) <= 300 and re.search(r"[\u0B80-\u0BFF]", sent):
                    if sent not in seen:
                        seen.add(sent)
                        out.write(sent + "\n")
                        count += 1
                        if count % 100_000 == 0:
                            print("sentences:", count, flush=True)
                        if count >= TARGET:
                            break
        elem.clear()
        if count >= TARGET:
            break

print("DONE real sentences:", count)
print("File:", OUT, round(os.path.getsize(OUT) / 1e6, 1), "MB")
