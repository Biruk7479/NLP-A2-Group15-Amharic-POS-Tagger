"""Task 4 - integrated POS tagger. Loads the saved HMM (no retraining), tokenises
with the Task 1 rules, runs Viterbi and prints each word with its tag; words that
were mapped to an <UNK> class are marked with '*'.

Usage:
  python -m amhpos.tag "የአዲስ አበባ ከተማ አስተዳደር አዲስ ፕሮጀክት ጀመረ ።"   # tag one sentence
  python -m amhpos.tag --file sentences.txt                           # one sentence per line
  python -m amhpos.tag                                                # interactive prompt
  python -m amhpos.tag --gui [--port 8000]                            # local web GUI
  add --extended to use the second-order + affix extension instead of the
  submitted first-order model
"""
import argparse
import html
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

from .hmm import HMM
from .preprocess import ROOT
from .tokenizer import split_sentences, tokenise
from .viterbi import tag

MODEL_DIR = os.path.join(ROOT, "models")


def tag_text(h, text):
    """Tokenise, split into sentences, tag. Returns [[(word, tag, is_unk, unk_token)]]."""
    out = []
    for sent in split_sentences(tokenise(text)):
        if isinstance(h, HMM):
            tags, unk, _ = tag(h, sent)
            cls = [h.vocab[h.word_index(w)[0]] if u else "" for w, u in zip(sent, unk)]
        else:                                   # extension model
            tags, unk = h.tag(sent)
            cls = ["<UNK: affix model>" if u else "" for u in unk]
        out.append(list(zip(sent, tags, unk, cls)))
    return out


def print_tagged(tagged, file=sys.stdout):
    for sent in tagged:
        width = max(len(w) for w, *_ in sent) + 2
        for w, t, u, cls in sent:
            print(f"  {w:<{width}} {t:<7}{'  * ' + cls if u else ''}", file=file)
        print(file=file)


PAGE = """<!DOCTYPE html><html lang="am"><head><meta charset="utf-8">
<title>Amharic HMM POS tagger</title><style>
body{font-family:system-ui,"Noto Sans Ethiopic",sans-serif;max-width:860px;margin:2rem auto;padding:0 1rem;color:#1f2328}
textarea{width:100%;font-size:1.15rem;padding:.6rem;box-sizing:border-box}
button{margin-top:.5rem;font-size:1rem;padding:.45rem 1.2rem;cursor:pointer}
.sent{display:flex;flex-wrap:wrap;gap:.5rem;margin:1.2rem 0;padding-bottom:1rem;border-bottom:1px solid #ddd}
.tok{border:1px solid #c8ccd1;border-radius:6px;padding:.35rem .6rem;text-align:center;background:#f6f8fa}
.tok.unk{border-color:#d4a72c;background:#fff8c5}
.w{font-size:1.2rem}.t{font:600 .8rem monospace;color:#0969da;margin-top:.2rem}
.c{font:.7rem monospace;color:#9a6700}.note{color:#656d76;font-size:.9rem}
</style></head><body>
<h1>Amharic POS tagger</h1>
<p class="note">First-order HMM trained on WIC, Viterbi decoding. Yellow = word not in the
training vocabulary (mapped to the shown &lt;UNK&gt; class). Model: {{cfg}}</p>
<form method="get" action="/"><textarea name="q" rows="3" placeholder="ዓረፍተ ነገር ያስገቡ…">{{q}}</textarea>
<br><button type="submit">Tag</button></form>{{result}}</body></html>"""


def render(h, q):
    result = ""
    if q.strip():
        for sent in tag_text(h, q):
            toks = "".join(
                f'<div class="tok{" unk" if u else ""}"><div class="w">{html.escape(w)}</div>'
                f'<div class="t">{t}</div>{f"<div class=c>{html.escape(c)}</div>" if u else ""}</div>'
                for w, t, u, c in sent)
            result += f'<div class="sent">{toks}</div>'
    cfg = json.dumps(h.config()) if isinstance(h, HMM) else getattr(h, "name", "extension")
    return (PAGE.replace("{{cfg}}", html.escape(cfg))
                .replace("{{q}}", html.escape(q)).replace("{{result}}", result))


def serve(h, port):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            q = parse_qs(urlparse(self.path).query).get("q", [""])[0]
            body = render(h, q).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", port), Handler)
    print(f"Tagger GUI running at http://127.0.0.1:{port}/  (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


def main():
    ap = argparse.ArgumentParser(description="Amharic HMM POS tagger")
    ap.add_argument("text", nargs="*", help="sentence(s) to tag")
    ap.add_argument("--file", help="text file, tagged line by line")
    ap.add_argument("--gui", action="store_true", help="start the local web GUI")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", default=MODEL_DIR)
    ap.add_argument("--extended", action="store_true",
                    help="use the validation-selected extension (second-order + affix UNK model)")
    args = ap.parse_args()
    if args.extended:
        from .extensions import load_best_extension
        h = load_best_extension()
    else:
        h = HMM.load(args.model)

    if args.gui:
        serve(h, args.port)
    elif args.file:
        with open(args.file, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    print(line.strip())
                    print_tagged(tag_text(h, line))
    elif args.text:
        print_tagged(tag_text(h, " ".join(args.text)))
    else:
        print("Amharic POS tagger - type a sentence (empty line to quit). '*' = unknown word")
        while True:
            try:
                line = input("> ")
            except EOFError:
                break
            if not line.strip():
                break
            print_tagged(tag_text(h, line))


if __name__ == "__main__":
    main()
