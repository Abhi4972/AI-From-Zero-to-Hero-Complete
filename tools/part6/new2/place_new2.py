"""place_new2.py: move the seven lessons built in temporary phase 34 (from aifs/new2/*.md) into their phases.

Run once, after `AIFS_UPD_SRC=/home/claude/aifs/new2 python3 build_p6.py 34`, with index.html still showing the old
numbers. It renames ids, fixes breadcrumbs and chips, inserts the lessons in data/course.json, removes phase 34,
renumbers the phases it touched, writes the step-through diagrams and adds the interview questions.
Then run, in the site: tools/renumber.py, this script with --chips, tools/diagrams.py, tools/build.py.
"""
import html, json, os, re, sys
import markdown
sys.path.insert(0, os.path.dirname(__file__))
from extras import QA, DIAGRAMS

SITE = "/home/claude/ai-from-zero-to-hero"
P = lambda *a: os.path.join(SITE, *a)
# temp id -> (new id, source stem, chapter, insert after (None = first lesson))
MOVES = {
    "a3401": ("a0222", "01-explaining-predictions", "ph-02", "a0218"),
    "a3402": ("a0223", "02-recsys-cf", "ph-02", "a0222"),
    "a3403": ("a0224", "03-recsys-two-tower", "ph-02", "a0223"),
    "a3404": ("a0314", "04-gnn", "ph-03", "l2407"),
    "a3405": ("a0913", "05-classical-search", "ph-09", None),
    "a3406": ("a1523", "06-interpretability-hands-on", "ph-15", "l1112"),
    "a3407": ("a1730", "07-gpu-kernels", "ph-17", "a1707"),
}
QLABEL = {"tests": "Checks", "code": "Code", "explain": "Explain the mechanism", "debug": "Debug a failure",
          "defend": "Defend a design", "tradeoff": "Weigh a trade-off", "estimate": "Estimate it"}


def qa_html(lid, items):
    out = ['<h2>Interview questions</h2>',
           '<p class="qa-tools"><button type="button" class="qa-all" aria-pressed="false">Open all answers</button>'
           '<span class="qa-hint">Try answering out loud first, then open one answer at a time.</span></p>',
           '<p>Questions of the kind AI engineering interviews ask about this topic. Answer out loud first, then open the worked answer.</p>']
    for k, (kind, level, minutes, q, a) in enumerate(items, 1):
        body = markdown.markdown(a, extensions=["fenced_code", "tables", "sane_lists"])
        out.append(f'<details class="qa" id="{lid}-qa{k}"><summary><span class="qa-lvl qa-{kind}">{QLABEL[kind]}</span>'
                   f'<span class="qa-q">{html.escape(q)}</span></summary><div class="qa-a"><p><em>Level {level} of 4 · about '
                   f'{minutes} minutes to answer well.</em></p>\n{body}</div></details>')
    return "\n".join(out)


def main():
    course = json.load(open(P("data", "course.json"), encoding="utf-8"))
    chap = {ch["id"]: ch for p in course for ch in p["chapters"]}
    temp = {l["id"]: l for l in chap["ph-34"]["lessons"]}
    for p in course:
        p["chapters"] = [ch for ch in p["chapters"] if ch["id"] != "ph-34"]
    course = [p for p in course if p["chapters"]]
    for old, (new, stem, cid, after) in MOVES.items():
        ch = chap[cid]
        crumb = re.search(r'<a href="#' + cid + r'">Phase [^<]*</a>', open(P("lessons", ch["lessons"][0]["id"] + ".html"), encoding="utf-8").read()).group(0)
        s = open(P("lessons", old + ".html"), encoding="utf-8").read()
        s = s.replace(old, new).replace('<a href="#ph-34">Phase 34 · Updates</a>', crumb)
        s = s.replace('<a href="#a0223">Lesson  · a0223</a>', '<a href="#a0223">Lesson 2.0 · Recommender Systems I: Collaborative Filtering, Item-to-Item Similarity and Matrix Factorization from Scratch</a>')
        s = s.replace('<a href="#a0718">Lesson  · a0718</a>', '<a href="#a0712">Lesson 7.18 · Inference Optimization with KV Cache and FlashAttention</a>')
        # interview questions at the end of the lesson body
        end = s.rindex("</div><footer")
        s = s[:end] + "\n" + qa_html(new, QA[stem]) + s[end:]
        open(P("lessons", new + ".html"), "w", encoding="utf-8").write(s); os.remove(P("lessons", old + ".html"))
        entry = dict(temp[old], id=new)
        L = ch["lessons"]
        k = 0 if after is None else next(n for n, l in enumerate(L) if l["id"] == after) + 1
        L.insert(k, entry)
        # step-through diagrams
        mmd = "\n\n".join(f"%% after: {h}\n{src}" for h, src in DIAGRAMS[stem])
        open(P("data", "diagrams", new + ".mmd"), "w", encoding="utf-8").write(mmd + "\n")
    for cid in {m[2] for m in MOVES.values()}:
        ch = chap[cid]; n = 0
        for l in ch["lessons"]:
            if re.fullmatch(r"\d+\.\d+", str(l.get("num", ""))):
                n += 1; l["num"] = f"{ch['code']}.{n}"
    json.dump(course, open(P("data", "course.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print({m[0]: [l["num"] for l in chap[m[2]]["lessons"] if l["id"] == m[0]][0] for m in MOVES.values()})


def chips():
    """renumber.py also rewrites the new lessons' own chips from old numbers; set them from course.json."""
    course = json.load(open(P("data", "course.json"), encoding="utf-8"))
    num = {l["id"]: l.get("num") for p in course for ch in p["chapters"] for l in ch["lessons"]}
    for new, *_ in MOVES.values():
        f = P("lessons", new + ".html"); s = open(f, encoding="utf-8").read()
        s = re.sub(r'chip-num">Lesson [\d.]+<', f'chip-num">Lesson {num[new]}<', s, count=1)
        open(f, "w", encoding="utf-8").write(s)
    # link texts that name a new lesson: "Lesson X.Y · Title"
    for f in os.listdir(P("lessons")):
        fp = P("lessons", f); s = open(fp, encoding="utf-8").read(); t = s
        for new, *_ in MOVES.values():
            t = re.sub(r'(href="#' + new + r'"[^>]*>Lesson )[\d.]+', lambda m: m.group(1) + num[new], t)
        if t != s: open(fp, "w", encoding="utf-8").write(t)
    print("chips set")


if __name__ == "__main__":
    chips() if "--chips" in sys.argv else main()
