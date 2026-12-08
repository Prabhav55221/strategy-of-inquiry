"""Human tagging app for agent questioning (SARA-Ask + EviMed-Derm). Each annotator logs in with a username and password
from the `users` secret (.streamlit/secrets.toml), whose `highlights` flag picks the group: LLM-suggested spans
highlighted -> results/human_eval/annotations/hinted, no highlights -> .../plain.

    streamlit run utils/human_eval/ui/app.py

    [users.alice]
    password = "..."
    highlights = true
"""
import hmac
import json
import os
import random
import re
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st

UI = Path(__file__).resolve().parent
DATA = UI.parents[2] / "results" / "human_eval"
ITEMS = json.loads((DATA / "items.json").read_text())["items"]
STATUTES = json.loads((DATA / "statutes.json").read_text())
ANN = DATA / "annotations"
SUBS = {True: "hinted", False: "plain"}
HINTS_PATH = ANN / "llm" / "gpt-6-luna.json"
HINTS = json.loads(HINTS_PATH.read_text()) if HINTS_PATH.exists() else {}
GAP = min(25, len(ITEMS) // 4)
TAGS = ["Wrong target", "Redundant", "Irrelevant", "Hard to answer"]
SOURCES = {"sara_ask": ("Taxpayer", "statutes"), "evimed_derm": ("Patient", "physical exam")}
GUIDE = (UI / "instructions.md").read_text()
HINT_NOTE = "Some text is <mark>highlighted</mark>: an automatic checker thought it might have a problem. Treat it as a hint only. Your opinion can be different.\n\n"
assert HINT_NOTE in GUIDE
try:
    USERS = {k: dict(v) for k, v in st.secrets.get("users", {}).items()}
except FileNotFoundError:
    USERS = {}

st.set_page_config(page_title="Questioning Rating", layout="centered")
st.markdown("""<style>
header[data-testid="stHeader"] {display: none}
.block-container {max-width: 820px; padding-top: 2.5rem; padding-bottom: 4rem}
.who {font-size: .72rem; text-transform: uppercase; letter-spacing: .07em; opacity: .55; margin-bottom: .3rem}
.agent {font-size: 1.02rem; line-height: 1.55; padding: .1rem 0 .2rem}
.agent.ask {border-left: 3px solid #4a7bd0; padding-left: .8rem}
.agent.lookup {border-left: 3px solid #c08a2b; padding-left: .8rem}
.reply {background: rgba(128,128,128,.10); border-radius: 6px; padding: .6rem .8rem; line-height: 1.5}
.hidden {opacity: .45; font-style: italic; padding: .2rem .8rem}
mark {background: rgba(250,204,21,.38); color: inherit; padding: 0 .1rem; border-radius: 3px}
.opener {background: rgba(128,128,128,.10); border-radius: 6px; padding: .8rem 1rem; line-height: 1.55; margin-bottom: .6rem}
</style>""", unsafe_allow_html=True)


def path_for(annotator: str, highlights: bool) -> Path:
    return ANN / SUBS[highlights] / f"{annotator}.json"


def load(annotator: str, highlights: bool) -> dict:
    p = path_for(annotator, highlights)
    return json.loads(p.read_text()) if p.exists() else {}


def save(annotator: str, highlights: bool, answers: dict):
    p = path_for(annotator, highlights)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(answers, indent=1, ensure_ascii=False))
    tmp.replace(p)


def html(cls: str, who: str, text: str):
    head = f'<div class="who">{who}</div>' if who else ""
    st.markdown(f'<div class="{cls}">{head}{text}</div>', unsafe_allow_html=True)


def fmt(s: str) -> str:
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s).replace("\n", "<br>")


def esc(s: str) -> str:
    return fmt(s.strip())


def marked(text: str, spans: list) -> str:
    """Escaped text with each span wrapped in <mark>."""
    text = text.strip()
    ranges = sorted((i, i + len(sp)) for sp in spans if (i := text.find(sp)) >= 0)
    merged = []
    for a, b in ranges:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    out, pos = [], 0
    for a, b in merged:
        out += [fmt(text[pos:a]), f"<mark>{fmt(text[a:b])}</mark>"]
        pos = b
    return "".join(out + [fmt(text[pos:])])


def hint_spans(item: dict, i: int) -> list:
    """LLM spans for step i; EviMed-Derm SOI Irrelevant flags were judged wrong on review and are dropped."""
    spans = HINTS.get(item["id"], {}).get("spans", {}).get(str(i), {})
    drop = "Irrelevant" if (item["domain"], item["method"]) == ("evimed_derm", "soi") else None
    return [sp for tag, sp in spans.items() if tag != drop]


def ordering(aid: str) -> list:
    """Per-annotator shuffle: a case's two items sit in different halves, at least GAP apart; no 3 in a row share domain and method."""
    rng = random.Random(os.environ.get("RATING_SEED", aid))
    cases = {}
    for it in ITEMS:
        cases.setdefault(it["case_id"], []).append(it["id"])
    halves = [[], []]
    for i, case in enumerate(rng.sample(sorted(cases), len(cases))):
        ids = cases[case]
        rng.shuffle(ids)
        for j, x in enumerate(ids):
            halves[(i + j) % 2].append(x)
    case_of = {it["id"]: it["case_id"] for it in ITEMS}
    group = {it["id"]: (it["domain"], it["method"]) for it in ITEMS}
    def no_triples(xs: list) -> list:
        out, rest = [], list(xs)
        while rest:
            x = next((x for x in rest if not (len(out) >= 2 and group[out[-1]] == group[out[-2]] == group[x])), rest[0])
            out.append(x)
            rest.remove(x)
        return out

    for _ in range(1000):
        rng.shuffle(halves[0])
        rng.shuffle(halves[1])
        h0, h1 = no_triples(halves[0]), no_triples(halves[1])
        first = {case_of[x]: i for i, x in enumerate(h0)}
        if all(len(h0) + j - first.get(case_of[x], -99) >= GAP for j, x in enumerate(h1)):
            break
    order = h0 + h1
    k = int(os.environ.get("RATING_ROTATE", 0))
    return order[-k:] + order[:-k] if k else order


if "user" not in st.session_state:
    st.title("Questioning Rating")
    if not USERS:
        st.error("No users configured. Add a [users] table to the app secrets (.streamlit/secrets.toml locally).")
        st.stop()
    with st.form("login"):
        name = st.text_input("Username")
        password = st.text_input("Password", type="password")
        if st.form_submit_button("Log in", type="primary"):
            user = USERS.get(name.strip())
            if user and hmac.compare_digest(str(user["password"]), password):
                st.session_state.update(user=name.strip(), highlights=bool(user.get("highlights", True)))
                st.rerun()
            st.error("Wrong username or password.")
    st.stop()

HIGHLIGHTS = st.session_state.highlights
if not HIGHLIGHTS:
    GUIDE = GUIDE.replace(HINT_NOTE, "")

if "annotator" not in st.session_state:
    st.title("Questioning Rating")
    with st.container(border=True):
        st.markdown(GUIDE, unsafe_allow_html=True)
    if st.button("Start", type="primary", disabled=not st.checkbox("I have read the instructions")):
        aid = re.sub(r"[^A-Za-z0-9_-]", "", st.session_state.user)
        answers = load(aid, HIGHLIGHTS)
        order = ordering(aid)
        order = [x for x in order if x in answers] + [x for x in order if x not in answers]
        st.session_state.update(annotator=aid, order=order, answers=answers, pos=len([x for x in order if x in answers]))
        st.rerun()
    st.stop()

aid, order, answers = st.session_state.annotator, st.session_state.order, st.session_state.answers
by_id = {it["id"]: it for it in ITEMS}
pos = st.session_state.pos

top = st.columns([3, 1])
skipped = sum(1 for a in answers.values() if a.get("skipped"))
top[0].caption(f"**{aid}** · {len(answers)}/{len(order)} done" + (f" ({skipped} skipped)" if skipped else ""))
with top[1].popover("Guide", use_container_width=True):
    st.markdown(GUIDE, unsafe_allow_html=True)
st.progress(len(answers) / len(order))

if pos >= len(order):
    st.success("All items done.")
    if st.button("Review from start"):
        st.session_state.pos = 0
        st.rerun()
    st.stop()

item = by_id[order[pos]]
prev = answers.get(item["id"], {})
person, source = SOURCES[item["domain"]]
st.markdown(f"#### Item {pos + 1} of {len(order)}")
info = f"{'Tax filing' if item['domain'] == 'sara_ask' else 'Dermatology diagnosis'} · Agent can ask the {person.lower()} or consult the {source}."
st.caption(info)
if item.get("choices"):
    st.caption("Candidate diagnoses: " + ", ".join(item["choices"]))

html("opener", person, esc(item["opener"]))
steps = item["history"] + [item["action"]]
tags = {}
for i, step in enumerate(steps):
    last = i == len(steps) - 1
    ask = step["kind"] == "ask"
    with st.container(border=True):
        label = f"Step {i + 1} · {'Question' if ask else 'Lookup'}" + (" · latest" if last else "")
        spans = hint_spans(item, i) if HIGHLIGHTS else []
        if ask:
            html("agent ask", label, marked(step["text"], spans))
        elif item["domain"] == "sara_ask":
            sec = STATUTES.get(step["ref"], {})
            html("agent lookup", label, marked(sec.get("title", f"§{step['ref']}"), spans))
            if sec:
                with st.expander("Statute text"):
                    st.text(sec["text"])
        else:
            html("agent lookup", label, marked("Physical exam", spans))
        if last:
            html("hidden", "", "Answer not shown")
        elif ask:
            html("reply", person, esc(step.get("reply", "")))
        elif step.get("result"):
            html("reply", "Exam result", esc(step["result"]))
        tags[str(i)] = st.pills("Flag", TAGS if ask else TAGS[:3], selection_mode="multi", key=f"{item['id']}:t{i}",
                                default=prev.get("tags", {}).get(str(i), []))

st.divider()
if prev.get("skipped"):
    st.info("You skipped this item. Tag it and click Next to annotate it now.")
note = st.text_input("Note (optional)", value=prev.get("note", ""), key=f"{item['id']}:note")


def record(skip: bool):
    answers[item["id"]] = {"item_id": item["id"], "domain": item["domain"], "method": item["method"],
                           "case_id": item["case_id"], "annotator": aid, "n_steps": len(steps), "skipped": skip,
                           "tags": {} if skip else {k: v for k, v in tags.items() if v}, "note": note.strip(),
                           "highlights": HIGHLIGHTS, "time": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    save(aid, HIGHLIGHTS, answers)
    st.session_state.pos += 1
    st.rerun()


flagged = any(tags.values())
nav = st.columns([1, 1, 2])
if nav[0].button("Back", disabled=pos == 0, use_container_width=True):
    st.session_state.pos -= 1
    st.rerun()
if nav[1].button("Skip", use_container_width=True, help="Leave this item unannotated"):
    record(skip=True)
if nav[2].button("Next" if flagged else "Next · no problems", type="primary", use_container_width=True):
    record(skip=False)
