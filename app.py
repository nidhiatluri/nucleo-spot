"""Nucleo Spot - an educational research prototype on CRISPR-Cas9 off-target prediction."""
import math
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

st.set_page_config(page_title="Nucleo Spot", page_icon="🧬", layout="wide")

NAVY, PANEL, TEAL, WHITE, CORAL, AMBER = "#0a1a33", "#10264a", "#14b8a6", "#f5f9ff", "#f87171", "#fbbf24"
QUESTION = ("How well can machine-learning models predict where CRISPR-Cas9 will make "
            "unintended cuts, compared to traditional sequence-matching methods?")
EDU_NOTE = ("Educational research prototype. Not a clinically validated prediction tool "
            "and not medical advice.")

st.markdown(f"""
<style>
.block-container {{padding-top: 2rem; max-width: 1150px;}}
h1, h2, h3 {{letter-spacing: -0.01em;}}
.card {{background:{PANEL}; border:1px solid rgba(20,184,166,.35); border-radius:14px; padding:1.1rem 1.3rem; margin-bottom:1rem;}}
.card h4 {{color:{TEAL}; margin:0 0 .4rem 0;}}
.rq {{background:linear-gradient(135deg,{PANEL},#0d3b4f); border-left:6px solid {TEAL}; border-radius:12px;
      padding:1.6rem 1.8rem; font-size:1.7rem; font-weight:600; line-height:1.35; margin:1rem 0 1.5rem 0;}}
.tag {{color:{TEAL}; font-size:.8rem; text-transform:uppercase; letter-spacing:.15em; font-weight:700;}}
.aln {{font-family:'Courier New',monospace; white-space:pre; background:{PANEL}; padding:1rem; border-radius:10px;
      overflow-x:auto; line-height:1.5; font-size:1.05rem; margin-bottom:.6rem;}}
.m {{color:{TEAL}; font-weight:700;}} .x {{color:{CORAL}; font-weight:700; background:rgba(248,113,113,.18);}}
.g {{color:{AMBER}; font-weight:700;}}
.note {{border:1px dashed {AMBER}; color:{AMBER}; border-radius:10px; padding:.6rem .9rem; font-size:.9rem; margin:.6rem 0;}}
</style>""", unsafe_allow_html=True)


# ---------- helpers ----------
def helix_svg(width=900, height=90):
    pts_a, pts_b, rungs = [], [], []
    n = 90
    for i in range(n + 1):
        x = i * width / n
        ya = height / 2 + 30 * math.sin(i / 5)
        yb = height / 2 - 30 * math.sin(i / 5)
        pts_a.append(f"{x:.1f},{ya:.1f}")
        pts_b.append(f"{x:.1f},{yb:.1f}")
        if i % 3 == 0:
            rungs.append(f'<line x1="{x:.1f}" y1="{ya:.1f}" x2="{x:.1f}" y2="{yb:.1f}" stroke="{TEAL}" stroke-opacity=".35"/>')
    return (f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}">{"".join(rungs)}'
            f'<polyline points="{" ".join(pts_a)}" fill="none" stroke="{TEAL}" stroke-width="2.5"/>'
            f'<polyline points="{" ".join(pts_b)}" fill="none" stroke="{WHITE}" stroke-opacity=".7" stroke-width="2.5"/></svg>')


def clean_dna(s):
    s = "".join(s.upper().split())
    if not s or set(s) - set("ACGT"):
        return None
    return s


def align(a, b, match=1, mismatch=-1, gap=-2):
    """Global (Needleman-Wunsch) alignment of two DNA strings."""
    n, m = len(a), len(b)
    S = np.zeros((n + 1, m + 1), dtype=int)
    S[:, 0] = np.arange(n + 1) * gap
    S[0, :] = np.arange(m + 1) * gap
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d = S[i - 1, j - 1] + (match if a[i - 1] == b[j - 1] else mismatch)
            S[i, j] = max(d, S[i - 1, j] + gap, S[i, j - 1] + gap)
    ra, rb, i, j = [], [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and S[i, j] == S[i - 1, j - 1] + (match if a[i - 1] == b[j - 1] else mismatch):
            ra.append(a[i - 1]); rb.append(b[j - 1]); i -= 1; j -= 1
        elif i > 0 and S[i, j] == S[i - 1, j] + gap:
            ra.append(a[i - 1]); rb.append("-"); i -= 1
        else:
            ra.append("-"); rb.append(b[j - 1]); j -= 1
    return "".join(reversed(ra)), "".join(reversed(rb))


def render_alignment(a, b, width=60):
    blocks = []
    for s in range(0, len(a), width):
        ca, cb = a[s:s + width], b[s:s + width]
        top, mid, bot = [], [], []
        for x, y in zip(ca, cb):
            if x == y:
                cls, bar = "m", "|"
            elif "-" in (x, y):
                cls, bar = "g", " "
            else:
                cls, bar = "x", "✕"
            top.append(f'<span class="{cls}">{x}</span>')
            mid.append(f'<span class="{cls}">{bar}</span>')
            bot.append(f'<span class="{cls}">{y}</span>')
        blocks.append(f'<div class="aln">Seq 1  {"".join(top)}\n       {"".join(mid)}\nSeq 2  {"".join(bot)}</div>')
    return "".join(blocks)


def style_fig(ax_list, fig):
    fig.patch.set_facecolor(NAVY)
    for ax in ax_list:
        ax.set_facecolor(PANEL)
        ax.tick_params(colors=WHITE)
        for sp in ax.spines.values():
            sp.set_color("#2b4a7a")
        ax.xaxis.label.set_color(WHITE); ax.yaxis.label.set_color(WHITE); ax.title.set_color(WHITE)


def card(title, body):
    st.markdown(f'<div class="card"><h4>{title}</h4>{body}</div>', unsafe_allow_html=True)


# ---------- sidebar ----------
PAGES = ["1 · Research Question", "2 · DNA Similarity Explorer", "3 · Off-Target Demo",
         "4 · Traditional vs Machine Learning", "5 · Genetics Learning Hub"]
st.sidebar.markdown("## 🧬 Nucleo Spot")
st.sidebar.caption("AI-powered genomics research and learning")
page = st.sidebar.radio("Navigate", PAGES)
st.sidebar.markdown("---")
st.sidebar.caption(EDU_NOTE)
st.sidebar.markdown(
    "**Owner & creator: Nidhi Atluri**  \n"
    "[Live website](https://nucleo-spot-hrvzgurr9xsrkbksvyemut.streamlit.app/)  \n"
    "[GitHub: nidhiatluri](https://github.com/nidhiatluri)")

# ---------- page 1 ----------
def page_home():
    st.markdown(helix_svg(), unsafe_allow_html=True)
    st.markdown('<span class="tag">Central research question</span>', unsafe_allow_html=True)
    st.markdown(f'<div class="rq">{QUESTION}</div>', unsafe_allow_html=True)
    st.caption(EDU_NOTE)
    c1, c2 = st.columns(2)
    with c1:
        card("What is CRISPR-Cas9?",
             "A genome-editing system. A <b>guide RNA</b> directs the Cas9 enzyme to a matching DNA sequence, "
             "next to a short <b>PAM</b> motif, where Cas9 cuts both DNA strands. Cells then repair the cut, "
             "which can be used to change a gene.")
        card("Why do unintended cuts matter?",
             "Cutting the wrong place can disrupt healthy genes or alter regulation. For any therapy, "
             "knowing where unintended edits may occur is a key part of preclinical safety assessment.")
    with c2:
        card("What are off-target effects?",
             "Cas9 can sometimes cut DNA that is similar, but not identical, to the intended target. "
             "These unintended changes at other genomic locations are called off-target effects.")
        card("How could machine learning help?",
             "Machine-learning models learn patterns from experimental off-target data, such as which mismatch "
             "positions and combinations are tolerated, and may capture relationships that simple "
             "sequence matching misses. Their quality depends on the training data.")
    st.subheader("Explore the five sections")
    cols = st.columns(5)
    desc = ["The question and background.", "Compare two sequences and see the alignment.",
            "Scan DNA for guide matches next to PAM sites.", "Published PR-AUC results and their limits.",
            "BRCA1, TP53, EGFR and APC explained."]
    for col, p, d in zip(cols, PAGES, desc):
        col.markdown(f'<div class="card"><h4>{p}</h4>{d}</div>', unsafe_allow_html=True)
    st.caption("Source study: Kaufmann et al. (2026), Systematic benchmarking of CRISPR-Cas9 off-target "
               "prediction tools reveals limitations and implications for preclinical assessment. "
               "https://doi.org/10.1177/10430342261466407")


# ---------- page 2 ----------
def page_explorer():
    st.title("DNA Similarity Explorer")
    st.write("Traditional sequence matching compares two DNA sequences base by base and reports matches and mismatches.")
    c1, c2 = st.columns(2)
    s1 = c1.text_input("Sequence 1 (intended target)", "ATGCCATGACCTGATCGTACGATC")
    s2 = c2.text_input("Sequence 2 (similar sequence)", "ATGCTATGACCTGATCGTACGATC")
    a, b = clean_dna(s1), clean_dna(s2)
    if a is None or b is None:
        st.error("Please enter DNA sequences using only A, C, G and T.")
        return
    ra, rb = align(a, b)
    L = len(ra)
    matches = sum(x == y for x, y in zip(ra, rb))
    mism = sum(x != y and "-" not in (x, y) for x, y in zip(ra, rb))
    gaps = L - matches - mism
    identity = 100 * matches / L
    coverage = 100 * sum(1 for x, y in zip(ra, rb) if x != "-" and y != "-") / len(a)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Identity", f"{identity:.2f}%")
    m2.metric("Matches", matches)
    m3.metric("Mismatches", mism)
    m4.metric("Gaps", gaps)
    st.markdown("#### Alignment")
    st.markdown(render_alignment(ra, rb), unsafe_allow_html=True)
    st.caption("Teal = match · Red = mismatch · Amber = gap")

    fig, ax = plt.subplots(figsize=(10, 1.6))
    colors = [TEAL if x == y else (AMBER if "-" in (x, y) else CORAL) for x, y in zip(ra, rb)]
    ax.bar(range(1, L + 1), [1] * L, color=colors, width=0.9)
    ax.set_yticks([]); ax.set_xlabel("Alignment position"); ax.set_title("Per-position match map")
    style_fig([ax], fig)
    st.pyplot(fig)

    st.markdown("#### What this means")
    st.write(f"Identity is matched positions divided by alignment length ({matches}/{L} = {identity:.2f}%). "
             f"Query coverage here is {coverage:.0f}%. "
             + ("The sequences are the same length with no gaps, so every difference is a single-base mismatch."
                if gaps == 0 else "Gaps mean one sequence has extra or missing bases relative to the other."))
    st.info("For the default example, an earlier NCBI BLAST demonstration reported 95.83% identity, "
            "100% query coverage and one mismatch, which this tool reproduces.")
    st.markdown('<div class="note">These are illustrative sequences, not confirmed genomic off-target sites. '
                'High sequence similarity does not establish that Cas9 will cut a location: PAM presence, '
                'mismatch position and biological context all matter.</div>', unsafe_allow_html=True)


# ---------- page 3 ----------
GUIDE = "ATGCCATGACCTGATCGTAC"


def mutate(seq, positions):
    comp = {"A": "T", "T": "A", "C": "G", "G": "C"}
    s = list(seq)
    for p in positions:
        s[p] = comp[s[p]]
    return "".join(s)


DEMO_SEQ = ("CCATTAGGCA" + GUIDE + "TGG" + "ACGTTAGCCA" + mutate(GUIDE, [19]) + "AGG" + "GGATCCAT"
            + mutate(GUIDE, [3, 12]) + "CGG" + "TTACGATCCA" + mutate(GUIDE, [0, 5, 9, 15]) + "TGG"
            + "ACCATTGA" + mutate(GUIDE, [7]) + "ATA" + "GATTACA")


def scan(seq, guide, max_mm, need_pam):
    k, rows = len(guide), []
    for i in range(len(seq) - k - 2):
        site, pam = seq[i:i + k], seq[i + k:i + k + 3]
        mm = [j for j in range(k) if site[j] != guide[j]]
        has_pam = pam[1:] == "GG"
        if len(mm) > max_mm or (need_pam and not has_pam):
            continue
        # Illustrative heuristic: mismatches near the PAM (seed region) are penalised more.
        score = float(np.prod([1 - 0.9 * (j + 1) / k for j in mm])) if mm else 1.0
        rows.append({"Position": i + 1, "Site": site, "PAM": pam, "PAM valid (NGG)": has_pam,
                     "Mismatches": len(mm), "Mismatch positions": [j + 1 for j in mm],
                     "Illustrative score": round(score, 3)})
    return pd.DataFrame(rows)


def page_offtarget():
    st.title("CRISPR Off-Target Demo")
    st.write("Cas9 is directed by a 20-base guide sequence and needs a PAM (for the common SpCas9: **NGG**) right "
             "after the target. This demo scans a short example DNA string for sites resembling the guide.")
    guide = clean_dna(st.text_input("Guide / target sequence (20 bases)", GUIDE))
    seq = clean_dna(st.text_area("DNA to scan (forward strand only)", DEMO_SEQ, height=100))
    c1, c2 = st.columns(2)
    max_mm = c1.slider("Maximum mismatches allowed", 0, 8, 5)
    need_pam = c2.checkbox("Require an NGG PAM", True)
    if guide is None or seq is None or len(guide) != 20:
        st.error("Enter a 20-base guide and a DNA string using only A, C, G and T.")
        return
    df = scan(seq, guide, max_mm, need_pam)
    if df.empty:
        st.warning("No candidate sites found with these settings.")
        return
    df = df.sort_values(["Mismatches", "Position"]).reset_index(drop=True)
    show = df.copy()
    show["Mismatch positions"] = show["Mismatch positions"].apply(lambda p: ", ".join(map(str, p)) or "none")
    st.dataframe(show, use_container_width=True, hide_index=True)

    fig, ax = plt.subplots(figsize=(10, 0.55 * len(df) + 1.2))
    grid = np.zeros((len(df), 20))
    for r, p in enumerate(df["Mismatch positions"]):
        for j in p:
            grid[r, j - 1] = 1
    ax.imshow(grid, cmap=ListedColormap([TEAL, CORAL]), aspect="auto")
    ax.set_xticks(range(20)); ax.set_xticklabels(range(1, 21), fontsize=8)
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels([f"pos {p} ({m} mm)" for p, m in zip(df["Position"], df["Mismatches"])], fontsize=8)
    ax.set_xlabel("Guide position (1 = far from PAM, 20 = next to PAM)")
    ax.set_title("Mismatch map: teal = match, red = mismatch")
    style_fig([ax], fig)
    st.pyplot(fig)

    st.markdown('<div class="note"><b>Illustrative estimates only.</b> The score is a simple heuristic that '
                'penalises mismatches near the PAM more heavily. It is not a trained or validated model, and '
                'results are not experimentally confirmed cuts.</div>', unsafe_allow_html=True)
    st.markdown("#### Why sequence similarity alone cannot confirm a cut")
    st.markdown("- **PAM:** without a suitable PAM, Cas9 generally does not cut, however similar the sequence.\n"
                "- **Mismatch position and pattern:** some positions and combinations are tolerated more than others.\n"
                "- **Biological context:** chromatin accessibility, Cas9 concentration and cell type influence real cutting.\n"
                "- **Scope of this demo:** only one strand, no bulges, tiny sequence. Real tools scan whole genomes.")


# ---------- page 4 ----------
RESULTS = {"MOFF": 0.31, "CRISOT": 0.30, "CRISPert": 0.48}


def page_compare():
    st.title("Traditional vs Machine Learning")
    st.markdown(f'<div class="rq" style="font-size:1.1rem">{QUESTION}</div>', unsafe_allow_html=True)
    st.markdown("#### Side-by-side comparison")
    st.table(pd.DataFrame({
        "Aspect": ["Core idea", "Approach", "Output", "Weakness"],
        "Traditional sequence matching": ["Looks for similarities and mismatches", "Sequence-based comparison of guide and DNA",
                                          "Lists similar DNA sequences", "Can miss patterns beyond simple matching"],
        "Machine learning": ["Learns patterns from experimental data", "Can consider more complex patterns",
                             "Estimates possible off-target activity", "Depends on quality and amount of training data"]}
    ).set_index("Aspect"))

    st.markdown("#### Published benchmark results (PR-AUC)")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bars = ax.bar(list(RESULTS), list(RESULTS.values()), color=[TEAL if k == "CRISPert" else "#2b6f8a" for k in RESULTS])
    for bar, v in zip(bars, RESULTS.values()):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", color=WHITE, fontweight="bold")
    ax.set_ylim(0, 0.6); ax.set_ylabel("PR-AUC (higher is generally better)")
    ax.set_title("Reported PR-AUC by tool")
    style_fig([ax], fig)
    col1, col2 = st.columns([3, 2])
    col1.pyplot(fig)
    with col2:
        st.markdown('<div class="note">These values come from the published benchmarking study '
                    '(Kaufmann et al., 2026), <b>not</b> from a model trained by this website. CRISPert scored '
                    'higher in this particular comparison, but the datasets were not perfectly equivalent, '
                    'so this does not show machine learning is universally superior.</div>', unsafe_allow_html=True)

    st.markdown("#### What is PR-AUC?")
    st.markdown("- **Precision:** of the predicted off-targets, how many are real.\n"
                "- **Recall:** of the real off-targets, how many were found.\n"
                "- **PR-AUC:** area under the precision-recall curve. Higher is generally better.\n"
                "- **Not percentage accuracy.** 0.48 does not mean '48% correct'. Off-target sites are rare, so "
                "a random predictor's PR-AUC is close to the fraction of real sites, which is small.")

    s, l = st.columns(2)
    with s:
        card("Strengths of ML approaches", "Can learn complex mismatch patterns from real experimental data and "
             "rank candidate sites rather than just listing them.")
    with l:
        card("Limitations", "Results depend on training data, datasets differ between studies, and performance "
             "on new cell types or guides may be lower. Fair benchmarking on equivalent data is needed.")

    with st.expander("Concept demo: what a precision-recall curve looks like (SYNTHETIC data)"):
        from sklearn.datasets import make_classification
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import precision_recall_curve, average_precision_score
        from sklearn.model_selection import train_test_split
        X, y = make_classification(n_samples=3000, n_features=10, n_informative=5, weights=[0.95], random_state=7)
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.4, random_state=7, stratify=y)
        ml = LogisticRegression(max_iter=1000).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
        base = Xte[:, 0]  # one-feature stand-in for a simple rule
        fig2, ax2 = plt.subplots(figsize=(6, 3.4))
        for name, sc, col in [("Toy model, all features", ml, TEAL), ("Toy rule, one feature", base, CORAL)]:
            p, r, _ = precision_recall_curve(yte, sc)
            ax2.plot(r, p, color=col, label=f"{name} (PR-AUC {average_precision_score(yte, sc):.2f})")
        ax2.set_xlabel("Recall"); ax2.set_ylabel("Precision"); ax2.legend(facecolor=PANEL, labelcolor=WHITE)
        style_fig([ax2], fig2)
        st.pyplot(fig2)
        st.caption("Synthetic toy data for teaching only. It is not experimental evidence and says nothing "
                   "about real CRISPR tools.")


# ---------- page 5 ----------
GENES = {
    "BRCA1": ("Chromosome 17q21", "DNA repair",
              "Makes a protein that helps repair breaks in double-stranded DNA, especially through homologous recombination.",
              "Maintains genome stability. Certain inherited variants are linked to higher risk of breast and ovarian cancer.",
              "BRCA1 repair pathways are central to how cells fix Cas9-induced cuts, and its variants are widely studied in genome editing and DNA-repair research."),
    "TP53": ("Chromosome 17p13.1", "Cell growth control and DNA-damage response",
             "Makes p53, a protein that can pause the cell cycle, trigger repair, or prompt a damaged cell to die.",
             "Often called the 'guardian of the genome'. TP53 is one of the most frequently altered genes in human cancers.",
             "Research has noted that Cas9 cuts can activate p53, which may affect which edited cells survive."),
    "EGFR": ("Chromosome 7p11.2", "Cell growth and signalling",
             "Makes a receptor on the cell surface that relays growth signals from outside the cell to the inside.",
             "Overactive EGFR signalling can drive uncontrolled growth in some cancers, and it is a target of several therapies.",
             "EGFR is a well-studied gene for understanding signalling and cancer, and a common subject in genomics research."),
    "APC": ("Chromosome 5q22.2", "Regulation of cell growth and development",
            "Makes a protein that helps control the Wnt signalling pathway and keeps cell division in check.",
            "Inherited APC variants cause familial adenomatous polyposis, and APC changes are common in colorectal cancer.",
            "APC is a classic example of a tumour suppressor gene used to study how gene changes lead to disease."),
}


def page_learn():
    st.title("Genetics Learning Hub")
    st.caption("Educational explanations for students. Not medical advice.")
    tabs = st.tabs(list(GENES))
    for tab, (g, (loc, role, does, matters, research)) in zip(tabs, GENES.items()):
        with tab:
            st.subheader(f"{g} · {role}")
            st.caption(f"Location: {loc}")
            c1, c2 = st.columns(2)
            with c1:
                card("What it does", does)
                card("Why it matters", matters)
            with c2:
                card("Relation to genetic research", research)
                card("In simple terms", f"Think of {g} as an instruction manual page for a protein involved in "
                     f"<b>{role.lower()}</b>. If the page has errors, the cell's job may not get done properly.")


{PAGES[0]: page_home, PAGES[1]: page_explorer, PAGES[2]: page_offtarget,
 PAGES[3]: page_compare, PAGES[4]: page_learn}[page]()
