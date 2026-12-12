#!/usr/bin/env python3
"""Pipeline architecture figure (fig:pipeline_overview, 04_methodology.tex).

Writes figures/pipeline.pdf (full version) and figures/pipeline_paper.pdf
(paper version, without the lead-time probe). Needs the Graphviz `dot`
binary; reads no data.
"""
import subprocess
from pathlib import Path

FIG_DIR = Path(__file__).resolve().parents[1] / "figures"
FONT = "Times-Roman"

HEAD = f"""digraph pipeline {{
  rankdir=TB; nodesep=0.15; ranksep=0.28; newrank=true;
  fontname="{FONT}"; fontsize=13;
  node [shape=box, style="rounded,filled", fontname="{FONT}", fontsize=13,
        color="#555555", fillcolor="#F2F2F2", margin="0.10,0.05"];
  edge [color="#555555", arrowsize=0.6, fontname="{FONT}", fontsize=11];
"""

BODY = """
  raw  [label="Postmortem files\\n(LLRF signals per event)", fillcolor="#DCEBF7"];
  gt   [label="Ground truth\\nClassify_PostMortemFile\\nfault categories + Normal", fillcolor="#DCEBF7"];
  epics[label="EPICS archiver\\n(continuous telemetry)", fillcolor="#DCEBF7"];
  subgraph cluster_ext {
    label="Feature extraction"; style="rounded,dashed"; color="#888888";
    align [label="Trigger alignment\\ninformatic trigger, all categories\\n(AMPT onset: sensitivity arm)"];
    filt  [label="High-pass filter\\nz-score: whole record;\\npre-trigger only for precursor columns"];
    feat  [label="Features per event\\nphysics families, statistical, temporal;\\npre-trigger window, 5 segments"];
    align -> filt -> feat;
    {rank=same; align; filt; feat}
  }
  raw -> align; gt -> align [style=dashed, label=" labels"];
  s05 [label="Step 05\\nFault vs normal,\\npre-trigger columns (RF)", fillcolor="#FCE8D5"];
  s06 [label="Steps 06, 06b\\nFault vs normal,\\nfull record / pre-trigger\\n(RF, XGBoost, LR, SVM)", fillcolor="#FCE8D5"];
  s08 [label="Step 08\\nFault category\\n(multi-class RF)", fillcolor="#FCE8D5"];
  feat -> s05; feat -> s06; feat -> s08;
  abl  [label="Signal ablation\\nper category"];
  s09  [label="Step 09\\nSubtype clustering\\nwithin categories"];
  s06 -> abl; s08 -> s09;
  xai  [label="Explainability (step 10)\\nSHAP per model and category,\\nphysics-group importance; LIME", fillcolor="#E2F0D9"];
  weak [label="Weakness diagnosis\\nimbalance, confusion,\\nlearning curves"];
  s05 -> xai; s06 -> xai; s08 -> xai; s06 -> weak; s08 -> weak;
  ep  [label="EPICS precursor validation\\nclassifier, matched-pair distance,\\nLSTM-attention, VAE, specificity check"];
  epics -> ep; gt -> ep [style=dashed];
  man [label="Results manifests\\n-> report numbers", shape=note, fillcolor="#FFFFFF"];
  {abl s09 xai weak ep} -> man [color="#AAAAAA"];
  {rank=same; raw; gt; epics}
  {rank=same; s05; s06; s08}
"""

LEAD = """
  lead [label="Lead-time probe\\nwindow shifted before the trigger,\\nper category; matched-window control"];
  s05 -> lead; lead -> man [color="#AAAAAA"];
"""


def render(name, with_lead):
    src = HEAD + BODY + (LEAD if with_lead else "") + "}\n"
    out = FIG_DIR / f"{name}.pdf"
    subprocess.run(["dot", "-Tpdf:cairo", "-o", str(out)], input=src,
                   text=True, check=True)
    print(f"Wrote {out}")


def main():
    render("pipeline", with_lead=True)
    render("pipeline_paper", with_lead=False)


if __name__ == "__main__":
    main()
