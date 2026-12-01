from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, ListFlowable, ListItem, HRFlowable, Image, Preformatted, KeepTogether, Table, TableStyle
from pathlib import Path
FIG = Path(__file__).resolve().parent / 'figs'

INK = colors.HexColor("#1a1a1a"); ACC = colors.HexColor("#1f4e79"); GREY = colors.HexColor("#666666")
body = ParagraphStyle("body", fontName="Times-Roman", fontSize=10.5, leading=14.5, textColor=INK, alignment=TA_JUSTIFY, spaceAfter=6)
h = ParagraphStyle("h", fontName="Helvetica-Bold", fontSize=11.5, leading=14, textColor=ACC, spaceBefore=10, spaceAfter=4)
title = ParagraphStyle("t", fontName="Helvetica-Bold", fontSize=17, leading=21, textColor=INK, spaceAfter=4)
sub = ParagraphStyle("s", fontName="Helvetica", fontSize=9.5, leading=13, textColor=GREY, spaceAfter=8)
bul = ParagraphStyle("b", parent=body, spaceAfter=3)

cap = ParagraphStyle("cap", fontName="Helvetica", fontSize=8.5, leading=11.5, textColor=GREY, spaceAfter=10, spaceBefore=3)
code = ParagraphStyle("code", fontName="Courier", fontSize=8.5, leading=11.5, textColor=INK)
def figure(name, caption, width=6.5*inch):
    from reportlab.lib.utils import ImageReader
    w, h_ = ImageReader(str(FIG / name)).getSize()
    return KeepTogether([Spacer(1, 4), Image(str(FIG / name), width=width, height=width * h_ / w), Paragraph(caption, cap)])
def codebox(text):
    t = Table([[Preformatted(text, code)]], colWidths=[6.5*inch])
    t.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,-1), colors.HexColor("#f5f7fa")), ("BOX", (0,0), (-1,-1), 0.5, colors.HexColor("#c2c2c2")),
                           ("LEFTPADDING", (0,0), (-1,-1), 10), ("TOPPADDING", (0,0), (-1,-1), 7), ("BOTTOMPADDING", (0,0), (-1,-1), 7)]))
    return t

def eqimg(name, scale=0.62):
    from reportlab.lib.utils import ImageReader
    w, h_ = ImageReader(str(FIG / f"{name}.png")).getSize()
    W = min(6.4 * inch, w / 300 * inch * 0.92)
    return Image(str(FIG / f"{name}.png"), width=W, height=W * h_ / w, hAlign="LEFT")

def bullets(items):
    return ListFlowable([ListItem(Paragraph(t, bul), leftIndent=14) for t in items], bulletType="bullet", bulletFontSize=7, bulletOffsetY=-2, leftIndent=14)

S = []
S += [Paragraph("Is a decompiled RASP program the model's real algorithm?", title),
      Paragraph("Project summary &nbsp;|&nbsp; Nathan Hittesdorf &nbsp;|&nbsp; status as of 29 November 2026 (work in progress)", sub),
      HRFlowable(width="100%", thickness=0.8, color=ACC, spaceAfter=6)]

S += [Paragraph("Problem", h), Paragraph(
 "Huang et al. (2026) introduced a \"decompiler\" that turns a trained transformer into a short program in RASP, a small "
 "language whose operations (select, aggregate, per-position maps) mirror attention and MLP layers. It first rewrites the "
 "model exactly as a very long RASP program, then prunes it with causal interventions down to a few readable lines. The "
 "pruning only guarantees <i>sufficiency</i>: the short program reproduces the model's outputs on at least 90% of inputs. "
 "It does not show that the program describes how the model computes them, and two different algorithms can agree on every "
 "input. Our question is whether a decompiled program can be shown to be the model's actual internal algorithm, and whether "
 "a decompiler can be built that guarantees this by construction.", body),
 figure("fig1_pipeline.png", "<b>Figure 1.</b> The decompiler's pipeline. The rewrite into RASP is exact; all approximation enters when the long program is pruned and its matrices are replaced by named primitives."),
 Paragraph("<b>Why it matters: an interpretable twin.</b> The long-term motivation is a program that acts as a nearly lossless, "
 "human-readable twin of the network. Such a program could be compiled back into a transformer with nearly the same "
 "behaviour, and, more importantly, it would let us predict the result of an ablation or a controlled intervention on the "
 "real network before running it. That last property is what separates a description of <i>how</i> the network computes "
 "from a description of <i>what</i> it computes, and it is the property our results show the current decompiler cannot "
 "guarantee.", body)]

S += [Paragraph("Setup", h), Paragraph(
 "We test on InterpBench (Gupta et al., NeurIPS 2024), a benchmark of small transformers trained to implement known RASP "
 "programs while having realistic dense weights. Each model's attention heads and MLPs are trained to behave like specific "
 "variables of a reference program, which gives a documented ground truth to compare against. We wrote a converter that puts "
 "these models into the decompiler's format with identical predictions (checked on 41 models), and ported the decompiler's "
 "cluster pipeline to run locally.", body)]

small = ParagraphStyle("small", parent=body, fontSize=9, leading=12, alignment=0, spaceAfter=0)
smallb = ParagraphStyle("smallb", parent=small, fontName="Times-Bold")
def table(rows, widths, header=True):
    data = [[Paragraph(c, smallb if (header and i == 0) else small) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * inch for w in widths], hAlign="LEFT")
    st = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.HexColor("#c2c2c2")),
          ("LINEBELOW", (0, -1), (-1, -1), 0.6, colors.HexColor("#c2c2c2")), ("TOPPADDING", (0, 0), (-1, -1), 3),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 3), ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]
    t.setStyle(TableStyle(st))
    return t

S += [Paragraph("What counts as \"the model's algorithm\"", h), Paragraph(
 "We use a strict definition from the causal-abstraction literature (Geiger et al.): a program counts as the model's "
 "algorithm only if it correctly predicts how the model responds to <i>interventions</i>, i.e. what happens when a part of "
 "the model is removed or its input is swapped. Matching the model's outputs is necessary but not sufficient: two programs "
 "can agree on every input and still make different predictions about what breaks when a component is removed.", body),
 Paragraph("<b>Hypothesis.</b> The decompiler's sufficiency criterion can return programs that match the model's behaviour "
 "but mispredict its response to interventions, in particular when the model computes something in more than one way.", body)]

S += [Paragraph("Result 1: on natural models, the decompiled mechanism holds up", h), Paragraph(
 "In the two cases inspected so far, interventions on the original model confirmed the mechanism the decompiled program "
 "describes, while InterpBench's documented program did not hold up. The benchmark only constrains what each component outputs, "
 "not how it computes it.", body)]

S += [KeepTogether([Paragraph(
 "<b>\"First occurrence\" task.</b> The decompiler kept exactly the documented attention head and produced this program:", body),
 codebox("s1 = select(q=token, k=token, op=(k==q))    # attend to positions holding my token\n"
         "a1 = aggregate(s=s1, v=token)                # copy the token found there\n"
         "logits = project(inp=a1, op=(inp==out))\n"
         "prediction = softmax(logits)")]),
 Spacer(1, 6), Paragraph(
 "It matches on equal <i>tokens</i>, where the documentation says equal <i>positions</i>. Both give the same outputs. "
 "Ablating each input route into that head, over all 19,683 inputs, showed the model uses tokens (Figure 2).", body),
 figure("fig2_case24.png", "<b>Figure 2.</b> Left three panels: attention of the head on one example input (rows are query "
 "positions, columns are key positions; darker is more attention). The model does not follow the documented same-position "
 "pattern: it attends to a position holding the same token, often not its own. The decompiled program spreads attention over "
 "all same-token positions, which gives the same output. Right: share of all 19,683 inputs still answered fully correctly "
 "after intervening on that head's query and key inputs.")]

S += [Paragraph(
 "<b>\"Trend\" task.</b> The benchmark model scores only 12% against its own documented program. The decompiled program kept "
 "exactly the documented components and showed that two heads fetch the previous and next token. Following that, we found a "
 "rule over (previous, current, next) that explains all its outputs at interior positions (Figure 3). Interventions confirm "
 "both heads select by position: removing position information from either head breaks the model (only 26% and 11% of "
 "sequences still match), removing token information changes nothing. We checked that our output-class ordering is the one "
 "InterpBench used to build its training labels, so the deviation is in the published model, not an artefact of our setup.", body),
 figure("fig3_case13.png", "<b>Figure 3.</b> Left: structure of the decompiled program for the \"trend\" model. Right: share "
 "of the model's outputs each candidate rule reproduces, over all 19,683 inputs (the 78% and 100% figures are for interior "
 "positions; the 12% figure is over all positions with a defined label).", width=5.6*inch)]

S += [Paragraph("Result 2: with a known redundant mechanism, the program mispredicts interventions", h), Paragraph(
 "Natural models do not tell us whether they compute something twice, so we planted a known redundancy into the "
 "\"first occurrence\" model. We overwrote an unused head with a second route to the answer and halved both heads' output "
 "weights. On all 19,683 inputs the planted models give the same outputs as the original, and removing either route head "
 "alone leaves them 100% correct, while removing both drops them to 0%. So the true structure is \"route A <i>or</i> "
 "route B\". We tested two variants: <b>pa</b>, where the second route is a different mechanism (match on position, the "
 "documented one), and <b>pc</b>, where it is an exact copy of the token head.", body),
 figure("fig4_planted.png", "<b>Figure 4.</b> Ground truth of the planted models (left) and the heads kept by the final "
 "decompiled programs (middle, right). Blue: route heads; orange: a head included by the program that the model does not need "
 "(removing it leaves all inputs correct); dashed red: a working route missing from the program."),
 Paragraph(
 "Both decompiled programs match the model's outputs perfectly, but neither predicts its response to interventions:", body),
 bullets([
 "<b>pa:</b> the position route is absent from the program. The program therefore predicts that removing the token head "
 "breaks the model; in fact the position route takes over and the model stays 100% correct. Under the stricter swap "
 "test the omitted head matters even on its own: giving it its output from another input changes 96% of answers, yet the "
 "program has no place for it. The program also includes a head (L0H3) whose removal changes nothing.",
 "<b>pc:</b> both copies are kept, but as two contributions that add together, so the program implies removing either "
 "degrades the model. In fact either copy alone suffices.",
 ])]

S += [Paragraph("<b>The result is stable, and the omission is caused by the redundancy.</b> We repeated the first pruning "
 "stage with 5 random seeds and 2 sparsity strengths per model (Figure 5). In <b>pa</b> the token head was kept in all 10 runs "
 "and the planted position head in none: the omission is systematic, not noise. In <b>pc</b> the choice between the two "
 "identical heads changed from run to run (7 different head sets in 10 runs), so which copy the program shows is effectively "
 "arbitrary.", body),
 figure("fig5_stability.png", "<b>Figure 5.</b> Share of 10 pruning runs (5 seeds x 2 sparsity strengths) that keep each "
 "first-layer head. In pa the planted position head is never kept; in pc either identical copy may be kept or dropped."),
 Paragraph(
 "One alternative explanation is that the decompiler simply prunes position heads. To rule it out, we built a control in "
 "which the position head is the model's <i>only</i> route (removing it drops accuracy to 3%). There the decompiler keeps it "
 "in every sparse run, and its final program contains exactly the planted mechanism, select(q=pos, k=pos) followed by "
 "aggregating the token. So the decompiler can see position mechanisms; it drops this one only when a second working route "
 "exists. (Its program again adds an originally unused head whose removal changes nothing.)", body),
 Paragraph(
 "<b>Natural counterparts.</b> One part of the failure, programs that include heads the model does not need, also appears "
 "without planting: in the \"remove duplicates\" model the program keeps two extra heads whose removal leaves the model 100% "
 "correct. We first expected the other part, hiding a working backup route, not to occur in InterpBench models, since their "
 "training pushes every non-circuit head to carry no information, and a scan of head pairs whose joint removal breaks the "
 "model found none. The intervention test of Result 5 later found one anyway, in the same \"remove duplicates\" model: a "
 "backup that only swaps reveal. Backup routes are also well documented in conventionally trained networks: GPT-2 "
 "has backup heads that take over when the main heads of a circuit are removed (Wang et al. 2022), and self-repair after "
 "ablation is common enough to have a name, the Hydra effect (McGrath et al. 2023). The failure shown here is therefore "
 "expected to matter for real models.", body),
 Paragraph(
 "<b>Why it happens.</b> Every mechanism the programs contain is real; what they get wrong is the model's causal "
 "structure. A plausible cause is that the objective matches the model's full output probabilities: with one route removed, "
 "the remaining route gives the right answer with lower confidence, and the optimiser recruits extra components to restore "
 "it. One caveat: the redundancy label depends on how a head is removed (replacing its output with its average instead of "
 "zeroing it makes the same models look as if both heads are required).", body)]

S += [Paragraph("Result 3: some mechanisms cannot be told apart on the training data", h), Paragraph(
 "The \"swap neighbours\" task (<i>abcd</i> to <i>badc</i>) shows a different limit. InterpBench's documented program has "
 "three steps: count the sequence length, work out each position's swap partner from it, then fetch the partner's token. "
 "The decompiled program keeps only the last step, with a fixed pattern in place of the first two:", body),
 codebox("s1 = select(q=pos, k=pos, op=fixed pattern)   # query 1->2, 2->1, 3->4, 4->3, ..., 9->9\n"
         "a1 = aggregate(s=s1, v=token)                 # fetch the partner's token\n"
         "prediction = project(inp=a1, op=(inp==out))   # match 99.996%"),
 Spacer(1, 6), Paragraph(
 "Both are correct on every input the model was trained on, because InterpBench trains only on length-9 sequences. The "
 "length is always 9, so each position's partner never changes and the first two steps always produce the same table. "
 "Interventions cannot separate the two: they swap a component's value for its value on another real input, and every real "
 "input has the same length. Removing any input of the fetch head changes nothing. The \"reverse\" task behaves the same way. "
 "Only inputs of other lengths could tell the algorithms apart, and the models never saw any.", body), Paragraph(
 "This also exposes a gap in the benchmark's ground truth. InterpBench lists the length-counting head as part of the true "
 "circuit, but its own training swapped that head's value between length-9 inputs only, so it never tested whether the head "
 "carries the length. A circuit-discovery method scored against InterpBench is penalised for leaving out a component that has "
 "no effect on any training input.", body)]

S += [Paragraph("Result 4: on the original paper's models, a LayerNorm problem and a fix", h), Paragraph(
 "We also ran the decompiler on models from the original paper. Of its 48 models, six formal-language models have "
 "few enough inputs to check <i>every</i> input (each string of the language up to length 50, at every position offset): "
 "Tomita 1 and 2, (aa)*, (aaaa)*, (abab)* and Tomita 7. Two results so far:", body),
 bullets([
 "<b>Exhaustive checks.</b> The decompiled programs for Tomita 1 and Tomita 2 agree with the network on every input "
 "(6,275 of 6,275 and 3,125 of 3,125). Both tasks are nearly trivial, but the check also exposed a quirk in the original "
 "pipeline: when a pruned graph is empty, later stages skip testing and copy the earlier accuracy, so a reported score "
 "can be stale.",
 "<b>LayerNorm.</b> The decompiler assumes each LayerNorm behaves linearly (a fixed scale instead of the true, "
 "input-dependent one). For (aaaa)* and (abab)* this alone breaks the rewrite: even with nothing pruned, the program "
 "matches the network on only 68% and 78% of inputs. Checking each LayerNorm separately on every input showed where it "
 "fails: in (aaaa)*, linearising a single LayerNorm (the one feeding the second layer's attention) drops agreement to "
 "59%, while others are harmless; in (aa)* every LayerNorm can be linearised with no loss.",
 ]), Spacer(1, 4), Paragraph(
 "This suggested a fix, <b>selective linearisation</b>: linearise a LayerNorm only if an exhaustive check shows it changes "
 "no answers, and otherwise keep its true per-input scale. It is our first change to the decompiler itself (kept on a "
 "separate branch, with the original preserved for reference). On (aaaa)*, with nothing pruned, it raises agreement "
 "with the network from 67.8% to 99.9%:", body),
 KeepTogether([table([
 ["Model, nothing pruned", "Original (all LayerNorms linear)", "Selective linearisation"],
 ["(aaaa)*", "67.8%", "99.9%"],
 ["(abab)*", "78% (lengths up to 150); 96.7% on training lengths", "to be run"],
 ["(aa)*", "100%", "same (all LayerNorms pass the check)"],
 ], [1.6, 2.6, 2.3]), Spacer(1, 4), Paragraph(
 "One caveat: kept LayerNorms use the full network's scale at each position, so the program is exact but not yet "
 "self-contained there. The full pruning search with selective linearisation is the next step.", body)])]

S += [Paragraph("Result 5: programs can depend on heads the network ignores", h), Paragraph(
 "So far, the decompiler's own check asks only whether the program gives the same answers as the network. We added the "
 "test the overall goal requires: <b>change something inside, and check that program and network respond the same way</b>. "
 "For every attention head of the network, we replace its output with its value on a different real input (a swap), once in "
 "the network and once in the decompiled program (the actual pruned program with its learned constants, the object its RASP "
 "code is written from), and count the inputs on which the two still agree. For \"first occurrence\" they agree on every "
 "input under every swap, although swapping its one head changes the network's answer on 99.99% of inputs; for \"reverse\" "
 "and \"swap neighbours\" they agree on at least 97%.", body), Paragraph(
 "Three of the seven natural programs, however, contain heads that the network does not depend on at all: swapping them "
 "changes at most 0.4% of the network's answers, but changes the program's answers on 6% to 98% of inputs (Figure 7, left). "
 "Each of these programs passes the decompiler's own check (90% to 99% same answers), so the problem is visible only under "
 "interventions. The two clearest cases have different causes, and they call for opposite repairs.", body),
 Paragraph("<b>Cause 1: an approximation leaks a signal (count of 'a').</b> In the network, head L1H3 does essentially "
 "nothing: every position attends 97% to the start token, whose content never changes, so swapping the head changes no "
 "answer. The program rebuilds this head's attention from a single upstream head (L0H3) instead of from everything the "
 "network uses, and the approximation is imperfect: about 10% of the attention spreads over the input tokens (Figure 6, left). "
 "Through that leak the head imports the strongly varying count signal. Swapping it now shifts the program's output scores by "
 "more than the winning margin (75 against 66), whereas in the network the same swap shifts them by 2 against 92 (Figure 6, "
 "middle). The extra heads are not only unnecessary but harmful: they are the source of all of the program's error. Removing "
 "both raises agreement with the network from 99.2% to 99.99%, and under the worst swap from 93.5% to 99.98% (Figure 6, "
 "right).", body),
 figure("fig6_leak14.png", "<b>Figure 6.</b> Count of 'a'. Left: average attention of head L1H3 over all 19,683 inputs, in "
 "the network and in the decompiled program (colour scale capped at 12%). Middle: the median winning margin of the output "
 "scores, and how far swapping L1H3 moves them. Right: agreement with the network before and after removing L0H3 and L1H3 "
 "from the program."),
 Paragraph("<b>Cause 2: a natural backup route (remove duplicates).</b> Here the program's head L1H1 has exactly the network's "
 "attention pattern, yet swapping it breaks 98% of the program's answers and none of the network's. The reason is redundancy: "
 "in the network, heads L1H0 and L1H2 together carry the same information. If both are replaced by their average output, "
 "the network still answers every input correctly, but swapping L1H1 now changes 94.6% of its answers (Figure 7, right). "
 "The program kept L1H1 and dropped its backups, so in the program L1H1 is the only route. Removing it from the program "
 "is therefore the wrong repair (agreement collapses to 11.5%); the right one is to add the backups, after which a "
 "head-level program built by our closure procedure agrees with the network under every single swap. This is the failure of "
 "Result 2, the hidden backup route, occurring in a model nobody planted it in. Our earlier scan missed it because it looked "
 "for heads whose joint <i>removal</i> breaks the answer, and here removal breaks nothing; only swaps reveal it.", body),
 figure("fig7_backup19n.png", "<b>Figure 7.</b> Left: for every program head whose swap changes less than 1% of the "
 "network's answers, the share of network answers the swap changes (blue) and the share of inputs on which the swapped "
 "program then disagrees with the network (orange); 19,683 to 20,000 inputs, two donor orderings. Right: in the \"remove "
 "duplicates\" network, swapping L1H1 matters only once L1H0 and L1H2 are replaced by their average output."),
 Paragraph("<b>What this means.</b> Matching answers does not imply matching internals: here, programs with 98% to 99% "
 "agreement contain heads that do something the network's heads do not. Both causes are found by the same single-swap "
 "relevance check (pipeline step 6), which flags exactly these heads, but the check alone does not say which repair is "
 "right: a leaking head should be removed, while a head with a hidden backup needs its backups added. Telling the two apart "
 "requires running the intervention on the program itself, which is why the intervention-consistency test belongs in "
 "the construction loop and not only in the final evaluation. (The \"histogram\" program, the third case, is in between: "
 "removing its two flagged heads lowers its agreement from 90% to 76%.)", body)]

S += [Paragraph("Result 6: the readable code often names the wrong carrier of the information", h), Paragraph(
 "Result 5 tested the decompiler's numeric program. The object a person reads is the D-RASP code produced after the "
 "numeric parts are replaced by named operations (select rules, lookup tables, output rules). We ran the same test on that "
 "code, in two forms. Swapping whole heads gives almost the same picture as before: naming the parts changes agreement by "
 "a few points either way, and the failures of Result 5 remain. The new test swaps a <i>single line</i> of the code, for "
 "example the variable produced by <font face=\"Courier\">a1 = aggregate(s1, v=token)</font>, and swaps in the network "
 "exactly the part of the head's output that the line names: here, the part coming from the token embedding. (Without "
 "LayerNorm this part can be separated exactly; swapping all parts of a head together reproduces the whole-head swap.)",
 body), Paragraph(
 "Only 17 of the 38 lines in the nine programs respond to their swap the way the network part they name does, and every "
 "program except \"first occurrence\" has at least one line that fails (Figure 8, right). The clearest case is the fetch "
 "head of \"swap neighbours\". The code says it reads the token: <font face=\"Courier\">aggregate(v=token)</font>. In the "
 "network, swapping the part of that head's input that comes directly from the token embedding changes no answer at all. "
 "What the head relies on is a copy of the token that the first MLP re-encodes: swapping that part alone changes 48% of "
 "answers, and all parts together change 99.95% (Figure 8, left). \"Reverse\" shows the same pattern: the code routes the "
 "token through the first MLP's table, while the network's fetch head barely reacts to that MLP (0.05%) and uses the copies "
 "made by the second and third MLPs.", body),
 figure("fig8_carrier.png", "<b>Figure 8.</b> Left: in the \"swap neighbours\" network, the share of answers changed when "
 "one source of the fetch head's input is swapped (2,000 inputs; the earlier heads are shown by the largest single effect). "
 "The code names the token embedding (orange). Right: for each natural model, the share of program variables whose swap "
 "agrees with swapping the network part they name, to within 5 points of the program's agreement without intervention."),
 Paragraph("<b>What this means.</b> A network keeps the same information in several places at once: the raw embedding and "
 "copies re-encoded by later layers. Every copy carries the same information, so behaviour cannot tell them apart, and the "
 "decompiler's pruning keeps whichever copy is cheapest. Interventions on single paths can tell them apart, and the network "
 "often uses a different copy. A reader who takes a line of the code literally, \"this head reads the token\", is then "
 "wrong about what changing it does. This is the identifiability limit of Result 3 appearing inside the computation rather "
 "than at the input. It points to the construction we want: choose each variable's path by testing which path the network "
 "actually uses (path-level swaps), or, where several copies are used together, let the variable stand for all of them.",
 body)]

S += [Paragraph("All decompiled models so far", h), table([
 ["Task (case)", "Ground-truth heads", "Heads kept", "Match", "Lines", "Readable?"],
 ["First occurrence (24)", "L0H0", "L0H0", "100%", "4", "Yes: all named primitives"],
 ["Swap neighbours (103)", "L0H0, L2H0", "L2H0", "100%", "4", "Yes: one fixed position pattern (Result 3)"],
 ["Trend (13)", "L0H0, L0H1", "L0H0, L0H1", "99.8%", "8", "Mostly: two shift selectors and an MLP table"],
 ["Reverse (2)", "L0H0, L3H0", "L3H0", "99.0%", "7", "Partly: attention is a clean reversal (1->9, 2->8, ...), but written as a 330x330 numeric matrix"],
 ["Count of 'a' (14)", "L0H0", "L0H0 + 2 extra", "99.1%", "14", "No: 7 numeric matrices"],
 ["Remove duplicates (19)", "L0H0", "L0H0 + 1 extra", "98.3%", "10", "No: numeric matrices"],
 ["Histogram (7)", "L0H0", "L0H0 + 2 extra", "90.3%", "24", "No: 14 numeric parts"],
 ["Identity, control (8)", "none (MLP only)", "5 heads", "100%", "15", "No (likely a search-budget artefact)"],
 ["+1 at odd positions, control (53)", "none (MLP only)", "n/a", "n/a", "n/a", "No program reached 90%"],
 ["Count smaller / larger (63, 44)", "L0H0", "running", "", "", "Only the full model passed early stages"],
], [1.55, 1.0, 1.0, 0.5, 0.45, 2.0]), Spacer(1, 4), Paragraph(
 "<b>Pattern.</b> Tasks that move or copy tokens give short programs built from the correct heads. Counting tasks find the "
 "correct head but add extra heads and numeric matrices that the primitive library cannot name. Heads kept are compared with "
 "InterpBench's listed circuit, which Result 3 shows is itself not always testable.", body)]

S += [Paragraph("Where things stand", h), table([
 ["Claim", "Evidence", "Status"],
 ["The documented (ground-truth) program is not always what the model implements",
  "\"First occurrence\": interventions show token, not position, matching. \"Trend\": model computes a different function.",
  "Supported (2 of 2 cases checked)"],
 ["The decompiled program uses a mechanism the model does not use",
  "Count of 'a': the program's version of a head that the network parks on the start token leaks a signal the network's head "
  "does not carry; removing it makes the program more accurate (Result 5).", "Observed (1 model)"],
 ["The decompiled program mispredicts the model's response to interventions",
  "Planted redundancy: a working route omitted in 10/10 runs, an unneeded head added, an \"either\" shown as \"both\". "
  "Single-route control: the same head is kept when it is the only route. Natural models: 3 of 7 programs mispredict "
  "swaps of heads the network ignores; one is a natural hidden backup (Result 5).",
  "Shown on planted and natural models"],
 ["The readable code names the right internal parts",
  "Whole-head swaps: mostly yes where the numeric program passes. Single lines: 17 of 38 behave like the network part "
  "they name; the network often uses a different copy of the same information (Result 6).", "Often not, at line level"],
 ["Some equivalent mechanisms are not identifiable from the training data",
  "Fixed-length inputs make the key heads of \"swap\" and \"reverse\" untestable.", "Observed (2 models)"],
 ["The benchmark lists circuit components its own training never tested",
  "The length-counting head of \"swap\" is listed as ground truth; training used length-9 inputs only.", "Verified in InterpBench's code"],
], [2.1, 3.0, 1.4]), Spacer(1, 6), Paragraph(
 "<b>Sweep status.</b> Of 11 benchmark models, 8 have a decompiled program, one MLP-only control produced no program "
 "at the 90% bar, and two counting tasks (63, 44) are still running from their unpruned starting points.", body)]

eqnote = ParagraphStyle("eqnote", parent=body, fontSize=9.5, leading=12.5, leftIndent=18, spaceAfter=7, textColor=GREY)
S += [Paragraph("What the method should guarantee", h), Paragraph(
 "The results above sharpen the goal. A faithful program must survive interventions on the real model, include every part "
 "the model depends on, and include nothing else. \"Nothing redundant\" therefore means no <i>useless</i> parts, not \"only one "
 "route\": if the model genuinely has two working routes, an honest program must show both. Formally, let <i>X</i> be the "
 "finite set of inputs, <i>E</i> the model's edges (the paths of the exact RASP rewrite), and <i>M</i>(<i>x</i>) the model's "
 "answers. An intervention σ gives chosen edges the values they take on other real inputs (no invented values), and "
 "<i>M</i>(<i>x</i>; σ) is the resulting answer. A program <i>P</i> has variables <i>V</i><sub>P</sub>, and an alignment "
 "τ assigns each variable the model edges it stands for. The aim is four conditions:", body),
 eqimg("eq_g1"), Paragraph("Same answers as the model on every input. The current decompiler guarantees this on 90% of inputs.", eqnote),
 eqimg("eq_g2"), Paragraph("Changing a program variable and changing the model edges it stands for give the same answer "
 "(causal abstraction).", eqnote),
 eqimg("eq_g3"), Paragraph("Edges the program leaves out have no effect, even combined with interventions on the program. "
 "This is what a hidden backup route violates (planted model pa).", eqnote),
 eqimg("eq_g4"), Paragraph("Every program variable can change some answer, and no smaller program meets G1 to G3. This is "
 "what an unneeded head violates (L0H3 in pa).", eqnote),
 Paragraph("Equivalently, call an edge <i>relevant</i> if swapping it can change some answer in some context. The target is "
 "that the program covers exactly the relevant edges:", body),
 eqimg("eq_estar"),
 Paragraph("Because interventions use only values from real inputs and the input set is finite, this set is unique: it "
 "depends on the model alone, not on an optimiser's choices. Backup routes belong to it, since each matters once the other "
 "is swapped; useless heads do not. All claims are relative to the input set, the kind of intervention, and the RASP edge "
 "basis, which the identifiability results above show no method can avoid.", body),
 Paragraph("<b>A practical target, not 100%.</b> Requiring exact agreement under every combination of interventions is "
 "intractable (exponential in the number of edges) and inflates programs with parts that only matter in combinations no real "
 "input produces. In planted model pa, head L0H3 never changes an answer when swapped alone, but does in up to 23% of inputs "
 "when a route head is swapped too. We therefore make structure the hard requirement at the level of single swaps: every edge "
 "whose swap alone can change an answer is in the program, and no edge whose swap alone never matters. Agreement on outputs "
 "and on single interventions is required only approximately (90% by default, as in the original decompiler), with the "
 "actual worst-case and average figures reported; larger combinations are sampled and reported, not required. Checking single "
 "swaps exhaustively takes minutes on these models.", body),
 KeepTogether([table([
 ["Program", "G1 same answers", "G2/G3 survives interventions", "G4 nothing useless"],
 ["First occurrence (natural)", "yes", "yes (path tests agree)", "yes"],
 ["Planted pa", "yes", "no: omits a head whose swap alone changes 96% of answers", "no at single-swap level: L0H3 never matters alone"],
 ["Planted pc", "yes", "no: copies shown as both required", "yes"],
 ["Swap neighbours (natural)", "yes", "yes, on length-9 inputs", "yes"],
 ], [1.7, 1.15, 1.95, 1.7]), Spacer(1, 6)])]

S += [Paragraph("The goal, restated after Results 5 and 6", h), Paragraph(
 "Given a network and a finite set of inputs, produce a D-RASP program together with an explicit map from each line of the "
 "code to the paths of the network it stands for, such that:", body),
 bullets([
 "<b>Same answers</b> as the network on at least 90% of inputs (the decompiler's current bar), with the exact figure reported.",
 "<b>Same response to interventions, line by line.</b> Swapping any line of the code and swapping the network paths it is "
 "mapped to give the same answer, within the same tolerance, with worst and average cases reported; swapping a whole head "
 "is the special case of swapping all lines through it. (Results 5 and 6: matching answers does not imply this.)",
 "<b>The map is chosen by the network, not by convenience.</b> Each line is mapped to the path(s) the network actually uses, "
 "found by path-level swaps; when the network uses several copies of the same information together, the line stands for "
 "all of them. (Result 6.)",
 "<b>Complete:</b> every path whose swap alone changes more than 1% of answers is covered, and genuine backups are shown "
 "as alternatives (\"A or B\"), not dropped. (Results 2 and 5.)",
 "<b>Nothing spurious:</b> every line's swap changes some answer in the network; repairs are decided by testing the "
 "program itself, since a flagged part may need removing (a leak) or its backups adding (a hidden backup). (Result 5.)",
 "<b>An honest size report:</b> where faithfulness needs much of the network, report the trade-off between program size "
 "and agreement under interventions instead of a single compact program.",
 ]), Spacer(1, 3), Paragraph(
 "All claims hold relative to the input set, the swap interventions and the RASP path basis (Result 3). The method we plan "
 "is built to meet these conditions by construction: test paths first, build the code from the paths that matter, accept "
 "a named operation only if its line still passes the intervention test, and output the measured figures as a certificate.",
 body)]

S += [KeepTogether([Paragraph("How close are we to an interpretable twin?", h), table([
 ["Capability", "Evidence so far", "Status"],
 ["Same behaviour as the network",
  "Programs match the model on 98% or more of sequences for most models, about 100% for first occurrence, swap and trend; "
  "counting tasks 90 to 99%, and two have no sparse program yet. Two of the paper's models verified on every input.", "Largely shown"],
 ["Readable", "Short readable programs for token-moving tasks; numeric matrices for counting tasks.", "Partly shown"],
 ["Compiles back into a transformer",
  "The simplified program already runs as a network (that is how its match accuracy is measured), but no standalone "
  "transformer has been built from a program and tested.", "Not tested"],
 ["Predicts the effect of interventions on the real network",
  "Tested on the actual programs, swapping each head: 100% agreement for first occurrence and at least 97% for reverse and "
  "swap neighbours; 3 of 7 natural programs mispredict swaps of heads the network ignores (to 2% agreement), and on planted "
  "redundancy the programs omit a head whose swap changes 96% of answers.",
  "The goal; fails for some programs today"],
 ], [1.6, 3.6, 1.3]), Spacer(1, 4), Paragraph(
 "The certified decompiler is aimed at the last row: a program that passes its conditions would, by construction, predict "
 "the network's response to single interventions to within a stated tolerance.", body)])]

S += [Paragraph("What we plan to build", h), Paragraph(
 "A literature review found no published work certifying decompiled programs beyond sufficiency. It also found two limits "
 "(Sutter et al. 2025; Méloux et al. 2025): \"the\" algorithm of a network cannot be proven without conditions, only "
 "relative to a fixed way of reading the model and a fixed set of interventions. The exact RASP rewrite gives us such a fixed "
 "reading, and the benchmark's input spaces are small enough to check exhaustively.", body), Paragraph(
 "We have a design, not yet implemented, for a certified decompiler that targets exactly these conditions. It would:", body),
 bullets([
 "test every connection by swapping in its value from another input, exhaustively for single swaps;",
 "report redundant mechanisms explicitly (\"A or B\") instead of keeping one arbitrarily;",
 "choose each variable's path by path-level swaps, so the code names the copy of the information the network uses;",
 "accept a readable primitive only if its line still passes the intervention test, and report its error;",
 "output a certificate of what was proven, including which intervention predictions hold.",
 ]), Spacer(1, 4), Paragraph(
 "<b>Evaluation on the original paper's models.</b> Once built, the certified decompiler will be run on all 48 models "
 "Huang et al. decompiled (algorithmic tasks such as sort, count and copying, and formal languages such as the Tomita and "
 "Dyck languages), comparing its programs with the ones the paper reports. These models differ from InterpBench in useful "
 "ways. They were trained the ordinary way, so genuine backup routes may exist: a natural test of Result 2. They were "
 "trained on sequences of varying length, so the ambiguity in Result 3 becomes testable. They also use LayerNorm, which "
 "the original method handles with an approximation whose error we will measure, and they are too large to check every "
 "input; how to extend the guarantees to that setting is left open until the method itself is built.", body)]

S += [Paragraph("References", h)] + [Paragraph(t, ParagraphStyle("r", parent=body, fontSize=9, leading=12, alignment=0, spaceAfter=2)) for t in [
 "Huang, Bakalova, Bhattamishra, Merrill, Hahn (2026). Discovering Interpretable Algorithms by Decompiling Transformers to RASP. arXiv:2602.08857.",
 "Gupta, Arcuschin, Kwa, Garriga-Alonso (2024). InterpBench: Semi-Synthetic Transformers for Evaluating Mechanistic Interpretability Techniques. NeurIPS D&amp;B. arXiv:2407.14494.",
 "Geiger, Ibeling, Zur, et al. (2023, v4 2025). Causal Abstraction: A Theoretical Foundation for Mechanistic Interpretability. arXiv:2301.04709.",
 "Sutter, Minder, Hofmann, Pimentel (2025). The Non-Linear Representation Dilemma. arXiv:2507.08802.",
 "Méloux, Maniu, Portet, Peyrard (2025). Everything, Everywhere, All at Once: Is Mechanistic Interpretability Identifiable? arXiv:2502.20914.",
 "Wang, Variengien, Conmy, Shlegeris, Steinhardt (2022). Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small. arXiv:2211.00593.",
 "McGrath, Rahtz, Kramár, Mikulik, Legg (2023). The Hydra Effect: Emergent Self-repair in Language Model Computations. arXiv:2307.15771.",
]]

def footer(c, d):
    c.setFont("Helvetica", 8); c.setFillColor(GREY)
    c.drawRightString(letter[0] - inch, 0.6 * inch, f"{d.page}")

SimpleDocTemplate("writeup/project_summary.pdf", pagesize=letter, leftMargin=inch, rightMargin=inch, topMargin=0.9*inch, bottomMargin=0.9*inch,
                  title="Is a decompiled RASP program the model's real algorithm?", author="Nathan Hittesdorf").build(S, onFirstPage=footer, onLaterPages=footer)
