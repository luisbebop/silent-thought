# On Silent Thought and Internal Judgment in Recurrent Language Models

**An Experimental Note**  
*December 28, 2026*

---

## I. The Question

When a modern language model solves a difficult problem, it ordinarily does so aloud. It writes out a long trail of intermediate words, reads its own sentences back, and arrives at an answer only at the end of a visible chain of text. Writing aloud is useful, yet it is a strange restriction. A human mathematician does not write down every micro-step of a calculation; much of the work takes place quietly, in internal recurrence, before a pencil touches paper. Moreover, a human thinker possesses a quiet sense of judgment—a feeling, before speaking or shortly after, of whether a line of reasoning has reached firm ground or gone astray.

This note investigates two concrete experimental questions on an open 26.4-billion-parameter recurrent language model (`thinkingmachines/TML-d24-varloop-research`), whose middle twelve layers may be repeated $L$ times before producing a single word:

1. **What happens when we train this recurrent backbone with verifiable reinforcement learning across multiple loop depths ($L \in \{3, 4, 6, 8\}$), with brevity pressure, trainable cross-loop gates, and silent filler tokens—and how do loop depth and filler tokens each affect reasoning, compression, and extrapolation to harder problems?**
2. **Can a tiny internal value head trained alongside RL learn to judge the model's own hidden states—both to rank candidate solutions and to choose how many loops a problem deserves?**

---

## II. Inspirations, Clues, and Related Work

Experimental work rarely begins in a vacuum; it begins by assembling clues left in plain sight. Six specific ideas and recent studies shaped our apparatus:

1. **Thinking Machines' Own Open Question (`Inkling 2 Mini` / `TML-d24-varloop-research`).** In releasing this variable-loop architecture, Thinking Machines noted that while the model was pretrained across 1 to 5 loops, their reinforcement learning was performed **exclusively at 3 loops**. They explicitly speculated that RL at higher loop counts might drive more aggressive reasoning compression, concluding: *"A cleaner comparison would include every pass count in RL, which we leave to future work."* Experiment 32 takes up that exact question directly—training RL across $L \in \{3, 4, 6, 8\}$.
2. **The Bitter Lesson (Rich Sutton).** Rather than hand-scripting intermediate reasoning steps, supply raw computational freedom (internal loops and silent token space), pair it with a verifiable outcome objective, and let optimization discover how to allocate its work.
3. **Model 7 and Filler-Token Scaling (METR, Ryan Greenblatt, and Redwood Research).** Recent evaluations of frontier systems—notably METR's assessment of Anthropic's Model 7 and Redwood Research's scaling of filler tokens—showed that sufficiently capable models can perform real hidden work during neutral filler sequences (`1 2 3 ... N`) before speaking.
4. **Causal Proof by Memory Transplant (*Reading Between the Dots*).** Seeing accuracy drop when fillers are perturbed proves little on its own. *Reading Between the Dots* established the right causal test: swap *only* the filler key-value states from Problem $B$ into matched Problem $A$ (leaving $A$'s question untouched) and measure whether the model shifts toward—and actually outputs—$B$'s answer.
5. **Internal Value Functions (Ilya Sutskever's Public Clues on Reasoning and SSI).** Ilya Sutskever has pointed to the role of a fast, domain-general *internal value function*—the felt intuition that tells a thinker whether a line of thought is sound or broken—as a key reason human reasoning is so much more sample-efficient than blind search.
6. **Concurrent December 2026 Work on Recurrent Depth.** Several contemporary studies illuminate neighboring facets of this same phenomenon: *Inside the Loop* (Dec 25) and *Loop, Think, & Generalize* examine how harder problems benefit from more loops while excessive looping hurts; *ELGO* (Nov 24) explores verifiable RL on looped LLMs; and *Looping Can Improve LLM Self-Assessment* (Dec 22) examines confidence on this exact backbone. What remains unexplored in the public record—and what we test here—is the combination of **multi-depth RL ($L \in \{3,4,6,8\}$), unlocked cross-loop gates, length-compression rewards, causal filler probing, and a jointly trained internal value head** in one unified 26.4B experiment.

---

## III. The Apparatus

Our instrument is `thinkingmachines/TML-d24-varloop-research` (26.4B parameters): an entry block (layers 0–5), a **recurrent core** (layers 6–17) traversed $L$ times in succession, and an exit block (layers 18–23). Between passes of the recurrent core sit `28,422,144` cross-loop coupling parameters (`MessageGate`s, `0.11%` of the model).

In an earlier trial (Experiment 28), we ran 4,736 rollouts of verifiable GRPO RL with `r=16` LoRA, frozen `MessageGate`s, and mild length pressure ($\lambda: 0.20 \to 0.50$). That model preserved accuracy but compressed by only ~10% (`213.7t → 192.4t` on correct answers).

In **Experiment 32**, starting from the fresh pretrained 26.4B checkpoint, we trained `38,748,929` parameters (`0.15%` of the model):

- **`10,027,008`** rank-32 LoRA adapter weights across layers 6–23;
- **`28,422,144`** unlocked `MessageGate` parameters across layers 6–17;
- **`299,777`** parameters (`0.001%` of the model) forming a scalar **Value Head**, $V(h) \in (0, 1)$, reading the final hidden state through one hidden layer of width 128.

We ran **30 rounds** of distributed verifiable PPO-GRPO on eight NVIDIA H100 GPUs (**7,680 total rollouts**, 256 per round) under a single correctness-gated brevity reward:

$$R = \mathbf{1}_{\text{correct}} \left(1 - \lambda \frac{T_{\text{verbal}}}{T_{\max}}\right)$$

with $\lambda$ ramping smoothly from $0.15$ to $0.85$. Incorrect answers always received zero. Each round sampled 32 fresh problems: 75% real mathematics (competition `MATH` and hard `GSM8K`), 15% cycle-free 32-node directed graphs ($4$–$12$ hops, only **150 unique graph prompts across all of training**!), and 10% two-cell `6×6` Sudoku puzzles. Loop depth cycled cleanly across $L \in \{3, 4, 6, 8\}$; half of the prompts included neutral counting fillers (`1 2 3 ... F`, $F \in \{32, 64\}$).

During training, at **zero extra forward-pass cost**, the Value Head $V(h)$ was trained by binary cross-entropy at two positions from the same GRPO pass:
- **Pre-answer** ($V_{\text{prompt}}(h_L)$): predicting the group's pass rate at depth $L$;
- **Post-answer** ($V_{\text{traj}}(h_{\text{end}})$): predicting whether *this specific rollout* was correct.

*(Important implementation note: while training $V(h)$ added zero extra forward passes, our offline evaluation scripts ran a separate forward pass to score candidate trajectories and evaluated all five depths $L \in \{4, 8, 12, 16, 20\}$ before selecting one. True online single-pass early halting remains to be engineered and timed.)*

---

## IV. First Observation: Multi-Depth RL Compression—and Distinct Roles for Loops vs. Fillers

Across the 30 training rounds, correct-answer verbal length compressed **threefold**—from `199.5` tokens on Round 1 down to **`67.1` tokens** on Round 28 ($L=8$)—while overall batch accuracy climbed from **`48.4%` to `75.8%–81.6%`**. On completely untouched `GSM8K-128`, Experiment 32 reached **`93.75%` (`120/128`) at just `59.4` tokens** at $L=3$ (and `90.6%` at `50.3` tokens at $L=6$; `85.9%` at `45.8` tokens at $L=8$).

On **all 500 untouched official `MATH-500` problems**, breaking down *short* ($\le 30$ tokens) versus *longer* ($> 30$ tokens) correct answers uncovered an unexpected structural split:

| `MATH-500` Setting *(All 500)* | Correct $\le 30$ Tokens | Correct $> 30$ Tokens | **Total Correct** | Mean Verbal Tokens (`ok`) | Level-5 Acc *(n=134)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`L = 3, F = 0`** | `71` | `274` | **`345` (`69.0%`)** | `142.3t` (`102.2t`) | **`59.0%`** (`79/134`) |
| **`L = 6, F = 0`** | `114` | `193` | **`307` (`61.4%`)** | `121.1t` (`95.1t`) | `53.7%` (`72/134`) |
| **`L = 8, F = 0`** | **`121`** | `168` | **`289` (`57.8%`)** | **`116.7t` (`91.7t`)** | `47.0%` (`63/134`) |
| **`L = 6, F = 64` *(Fillers)*** | `110` | **`220`** | **`330` (`66.0%`)** | `122.6t` (`97.9t`) | `55.2%` (`74/134`) |

Two sharp phenomena stand out immediately:

1. **Increasing loop depth (`L = 3 → 8`) drives aggressive compression, but at a trade-off on longer chains.** Going from $L=3$ to $L=8$ produced **`+50` additional correct ultra-short ($\le 30$-token) answers** (`71 → 121`, raising the share of correct answers in $\le 30$ tokens from `20.6% → 41.9%`), while losing **`-106` longer correct solutions** (`274 → 168`).
2. **Adding 64 silent fillers at `L = 6` does the exact opposite: it rescues longer reasoning.** Comparing `L=6, F=64` against `L=6, F=0` under the exact same prompt and grader yielded **`+23` extra solved problems (`61.4% → 66.0%`, `+4.60` points)**—coming from **`+27` additional longer correct solutions** (`193 → 220`) and 4 fewer ultra-short ones (`114 → 110`).

Loop depth and silent fillers appear to play **distinct computational roles**: extra vertical loops push harder toward short, compressed answers, whereas horizontal counting fillers stabilize and bolster the remaining explicit reasoning. *(Note: because Experiment 32 changed multiple knobs together—multi-depth RL, rank-32 LoRA, unlocked `MessageGate`s, stronger brevity pressure, and the value head—we treat this as the outcome of the combined recipe rather than any single switch in isolation.)*

---

## V. Second Observation: Causal Proof That Silent Fillers Carry the Answer

To verify that the 64-to-512 silent filler positions are causally carrying problem-specific computation rather than acting as a harmless prompt cue, we ran a **KV-cache memory transplant** on 24 matched pairs of `GSM8K` word problems $(A, B)$ with different numerical answers and identical prefix lengths ($L=5, F=512$). Leaving Problem $A$'s actual question tokens untouched, we swapped Problem $B$'s key-value states *only inside the 512 filler positions* into Problem $A$:

| Transplant Condition *(GSM8K, $L=5, F=512$)* | Accuracy on $A$ | Exact Output of $B$'s Answer | $\Delta \log P(B)$ |
| :--- | :---: | :---: | :---: |
| **Original Problem $A$** *(no edit)* | 50.0% | 0.0% | `0.00` |
| **Control: Shuffled $A$ Fillers** *(same states, scrambled)* | **54.2%** | **0.0%** | **`+0.08`** |
| **Loop Pass 0** *(layers 6–17, first traversal)* | 50.0% | 0.0% | `+0.01` |
| **Loop Pass 1** *(second traversal)* | 50.0% | 0.0% | `+0.16` |
| **Loop Pass 2** *(third traversal)* | 50.0% | 0.0% | `+0.52` |
| **Loop Pass 3** *(fourth traversal)* | 50.0% | 0.0% | `+1.00` |
| **Loop Pass 4** *(fifth traversal)* | 45.8% | 0.0% | **`+3.90`** |
| **Exit Block / Coda** *(layers 18–23)* | 16.7% | 16.7% | `+7.96` |
| **All Filler KV States** *(full transplant)* | **0.0%** | **33.3% (1 in 3!)** | **`+11.35`** |

Shuffling Problem $A$'s own filler states did nothing (`+0.08` nats, `0.0%` transfer). Transplanting Problem $B$'s filler memory into Problem $A$ shifted log-probability toward $B$'s answer by **`+11.35` nats** (an odds ratio exceeding $80{,}000\times$) and caused **one in three problems (`33.3%`) to literally print Problem $B$'s exact numerical answer**, with causal signal climbing monotonically across every recurrent pass (`+0.01 → +0.16 → +0.52 → +1.00 → +3.90`). The silent positions are unmistakably storing structured intermediate computation.

---

## VI. Third Observation: Difficulty vs. Optimal Depth—and Unseen 16-Hop Extrapolation

Perhaps the cleanest structural pattern in all of Experiment 32 emerged on our 32-node cycle-free directed graphs—trained on just **150 graph prompts** (8 rollouts each), at most **12 hops**, and at most **$L = 8$ loops**—and evaluated on 256 fresh graphs across $k \in \{4, 8, 12, 16\}$ hops and $L \in \{4, 8, 12, 16, 20\}$:

| Graph Difficulty *(64 fresh graphs each)* | $L = 4$ | $L = 8$ | **$L = 12$ *(unseen)*** | $L = 16$ *(unseen)* | $L = 20$ *(unseen)* | Mean Output Length |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`k = 4` hops** *(in-dist.)* | **100.0%** | **100.0%** | 98.4% | 96.9% | 95.3% | `23.0t` |
| **`k = 8` hops** *(in-dist.)* | **96.9%** | 92.2% | 81.2% | 73.4% | 62.5% | `35.1t–36.1t` |
| **`k = 12` hops** *(max train)* | 93.8% | **98.4%** | 79.7% | 62.5% | 42.2% | `46.8t–48.7t` |
| **`k = 16` hops *(UNSEEN OOD)*** | **4.7%** | **46.9%** | **85.9% (`18×`!)** | 78.1% | 53.1% | **`56.1t–60.4t`** |

Read this table with two equally important eyes—one for the breakthrough, and one for the exact mechanism:

1. **Harder problems demand deeper loops, while excessive looping hurts easier problems.** On unseen 16-hop graphs, $L=4$ fails completely (`4.7%`), $L=8$ jumps tenfold (`46.9%`), and **unseen $L=12$ rockets eighteenfold to `85.9%`**—all at virtually constant output length (`56.1t → 58.6t`). Yet past each difficulty's optimal depth, over-unrolling degrades performance sharply (`98.4% → 42.2%` on 12-hop graphs; `85.9% → 53.1%` on 16-hop graphs).
2. **Important qualification on verbal trace length:** Notice the right-hand column: output length grows linearly with hop count—**`23 → 35 → 47 → 59` tokens**, or **almost exactly 3 tokens per additional hop**. Unlike Experiment 31 (which capped generation at 1–6 tokens and forced pure silent answering), Experiment 32 allowed up to 64 tokens and is almost certainly emitting a compact node-by-node traversal trace. What makes the 16-hop jump remarkable is that even *with* a ~58-token trace, **4 internal loops could not execute the traversal (`4.7%`), whereas 12 internal loops executed it at `85.9%`** without needing longer text.

Aggregating across all **256 graphs** ($k = 4, 8, 12, 16$) reveals just how large the prize is for **matching depth to difficulty**:

| Depth Selection Strategy *(All 256 Graphs)* | Overall Accuracy | Average Loops Used |
| :--- | :---: | :---: |
| Fixed $L = 4$ | 73.8% | `4.0` |
| Fixed $L = 8$ | 84.4% | `8.0` |
| Fixed $L = 12$ | 86.3% | `12.0` |
| Learned Pre-Answer Value $V_{\text{prompt}}(h_L)$ *(offline)* | 75.4% | `4.3` |
| Learned Completed-Answer Value $V_{\text{end}}(h_{\text{end}})$ *(offline)* | 85.5% | `7.5` |
| **Simple Difficulty Rule $L = \max(4, \text{hops} - 4)$** *(retrospective)* | **`95.3%` (`244/256`)** | **`7.0`** |
| Oracle *(any depth among 4..20)* | `98.8%` | — |

That retrospective rule—`L = max(4, hops - 4)`—solves **95.3% of all 256 graphs using an average of just 7 loops** (beating every fixed depth by `+9 to +21.5` points while using *less* compute than fixed $L=8$ or $L=12$!). It must be validated prospectively on fresh data, of course—yet it points straight to the single largest opportunity ahead: **teaching the model how much computation a problem actually requires**.

---

## VII. Fourth Observation: The Internal Value Function $V(h_t)$

Our tiny `LoopValueHead` (`299,777` parameters, `0.001%` of the model) delivered two clean results and one instructive failure:

### 1. Internal Self-Verification Beats Majority Vote (Best-of-8 at $L = 6$)
Drawing 8 candidate solutions per unseen problem at temperature `0.7` and selecting one using *only* $V_{\text{traj}}(h_{\text{end}})$ beat **both Greedy decoding and Majority Vote (`Maj@8`)** on both math benchmarks:

| Untouched Benchmark *($L = 6$)* | Greedy | Majority Vote (`Maj@8`) | **Internal Value `V-Bo8`** | Oracle (`pass@8`) | **Held-Out AUROC** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`GSM8K-128`** *(50t greedy)* | 91.4% | 93.0% | **`95.3%`** | 96.1% | **`0.919`** |
| **Stratified `MATH-150`** *(97t greedy)* | 62.0% | 68.0% | **`69.3%`** | 79.3% | **`0.764`** |

### 2. Depth Selection on 32-Node Graphs (Success In-Distribution, Under-Scaling Out-of-Distribution)
- On **$k = 4, 8, 12$ hops**, $V_{\text{prompt}}$ halted near $L \approx 4$ (`100.0% / 96.9% / 93.8%`), completely dodging the `-56` point over-unrolling crash at $L=20$, while $V_{\text{end}}$ reached **`95.3%`** on $k=12$ with a held-out AUROC of **`0.883`**.
- **Where it fell short:** Because $V_{\text{prompt}}$ was never trained on any depth above $L=8$, it remained overconfident at $L \approx 4$ on unseen 16-hop graphs (`10.9%`), dragging its 256-graph average down to `75.4%`, whereas $V_{\text{end}}$ scaled up to `avgL = 8.1` (`54.7%`, overall `85.5%`). Closing the gap from `85.5%` to the `95.3%` difficulty-matched frontier requires training the value head explicitly across wider depths and wiring it into a true online single-pass halting loop.

---

## VIII. Honest Limits & Open Doors for the Next Builder

For any human or agent picking up this thread next, here is exactly where the wall still stands—and where the biggest leverage sits:

1. **Pure RL cannot bootstrap from zero hits (Sudoku).** On fresh two-cell `6×6` Sudoku puzzles, cold-start RL scored **`0.0%`** greedy (Oracle@8 `16.7%`) and `4.9%–5.8%` delayed-query, vs. `83.7%` cell accuracy under supervised training in Experiment 31. **Open door:** start multi-depth RL from a supervised warm-start so the model already has nonzero `pass@8` on hard combinatorial tasks.
2. **Teach the model *how long* to think online.** Our offline evaluation ran all five loop depths before picking one, and $V_{\text{prompt}}$ halted too early on unseen 16-hop graphs (`10.9%`) because it never trained above $L=8$. Meanwhile, matching depth to difficulty unlocks a **`95.3%`** frontier at just **7 average loops**. **Open door:** train the value head across wider loop depths and wire it directly into single-pass online early stopping.
3. **Push from compact traces to true zero-word silent reasoning.** On 32-node graphs, output still grew ~3 tokens per hop (`23 → 35 → 47 → 59` tokens), and strict 16-token Zero-CoT on `GSM8K-1319` suffered from prompt mismatch (`13.1% → 22.8%`). **Open door:** mix strict answer-only prompts alongside adaptive prompts during RL so the model learns *both* modes smoothly.
4. **Cure over-unrolling drift at the root.** Past peak depth ($L=16, 20$ on graphs; $L=8$ on `MATH-500`), standard Euclidean loops still drift and lose accuracy. **Open door:** pair this multi-depth RL + internal value recipe with norm-preserving recurrent state geometry (a subject we take up in a separate note).

---

## IX. Conclusion

Four disciplined conclusions emerge from this study on `TML-d24-varloop-research` (26.4B):

1. **Multi-depth verifiable RL ($L \in \{3, 4, 6, 8\}$)—explicitly left as open future work by the backbone's creators—drives strong reasoning compression and high accuracy** (`93.75%` at `59` tokens on `GSM8K-128`; `69.0%` at `142` tokens on ALL-500 `MATH-500`), while revealing a clean division of labor: deeper loops aggressively create ultra-short answers (`+50` more $\le 30$t solves at $L=8$), whereas 64 silent fillers at $L=6$ rescue longer explicit chains (`+27` more $>30$t solves, `+4.60` points overall).
2. **Silent filler positions perform causally verified computation.** Transplanting filler KV states from Problem $B$ into matched Problem $A$ shifts probability by **`+11.35` nats**, causes **1 in 3 problems (`33.3%`)** to print $B$'s exact answer, and builds monotonically across recurrent passes (`pass_0 → pass_4`), while shuffling produces `+0.08` nats.
3. **Optimal loop depth scales with problem difficulty—and extrapolates past training depth.** On unseen 16-hop 32-node graphs, extra unseen loops lift accuracy **eighteenfold (`4.7% @ L=4 → 85.9% @ L=12`)** at flat trace length (`~58t`), while over-unrolling hurts easier graphs—opening a `95.3%` difficulty-matched frontier at just 7 average loops.
4. **A tiny `0.001%` internal value head turns the model into its own verifier.** Trained at zero extra forward-pass cost during RL, it beats Majority Vote on both `GSM8K-128` (`95.3%`, AUROC `0.919`) and `MATH-150` (`69.3%`, AUROC `0.764`), pointing directly toward fast, online self-guided recurrent computation.
