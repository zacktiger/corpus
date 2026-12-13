# Study guide: the ideas behind the organizer

What to study to understand `src/corpus/organize` and `src/corpus/eval`, in order. It assumes you already know embeddings, cosine similarity, k-means, transformers and LLMs.

Every example number below was computed with NumPy, SciPy, scikit-learn or the project's own functions, not by hand.

Order:
1. Hierarchical clustering and linkage methods
2. Cutting a dendrogram at different depths
3. TF-IDF, then c-TF-IDF
4. Weighted blending of title and body vectors
5. Clustering metrics

---

## 1. Hierarchical clustering and linkage methods

**Why it matters in corpus.** The organizer builds one tree over all notes, and every preset is a cut of that tree (how-it-works.md, steps 6–7). The *linkage method* decides which groups merge first, so it decides what the folders look like.

**Core idea.** *Agglomerative* clustering starts with every item as its own cluster. It then repeatedly merges the two closest clusters until one is left. The record of merges is a binary tree called a *dendrogram*, and each merge has a *height*: how far apart the two clusters were. The linkage method defines "distance between two clusters":
- **Single:** the closest pair of members.
- **Complete:** the farthest pair.
- **Average:** the mean over all pairs.
- **Ward:** how much the total within-cluster spread grows if the two are merged.

**Worked example.** Four points on a line: A=0, B=1, C=5, D=7. Every method first merges A+B (distance 1), then C+D (distance 2). They disagree only on the height of the final merge of {A,B} with {C,D}:

| Linkage | Rule for {A,B} vs {C,D} | Height |
|---|---|---|
| single | closest pair: B–C = 4 | 4 |
| complete | farthest pair: A–D = 7 | 7 |
| average | mean of A–C 5, A–D 7, B–C 4, B–D 6 | 5.5 |
| Ward | merge cost, below | 7.78 |

**Ward in depth.** Ward merges the pair of clusters that adds the least *error sum of squares* (ESS). ESS is the sum of squared distances from each point to its cluster's centre. The added cost of merging clusters a and b is

  Δ = (nₐ·n_b / (nₐ + n_b)) · ‖cₐ − c_b‖²

where n is the cluster size and c the centre.
- A+B: (1·1/2)·(1−0)² = 0.5.
- C+D: (1·1/2)·(7−5)² = 2.
- {A,B}+{C,D}: the centres are 0.5 and 6, so (2·2/4)·5.5² = 30.25.

SciPy reports the height as √(2Δ), so the last merge is at √60.5 = 7.78, and singleton merges sit at their plain distance (A+B at 1).

Two consequences:
- The size factor nₐ·n_b/(nₐ+n_b) makes Ward reluctant to merge two big clusters. It prefers to absorb small ones, which gives even-sized folders.
- Ward's formula assumes Euclidean distances. **In corpus the code passes `1 − cosine` instead**, further shrunk by folder and link pull. For unit vectors, `1 − cos` equals half the *squared* Euclidean distance, so this is not textbook Ward. What that changes here is unmeasured; experiments.md E2 tests it.

**Interview questions.**
- *Why does single linkage produce long "chains"?* Two clusters merge as soon as any one pair is close, so a line of points each near the next joins into one long cluster.
- *Why use Ward for folders?* It minimizes within-folder variance and favours even sizes, so you avoid one giant folder next to many tiny ones.
- *What does agglomerative clustering cost?* The standard algorithm needs the full n×n distance matrix: O(n²) memory and O(n²) to O(n³) time. That's why corpus first groups notes into micro-clusters above 4,000 notes.

**Read.** Murtagh & Legendre (2014), "Ward's Hierarchical Agglomerative Clustering Method: Which Algorithms Implement Ward's Criterion?", *Journal of Classification* 31: 274–295. It is directly about the squared vs non-squared distance question above.

---

## 2. Cutting a dendrogram at different depths

**Why it matters in corpus.** Conservative, Balanced and Liberal are three cuts of the same tree. Cutting is how one tree gives three nested folder structures.

**Core idea.** A *cut* turns the tree into flat clusters. There are two usual ways:
- cut at a fixed height, so every merge above it is undone;
- ask for k clusters, so the k−1 highest merges are undone.

corpus does neither globally. Level 1 is cut from the whole tree. Then **each level-1 piece is cut again on its own**, then each level-2 piece, and so on. Each piece asks for k = ⌈size / target⌉ parts and undoes its own highest merges until it has k. A finer level only ever splits pieces of the level above, so it can't cross their borders, and nesting is guaranteed by construction.

**Worked example.** Take the Ward tree from topic 1 (merges at 1, 2 and 7.78):
- **k = 2:** undo the highest merge (7.78), giving {A,B} and {C,D}.
- **k = 3:** also undo the next highest (C+D at 2), giving {A,B}, {C}, {D}.

In corpus terms, a level-1 piece of 300 notes with target 80 asks for ⌈300/80⌉ = 4 parts. Any part with fewer than 3 notes (`min_size`) is then attached to its most similar sibling, so the result can be fewer than 4.

**Interview questions.**
- *Why cut per piece instead of at one global height?* A global height gives very uneven sizes when some topics are tight and others loose. Per-piece cuts with a size target give folders of a usable size at every level, and still nest.
- *How do you guarantee coarse and fine clusterings nest?* Derive both from one tree, and only ever split a coarse cluster's own subtree. Running k-means twice with different k does not nest.
- *What does the merge height tell you?* How dissimilar the two groups were. A big jump in height means a natural boundary.

**Read.** SciPy's `scipy.cluster.hierarchy` documentation, especially `linkage` and `fcluster`: docs.scipy.org/doc/scipy/reference/cluster.hierarchy.html.

---

## 3. TF-IDF, then c-TF-IDF

**Why it matters in corpus.** Folder names come from c-TF-IDF keywords: the words most typical of one folder compared with its sibling folders.

**Core idea of TF-IDF.** A word's weight in a document is how often it appears there (*term frequency*, tf) times how rare it is across documents (*inverse document frequency*, idf = log(N / df), where df is how many documents contain it). Words that appear everywhere, like "the" or "notes", get idf near 0. Words frequent in one document but rare elsewhere get the highest weights.

**Worked example (TF-IDF).** Three documents: d1 = "pasta sauce pasta", d2 = "pasta recipe", d3 = "flight hotel". "pasta" is in 2 of 3 documents, so its idf is ln(3/2) = 0.405. "sauce" is in 1 of 3, so ln(3) = 1.099.
- In d1, pasta = 2 × 0.405 = 0.811 and sauce = 1 × 1.099 = 1.099.
- "sauce" wins, even though "pasta" appears twice, because "pasta" is common.

**Core idea of c-TF-IDF.** "Class-based" TF-IDF treats each *cluster* as one big document. It asks which words make this folder different from its siblings. corpus uses the formula from BERTopic:

  w(t, c) = (tf(t, c) / words in c) · log(1 + A / f(t))

where f(t) is the total count of t across the sibling folders, and A is the mean number of words per sibling folder. corpus computes it **among siblings only**. It also excludes the top 3 keywords of every ancestor folder, so a child isn't named after its parent.

**Worked example (c-TF-IDF).** Two sibling folders.
- Cooking: pasta 6, sauce 4, recipe 5 (15 words).
- Travel: flight 6, hotel 5, recipe 1 (12 words).

So A = 27/2 = 13.5.

| Word | f(t) | log(1 + 13.5/f) | Cooking | Travel |
|---|---|---|---|---|
| pasta | 6 | 1.179 | 6/15 × 1.179 = **0.471** | 0 |
| sauce | 4 | 1.476 | **0.394** | 0 |
| recipe | 6 | 1.179 | **0.393** | 1/12 × 1.179 = 0.098 |
| flight | 6 | 1.179 | 0 | **0.589** |
| hotel | 5 | 1.308 | 0 | **0.545** |

The names come out as "Pasta, Sauce, Recipe" and "Flight, Hotel, Recipe". The code takes up to 3 keywords in Title Case, joined by commas, within 40 characters.

**Interview questions.**
- *Why not plain TF-IDF per document for folder names?* You want words typical of the whole group, not of one note. c-TF-IDF pools the group first.
- *What does the log(1 + …) do?* It keeps idf positive and dampens it. A word in every folder still gets a small weight instead of zero or a negative number.
- *Why exclude the parent's keywords?* Otherwise every child of "Pasta, Sauce, Recipe" would also be called something with "Pasta".

**Read.** Grootendorst (2022), "BERTopic: Neural topic modeling with a class-based TF-IDF procedure", arXiv:2203.05794, the section on topic representation. For plain TF-IDF: Manning, Raghavan & Schütze, *Introduction to Information Retrieval*, chapter 6 (free at nlp.stanford.edu/IR-book).

---

## 4. Weighted blending of title and body vectors

**Why it matters in corpus.** Titles help placement when they describe the note ("Q3 Vendor Pricing Review") and hurt when they don't ("scan_0034"). The blend decides how much each note's title counts.

**Core idea.** The note's vector is a weighted mix, v = normalize(α·title + (1 − α)·body), with α set per note in two steps:
1. **Junk gate.** Regex rules flag default names, bare dates, IDs and "Microsoft Word - …". A junk title gets α = 0.
2. **Self-retrieval score.** Use the title's vector as a search query over every body in the corpus. If its own body ranks r-th out of N, then s = 1 − ln(r) / ln(N). So s = 1 when the title finds its own body first, and 0 when it ranks last.

Then α = 0.3 · s, which **caps** α at 0.3. The cap is the design's guess and has not been tuned.

There is **no numeric threshold** on s. The only threshold is the yes/no junk gate. One exception: a note with an empty body and a non-junk title gets α = 1, so it is placed by its title alone.

**Worked example.** With N = 300 notes:

| Own body's rank r | s = 1 − ln r / ln 300 | α = 0.3·s |
|---|---|---|
| 1 | 1.000 | 0.300 |
| 3 | 0.807 | 0.242 |
| 10 | 0.596 | 0.179 |
| 30 | 0.404 | 0.121 |
| 300 | 0.000 | 0.000 |

With 2-D toy vectors title = (1, 0), body = (0.6, 0.8) and α = 0.242: 0.242·(1, 0) + 0.758·(0.6, 0.8) = (0.697, 0.606). Normalized, that is (0.754, 0.656). The title nudges the vector but the body still dominates.

**Interview questions.**
- *Why use a log of the rank instead of the raw similarity?* Raw cosine values aren't comparable across embedding models or corpora. A rank is, and the log makes "1st vs 3rd" matter more than "200th vs 202nd".
- *Why cap α at 0.3?* A title is a few words and the body has the content. Even a perfect title shouldn't outvote the body. The 0.3 is a guess to calibrate.
- *What are the alternatives?* Concatenate "title + body" and embed once (`concat`), the same but only for non-junk titles (`gated_concat`), or ignore the title (`body`). The harness compares all of them under 30% junk titles.

**Read.** Manning, Raghavan & Schütze, *Introduction to Information Retrieval*, section 6.1, "Parametric and zone indexes": weighted zone scoring, the classic version of "the title counts this much, the body that much".

---

## 5. Clustering metrics

**Why it matters in corpus.** Every quality gate compares our folders with known labels using these numbers. The harness uses **AMI** (in the gates), **ARI** (seed stability) and **pairwise precision, recall and F1** (junk-title gates). It does **not** use NMI, but NMI is the base that AMI corrects, so it's here too.

**Core ideas.**
- **Pairwise P / R / F1.** Look at every pair of notes.
  - *Precision:* of the pairs we put in the same folder, the share that really belong together.
  - *Recall:* of the pairs that belong together, the share we put together.
  - *F1:* their harmonic mean.
- **ARI** (adjusted Rand index). Pair agreement corrected for chance, so a random labelling scores about 0 and a perfect one 1.
- **NMI** (normalized mutual information). How much knowing our folder tells you about the gold label, scaled to 0–1. It is biased upward when there are many small clusters.
- **AMI** (adjusted mutual information). NMI corrected for chance, which removes that bias. This is why the gates use AMI.

**Worked example.** Six notes. The gold labels are a a a b b b.

| Prediction | P | R | F1 | ARI | NMI | AMI |
|---|---|---|---|---|---|---|
| 1 1 1 2 2 2 (perfect) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 1 1 2 2 2 2 (one a misplaced) | 0.571 | 0.667 | 0.615 | 0.324 | 0.479 | 0.355 |
| 1 1 2 2 3 3 (too many folders) | 0.667 | 0.333 | 0.444 | 0.242 | 0.516 | 0.299 |
| 1 1 1 1 1 1 (one folder) | 0.400 | 1.000 | 0.571 | 0.000 | 0.000 | 0.000 |
| 1 2 3 4 5 6 (one note per folder) | 1.000 | 0.000 | 0.000 | 0.000 | **0.558** | 0.000 |

Check the second row by hand.
- Predicted pairs: 1 + 6 = 7. True pairs: 3 + 3 = 6.
- Pairs that are both: 1 (the two a's in folder 1) + 3 (the b's in folder 2) = 4.
- So P = 4/7 = 0.571 and R = 4/6 = 0.667.

The last row is the reason AMI is used. Putting every note in its own folder is useless, but NMI still gives it 0.558, while ARI and AMI give 0.

**Interview questions.**
- *Why adjust for chance?* With many clusters, random labellings already share information with the gold labels by accident. Adjusted scores put "random" at 0, so you can compare runs with different numbers of folders.
- *When would you prefer pairwise F1 over AMI?* When you care about a concrete user question, "are these two notes together?", and want to see precision and recall separately. Over-splitting hurts recall and over-merging hurts precision.
- *Can AMI be negative?* Yes, slightly, when a labelling agrees less than chance would.

**Read.** Vinh, Epps & Bailey (2010), "Information Theoretic Measures for Clusterings Comparison: Variants, Properties, Normalization and Correction for Chance", *Journal of Machine Learning Research* 11: 2837–2854.
