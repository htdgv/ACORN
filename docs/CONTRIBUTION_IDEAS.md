# Contribution ideas for our ACORN project

These are small, scoped contributions we could make on top of ACORN (SIGMOD '24) for the Advanced Database Systems project. Each one is tied to recent work on filtered vector search, sized for a student team, and anchored to the exact code we'd touch. Compiled 2026-12-24.

To get the code running first, see [RUNNING_ACORN.md](RUNNING_ACORN.md).

---

## TL;DR: what we recommend

Do **Idea 1 + Idea 2 + Idea 3** as one project: *"When should a filtered vector query use ACORN at all? A cost-based planner for ACORN, evaluated under selectivity and correlation stress."*

- **Idea 1** (evaluation harness) is the foundation, and every other idea needs it.
- **Idea 2** (stress workloads) gives us the interesting experiments.
- **Idea 3** (planner) is our actual "system" contribution, and it's very database-flavored. It's query optimization, but for vector search.
- **Idea 4** is a stretch goal if we have time.

| # | Idea | Type | Effort | Risk | Grounded in |
|---|---|---|---|---|---|
| 0 | Fix build + README | Engineering | ½ day | none | our own run notes |
| 1 | Proper evaluation harness (recall/QPS curves, baselines) | Evaluation | ~1 week | low | Li et al. SIGMOD '26; Shi et al. 2025 |
| 2 | Low-selectivity and correlated-filter workloads | Evaluation | ~1 week | low | Qdrant blog; RACORN 2026 |
| 3 | Cost-based planner: brute-force pre-filter vs ACORN | Systems / optimizer | 1–2 weeks | low–med | SIEVE PVLDB '25; Gan et al. 2026 |
| 4 | Fallback traversal for extreme selectivity | Algorithm | 2–3 weeks | medium | RACORN 2026; NaviX PVLDB '25 |
| 5 | Compact filter representation (bitset instead of `char` map) | Systems / memory | ~1 week | low–med | engineering |
| 6 | Range and multi-attribute predicates | Evaluation | 1–2 weeks | medium | iRangeGraph; DIGRA; Compass |

---

## Idea 0: Fix the build and README (warm-up)

This is already done locally (see the last section of `RUNNING_ACORN.md`):
- the CMake `$<BUILD_INTERFACE:...>` fix
- the wrong constructor signature in the README example
- the missing data-preparation steps
- the misleading usage string in `test_acorn`

We can send this upstream as a small PR to `stanford-futuredata/ACORN`. It's not the project itself, but it's a nice first commit and proves we understand the build.

## Idea 1: Evaluation harness

**Problem.** `demos/test_acorn.cpp` loads ground truth but never computes recall. It builds ACORN-1 but never searches it. It runs a single `efSearch=16` point. That means it can't produce the recall-vs-QPS curves every paper in this area reports.

**What to build.** A new demo, e.g. `demos/bench_acorn.cpp`, registered in `demos/CMakeLists.txt` like `test_acorn`. It should:
- sweep `efSearch` and report **recall@10** and **QPS** for each index
- cover these methods:
  - ACORN-γ
  - ACORN-1
  - **HNSW + post-filter**: search a larger `k'`, then drop failing results
  - **brute-force pre-filter**: exact scan over only the passing vectors
- write results to CSV, plus a small Python script to plot them

**Why it matters.** Recent experimental studies argue that there is no single best method across selectivities, and that results depend heavily on tuning and workload ([Li et al., SIGMOD '26](https://arxiv.org/abs/2508.16263); [Shi et al., 2025](https://arxiv.org/abs/2509.07789)). Without proper curves, none of our other claims are credible.

**Code anchors.**
- `IndexACORN::search(..., char* filter_id_map, ...)` is declared in `faiss/IndexACORN.h:70-76`.
- `efSearch` is a public field: `index.acorn.efSearch`.
- Our ground-truth generator script already lives in `RUNNING_ACORN.md` §3b.

## Idea 2: Low-selectivity and correlated-filter workloads

**Problem.** The demo uses uniformly random attributes, so every query's filter passes about 1/γ of the data, independently of the query vector. That's the easy case. Independent evaluations report that ACORN degrades in two harder cases:
- **Very selective filters (≤1%).** Qdrant measured about 68% recall at a 1% filter ([Qdrant blog](https://qdrant.tech/articles/filtered-vector-search-acorn/)). RACORN reports that ACORN-1 no longer reaches 0.9 recall at any `ef` from 1% selectivity down ([Kim et al., 2026](https://arxiv.org/abs/2607.00768)).
- **Negative query–filter correlation.** Here the passing vectors are far from the query in vector space. RACORN reports recall collapsing in this regime.

**What to build.** Workload generators that extend the data script:
- **Selectivity sweep.** Choose attributes so the passing fraction is 50%, 10%, 1%, 0.1%.
- **Correlated attributes.** Run k-means on the SIFT base vectors and use the cluster id as the attribute.
  - *Positive correlation*: a query filters on its own nearest cluster.
  - *Negative correlation*: a query filters on its farthest cluster.

Before designing this, check how the original ACORN paper builds its correlated workloads ([Patel et al., SIGMOD '24](https://dl.acm.org/doi/10.1145/3654923)), so our numbers are comparable.

**Deliverable.** Recall/QPS plots from Idea 1 for each workload, showing *where* ACORN breaks on our hardware. That gives us the motivation for Ideas 3 and 4.

## Idea 3: Cost-based planner (recommended core contribution)

**Problem.** For very selective filters, the cheapest correct plan is often to skip the graph entirely and brute-force scan the few passing vectors. For broad filters, ACORN wins. Real systems decide this with a cost model. Milvus picks between pre-, in- and post-filtering by cost. [SIEVE (Li et al., PVLDB 18(11), 2025)](https://arxiv.org/abs/2507.11907) uses an analytical model to choose between index search and brute-force kNN per query. [Gan et al. (2026)](https://arxiv.org/abs/2602.17914) *learn* a per-query choice between pre- and post-filtering and report up to 4× speedups. ACORN has no such planner: it always runs graph search.

**Our advantage.** ACORN's API receives the full filter bitmap, so we know each query's selectivity **exactly**. One popcount over that query's slice of `filter_id_map` gives it. That's a classic database idea we can demonstrate cleanly.

**What to build.**
1. A wrapper, e.g. `HybridPlanner::search(...)`. For each query it computes `s = passing / N` and then either:
   - runs brute-force over the passing ids (cost ≈ `s·N` distance computations), or
   - calls ACORN (cost ≈ measured distance computations per query for that `efSearch`; the demo already reports `n3`, the distance count at level 0).
2. **Calibration.** Fit the threshold `s*` from Idea 1/2 measurements. Optionally use a tiny learned model on (selectivity, `efSearch`, target recall), in the spirit of Gan et al.
3. **Evaluation.** The planner against "always ACORN" and "always brute force" on the mixed-selectivity workload from Idea 2. Report recall and QPS, and show the planner never loses badly while sometimes winning by a lot.

**Code anchors.** This is pure orchestration on top of the existing API, so there's no need to touch `faiss/impl/ACORN.cpp`. The brute-force path can use `faiss::IndexFlatL2` on the gathered passing vectors, or a simple loop over `fvec_L2sqr`.

**Why it's a good course project.** It is query optimization (cardinality → cost → plan choice) applied to a modern vector index. The result is easy to explain, measurable, and low-risk.

## Idea 4: Fallback traversal for extreme selectivity (stretch goal)

**Problem.** In ACORN's filtered search loop, a neighbor that fails the predicate is dropped, except through the 2-hop expansion. You can see this in `faiss/impl/ACORN.cpp`:
- the `filter_map[v1]` check at line 1299
- the 2-hop expansion at lines 1327–1385
- the `else continue;` at line 1349

When very few nodes pass, the traversal runs out of passing neighbors and stops early.

**Idea from recent work.** [RACORN (Kim et al., 2026, preprint)](https://arxiv.org/abs/2607.00768) keeps ACORN-1's graph but lets *failing* nodes enter the **candidate** queue as bridges, under a per-expansion budget. They never enter the **result** heap. The authors report 0.95 recall down to 3% selectivity. [NaviX (Sehgal et al., PVLDB '25)](https://arxiv.org/abs/2506.23397) similarly adapts its heuristic to *local* selectivity around each node.

**What to build.** A flag on `SearchParametersACORN` (e.g. `bridge_budget`). In the search loop, push up to `bridge_budget` failing neighbors into `candidates` without touching `D`/`I`. Then compare recall/QPS against vanilla ACORN on the Idea 2 workloads.

**Risk.** This is algorithm tuning inside a 1700-line file. Budget time for debugging. It's a great "if we finish early" extension, and Idea 3 gives us a result even if this doesn't pan out.

## Idea 5: Compact filter representation

**Problem.** The search API takes a dense `char` array of `nq × N` bytes. At N=1M and 10k queries that's 10 GB, which is why our run guide warns about memory. Every check is `filter_map[v]`, using a byte where a bit would do.

**What to build.** A bit-packed filter, which is 8× smaller, or a per-query `IDSelector`. FAISS already threads `const IDSelector* sel` through this code; see `faiss/impl/ACORN.cpp:1220`. Measure the memory saved and any change in latency, since bit tests cost a shift and a mask.

**Note.** This touches the search signatures in `IndexACORN.{h,cpp}` and `ACORN.{h,cpp}`. It's mechanical, but spread across files.

## Idea 6: Range and multi-attribute predicates

ACORN is *predicate-agnostic*: anything you can express as a bitmap works, including ranges (`price BETWEEN a AND b`) and conjunctions. A whole line of work builds *range-specialized* indexes:
- [iRangeGraph (PACMMOD 2(6))](https://dl.acm.org/doi/10.1145/3698814)
- [DIGRA (SIGMOD '25)](https://www1.se.cuhk.edu.hk/~swang/V3mod148-DIGRA.pdf)
- [Compass (2025, preprint)](https://arxiv.org/abs/2510.27141), which composes existing vector and B+-tree indexes for arbitrary predicates

A small study could measure *how much* ACORN gives up against a specialized range index, or against Idea 3's planner, on range filters. That would be a nice discussion section. It needs more setup, though, because we'd have to build one of those baselines.

---

## Suggested 4-week plan (Ideas 1 → 2 → 3)

| Week | Goal | Output |
|---|---|---|
| 1 | Idea 0 PR + Idea 1 harness | `bench_acorn` with CSV output; first recall/QPS plot on the uniform workload |
| 2 | Idea 2 workloads | selectivity sweep + correlated (k-means) attributes; plots showing where ACORN degrades |
| 3 | Idea 3 planner | `HybridPlanner` + calibrated threshold; mixed-workload results |
| 4 | Write-up | report + slides; optional Idea 4 prototype if time allows |

A natural split for 3–4 people:
- one person on the harness and plotting
- one on the workload generators
- one or two on the planner and the write-up

## References

Peer-reviewed:
- **ACORN.** Patel et al. *ACORN: Performant and Predicate-Agnostic Search Over Vector Embeddings and Structured Data.* SIGMOD '24. [ACM DL](https://dl.acm.org/doi/10.1145/3654923)
- **SIEVE.** Li et al. *SIEVE: Effective Filtered Vector Search with Collection of Indexes.* PVLDB 18(11), 2025. [arXiv](https://arxiv.org/abs/2507.11907) · [PVLDB](https://www.vldb.org/pvldb/vol18/p4723-li.pdf)
- **NaviX.** Sehgal et al. *NaviX: A Native Vector Index Design for Graph DBMSs With Robust Predicate-Agnostic Search Performance.* PVLDB 18, 2025. [arXiv](https://arxiv.org/abs/2506.23397) · [PVLDB](https://www.vldb.org/pvldb/vol18/p4438-sehgal.pdf)
- **Experimental study.** Li et al. *Attribute Filtering in Approximate Nearest Neighbor Search: An In-depth Experimental Study.* SIGMOD '26 (PACMMOD 3(6)). [arXiv](https://arxiv.org/abs/2508.16263) · [ACM DL](https://dl.acm.org/doi/abs/10.1145/3769763)
- **Curator.** Jin et al. *Curator: Efficient Vector Search with Low-Selectivity Filters.* SIGMOD '26 (accepted, per arXiv). [arXiv](https://arxiv.org/abs/2601.01291)
- **iRangeGraph.** *iRangeGraph: Improvising Range-dedicated Graphs for Range-filtering Nearest Neighbor Search.* PACMMOD 2(6). [ACM DL](https://dl.acm.org/doi/10.1145/3698814)
- **DIGRA.** *DIGRA: A Dynamic Graph Indexing for Approximate Nearest Neighbor Search with Range Filter.* PACMMOD 3(3), Art. 148 (SIGMOD '25). [PDF](https://www1.se.cuhk.edu.hk/~swang/V3mod148-DIGRA.pdf)

Preprints and other sources (not yet peer-reviewed, so cite with care):
- **RACORN.** Kim et al. *RACORN: Robust Predicate-Agnostic Filtered Vector Search under Extreme Selectivity.* arXiv 2026. [arXiv](https://arxiv.org/abs/2607.00768)
- **Learned planner.** Gan et al. *Efficient Filtered-ANN via Learning-based Query Planning.* arXiv 2026. [arXiv](https://arxiv.org/abs/2602.17914)
- **Benchmark study.** Shi et al. *Filtered Approximate Nearest Neighbor Search: A Unified Benchmark and Systematic Experimental Study.* arXiv 2025. [arXiv](https://arxiv.org/abs/2509.07789)
- **Compass.** Ye et al. *Compass: General Filtered Search across Vector and Structured Data.* arXiv 2025. [arXiv](https://arxiv.org/abs/2510.27141)
- **Qdrant blog.** *Filtered Vector Search: What ACORN Fixes, and What Fixes ACORN* (a vendor benchmark). [Qdrant](https://qdrant.tech/articles/filtered-vector-search-acorn/)
- **Survey.** Xie et al., a curated list of filtered vector search papers. [GitHub: Vector-Survey](https://github.com/Xiejiadong/Vector-Survey)

Venues for preprints, and the headline numbers quoted above, come from each paper's arXiv abstract page as of Dec 2026. Check the full papers before quoting numbers in our report.
