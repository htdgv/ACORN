# Running ACORN locally

This guide gets you from a fresh clone to a working ACORN hybrid search run on SIFT data (vectors plus a structured attribute filter). It was tested on 2026-12-24 on Ubuntu 24.04 (g++ 13.3, cmake 3.28, 16 cores, 62 GB RAM).

The top-level `README.md` is not enough on its own. Three of its steps are wrong or missing (see [Where the README is wrong](#where-the-readme-is-wrong)), and this guide includes the fixes.

---

## 1. Prerequisites

You only need standard system packages. No conda env is required.

| Need | Check with | Ubuntu package (if missing) |
|---|---|---|
| CMake ≥ 3.17 | `cmake --version` | `cmake` |
| C++ compiler with OpenMP | `g++ --version` | `build-essential` (libgomp ships with gcc) |
| BLAS + LAPACK | `ldconfig -p \| grep -E "libblas\|liblapack"` | `libopenblas-dev` or `libblas-dev liblapack-dev` |
| zlib headers | `ls /usr/include/zlib.h` | `zlib1g-dev` |
| Python 3 + numpy (data prep only) | `python3 -c "import numpy"` | `python3-numpy`, or any conda env with numpy |
| Internet access | | CMake downloads nlohmann_json and googletest on first configure |

If you can't install system packages, a conda env works too:
`conda create -n acorn -c conda-forge cmake cxx-compiler openblas zlib numpy`.

## 2. Build

From the repo root:

```bash
cmake -DFAISS_ENABLE_GPU=OFF -DFAISS_ENABLE_PYTHON=OFF -DBUILD_TESTING=ON \
      -DBUILD_SHARED_LIBS=ON -DCMAKE_BUILD_TYPE=Release -B build
make -C build -j$(nproc) faiss          # ~1 min on 16 cores -> build/faiss/libfaiss.so
make -C build -j$(nproc) test_acorn     # the ACORN demo     -> build/demos/test_acorn
```

> **Needs the CMake fix.** Upstream `CMakeLists.txt` fails at the configure step with
> `Target "faiss" INTERFACE_INCLUDE_DIRECTORIES property contains path ... which is prefixed in the build directory`.
> Our repo already has the one-line fix (line 80):
> ```cmake
> target_include_directories(faiss PUBLIC $<BUILD_INTERFACE:${nlohmann_json_SOURCE_DIR}/include>)
> ```

The first configure can take a few minutes because it git-clones nlohmann_json.

Use `-j$(nproc)` rather than the README's bare `-j`, which starts unlimited parallel jobs and can run the machine out of RAM.

## 3. Get the data

`test_acorn` uses paths relative to the directory you run it from. Run it from `build/demos/`, so all data and outputs stay inside `build/`, which is easy to delete and not committed.

It expects this layout:

```
build/demos/
├── Datasets/sift1M/sift_base.fvecs      # 1M x 128 base vectors
├── Datasets/sift1M/sift_query.fvecs     # 10k query vectors
├── testing_data/sift_attr.json          # one int attribute per base vector
├── testing_data/sift_gt_5.json          # filtered ground truth (10 ids per query)
└── tmp/sift1M_test/                     # the demo writes its indexes here
```

### 3a. SIFT1M vectors (~160 MB download, ~570 MB extracted)

```bash
cd build/demos
mkdir -p Datasets tmp/sift1M_test
curl -o Datasets/sift.tar.gz ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz
tar -xzf Datasets/sift.tar.gz -C Datasets && mv Datasets/sift Datasets/sift1M && rm Datasets/sift.tar.gz
```

### 3b. Attributes and filtered ground truth

These files are not shipped with the repo, so you generate them. Save the script below as `make_sift_test_data.py` anywhere and run it from `build/demos/`:

```bash
python3 /path/to/make_sift_test_data.py 100000 12   # <N> <gamma>
```

It gives every base vector a random attribute in `1..gamma` with a fixed seed. It then computes the exact top-10 neighbours among the first `N` base vectors whose attribute is 5, because in `sift1M_test` mode every query filters on `attr == 5`. Re-run it whenever you change `N`.

```python
import json, os, sys
import numpy as np

def read_fvecs(path):
    raw = np.fromfile(path, dtype=np.int32)
    return raw.reshape(-1, raw[0] + 1)[:, 1:].view(np.float32)

N = int(sys.argv[1]); gamma = int(sys.argv[2]) if len(sys.argv) > 2 else 12
k, query_attr = 10, 5
xb = read_fvecs("Datasets/sift1M/sift_base.fvecs")
xq = read_fvecs("Datasets/sift1M/sift_query.fvecs")
attrs = np.random.default_rng(0).integers(1, gamma + 1, size=len(xb))
ids = np.where(attrs[:N] == query_attr)[0]
sub = xb[ids]
d2 = (xq ** 2).sum(1)[:, None] - 2 * xq @ sub.T + (sub ** 2).sum(1)[None, :]
gt = ids[np.argsort(d2, axis=1)[:, :k]]
os.makedirs("testing_data", exist_ok=True)
json.dump(attrs.tolist(), open("testing_data/sift_attr.json", "w"))
json.dump(gt.reshape(-1).tolist(), open("testing_data/sift_gt_5.json", "w"))
print(f"N={N}: {len(ids)} vectors pass the filter (selectivity {len(ids)/N:.3f})")
```

## 4. Run

```bash
cd build/demos
./test_acorn 100000 12 sift1M_test 32 64
#            <N>    <gamma> <dataset> <M> <M_beta>
```

- Use the five positional arguments shown. The program's usage message also lists `[<assignment_type>] [<alpha>]`, but it never parses them.
- `dataset` must be `sift1M_test` for this setup. The other values (`sift1M`, `sift1B`, `tripclick`, `paper`) need data files from the authors that aren't public in this repo.
- Keep `N ≥ 10000`, the number of queries, because the query-attribute array has length `N`.
- **Memory:** the demo builds a dense filter bitmap of `nq × N` bytes. That's 1 GB at N=100k and 10 GB at N=1M.

What it does:
1. Builds three indexes: plain HNSW, ACORN-γ (`gamma`, `M_beta`) and ACORN-1.
2. Writes them to `tmp/sift1M_test/`.
3. Runs the 10k queries: HNSW without a filter, then ACORN-γ with the filter `attr == 5`.
4. Prints the first 5 results and the distance-computation counts.

Note that `test_acorn` builds ACORN-1 but doesn't search it.

### Expected output (N=100k, γ=12, M=32, M_β=64)

```
[4.0 s]  Vectors added to base index           # HNSW build
[42.2 s] Vectors added to hybrid index         # ACORN-gamma build (the slow part)
[44.5 s] Vectors added to hybrid index with gamma=1
...
HNSW  (no filter):    Query time ≈ 0.23 s for 10k queries, ~530 dist comps/query
ACORN (attr == 5):    Query time ≈ 0.21 s for 10k queries, ~438 dist comps/query
[46.8 s] -----DONE-----
```

Total wall time was about 47 s, with about 1.3 GB peak RAM. On the 5 printed queries, every ACORN result passed the filter, and recall@10 against the exact filtered ground truth was 0.9–1.0.

## 5. Unit tests (optional)

```bash
make -C build -j$(nproc) faiss_test
cd build && OMP_NUM_THREADS=1 ctest -j$(nproc) --output-on-failure
```

These are the inherited FAISS C++ tests. None of them exercise ACORN. On our test machine all 85 passed in about 76 s.

Set `OMP_NUM_THREADS=1` for the test run. Without it, every test starts one OpenMP thread per core while `ctest -j` also runs tests in parallel. That oversubscribes the CPU, and our first run took over 50 minutes without finishing.

## 6. Cleanup

Everything lives in `build/`, about 1.2 GB with the dataset. Delete it with `rm -rf build`.

---

## Where the README is wrong

| README says | Reality |
|---|---|
| `cmake ... -B build` just works | Configure fails on the nlohmann_json include path; needs the `$<BUILD_INTERFACE:...>` fix above. |
| `faiss::IndexACORNFlat acorn_gamma(d, M, gamma, M_beta);` | The real constructor needs the metadata vector: `IndexACORNFlat(d, M, gamma, metadata, M_beta)` (see `faiss/IndexACORN.h:133`). The README snippet won't compile. |
| `make -C build -j faiss` is the whole story | It builds only the library. You also need `make test_acorn`, the SIFT1M download and the attribute/ground-truth JSON files. None of that is documented. |
| (not mentioned) | `test_acorn`'s usage string doesn't match the arguments it actually parses. |
