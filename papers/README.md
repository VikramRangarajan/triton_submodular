# Literature: GPU-accelerated submodular optimization

PDFs of every paper I could obtain, grouped by what they contribute. The starting point is
Flash Greedy (this repository's reference GPU solver); its own reference list, the baselines named
in its code (MMTok, SCOPE, Selective Annotation), the `ICLR` review discussion (FLoC,
Flash-KMeans, FLASH-MAXSIM) and arXiv/web searches for GPU submodular work were all mined.

There are very few papers that implement a *submodular solver* on the GPU; most of the literature
is CPU-parallel (adaptive rounds, MapReduce, shared memory). Both groups are included, with the GPU
ones first. Each entry gives the file, the title, and why it matters here.

## 1. GPU kernels for submodular selection and IO-aware operators

| file | paper | why it matters |
|---|---|---|
| `flash_greedy.pdf` | *Facility Location Submodular Optimization on GPU for Token Subset Selection* (anonymous, ICLR 2027 submission, under review) | The reference GPU solver this repository reimplements: a persistent cooperative CUDA kernel that tiles the similarity matrix over the SMs, keeps a private coverage vector per SM, evaluates one candidate per SM per iteration and admits several tokens per grid barrier with certified bounds. The PDF was supplied by the author, since OpenReview blocks automated download. |
| `honysz2021_gpu_exemplar_clustering.pdf` | *GPU-Accelerated Optimizer-Aware Evaluation of Submodular Exemplar Clustering* (Honysz, Buschjäger, Morik; arXiv:2101.08763) | The other real GPU submodular evaluator in the literature: it evaluates the exemplar-clustering gain on the GPU while keeping the optimizer's access pattern in mind, reporting up to 72x over multi-threaded CPU and 452x over single-thread CPU with half precision. |
| `honysz2021_exemplar_clustering_industry.pdf` | *Providing Meaningful Data Summarizations Using Exemplar-based Clustering in Industry 4.0* (Honysz et al.; arXiv:2105.12026) | The applied companion of the above, with the same GPU summarization core on injection-molding process data. |
| `toma_token_merge.pdf` | *ToMA: Token Merge with Attention for Diffusion Models* (Lu et al., ICML 2025; arXiv:2509.10918) | Reformulates token merging as submodular optimization and then makes it GPU-friendly with attention-like operations instead of sorting/scatter, i.e. a submodular selection designed around GPU efficiency end to end. |
| `flash_attention.pdf` | *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness* (Dao et al., NeurIPS 2022) | The IO-aware kernel template every solver above follows: tile the matrix over SMs, keep state on chip, minimise HBM traffic. |
| `flash_maxsim.pdf` | *FLASH-MAXSIM: IO-Aware Fused Kernels for Late-Interaction Retrieval* (Pony et al., EMNLP 2026 industry; arXiv:2605.29517) | Fused GPU MAXSIM scoring that avoids materialising the full similarity tensor - the same "the similarity matrix is the whole cost" argument as Flash Greedy. |
| `tilemaxsim.pdf` | *TileMaxSim: Roofline Regimes and Compression Limits for Fused GPU MaxSim Scoring* (Sharma; arXiv:2606.26439) | A roofline analysis of fused GPU MaxSim kernels: which side of the ridge a shape falls on decides whether bandwidth is even the right success metric - useful when interpreting our own "% of peak" numbers. |
| `flash_kmeans.pdf` | *Flash-KMeans: Fast and Memory-Efficient Exact K-Means* (Yang et al.; arXiv:2603.09229) | A sibling IO-aware kernel for a different greedy-style workload (exact k-means on GPU), cited by Flash Greedy as the same design school. |

## 2. GPU submodular selection inside model inference

These are the papers whose PyTorch GPU greedy loops are the practical baselines for a GPU solver.

| file | paper | why it matters |
|---|---|---|
| `mmtok.pdf` | *MMTok: Multimodal Coverage Maximization for Efficient Inference of VLMs* (Dong et al., ICLR 2026) | Coverage/FL selection for vision-token pruning with a GPU JIT kernel; one of the three matrices in Flash Greedy's evaluation. |
| `scope_token_pruning.pdf` | *SCOPE: Saliency-Coverage Oriented Token Pruning for Efficient Multimodal LLMs* (Deng et al., NeurIPS 2025) | Saliency-weighted coverage with a batched GPU greedy; second evaluation matrix. |
| `floc_video_token_compression.pdf` | *FLoC: Facility Location-Based Efficient Visual Token Compression for Long Video Understanding* (Cho et al., ICLR 2026) | Facility-location token compression for long video, i.e. the FL objective applied at scale in an LMM. |
| `selective_annotation.pdf` | *Selective Annotation Makes Language Models Better Few-Shot Learners* (Su et al., ICLR 2023) | Facility-location diverse example selection for in-context learning; its GPU MFL loop is a baseline in Flash Greedy. |
| `h2o_kv_cache.pdf` | *H2O: Heavy-Hitter Oracle for Efficient Generative Inference of LLMs* (Zhang et al., NeurIPS 2023) | KV-cache eviction framed as dynamic submodular maximization inside a GPU serving loop - submodular selection as part of an inference system rather than an offline step. |
| `otprune_token_pruning.pdf` | *OTPrune: Distribution-Aligned Visual Token Pruning via Optimal Transport* (Chen et al., CVPR 2026) | Not submodular, but the adjacent token-selection line (optimal transport instead of submodular coverage) that a reviewer would expect to see compared. |

## 2b. GPU influence maximization (submodular maximization at graph scale)

Influence maximization is monotone submodular, and it is the application where GPU submodular
solvers have been deployed most: reverse-influence sampling turns it into many independent
sketch traversals, which map well onto GPUs.

| file | paper | why it matters |
|---|---|---|
| `gim_gpu_influence_maximization.pdf` | *gIM: GPU Accelerated RIS-based Influence Maximization Algorithm* (arXiv:2009.07325) | Reverse-influence-sampling IM entirely on the GPU, the algorithmic template for the ones below. |
| `difuser_distributed_gpu_influence.pdf` | *DiFuseR: A Distributed Sketch-based Influence Maximization Algorithm for GPUs* (arXiv:2410.14047) | Multi-GPU distributed version of the same idea. |
| `fused_bfs_gpu_traversals.pdf` | *Fused Breadth-First Probabilistic Traversals on Distributed GPU Systems* (arXiv:2311.10201) | The traversal kernel underneath sketch-based IM, fused and distributed across GPUs. |
| `massively_parallel_max_coverage.pdf` | *Massively Parallel Maximum Coverage Revisited* (Bui, Vu; arXiv:2411.11277) | Maximum coverage (the same family as our MaxCoverage) in the massively-parallel model - rounds and memory analysis rather than one GPU, but the closest theory for covering on many processors. |

## 3. Parallel and distributed submodular algorithms (CPU multi-core)

The theory that a GPU implementation borrows from: parallelism measured as adaptive rounds, or as
distributed machines. None of these ship a GPU kernel, but they define the approximation
guarantees a GPU solver must preserve.

| file | paper | why it matters |
|---|---|---|
| `distributed_submodular_maximization.pdf` | *Distributed Submodular Maximization* (Mirzasoleiman, Karbasi, Sarkar, Krause; JMLR 2016) | GreeDi: the canonical distributed greedy, a `(1-1/e)/2`-ish guarantee with two MapReduce rounds. |
| `new_framework_distributed_submodular.pdf` | *A New Framework for Distributed Submodular Maximization* (Barbosa, Ene, Nguyen, Ward; 2016) | RandGreedi, the framework GreedyML builds on. |
| `greedyml.pdf` | *GreedyML: A Parallel Algorithm for Maximizing Constrained Submodular Functions* (Gopal, Ferdous, Maji, Pothen; SEA 2025) | Multi-round accumulation on distributed-memory machines, with BSP analysis. |
| `dash_distributed_parallel.pdf` | *DASH: A Distributed and Parallelizable Algorithm for Size-Constrained Submodular Maximization* (Dey, Chen, Kuhnle; AAAI 2023) | MapReduce with low-adaptivity algorithms rather than sequential greedy. |
| `best_of_both_worlds_parallel.pdf` | *Best of Both Worlds: Practical and Theoretically Optimal Submodular Maximization in Parallel* (Chen, Dey, Kuhnle; NeurIPS 2021) | Near-optimal approximation, adaptivity and query complexity at once; the practical parallel baseline. |
| `practical_parallel_nonmonotone.pdf` | *Practical Parallel Algorithms for Non-Monotone Submodular Maximization* (Cui et al.; 2024) | Low-adaptivity algorithms for knapsack/k-system constraints with experiments. |
| `parallel_submodular_minimization.pdf` | *Parallel Submodular Function Minimization* (Chakrabarty, Graur, Jiang, Sidford; FOCS 2023) | The minimization side, with new query/depth trade-offs. |
| `distributed_parallel_greedy.pdf` | *Distributed Submodular Maximization with Parallel Execution* (Sun, Grimsman, Marden; 2020) | Bounds for parallelizing the greedy across agents. |
| `adaptivity_query_complexity.pdf` | *Submodular Maximization with Nearly Optimal Approximation, Adaptivity and Query Complexity* (Fahrbach, Mirrokni, Zadimoghaddam; SODA 2019) | The adaptive-rounds formulation that later GPU work implicitly measures against. |
| `parallel_double_greedy.pdf` | *A Parallel Double Greedy Algorithm for Submodular Maximization* (Ene, Nguyen, Vladu; 2018) | Parallel double greedy for non-monotone objectives. |
| `lazier_than_lazy_greedy.pdf` | *Lazier Than Lazy Greedy* (Mirzasoleiman, Badanidiyuru, Karbasi, Vondrák, Krause; AAAI 2015) | Stochastic greedy - the other optimizer family implemented in this repository (and the sampling scheme the Triton path mirrors). |
| `coresets_data_efficient_training.pdf` | *Coresets for Data-efficient Training of Machine Learning Models* (Mirzasoleiman, Bilmes, Leskovec; ICML 2020) | Submodular selection applied to training data (CRAIG); a large-scale consumer of a fast solver. |
| `core_set_active_learning.pdf` | *Active Learning for Convolutional Neural Networks: A Core-Set Approach* (Sener, Savarese; ICLR 2018) | k-center greedy, the non-submodular cousin that started the deep-learning subset-selection line. |

## 4. Libraries and background

| file | paper | why it matters |
|---|---|---|
| `submodlib.pdf` | *Submodlib: A Submodular Optimization Library* (Kaushal, Ramakrishnan, Iyer; arXiv:2202.10680) | The CPU C++ library used as this repository's correctness reference (lazy/naive/stochastic greedy over many functions). |
| `apricot.pdf` | *apricot: Submodular Selection for Data Summarization in Python* (Schreiber, Bilmes, Noble; JMLR 2020) | The second reference implementation, pure Python/Numba. |
| `krause_golovin_survey.pdf` | *Submodular Function Maximization* (Krause, Golovin; 2014) | The standard survey of the approximation theory behind every algorithm above. |

## Notes

- **Flash Greedy's own PDF** is the one file supplied by the author; OpenReview (`openreview.net/pdf?id=9E1uuL9NBp`) serves a browser-verification page to automated clients. Its supplementary code is not duplicated here since this repository already contains the reimplementation.
- **Not included** (cited by these papers but not submodular-GPU work): Triton, Numba, CUDA-graph documentation, Stream-K, ColBERT, and the dataset/benchmark papers.
- Also found but paywalled (ACM DL), so not included: cuRipples (ICS 2020), FuseIM (ICS 2024) and *Fast and High-Quality Influence Maximization on Multiple GPUs* (IPDPS 2022).
- The list is complete as of this session's searches; the arXiv API (`export.arxiv.org`) and the ICLR/NeurIPS/AAAI/ACL anthologies were the sources. If a paper is missing, drop the PDF in this directory and add a row.
