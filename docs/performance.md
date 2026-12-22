# Search and inference measurements

These measurements come from two separate CS426 experiments. The Windows test measured image matching. The Colab test measured face preprocessing and inference on already prepared crops.

## Windows MPI search

The experiment used four query images and 80 simulated candidates. Each row reports the median of three trials. All workers used SHA-256 and the same 60% perceptual similarity rule.

| Execution | Search time | Candidates/s | Time including launch |
| --- | ---: | ---: | ---: |
| Serial | 251.4 ms | 318.2 | — |
| 1 MPI rank | 319.3 ms | 250.5 | 846 ms |
| 2 MPI ranks | 195.6 ms | 409.1 | 718 ms |
| 4 MPI ranks | 144.7 ms | 552.7 | 697 ms |

Four ranks cut the timed search from 319.3 ms to 144.7 ms compared with one MPI rank. Launching the workers changed the practical result. At this small workload, even the fastest MPI run took longer end to end than the serial search.

To try a local comparison, install the MPI runtime and `mpi4py`, activate the virtual environment and run the [benchmark driver](../scripts/bench_mpi.py).

```bash
python scripts/bench_mpi.py --ranks 1,2,4 --queries 4 --trials 3
```

The driver creates its own candidate set and writes CSV, JSON and Markdown files under the wallet's `benchmarks/` directory. Check the reported transport and candidate count when comparing runs. Without MPI the multi-worker measurements describe a process pool.

## Colab Tesla T4

The archived experiment used seven face crops from two reference images, a two-thread CPU baseline and five paired trials. Timings below are medians per batch.

| Stage | CPU | Tesla T4 |
| --- | ---: | ---: |
| SBI inference | 3,020.26 ms | 108.20 ms |
| Preprocessing, transfers and inference | 4,251.79 ms | 123.56 ms |

The timing excludes face detection, cropping, model loading and GPU warm-up. It measures throughput on those inputs. It cannot establish detector accuracy or predict total scan time.

The [T4 notebook](../colab/SecureDigitalWalletCS426_T4_Completion.ipynb) records the experiment procedure. Its original submission bundle, images, model weights and run logs are outside the public repository. Use only authorized inputs when preparing a new experiment. Never upload a live wallet or provider credentials to a notebook runtime.
