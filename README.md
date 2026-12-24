# Shared prices

Complete tables of optimal transport costs from a few solved pairs.

The cost of moving one distribution onto another requires the solution of an optimization problem. Shared prices solves this problem for a few pairs of a collection. The prices of the solved pairs give a lower bound and their routes give an upper bound for every other pair, and the position of the cost between the bounds is learned from the solved pairs.

This repository contains the code of the method and of the experiments.

## Installation

Python 3.12 or later on Linux.

```
pip install -r requirements.txt
```

The numerical functions are compiled at the first call, which takes about one minute.

## Example

```
python src/example.py
```

The example computes the costs of all pairs of 40 distributions from 40 solved pairs, without any download, and prints

```
unsolved pairs: 740
mean relative error: 2.06%
costs between their bounds: 740 of 740
```

For new data, use the function `shared_prices` in `src/core.py`.

```python
estimate, lower, upper, library = shared_prices(M, C, pairs)
```

`M` contains one distribution in each row, `C` contains the distances between the places, and `pairs` lists the solved pairs. The first three results are tables with the estimated costs and both bounds of all pairs, and `library` contains the price lists and the route trees.

## Files

| File in `src` | Content |
|---|---|
| `core.py` | shared prices for distances |
| `other_costs.py` | shared prices for the squared and the cubed distance |
| `data.py`, `cielab.py` | download and preparation of all collections |
| `competing_methods.py`, `wormhole.py`, `get_published_code.sh` | competing methods and the published software of four of them |
| `benchmark.py`, `significance.py` | benchmark on 25 collections and paired comparison |
| `analyses.py`, `gap.py` | all other analyses |
| `computing_times.py` | computing times on a single processor core |

## Experiments

```
bash src/get_published_code.sh published_code
python src/wormhole.py
python src/benchmark.py
python src/significance.py
python src/analyses.py theory collection_size certified_neighbors new_distributions powers components parameters groups
python src/analyses.py example rainfall gene_perturbations equal_cells
python src/gap.py
python src/computing_times.py benchmark large grids
```

The scripts write to the folders `data`, `cost_tables` and `results`. The published software of Quadtree and Flowtree uses random shifts, and the optimal prices of a pair can be non-unique. Single values can therefore differ slightly between runs and computers.

## Data

The collections are downloaded from public sources at the first use (about 1.4 GB).

| Collection | Source |
|---|---|
| Digits | https://huggingface.co/datasets/ylecun/mnist |
| Cursive Japanese | https://huggingface.co/datasets/tanganke/kmnist |
| Clothing | https://huggingface.co/datasets/zalando-datasets/fashion_mnist |
| Photo colors | https://huggingface.co/datasets/uoft-cs/cifar10 |
| Shapes | https://huggingface.co/datasets/jxie/modelnet40-2048 |
| News | https://huggingface.co/datasets/SetFit/20_newsgroups |
| Sketches | https://quickdraw.withgoogle.com/data |
| Handwriting, robot walks, gestures | https://www.openml.org (data sets 1501, 1497, 4538) |
| Beijing air, Italian air, gas turbine, house climate, city power, steel plant, household power | https://archive.ics.uci.edu (data sets 381, 360, 551, 374, 849, 851, 235) |
| Small digits | https://archive.ics.uci.edu (data set 80) |
| Tweets | https://github.com/oist/treeOT |
| Gene perturbations | https://zenodo.org/records/13350497 |
| Rainfall | https://psl.noaa.gov/data/gridded/data.gpcp.html |
| Oceanic Niño Index | https://psl.noaa.gov/data/correlation/oni.data |
| Earthquakes | https://earthquake.usgs.gov/fdsnws/event/1 |
| Daily load, road traffic | https://github.com/laiguokun/multivariate-time-series-data |
| Transformer | https://github.com/zhouhaoyi/ETDataset |

The programs `src/competing_methods.py` and `src/wormhole.py` use the published software of other groups, which keeps its own licenses.
