# Complex networks

Two computational studies and a configuration-model exercise by Alessandro Neri for *Physics of Complex Networks: Structure and Dynamics*.

## Network robustness

How much spare capacity does a network need after its busiest node fails? On 30 Erdős–Rényi and 30 preferential-attachment graphs, we compare recalculated node betweenness with a rule that also restores the initial total load. At 30% spare capacity, switching to the conserved-load rule takes mean survival from 95.6% to 46.8% on Erdős–Rényi graphs, and from 49.7% to 23.1% on preferential-attachment graphs.

[Notebook](notebooks/network_robustness.ipynb) · [Surviving node counts](results/survival.csv)

<img src="figures/soft_rgg_cascade.webp" width="460" alt="Overloaded edges fail in successive waves on a soft random geometric graph">

The animation shows the edge version on a spatial graph. The busiest edge fails first. Each flash marks a new wave of overloads.

## Italian mobility

How well do gravity and radiation models describe flows between 110 Italian administrative areas? On 3,903 positive inter-area flows, the in-sample log-scale R² is 0.688 for gravity and 0.492 for radiation.

[Notebook](notebooks/italian_mobility.ipynb) · [Data](complex_networks/data/README.md)

<img src="figures/italian_mobility_residuals.png" width="830" alt="Two maps of Italy showing gravity and radiation model residuals for the 500 largest directed inter-area flows">

The arrows show the 500 largest observed flows. Red marks an overestimate and blue an underestimate. The scale gives the ratio of predicted to observed flow.

## Configuration model

Pair a prescribed set of half-edges at random, then measure how removing self-loops and repeated edges changes the degree distribution. [Notebook](notebooks/configuration_model.ipynb)

## Run

With Python 3.10 or later, run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
jupyter lab notebooks
```

Run the numerical tests with `python -m unittest discover -s tests -v`.

To render the figures into `build/`, run the commands below. The MP4 also requires FFmpeg and either graph-tool or the pip animation extra.

```bash
python scripts/plot_mobility.py
python -m pip install -e ".[animation]"
python scripts/render_cascade.py
```

[License](LICENSE) · [Data and media terms](NOTICE)
