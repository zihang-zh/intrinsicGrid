"""Training of IntrinsicGrid: the trainer, the losses and priors, the materials and the dataset pipelines. The inner
progress bars of data loading, caches and resampling are off in training runs (one progress over all steps,
igrid.config.PROGRESS)."""

import os

os.environ.setdefault('TQDM_DISABLE', '1')
