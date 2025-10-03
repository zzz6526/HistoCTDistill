from itertools import product

import numpy as np
import torch
from matplotlib import pyplot as plt
from mmengine import METRICS

from mm.metrics.distiller_metric import DistillerMetric
from mm.utils import to_tensor


@METRICS.register_module()
class ConfusionMatrix(DistillerMetric):

    def __init__(self, n_classes, prefix, log_cohort='all', **kwargs):
        self.n_classes = n_classes
        super().__init__(log_cohort=log_cohort, prefix=prefix, **kwargs)

    def log_value(self, outputs, attrs):
        Y_hat = outputs['Y_hat'].item()
        label = attrs['label']
        return Y_hat, label

    def calculate_metrics(self, results, mode):
        if len(results) == 0:
            return {}
        ret = {}
        labels = [result[1] for result in results]
        preds = [result[0] for result in results]

        labels = to_tensor(labels).int()
        preds = to_tensor(preds)

        with torch.no_grad():
            indices = self.n_classes * labels + preds
            matrix = torch.bincount(indices, minlength=self.n_classes ** 2)
            matrix = matrix.reshape(self.n_classes, self.n_classes)
            ret['matrix'] = self.get_figure(matrix)

        return ret

    @staticmethod
    def get_figure(matrix) -> None:
        n_classes = matrix.size(0)
        fig, ax = plt.subplots(figsize=(10, 10))

        im_ = ax.imshow(matrix, interpolation='nearest', cmap='viridis')
        cmap_min, cmap_max = im_.cmap(0), im_.cmap(1.0)

        # attach text to the figure
        text_ = np.empty_like(matrix, dtype=object)
        thresh = (matrix.max() + matrix.min()) / 2.0

        for i, j in product(range(n_classes), range(n_classes)):
            color = cmap_max if matrix[i, j] < thresh else cmap_min
            text_cm = format(matrix[i, j], '.2g')
            text_d = format(matrix[i, j], 'd')
            if len(text_d) < len(text_cm):
                text_cm = text_d
            text_[i, j] = ax.text(j, i, text_cm, ha='center', va='center', color=color, fontsize=17)

        display_labels = np.arange(n_classes)

        # attach color bar to the figure
        fig.colorbar(im_, ax=ax)

        ax.set(
            xticks=np.arange(n_classes),
            yticks=np.arange(n_classes),
            xticklabels=display_labels,
            yticklabels=display_labels,
            ylabel='True label',
            xlabel='Predicted label',
        )
        ax.invert_yaxis()
        ax.xaxis.tick_top()

        ax.set_ylim((n_classes - 0.5, -0.5))
        # Automatically rotate the x labels.
        fig.autofmt_xdate(ha='center')
        return fig
