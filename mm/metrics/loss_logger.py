from typing import Any, Sequence

from mmengine import METRICS
from mmengine.evaluator import BaseMetric

from mm.metrics.metrics_utils import parse_batch


@METRICS.register_module()
class LossLogger(BaseMetric):
    def __init__(self, prefix, log_cohort='all', **kwargs):
        super().__init__(prefix=prefix, **kwargs)
        if isinstance(log_cohort, (list, tuple)):
            log_cohort = [l.upper() for l in log_cohort]
        else:
            log_cohort = [log_cohort.upper()]
        self.log_cohort = log_cohort

    def process(self, data_batch: Any, data_samples: Sequence[dict]) -> None:
        outputs, attrs = parse_batch(data_batch, data_samples)
        if 'ALL' in self.log_cohort or attrs['cohort'].upper() in self.log_cohort:
            log_loss = outputs['log_loss']
            result = {k: v.item() for k, v in log_loss.items()}
            self.results.append(result)

    def compute_metrics(self, results: list) -> dict:
        if len(results) == 0:
            return {}
        _results = {
            k: sum(d[k] for d in results) / len(results)
            for k in results[0].keys()
        }
        return _results

