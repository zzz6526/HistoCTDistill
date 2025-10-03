from mmengine import METRICS

from mm.metrics.distiller_metric import DistillerMetric


@METRICS.register_module()
class DistillerAccurate(DistillerMetric):

    def __init__(self, n_classes, log_cohort='all', prefix=None, **kwargs):
        self.n_classes = n_classes
        super().__init__(prefix=prefix, log_cohort=log_cohort, **kwargs)

    def log_value(self, outputs, attrs):
        Y_hat = outputs['Y_hat'].item()
        label = attrs['label']
        result = []
        for c in range(self.n_classes):
            count = int(label == c)
            correct = int(label == c and Y_hat == label)
            result.append((correct, count))
        return result

    def calculate_metrics(self, results, mode):
        metrics = {}
        eps = 1e-5
        all_correct = 0
        all_count = 0
        for c in range(self.n_classes):
            correct = sum([result[c][0] for result in results])
            count = sum([result[c][1] for result in results])
            metrics[f'acc_{c}'] = correct / (count + eps)
            all_correct += correct
            all_count += count

        metrics['acc'] = all_correct / (all_count + eps)

        return metrics
