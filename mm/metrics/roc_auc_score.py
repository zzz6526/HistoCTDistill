from matplotlib import pyplot as plt
from mmengine import METRICS
from sklearn import metrics

from mm.metrics.distiller_metric import DistillerMetric


@METRICS.register_module()
class ROC_AUC_Score(DistillerMetric):

    def __init__(self, prefix, log_cohort="all", log_figure=True, **kwargs):
        super().__init__(log_cohort=log_cohort, prefix=prefix, **kwargs)
        self.log_figure = log_figure

    def log_value(self, outputs, attrs):
        prob = outputs['prob'].squeeze().tolist()[1]
        label = attrs['label']
        return label, prob

    def calculate_metrics(self, results, mode):
        labels = [result[0] for result in results]
        preds = [result[1] for result in results]
        ret = {}
        if len(labels) != 0:
            fpr, tpr, thresholds = metrics.roc_curve(labels, preds)
            auc = metrics.auc(fpr, tpr)
            ret['auc'] = auc
            if self.log_figure:
                ret['roc'] = self.get_figure(fpr, tpr, thresholds)

        return ret

    @staticmethod
    def get_figure(fpr, tpr, thresholds) -> None:

        fig, ax = plt.subplots(figsize=(10, 10))
        ax.plot(fpr, tpr, label='ROC Curve')
        ax.plot([0, 1], [0, 1], linestyle='--', label='Random Guessing')
        ax.set(
            xlabel='False Positive Rate (FPR)',
            ylabel='True Positive Rate (TPR)',
            title='Receiver Operating Characteristic (ROC) Curve'
        )

        return fig
