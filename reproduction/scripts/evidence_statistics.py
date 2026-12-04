"""Independent statistical calculations for evidence audits."""
from collections import Counter
import math

from scipy.stats import beta


def binomial_upper(errors, count, delta=.05):
    if not 0 <= errors <= count or not 0 < delta < 1:
        raise ValueError('Invalid binomial count or confidence level')
    if count == 0 or errors == count:
        return 1.0
    return float(beta.ppf(1-delta, errors+1, count-errors))


def wilson_lower(successes, count):
    if not 0 <= successes <= count or count == 0:
        raise ValueError('Wilson interval requires a positive valid denominator')
    z = 1.959963984540054
    p = successes/count
    return (p+z*z/(2*count)-z*math.sqrt(p*(1-p)/count+z*z/(4*count*count)))/(1+z*z/count)


def unique_recall(correct_source_keys, source_keys):
    return len(set(correct_source_keys) & set(source_keys))/len(source_keys) if source_keys else None


def classification_metrics(predictions, truth):
    if len(predictions) != len(truth):
        raise ValueError('Predictions and truth must have equal lengths')
    cm = Counter((bool(p), bool(y)) for p, y in zip(predictions, truth))
    tp, fp, fn, tn = cm[1, 1], cm[1, 0], cm[0, 1], cm[0, 0]
    return {'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
            'precision': tp/(tp+fp) if tp+fp else None,
            'recall': tp/(tp+fn) if tp+fn else None,
            'fpr': fp/(fp+tn) if fp+tn else None,
            'f1': 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None}


def negative_threshold(negative_scores, alpha):
    if not negative_scores or not 0 < alpha < 1:
        raise ValueError('A nonempty negative set and alpha in (0,1) are required')
    ordered = sorted(negative_scores)
    index = min(len(ordered)-1, math.ceil((1-alpha)*len(ordered))-1)
    return math.nextafter(ordered[index], math.inf)
