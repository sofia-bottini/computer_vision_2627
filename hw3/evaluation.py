import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics.cluster import contingency_matrix
from scipy.ndimage import distance_transform_edt
from skimage.segmentation import find_boundaries
from sklearn.metrics import adjusted_rand_score

def mean_iou(pred, ref):
    overlap = contingency_matrix(pred.ravel(),
                                 ref.ravel()
                                 ).astype(float)
    union = overlap.sum(axis=1, keepdims=True) + overlap.sum(axis=0, keepdims=True) - overlap

    iou=np.divide(overlap,
                  union,
                  out=np.zeros_like(overlap),
                  where=union > 0)
    rows, cols = linear_sum_assignment(iou,
                                       maximize=True)
    sum_iou = iou[rows, cols].sum()
    mean_iou=np.divide(sum_iou,
                       max(iou.shape),
                       out=np.zeros_like(sum_iou),
                       where=max(iou.shape) > 0)
    return float(sum_iou / max(iou.shape))

# quanto i bordi delle regioni sono vicini ai bordi disegnati dall'essere umano, con una tolleranza di 2 pixel.
def boundary_fscore(pred, ref, tolerance=2):
    p = find_boundaries(pred, connectivity=1, mode="inner")
    r = find_boundaries(ref, connectivity=1, mode="inner")
    if not p.any() and not r.any():
        return 1.0
    elif not p.any() or not r.any():
        return 0.0
    precision = np.mean(distance_transform_edt(~r)[p] <= tolerance)
    recall = np.mean(distance_transform_edt(~p)[r] <= tolerance)

    if recall+precision==0:
        return 0.0

    return float((2*precision*recall)/(precision+recall))

def evaluate(pred, references, tolerance):
    values=[]
    for r in references:
        values.append([mean_iou(pred, r),
                       adjusted_rand_score(pred.ravel(),
                                           r.ravel()),
                                           boundary_fscore(pred, r,tolerance)])
    mean=np.mean(values, axis=0).tolist()

    return dict(zip(("miou", "ari", "boundary_f"), mean))