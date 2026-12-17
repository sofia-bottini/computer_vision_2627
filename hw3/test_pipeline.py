"""Small synthetic tests: no BSDS500 download required."""
import json
import tempfile
from pathlib import Path
import unittest
import numpy as np
from scipy.io import savemat
from PIL import Image
from threadpoolctl import threadpool_limits
from dati import load_image, load_references
from evaluation import mean_iou, boundary_fscore, evaluate
from segmentation import segment, features, METHODS

CFG = json.loads(Path(__file__).with_name('config.json').read_text())


class PipelineTests(unittest.TestCase):
    def test_metrics(self):
        a = np.array([[0, 0, 1, 1], [0, 0, 1, 1]])
        b = 1 - a
        self.assertEqual(mean_iou(a, b), 1)
        self.assertEqual(boundary_fscore(a, b), 1)
        self.assertEqual(evaluate(a, [a, b], 2)['ari'], 1)
        self.assertAlmostEqual(mean_iou(np.zeros_like(a), a), .25)
        self.assertEqual(boundary_fscore(np.zeros_like(a), a), 0)

    def test_data_and_methods(self):
        rng = np.random.default_rng(42)
        im = rng.integers(0, 256, (40, 60, 3), dtype=np.uint8)
        labels = (np.indices((40,60))[1] >= 30).astype(np.int32)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/'groundTruth/train').mkdir(parents=True)
            Image.fromarray(im).save(root/'sample.jpg')
            cells = np.empty((1,2),dtype=object)
            cells[0,0] = {'Segmentation':labels}
            cells[0,1] = {'Segmentation':labels+1}
            savemat(root/'groundTruth/train/sample.mat', {'groundTruth':cells})
            im, size = load_image(root/'sample.jpg', 30)
            refs = load_references(root,'train','sample',size,im.shape[:2])
            self.assertEqual(im.shape, (20,30,3))
            self.assertEqual(len(refs),2)
            self.assertEqual(features(im,0).shape,(600,3))
            self.assertEqual(features(im,.5).shape,(600,5))
            with threadpool_limits(limits=1):
                for method in METHODS:
                    for weight in (0,.5):
                        pred, repairs = segment(im,method,6,weight,CFG)
                        self.assertEqual(pred.shape,im.shape[:2])
                        self.assertEqual(np.unique(pred).size,6)
                        self.assertEqual(pred.tolist(),segment(im,method,6,weight,CFG)[0].tolist())
                        self.assertTrue(all(np.isfinite(list(evaluate(pred,refs,2).values()))))

if __name__ == '__main__': unittest.main()
