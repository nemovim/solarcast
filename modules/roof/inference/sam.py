"""Building-prompted SAM ViT-H roof segmentation on an image mosaic."""
import math
from pathlib import Path
import numpy as np
from affine import Affine
from pyproj import Transformer
from rasterio.features import rasterize
from shapely.geometry import mapping, shape, box
from scipy import ndimage
from shapely.ops import transform
from modules.imagery import relief
from .heuristics import seeds, negatives, select_mask, refine


class SamRoofModel:
    def __init__(self, checkpoint_path, *, device='cuda:0', half=False, points_per_side=16):
        """`half` runs SAM in float16 autocast on CUDA; `points_per_side` sets the body
        segmentation grid of measure_lean."""
        path = Path(checkpoint_path)
        if not path.is_file():
            raise FileNotFoundError(f'SAM checkpoint not found: {path}')
        import torch
        from segment_anything import SamPredictor, sam_model_registry
        # This adapter intentionally supports the original ViT-H architecture only.
        with torch.device('meta'):
            model = sam_model_registry['vit_h'](checkpoint=None)
        state = torch.load(str(path), map_location='cpu', weights_only=True, mmap=True)
        model.load_state_dict(state.get('state_dict', state), strict=True, assign=True)
        model.pixel_mean = torch.tensor([123.675, 116.28, 103.53]).view(3, 1, 1)
        model.pixel_std = torch.tensor([58.395, 57.12, 57.375]).view(3, 1, 1)
        self.predictor = SamPredictor(model.to(device).eval())
        self.points_per_side = points_per_side
        self.half = half and str(device).startswith('cuda')

    def _amp(self):
        import contextlib
        import torch
        return torch.autocast('cuda', dtype=torch.float16) if self.half else contextlib.nullcontext()

    def predict_tile(self, image, affine, features, tile_bounds, latitude):
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError('SAM input must be an RGB uint8 image')
        inverse = ~affine
        to_image = Transformer.from_crs(4326, 3857, always_xy=True).transform
        h, w = image.shape[:2]
        roof_all = np.zeros((h, w), dtype=bool)
        tile = box(*tile_bounds)
        for feature in features:
            geometry = transform(to_image, shape(feature['geometry']))
            if not geometry.is_valid or geometry.is_empty:
                raise ValueError('Invalid building geometry; tile was not marked complete')
            if not geometry.intersects(tile):
                continue
            minx, miny, maxx, maxy = geometry.bounds
            corners = [inverse * (x, y) for x in (minx, maxx) for y in (miny, maxy)]
            if min(p[0] for p in corners) < 0 or max(p[0] for p in corners) > w or min(p[1] for p in corners) < 0 or max(p[1] for p in corners) > h:
                raise ValueError('Building exceeds imagery mosaic; tile was not marked complete')
            left = max(0, math.floor(min(p[0] for p in corners)) - 40)
            right = min(w, math.ceil(max(p[0] for p in corners)) + 40)
            top = max(0, math.floor(min(p[1] for p in corners)) - 40)
            bottom = min(h, math.ceil(max(p[1] for p in corners)) + 40)
            if right <= left or bottom <= top:
                raise ValueError('Invalid building crop; tile was not marked complete')
            crop = image[top:bottom, left:right]
            footprint = rasterize([(mapping(geometry), 1)], out_shape=crop.shape[:2],
                                  transform=affine * Affine.translation(left, top)).astype(bool)
            if not footprint.any():
                raise ValueError('Building footprint is smaller than one pixel; tile was not marked complete')
            positive, negative = seeds(footprint), negatives(footprint)
            points = np.vstack([positive, negative])
            labels = np.r_[np.ones(len(positive)), np.zeros(len(negative))]
            ys, xs = np.nonzero(footprint)
            prompt_box = np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=float)
            self.predictor.set_image(crop)
            masks, scores, _ = self.predictor.predict(point_coords=points.astype(float), point_labels=labels,
                                                       box=prompt_box, multimask_output=True)
            gsd = abs(affine.a) * math.cos(math.radians(latitude))
            roof = refine(select_mask(masks, scores, positive), footprint, crop, positive, gsd)
            if not roof.any():
                raise ValueError('SAM returned an empty roof; tile was not marked complete')
            roof_all[top:bottom, left:right] |= roof
        tile_left, tile_top = inverse * (tile_bounds[0], tile_bounds[3])
        col, row = round(tile_left), round(tile_top)
        if col < 0 or row < 0 or col + 256 > w or row + 256 > h:
            raise ValueError('Tile exceeds imagery mosaic; tile was not marked complete')
        return roof_all[row:row + 256, col:col + 256]

    def _segments(self, crop):
        if not hasattr(self, 'generator'):
            from segment_anything import SamAutomaticMaskGenerator
            self.generator = SamAutomaticMaskGenerator(self.predictor.model, points_per_side=self.points_per_side, points_per_batch=144,
                                                       pred_iou_thresh=0.8, stability_score_thresh=0.88)
        with self._amp():
            return [item['segmentation'] for item in self.generator.generate(crop)]

    @staticmethod
    def _crop(image, affine, geometry, margin):
        """Crop of `image` around footprint `geometry` (EPSG:3857) with its rasterised footprint."""
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError('SAM input must be an RGB uint8 image')
        inverse = ~affine
        h, w = image.shape[:2]
        minx, miny, maxx, maxy = geometry.bounds
        corners = [inverse * (x, y) for x in (minx, maxx) for y in (miny, maxy)]
        left = math.floor(min(p[0] for p in corners)) - margin
        right = math.ceil(max(p[0] for p in corners)) + margin
        top = math.floor(min(p[1] for p in corners)) - margin
        bottom = math.ceil(max(p[1] for p in corners)) + margin
        if left < 0 or top < 0 or right > w or bottom > h:
            raise ValueError('Building exceeds imagery mosaic; tile was not marked complete')
        crop = image[top:bottom, left:right]
        footprint = rasterize([(mapping(geometry), 1)], out_shape=crop.shape[:2],
                              transform=affine * Affine.translation(left, top)).astype(bool)
        if not footprint.any():
            raise ValueError('Building footprint is smaller than one pixel; tile was not marked complete')
        return crop, footprint, (left, top)

    def measure_lean(self, image, affine, geometry, height, latitude):
        """Fit one building's leaning body (see modules.imagery.relief).

        `geometry` is the footprint in EPSG:3857. Returns the lean axis (dx, dy) in image pixels
        with the fit's IoU, or lean None when no SAM segment looks like the building's body.
        """
        resolution = abs(affine.a) * math.cos(math.radians(latitude))
        radius = relief.max_shift_pixels(height, resolution)
        crop, footprint, _ = self._crop(image, affine, geometry, radius + 32)
        fit = relief.fit_sweep(footprint, relief.body_candidates(footprint, self._segments(crop)), radius)
        return {'lean': (fit[1], fit[2]) if fit else None, 'iou': round(float(fit[0]) if fit else 0.0, 3)}

    def roof_at(self, image, affine, geometry, shift, latitude):
        """SAM roof mask prompted by the footprint moved by `shift` image pixels (dx, dy).

        Returns the mask on a crop of `image` and the crop's pixel origin.
        """
        resolution = abs(affine.a) * math.cos(math.radians(latitude))
        margin = int(math.ceil(max(abs(shift[0]), abs(shift[1])))) + 32
        crop, footprint, origin = self._crop(image, affine, geometry, margin)
        moved = relief.shift_array(footprint, *shift)
        if not moved.any():
            moved = footprint
        allowed = ndimage.binary_dilation(moved, iterations=4)
        positive, negative = seeds(moved), negatives(moved)
        points = np.vstack([positive, negative])
        labels = np.r_[np.ones(len(positive)), np.zeros(len(negative))]
        ys, xs = np.nonzero(moved)
        with self._amp():
            self.predictor.set_image(crop)
            masks, scores, _ = self.predictor.predict(point_coords=points.astype(float), point_labels=labels,
                                                       box=np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=float),
                                                       multimask_output=True)
        return refine(select_mask(masks, scores, positive), allowed, crop, positive, resolution), origin
