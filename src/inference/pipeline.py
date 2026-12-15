
from pathlib import Path
from functools import lru_cache
from threading import RLock
import hashlib
import json
import os
import io
import time

import cv2
import faiss
import torch
import numpy as np
import pandas as pd

from PIL import Image, ImageOps
from torch.nn import functional as F

from src.deep.config import CNNConfig
from src.deep.extractor import CNNExtractor


class ArtDetectivePipeline:

    # ========================================================
    # 1. INITIALIZATION
    # ========================================================

    def __init__(
        self,
        root,
        device=None,
        max_side=1600,
        sift_cache_size=128
    ):

        self.root = Path(root)
        self.artifacts = self.root / 'artifacts'

        self.cnn_dir = self.artifacts / 'cnn_v1'
        self.stage8_dir = self.artifacts / 'stage8_v1'

        self.index_dir = self.stage8_dir / 'finetuned'

        self.cache_dir = (
            self.artifacts
            / 'geometry_v1'
            / 'sift_cache_v1'
        )

        self.cache_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.device = torch.device(
            device or (
                'cuda'
                if torch.cuda.is_available()
                else 'cpu'
            )
        )

        self.max_side = max_side

        self.tile_k = 100
        self.n_candidates = 20

        self.lock = RLock()

        cv2.setNumThreads(
            min(4, os.cpu_count() or 1)
        )

        self._load_configuration()
        self._load_gallery()
        self._load_model()
        self._load_index()
        self._load_confidence()
        self._locate_paintings()

        # Geometry configuration

        self.sift = cv2.SIFT_create(
            nfeatures=3000
        )

        self.matcher = cv2.BFMatcher(
            cv2.NORM_L2
        )

        self.clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )

        self.painting = lru_cache(
            maxsize=12
        )(self._read_painting)

        self.gallery_sift = lru_cache(
            maxsize=sift_cache_size
        )(self._gallery_sift)

        print("Art Detective initialized.")
        print("Device:", self.device)
        print("Paintings:", self.gallery.objectID.nunique())
        print("FAISS vectors:", self.index.ntotal)
        print("Confidence threshold:", self.threshold)


    # ========================================================
    # 2. LOAD CONFIGURATION
    # ========================================================

    def _load_configuration(self):

        config_path = (
            self.cnn_dir / 'index_config.json'
        )

        self.config_data = json.loads(
            config_path.read_text()
        )

        self.cfg = CNNConfig(
            **self.config_data['config']
        )

        self.mean = torch.tensor(
            self.cfg.mean
        ).view(3, 1, 1)

        self.std = torch.tensor(
            self.cfg.std
        ).view(3, 1, 1)


    # ========================================================
    # 3. LOAD GALLERY
    # ========================================================

    def _load_gallery(self):

        tiles = pd.read_csv(
            self.cnn_dir / 'tiles.csv',
            dtype={
                'objectID': str,
                'tile_id': str
            }
        )

        self.gallery = (
            tiles.copy()
            .reset_index()
            .rename(
                columns={'index': 'original_row'}
            )
        )

        assert len(self.gallery) == 218799

        self.gallery_ids = set(
            self.gallery.objectID
        )

        assert len(self.gallery_ids) == 667

        manifest = pd.read_csv(
            self.root
            / 'data/queries_compact_v1/manifest.csv',
            dtype={'objectID': str}
        )

        self.hashes = (
            manifest.groupby('objectID')
            .source_sha256
            .first()
            .to_dict()
        )

        assert self.gallery_ids.issubset(
            self.hashes
        )


    # ========================================================
    # 4. LOAD TRAINED CNN
    # ========================================================

    def _load_model(self):

        self.checkpoint = (
            self.stage8_dir / 'best_model.pt'
        )

        if not self.checkpoint.exists():

            raise FileNotFoundError(
                self.checkpoint
            )

        extractor = CNNExtractor(
            config=self.cfg,
            preprocess_fn=None,
            device=str(self.device)
        )

        self.model = extractor.model

        state = torch.load(
            self.checkpoint,
            map_location=self.device,
            weights_only=True
        )

        self.model.load_state_dict(state)

        self.model.to(self.device)

        self.model.eval()

        for parameter in self.model.parameters():

            parameter.requires_grad = False


    # ========================================================
    # 5. LOAD FAISS INDEX
    # ========================================================

    def _load_index(self):

        fingerprint = hashlib.sha256(
            self.checkpoint.read_bytes()
        ).hexdigest()

        signature = hashlib.sha256(
            (
                fingerprint
                + self.gallery.to_csv(index=False)
                + 'resize-area-v1'
            ).encode()
        ).hexdigest()

        saved_signature = (
            self.index_dir / 'signature.txt'
        ).read_text().strip()

        if signature != saved_signature:

            raise ValueError(
                'CNN checkpoint and FAISS index mismatch.'
            )

        self.index = faiss.read_index(
            str(self.index_dir / 'index.faiss')
        )

        assert self.index.ntotal == len(self.gallery)

        assert self.index.d == self.cfg.embedding_dim

        assert (
            self.index.metric_type
            == faiss.METRIC_INNER_PRODUCT
        )


    # ========================================================
    # 6. LOAD CONFIDENCE PARAMETERS
    # ========================================================

    def _load_confidence(self):

        settings = json.loads(
            (
                self.stage8_dir / 'confidence.json'
            ).read_text()
        )

        self.variant = settings['variant']

        self.threshold = float(
            settings['threshold']
        )

        self.alpha = float(
            settings['alpha']
        )

        self.n_ref = int(
            settings['n_ref']
        )

        assert self.variant == 'finetuned'


    # ========================================================
    # 7. LOCATE ORIGINAL PAINTINGS
    # ========================================================

    def _locate_paintings(self):

        image_root = self.root / 'data'

        extensions = {
            '.jpg', '.jpeg', '.png',
            '.webp', '.tif', '.tiff'
        }

        candidates = {}

        for directory, dirs, filenames in os.walk(
            image_root
        ):

            dirs[:] = [
                d for d in dirs
                if not d.startswith('queries')
                and not d.startswith('real_queries')
                and d not in {'tiles', 'tiles_png'}
            ]

            for filename in filenames:

                path = Path(directory) / filename

                if path.suffix.lower() not in extensions:
                    continue

                oid = path.stem

                if oid in self.gallery_ids:

                    candidates.setdefault(
                        oid, []
                    ).append(path)

        self.images = {}

        for oid in sorted(self.gallery_ids):

            for path in candidates.get(oid, []):

                sha = hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()

                if sha == self.hashes[oid]:

                    self.images[oid] = path

                    break

        missing = (
            self.gallery_ids
            - set(self.images)
        )

        if missing:

            raise FileNotFoundError(
                f'Missing original paintings: '
                f'{list(sorted(missing))[:10]}'
            )


    def _read_painting(self, oid):

        image = cv2.imread(
            str(self.images[str(oid)])
        )

        if image is None:

            raise ValueError(
                f'Cannot read painting {oid}'
            )

        return image


    # ========================================================
    # 8. INPUT IMAGE PREPROCESSING
    # ========================================================

    def preprocess(self, image):

        # Supported inputs:
        # path, bytes, PIL Image or BGR ndarray

        if isinstance(image, (str, Path)):

            with Image.open(image) as pil:

                pil = ImageOps.exif_transpose(pil)

                rgb = np.array(
                    pil.convert('RGB')
                )

            bgr = cv2.cvtColor(
                rgb,
                cv2.COLOR_RGB2BGR
            )

        elif isinstance(image, bytes):

            with Image.open(io.BytesIO(image)) as pil:

                pil = ImageOps.exif_transpose(pil)

                rgb = np.array(
                    pil.convert('RGB')
                )

            bgr = cv2.cvtColor(
                rgb,
                cv2.COLOR_RGB2BGR
            )

        elif isinstance(image, Image.Image):

            pil = ImageOps.exif_transpose(image)

            rgb = np.array(
                pil.convert('RGB')
            )

            bgr = cv2.cvtColor(
                rgb,
                cv2.COLOR_RGB2BGR
            )

        elif isinstance(image, np.ndarray):

            bgr = image.copy()

            if bgr.ndim == 2:

                bgr = cv2.cvtColor(
                    bgr,
                    cv2.COLOR_GRAY2BGR
                )

            elif bgr.ndim == 3 and bgr.shape[2] == 4:

                bgr = cv2.cvtColor(
                    bgr,
                    cv2.COLOR_BGRA2BGR
                )

        else:

            raise TypeError(
                'Unsupported image type.'
            )

        if (
            bgr.ndim != 3
            or bgr.shape[2] != 3
            or bgr.size == 0
            or bgr.dtype != np.uint8
        ):

            raise ValueError(
                'Expected a non-empty uint8 image.'
            )

        h, w = bgr.shape[:2]

        if min(h, w) < 8:

            raise ValueError(
                'Image is too small.'
            )

        if self.max_side and max(h, w) > self.max_side:

            scale = self.max_side / max(h, w)

            bgr = cv2.resize(
                bgr,
                (
                    max(1, round(w * scale)),
                    max(1, round(h * scale))
                ),
                interpolation=cv2.INTER_AREA
            )

        return bgr


    # ========================================================
    # 9. CNN TENSOR NORMALIZATION
    # ========================================================

    def tensorize(self, bgr):

        rgb = cv2.cvtColor(
            cv2.resize(
                bgr,
                (
                    self.cfg.image_size,
                    self.cfg.image_size
                ),
                interpolation=cv2.INTER_AREA
            ),
            cv2.COLOR_BGR2RGB
        )

        x = torch.from_numpy(
            rgb.copy()
        ).permute(2, 0, 1).float() / 255.0

        return (
            x - self.mean
        ) / self.std


    # ========================================================
    # 10. CNN EMBEDDING
    # ========================================================

    @torch.inference_mode()
    def embed(self, image):

        x = self.tensorize(image)

        x = x.unsqueeze(0).to(
            self.device
        )

        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.float16,
            enabled=(self.device.type == 'cuda')
        ):

            z = self.model(x)

            if isinstance(z, (tuple, list)):

                z = z[0]

            z = z.flatten(1)

            assert (
                z.shape[1]
                == self.cfg.embedding_dim
            )

            z = F.normalize(
                z.float(),
                dim=1
            )

        return np.ascontiguousarray(
            z.cpu().numpy(),
            dtype=np.float32
        )


    # ========================================================
    # 11. FAISS RETRIEVAL
    # ========================================================

    def retrieve(self, image):

        z = self.embed(image)

        k = min(
            self.tile_k,
            self.index.ntotal
        )

        while True:

            scores, indices = self.index.search(
                z, k
            )

            results = []
            seen = set()

            for score, index in zip(
                scores[0],
                indices[0]
            ):

                if index < 0:
                    continue

                tile = self.gallery.iloc[
                    int(index)
                ]

                oid = str(tile.objectID)

                if oid in seen:
                    continue

                seen.add(oid)

                results.append({

                    'objectID': oid,

                    'similarity': float(score),

                    'tile_id': str(tile.tile_id)

                })

                if len(results) == self.n_candidates:

                    break

            if (
                len(results) >= self.n_candidates
                or k == self.index.ntotal
            ):

                return results

            k = min(
                k * 2,
                self.index.ntotal
            )


    # ========================================================
    # 12. GRAYSCALE + CLAHE + SIFT
    # ========================================================

    def sift_features(self, image, mask=None):

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        gray = self.clahe.apply(gray)

        keypoints, descriptors = (
            self.sift.detectAndCompute(
                gray,
                mask
            )
        )

        xy = np.array(
            [p.pt for p in keypoints],
            dtype=np.float32
        ).reshape(-1, 2)

        if descriptors is None:

            descriptors = np.empty(
                (0, 128),
                dtype=np.float32
            )

        return (
            keypoints,
            xy,
            descriptors.astype(np.float32)
        )


    # ========================================================
    # 13. GALLERY SIFT CACHE
    # ========================================================

    def _gallery_sift(self, oid):

        oid = str(oid)

        path = self.cache_dir / (
            oid
            + '_'
            + self.hashes[oid][:12]
            + '.npz'
        )

        if path.exists():

            with np.load(path) as data:

                return (
                    data['xy'],
                    data['desc'],
                    data['wh'],
                    data['scale']
                )

        image = self.painting(oid)

        h, w = image.shape[:2]

        ratio = min(
            1.0,
            1600 / max(h, w)
        )

        nw = max(1, round(w * ratio))
        nh = max(1, round(h * ratio))

        small = cv2.resize(
            image,
            (nw, nh),
            interpolation=cv2.INTER_AREA
        )

        _, xy, desc = self.sift_features(
            small
        )

        wh = np.array([nw, nh])

        scale = np.array([
            nw / w,
            nh / h
        ])

        temporary = path.with_suffix(
            '.tmp.npz'
        )

        np.savez_compressed(
            temporary,
            xy=xy,
            desc=desc,
            wh=wh,
            scale=scale
        )

        os.replace(
            temporary,
            path
        )

        return xy, desc, wh, scale


    # ========================================================
    # 14. QUERY SIFT
    # ========================================================

    def query_sift(self, image):

        h, w = image.shape[:2]

        keypoints, xy, desc = (
            self.sift_features(image)
        )

        factor = 1

        if len(keypoints) < 25:

            factor = 2

            enlarged = cv2.resize(
                image,
                None,
                fx=2,
                fy=2,
                interpolation=cv2.INTER_CUBIC
            )

            keypoints, xy, desc = (
                self.sift_features(enlarged)
            )

        return (
            xy / factor,
            desc,
            (w, h)
        )


    # ========================================================
    # 15. SIFT MATCHING + RANSAC
    # ========================================================

    def verify(self, features, oid):

        src, qd, (w, h) = features

        dst, gd, wh, scale = (
            self.gallery_sift(oid)
        )

        result = {

            'inliers': 0,

            'valid': False,

            'polygon': None,

            'inlier_ratio': 0.0,

            'matches': 0

        }

        if len(qd) < 4 or len(gd) < 2:

            return result

        # Lowe's ratio test

        good = [

            pair[0]

            for pair in self.matcher.knnMatch(
                qd, gd, k=2
            )

            if len(pair) == 2

            and pair[0].distance
            < 0.75 * pair[1].distance

        ]

        # Unique destination matches

        unique = {}

        for match in sorted(
            good,
            key=lambda m: m.distance
        ):

            unique.setdefault(
                match.trainIdx,
                match
            )

        good = list(unique.values())

        result['matches'] = len(good)

        if len(good) < 4:

            return result

        a = np.float32([
            src[m.queryIdx]
            for m in good
        ])

        b = np.float32([
            dst[m.trainIdx]
            for m in good
        ])

        # Homography estimation

        H, mask = cv2.findHomography(
            a,
            b,
            cv2.RANSAC,
            5.0
        )

        if (
            H is None
            or mask is None
            or not np.isfinite(H).all()
        ):

            return result

        n = int(mask.sum())

        result.update(
            inliers=n,
            inlier_ratio=n / len(good)
        )

        corners = np.float32([

            [0, 0],

            [w - 1, 0],

            [w - 1, h - 1],

            [0, h - 1]

        ])

        polygon = cv2.perspectiveTransform(
            corners[None],
            H
        )[0]

        if (
            not np.isfinite(polygon).all()
            or not cv2.isContourConvex(polygon)
        ):

            return result

        area = abs(
            cv2.contourArea(polygon)
        )

        gw, gh = wh

        if not (
            0.001
            <= area / (gw * gh)
            <= 1.2
        ):

            return result

        rectangle = np.float32([

            [0, 0],

            [gw, 0],

            [gw, gh],

            [0, gh]

        ])

        inside, _ = cv2.intersectConvexConvex(
            polygon,
            rectangle
        )

        if (
            inside / max(area, 1e-8) < 0.65
            or n < 6
            or n / len(good) < 0.25
        ):

            return result

        inlier_mask = mask.ravel() > 0

        result.update(

            valid=True,

            polygon=(
                polygon / scale
            ).tolist(),

            query_points=(
                a[inlier_mask]
            ).tolist(),

            gallery_points=(
                b[inlier_mask] / scale
            ).tolist()

        )

        return result


    # ========================================================
    # 16. GEOMETRIC RE-RANKING
    # ========================================================

    def rerank(self, image, candidates):

        features = self.query_sift(image)

        results = [

            dict(
                candidate,
                **self.verify(
                    features,
                    candidate['objectID']
                )
            )

            for candidate in candidates

        ]

        return sorted(

            results,

            key=lambda r: (

                not r['valid'],

                -r['inliers']
                if r['valid']
                else 0,

                -r['similarity']

            )

        )


    # ========================================================
    # 17. CONFIDENCE SCORE
    # ========================================================

    def score(self, candidate):

        if not candidate:

            return 0.0

        cnn = float(

            np.clip(
                (candidate['similarity'] + 1) / 2,
                0,
                1
            )

        )

        geometry = (

            min(
                candidate.get('inliers', 0)
                / self.n_ref,
                1.0
            )

            if candidate.get('valid', False)

            else 0.0

        )

        return float(

            self.alpha * cnn

            + (1 - self.alpha) * geometry

        )


    # ========================================================
    # 18. COMPLETE INFERENCE PIPELINE
    # ========================================================

    def predict(self, image):

        with self.lock:

            start = time.perf_counter()

            # Step 1: preprocessing

            fragment = self.preprocess(image)

            # Step 2: CNN + FAISS

            candidates = self.retrieve(fragment)

            # Step 3: SIFT + RANSAC

            ranking = self.rerank(
                fragment,
                candidates
            )

            # Step 4: confidence

            for candidate in ranking:

                candidate['confidence'] = (
                    self.score(candidate)
                )

                candidate['image_path'] = str(
                    self.images[
                        candidate['objectID']
                    ]
                )

                candidate['museum_url'] = (

                    'https://www.metmuseum.org/'
                    'art/collection/search/'

                    + candidate['objectID']

                )

            best = ranking[0] if ranking else None

            confidence = self.score(best)

            accepted = bool(

                best is not None

                and confidence >= self.threshold

            )

            if self.device.type == 'cuda':

                torch.cuda.synchronize()

            latency_ms = (

                time.perf_counter() - start

            ) * 1000

            return {

                'accepted': accepted,

                'identified_painting': (
                    best if accepted else None
                ),

                'best_candidate': best,

                'confidence': confidence,

                'threshold': self.threshold,

                'polygon': (
                    best.get('polygon')
                    if accepted else None
                ),

                'top5': ranking[:5],

                'ranking': ranking,

                'latency_ms': latency_ms,

                'input_image': fragment,

                'message': (

                    'Painting identified'

                    if accepted

                    else 'No reliable painting match found'

                )

            }


    # ========================================================
    # 19. VISUALIZATION
    # ========================================================

    def visualize(
        self,
        result,
        save_path=None,
        show=True
    ):

        import matplotlib.pyplot as plt

        fig = plt.figure(
            figsize=(22, 12)
        )

        gs = fig.add_gridspec(
            2, 10,
            height_ratios=[1.3, 1]
        )

        # Input photograph

        ax = fig.add_subplot(gs[0, :5])

        ax.imshow(

            cv2.cvtColor(
                result['input_image'],
                cv2.COLOR_BGR2RGB
            )

        )

        ax.set_title(
            'Input photograph',
            fontsize=15
        )

        ax.axis('off')

        # Identified painting

        ax = fig.add_subplot(gs[0, 5:])

        best = result['best_candidate']

        if best:

            painting = self.painting(
                best['objectID']
            ).copy()

            polygon = result['polygon']

            if polygon is not None:

                cv2.polylines(

                    painting,

                    [
                        np.round(polygon)
                        .astype(np.int32)
                    ],

                    True,

                    (0, 255, 0),

                    max(
                        3,
                        painting.shape[1] // 250
                    )

                )

            ax.imshow(

                cv2.cvtColor(
                    painting,
                    cv2.COLOR_BGR2RGB
                )

            )

            status = (

                'Identified painting'

                if result['accepted']

                else 'Best candidate — rejected'

            )

            ax.set_title(

                f"{status}\n"

                f"ID: {best['objectID']}\n"

                f"Confidence: {result['confidence']:.4f}",

                fontsize=15,

                color=(
                    'green'
                    if result['accepted']
                    else 'darkorange'
                )

            )

        else:

            ax.set_title('No candidate found')

        ax.axis('off')

        # Top-5 artworks

        for i in range(5):

            ax = fig.add_subplot(
                gs[1, i*2:(i+1)*2]
            )

            ax.axis('off')

            if i >= len(result['top5']):

                continue

            candidate = result['top5'][i]

            painting = self.painting(
                candidate['objectID']
            )

            ax.imshow(

                cv2.cvtColor(
                    painting,
                    cv2.COLOR_BGR2RGB
                )

            )

            ax.set_title(

                f"Rank #{i+1}\n"

                f"ID: {candidate['objectID']}\n"

                f"CNN: {candidate['similarity']:.4f}\n"

                f"Inliers: {candidate['inliers']}\n"

                f"Confidence: {candidate['confidence']:.4f}",

                fontsize=11

            )

        fig.suptitle(

            result['message']

            + f" | {result['latency_ms']/1000:.2f} s",

            fontsize=19,

            fontweight='bold'

        )

        plt.tight_layout()

        if save_path is not None:

            fig.savefig(
                save_path,
                dpi=140,
                bbox_inches='tight'
            )

        if show:

            plt.show()

        plt.close(fig)
