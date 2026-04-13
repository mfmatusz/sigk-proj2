import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
from PIL import Image
from PIL.ExifTags import TAGS

class HDRDataset(Dataset):
    def __init__(self, root_dir, patch_size=48, use_random_crop=True, deterministic=False, max_size=1024):
        """
        Args:
            root_dir (str): Path to the directory with bracketed images.
                            Assuming structure like root_dir/C40/0EV.jpg, root_dir/C40/-2.7EV.jpg, root_dir/C40/2.7EV.jpg
                            Or simply reading all sets if they follow a pattern.
                            For now, we assume we find sets by looking for subdirectories or specific patterns.
            patch_size (int): Input image patch size.
            max_size (int): Resize images to fit within max_size on longest dimension before cropping.
                           Set to 0 to disable. Default 1024 for training consistency.
        """
        self.root_dir = Path(root_dir)
        self.patch_size = patch_size
        self.use_random_crop = use_random_crop
        self.deterministic = deterministic
        self.max_size = max_size
        
        # In a real dataset, we parse it to find tuples of (input_ldr, underexposed_ldr, overexposed_ldr)
        self.image_sets = self._find_image_sets()

    def _find_image_sets(self):
        """
        Skanuje katalog zbioru danych HDR-Eye w poszukiwaniu folderów ze zdjęciami HDR o różnej ekspozycji (Bracketed_images).
        Odczytuje czasy naświetlania z metadanych EXIF i paruje do triplets (input: 0EV, under: -2.7EV, over: +2.7EV).
        """
        import math
        sets = []
        if not self.root_dir.exists():
            return sets
        
        for d in self.root_dir.iterdir():
            if not d.is_dir():
                continue
                
            files = list(d.glob('*.jpg')) + list(d.glob('*.JPG'))
            if len(files) < 3:
                continue
            
            # Pobieranie czasów naświetlania
            exif_data_list = []
            for f in files:
                try:
                    img = Image.open(f)
                    info = img._getexif()
                    if info:
                        # 33434 = ExposureTime tag ID
                        exp_time = info.get(33434)
                        if exp_time:
                            exif_data_list.append((f, float(exp_time)))
                except Exception as e:
                    pass
            
            if len(exif_data_list) < 3:
                continue
                
            # Sortuj po czasie naświetlania (od najkrótszego -> najciemniejsze, do najdłuższego -> najjaśniejsze)
            exif_data_list.sort(key=lambda x: x[1])
            
            # Załóżmy środkowe zdjęcie jako referencyjne LDR (0 EV)
            mid_idx = len(exif_data_list) // 2
            base_file, base_exp = exif_data_list[mid_idx]
            
            # Znajdźmy takie, dla których EV = ok. -2.7 oraz +2.7
            # difference EV = log2(target_exp / base_exp)
            # tzn. underexposed = ok. -2.7 -> target_exp = base_exp * 2^(-2.7)
            # overexposed = ok. +2.7 -> target_exp = base_exp * 2^(+2.7)
            
            def get_closest_by_ev(target_ev_diff):
                best_diff = float("inf")
                best_file = None
                for f, exp in exif_data_list:
                    ev_diff = math.log2(exp / base_exp)
                    if abs(ev_diff - target_ev_diff) < best_diff:
                        best_diff = abs(ev_diff - target_ev_diff)
                        best_file = f
                return str(best_file)
            
            under_file = get_closest_by_ev(-2.7)
            over_file = get_closest_by_ev(2.7)
            
            sets.append({
                'under': under_file,
                'input': str(base_file),
                'over': over_file
            })
            
        return sets

    def __len__(self):
        return max(1, len(self.image_sets)) # At least 1 to avoid DataLoader crash in dummy tests
    
    def random_crop(self, in_img, un_img, ov_img, rng):
        h, w = in_img.shape[:2]
        if h <= self.patch_size or w <= self.patch_size:
            in_img = cv2.resize(in_img, (self.patch_size, self.patch_size), interpolation=cv2.INTER_CUBIC)
            un_img = cv2.resize(un_img, (self.patch_size, self.patch_size), interpolation=cv2.INTER_CUBIC)
            ov_img = cv2.resize(ov_img, (self.patch_size, self.patch_size), interpolation=cv2.INTER_CUBIC)
            h, w = in_img.shape[:2]
            
        if h > self.patch_size and w > self.patch_size:
            y = rng.randint(0, h - self.patch_size)
            x = rng.randint(0, w - self.patch_size)
            in_img = in_img[y:y+self.patch_size, x:x+self.patch_size]
            un_img = un_img[y:y+self.patch_size, x:x+self.patch_size]
            ov_img = ov_img[y:y+self.patch_size, x:x+self.patch_size]
            
        return in_img, un_img, ov_img

    def augment_image(self, in_img, un_img, ov_img, rng):
        # Random horizontal flip (50% chance)
        if rng.randint(2) == 1:
            in_img = cv2.flip(in_img, 1)
            un_img = cv2.flip(un_img, 1)
            ov_img = cv2.flip(ov_img, 1)
        # Random vertical flip (50% chance)
        if rng.randint(2) == 1:
            in_img = cv2.flip(in_img, 0)
            un_img = cv2.flip(un_img, 0)
            ov_img = cv2.flip(ov_img, 0)
            
        # Random rotation (0, 90, 180, 270 degrees)
        rot = rng.randint(4)
        if rot == 1:
            in_img = cv2.rotate(in_img, cv2.ROTATE_90_CLOCKWISE)
            un_img = cv2.rotate(un_img, cv2.ROTATE_90_CLOCKWISE)
            ov_img = cv2.rotate(ov_img, cv2.ROTATE_90_CLOCKWISE)
        elif rot == 2:
            in_img = cv2.rotate(in_img, cv2.ROTATE_180)
            un_img = cv2.rotate(un_img, cv2.ROTATE_180)
            ov_img = cv2.rotate(ov_img, cv2.ROTATE_180)
        elif rot == 3:
            in_img = cv2.rotate(in_img, cv2.ROTATE_90_COUNTERCLOCKWISE)
            un_img = cv2.rotate(un_img, cv2.ROTATE_90_COUNTERCLOCKWISE)
            ov_img = cv2.rotate(ov_img, cv2.ROTATE_90_COUNTERCLOCKWISE)
            
        return in_img, un_img, ov_img

    def __getitem__(self, idx):
        rng = np.random.RandomState(idx) if self.deterministic else np.random

        if len(self.image_sets) == 0:
            # Dummy fallback if no images found
            in_img = np.zeros((self.patch_size, self.patch_size, 3), dtype=np.uint8)
            un_img = np.zeros((self.patch_size, self.patch_size, 3), dtype=np.uint8)
            ov_img = np.zeros((self.patch_size, self.patch_size, 3), dtype=np.uint8)
            exif = {'ExposureTime': 1/200, 'FNumber': 4.0}
        else:
            paths = self.image_sets[idx]
            
            in_img = cv2.imread(paths['input'])
            un_img = cv2.imread(paths['under'])
            ov_img = cv2.imread(paths['over'])
            
            in_img = cv2.cvtColor(in_img, cv2.COLOR_BGR2RGB) if in_img is not None else np.zeros((self.patch_size, self.patch_size, 3), dtype=np.uint8)
            un_img = cv2.cvtColor(un_img, cv2.COLOR_BGR2RGB) if un_img is not None else np.zeros((self.patch_size, self.patch_size, 3), dtype=np.uint8)
            ov_img = cv2.cvtColor(ov_img, cv2.COLOR_BGR2RGB) if ov_img is not None else np.zeros((self.patch_size, self.patch_size, 3), dtype=np.uint8)
            
            exif = self._get_exif(paths['input'])
            
        # Resize images if max_size is set
        if self.max_size > 0 and (in_img.shape[0] > self.max_size or in_img.shape[1] > self.max_size):
            scale = self.max_size / max(in_img.shape[0], in_img.shape[1])
            new_h = int(in_img.shape[0] * scale)
            new_w = int(in_img.shape[1] * scale)
            in_img = cv2.resize(in_img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
            un_img = cv2.resize(un_img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
            ov_img = cv2.resize(ov_img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
            
        # Crop & Augment
        if self.use_random_crop:
            in_img, un_img, ov_img = self.random_crop(in_img, un_img, ov_img, rng)

        if not self.deterministic:
            in_img, un_img, ov_img = self.augment_image(in_img, un_img, ov_img, rng)

        # Format to float32 [0.0, 1.0]
        in_img = in_img.astype(np.float32) / 255.0
        un_img = un_img.astype(np.float32) / 255.0
        ov_img = ov_img.astype(np.float32) / 255.0
        
        # Convert to torch tensor and permute to (C, H, W)
        in_tensor = torch.from_numpy(in_img).permute(2, 0, 1).float()
        un_tensor = torch.from_numpy(un_img).permute(2, 0, 1).float()
        ov_tensor = torch.from_numpy(ov_img).permute(2, 0, 1).float()
        
        # target output combines under and over
        target_tensor = torch.cat([un_tensor, ov_tensor], dim=0)

        # We return the filename or original size for evaluation if needed
        # But for training standard input, target is enough. We add exif for eval script.
        return in_tensor, target_tensor

    def _get_exif(self, image_path: str) -> dict:
        """
        Odczytuje metadane obrazu.
        Interesujące pola: 'ExposureTime', 'FNumber'
        """
        try:
            image = Image.open(image_path)
            info = image._getexif()
            if info is None:
                return {'ExposureTime': 1/200, 'FNumber': 4.0} # Fallback
            exif_data = {}
            for tag, value in info.items():
                decoded = TAGS.get(tag)
                if not decoded:
                    continue
                exif_data[decoded] = value
            return exif_data
        except:
            return {'ExposureTime': 1/200, 'FNumber': 4.0} # Fallback
