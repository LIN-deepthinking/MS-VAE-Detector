import os
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T

class RoadAnomalyDataset(Dataset):
    def __init__(self, root, split='train', image_size=256):
        self.root = root
        self.split = split
        self.image_size = image_size
        self.samples = []

        base = os.path.join(root, split)

        if split == 'train':
            # train mode: 只用正常路面
            normal_dir = os.path.join(base, 'normal')
            for f in os.listdir(normal_dir):
                if f.endswith('.jpg'):
                    self.samples.append((os.path.join(normal_dir, f), 0))  # 0 = normal

        elif split in ('val', 'test'):
            # val/test mode: 正常 + 异常，都带标签
            for cls, label in [('normal', 0), ('abnormal', 1)]:
                cls_dir = os.path.join(base, cls)
                if os.path.exists(cls_dir):
                    for f in os.listdir(cls_dir):
                        if f.endswith('.jpg'):
                            self.samples.append((os.path.join(cls_dir, f), label))

        if split == 'train':
            self.transform = T.Compose([
                T.Resize((image_size, image_size)),
                T.RandomHorizontalFlip(),
                T.ToTensor(),
            ])
        else:
            self.transform = T.Compose([
                T.Resize((image_size, image_size)),
                T.ToTensor(),
            ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')
        img = self.transform(img)
        return img, label
