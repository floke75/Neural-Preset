from datasets.coco import get_loader as get_coco_loader
from datasets.test_data import get_loader as get_test_loader

def get_loader(cfg, phase):
    """Returns a DataLoader for the specified dataset.

    Args:
        cfg (omegaconf.DictConfig): Configuration object.
        phase (str): The dataset split to use ('train', 'val', or 'test').

    Returns:
        torch.utils.data.DataLoader: A DataLoader for the specified dataset.
    """
    if cfg.mode == 'train' and cfg.data.name == 'coco':
        return get_coco_loader(cfg, phase)
    elif cfg.mode == 'test':
        return get_test_loader(cfg, phase)
    else:
        raise NotImplementedError(f"Dataset {cfg.data.name} is not implemented")