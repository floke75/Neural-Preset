import torch, os, sys
import torch.nn as nn
sys.path.insert(1,os.path.abspath('..'))
from models.efficientnet import EfficientNet

class neural_styler(nn.Module):
    """Neural Preset model for color style transfer.

    This class implements the core logic of the Neural Preset model, which learns
    to extract color styles from reference images and apply them to target images.

    Args:
        cfg (omegaconf.DictConfig): Configuration object containing model hyperparameters.
    """
    def __init__(self, cfg):
        """Initializes the neural_styler model.

        Args:
            cfg (omegaconf.DictConfig): Configuration object containing model hyperparameters.
        """
        super(neural_styler, self).__init__()
        self.cfg = cfg
        self.k = cfg.model.k
        self.style_encoder = EfficientNet.from_name(f'{cfg.model.style_encoder}', num_classes=(self.k ** 2)*2)
        self.transform_p = nn.Parameter(torch.rand(3, self.k))
        self.transform_q = nn.Parameter(torch.rand(self.k, 3))

    def get_r_and_d(self, style):
        """Extracts style matrices R and D from a style image.

        Args:
            style (torch.Tensor): A batch of style images with shape (B x 3 x 256 x 256).

        Returns:
            tuple[torch.Tensor, torch.Tensor]: A tuple containing:
                - r (torch.Tensor): The style matrix R of shape (B x k x k).
                - d (torch.Tensor): The style matrix D of shape (B x k x k).
        """
        tmp_matrix = self.style_encoder(style)  # B x (k^2)*2
        
        # split tmp_matrix into r and d (B x k x k matrix each)
        r = tmp_matrix[:, :self.k**2].reshape(-1, self.k, self.k)
        d = tmp_matrix[:, self.k**2:].reshape(-1, self.k, self.k)

        return r, d
        

    def forward(self, content, style):
        """Applies the color style from the style image to the content image.

        Args:
            content (torch.Tensor): A batch of content images with shape (B x 3 x H x W).
            style (torch.Tensor): A batch of style images with shape (B x 3 x 256 x 256).

        Returns:
            tuple[torch.Tensor, torch.Tensor]: A tuple containing:
                - whitened_content (torch.Tensor): The content image after style whitening,
                  with shape (B x 3 x H x W).
                - colored_content (torch.Tensor): The final stylized image, with shape
                  (B x 3 x H x W).
        """

        # batch-specific style whitening/coloring matrix (B x k x k matrix)
        r_c, d_c = self.get_r_and_d(content)
        r_s, d_s = self.get_r_and_d(style)

        # calculate whitening transform matrix & coloring transform matrix
        transform_z = torch.matmul(torch.matmul(self.transform_p, d_c), self.transform_q)   # B x 3 x 3
        transform_y = torch.matmul(torch.matmul(self.transform_p, r_s), self.transform_q)   # B x 3 x 3

        # apply whitening transform matrix & coloring transform matrix to content image
        whitened_content = torch.bmm(transform_z, content.reshape(-1, 3, content.shape[2]*content.shape[3]))  # B x 3 x (H*W)
        colored_content = torch.bmm(transform_y, whitened_content).reshape(-1, 3, content.shape[2], content.shape[3])  # B x 3 x H x W

        return whitened_content.reshape(-1, 3, content.shape[2], content.shape[3]), colored_content