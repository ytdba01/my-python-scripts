import math

from torch import nn as nn

from util.logconf import logging

# 設置日誌記錄器
log = logging.getLogger(__name__)
# log.setLevel(logging.WARN)
# log.setLevel(logging.INFO)
log.setLevel(logging.DEBUG)


class LunaModel(nn.Module):
    """
    用於 LUNA 數據集結節分類的 3D 卷積神經網絡模型。
    """
    def __init__(self, in_channels=1, conv_channels=8):
        super().__init__()

        # 尾部的 3D 批次標準化層，對輸入進行標準化
        self.tail_batchnorm = nn.BatchNorm3d(1)

        # 四個卷積塊，通道數逐層加倍
        self.block1 = LunaBlock(in_channels, conv_channels)
        self.block2 = LunaBlock(conv_channels, conv_channels * 2)
        self.block3 = LunaBlock(conv_channels * 2, conv_channels * 4)
        self.block4 = LunaBlock(conv_channels * 4, conv_channels * 8)

        # 頭部的全連接層，將展平的特徵映射到 2 個輸出（結節 vs 非結節）
        self.head_linear = nn.Linear(1152, 2)
        # Softmax 層，將輸出轉換為概率
        self.head_softmax = nn.Softmax(dim=1)

        self._init_weights()

    def _init_weights(self):
        """
        初始化模型權重。
        對卷積層和線性層使用 Kaiming (He) 初始化。
        """
        # see also https://github.com/pytorch/pytorch/issues/18182
        for m in self.modules():
            if type(m) in {
                nn.Linear,
                nn.Conv3d,
                nn.Conv2d,
                nn.ConvTranspose2d,
                nn.ConvTranspose3d,
            }:
                nn.init.kaiming_normal_(
                    m.weight.data, a=0, mode='fan_out', nonlinearity='relu',
                )
                if m.bias is not None:
                    fan_in, fan_out = \
                        nn.init._calculate_fan_in_and_fan_out(m.weight.data)
                    bound = 1 / math.sqrt(fan_out)
                    nn.init.normal_(m.bias, -bound, bound)



    def forward(self, input_batch):
        """
        定義模型的前向傳播過程。
        :param input_batch: 輸入的數據批次，形狀為 (batch_size, 1, depth, height, width)
        :return: (logits, probabilities)
        """
        # 應用批次標準化
        bn_output = self.tail_batchnorm(input_batch)

        # 依次通過四個卷積塊
        block_out = self.block1(bn_output)
        block_out = self.block2(block_out)
        block_out = self.block3(block_out)
        block_out = self.block4(block_out)

        # 將卷積塊的輸出展平，以便送入全連接層
        conv_flat = block_out.view(
            block_out.size(0),
            -1,
        )
        # 通過全連接層得到 logits
        linear_output = self.head_linear(conv_flat)

        # 返回 logits 和經過 softmax 處理的概率
        return linear_output, self.head_softmax(linear_output)


class LunaBlock(nn.Module):
    """
    模型的基本構建塊，包含兩個 3D 卷積層和一個最大池化層。
    """
    def __init__(self, in_channels, conv_channels):
        super().__init__()

        # 第一個 3D 卷積層
        self.conv1 = nn.Conv3d(
            in_channels, conv_channels, kernel_size=3, padding=1, bias=True,
        )
        # ReLU 激活函數
        self.relu1 = nn.ReLU(inplace=True)
        # 第二個 3D 卷積層
        self.conv2 = nn.Conv3d(
            conv_channels, conv_channels, kernel_size=3, padding=1, bias=True,
        )
        # ReLU 激活函數
        self.relu2 = nn.ReLU(inplace=True)

        # 3D 最大池化層，用於下採樣
        self.maxpool = nn.MaxPool3d(2, 2)

    def forward(self, input_batch):
        """
        定義卷積塊的前向傳播過程。
        """
        # 輸入 -> conv1 -> relu1 -> conv2 -> relu2
        block_out = self.conv1(input_batch)
        block_out = self.relu1(block_out)
        block_out = self.conv2(block_out)
        block_out = self.relu2(block_out)

        # 應用最大池化並返回結果
        return self.maxpool(block_out)
