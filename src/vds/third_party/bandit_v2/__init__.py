"""BandIt v2: 台詞、音楽、効果音の 3 つに分ける映画やドラマ向けの音源分離モデル。

モデルのコードは ZFTurbo/Music-Source-Separation-Training の models/bandit_v2 から取り込んだ。
元の実装は kwatcharasupat/bandit-v2 で、論文は "Remastering Divide and Remaster: A Cinematic Audio
Source Separation Dataset with Multilingual Support" (Watcharasupat, Wu, Orife, 2024)。
推論だけに使うので、pytorch_lightning への依存を外した以外は手を加えていない。
ライセンスは同じフォルダの LICENSE を参照。重みは Zenodo の record 12701995 で CC BY-SA 4.0。
"""

from .bandit import Bandit

__all__ = ["Bandit"]
