Fontify 默认数据集
=================

后续 Fontify 新实验统一使用 ``fontdata_runb_reviewed/``。Git 只跟踪运行读取的 40 个数据集 JSON，包括训练与验证清单、固定配对、COCO 标注、缓存索引与元数据。
新机器检出代码后还需将对应的图片、NPY 掩码和 NPZ 缓存放到清单中指定的相对路径，本地及当前训练服务器已经具备这些文件。
``fontdata_example/`` 是历史制备和复现实验用目录。回看旧模型时以该次运行记录的数据和标定为准。

* 训练清单为 ``train_json_dual_complete/train_dual.json``，共 1,073 条。其中 617 条双标注、263 条仅有笔法、193 条仅有结体。
* 验证使用 ``val_json_clean_v2/`` 和 ``val_pairs_fixed_clean.json`` 的原配对与次序，共 229 对，含笔法 133 对及结体 96 对。
* ``font/`` 和 ``ttf/`` 包含本次用到的原扫描、去噪 GT、COCO 区域标注、掩码及电脑字 PNG。``dual_targets_complete/`` 是对应的目标缓存。
* 图像裁定在 ``tools/runb_glyph_review.json``。更新数据时按原扫描核对训练目标、随机参考池及固定验证两端。
* 新实验使用与当前清单、配对和缓存摘要相符的标定。历史 240 对的统计保留原口径，不与这 229 对的成绩混用。
