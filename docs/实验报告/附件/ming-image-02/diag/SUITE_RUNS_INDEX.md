# 32 例用例集 · 按运行次序存档

每个目录里是用例名命名的 **软链**（指回 `../<prefix>_<case>.png` 原图，不占空间）。
prompt 原文与人工检查项见 `../../h3i_prompts.json`（来自仓库 `bench/h3i-lora-kook/cases.py`）。

## 01_ming-image_sp2-8step-tc0.4

- 张数：**32**
- 条件：Ming-Image-0.2-Design · 4卡 stage0 TP2 + stage1 Ulysses SP2 · 8步 · TeaCache rel_l1_thresh=0.4 · VAE tiling · 2048² · seed42

## 02_minimax-h3-image_maas

- 张数：**32**
- 条件：MiniMax-H3-Image · MaaS 托管 (maas.ovaijisuan.com) · size=2048x2048 · 同 32 条 prompt

## 03_ming-image_recommended_rerun

- 张数：**32**
- 条件：Ming-Image-0.2-Design · 旧推荐档复跑（8步+TC+tile，与 01 逐字节相同；后发现有重影/多指）

## 04_ming-image_8step_noTC_notile

- 张数：**32**
- 条件：Ming-Image-0.2-Design · 8步 · 无 TeaCache · 无 VAE tiling · 2048² · seed42

## 05_ming-image_12step_noTC_notile

- 张数：**32**
- 条件：Ming-Image-0.2-Design · **12 步（官方步数）** · 同一并行/无TC/无tiling 配置 · 2048² · seed42

## 用例分类

- **other**（5）：`o01_animal_cat`、`o02_animal_dog_running`、`o03_action_sports`、`o04_macro_texture`、`o05_infographic_chart`
- **portrait**（6）：`p01_portrait_west_female`、`p02_portrait_east_male`、`p03_portrait_group_3`、`p04_portrait_child`、`p05_portrait_elderly_man`、`p06_portrait_hands_closeup`
- **product**（4）：`c01_product_earbuds`、`c02_product_perfume`、`c03_product_sneaker`、`c04_product_food`
- **scene**（4）：`e01_scene_architecture`、`e02_scene_interior`、`e03_scene_city_night`、`e04_scene_landscape`
- **style**（6）：`s01_style_watercolor`、`s02_style_cyberpunk`、`s03_style_ink_wash`、`s04_style_film_grain`、`s05_style_3d_render`、`s06_style_flat_vector`
- **text**（7）：`t01_text_poster_headline`、`t02_text_product_label`、`t03_text_ui_screen`、`t04_text_street_sign`、`t05_text_book_cover`、`t06_text_math_formula`、`t07_text_chinese_sign`

## 说明

- 每个 run 目录里的 `_timings.json` 是逐例耗时（秒）。
- `01` 与 `03` 是同一配置（含 TC）的两次运行，**32/32 张图 md5 完全相同**（确定性验证）。
- ⚠️ `01`/`03` 那套含 TeaCache，已确诊有重影与多指问题（报告 §25）；**对外请用 `04`**。
- `02` 是 H3-Image 对照组（不同模型，仅 prompt 相同）。
- 分类拼图（每类一张横向对比）在 `../reco_sheet_<category>.png`。
- 全量原图仍在 `../` 下，按前缀 `ming02_` / `h3img_` / `reco_` 命名，软链不会改动它们。
