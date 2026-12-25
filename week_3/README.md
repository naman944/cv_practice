normalized = (pixel / 255 − mean) / std

TRAIN batch, predicted:
  shape: (16,3,224,224)       dtype: float32
  R: min -2.118 max 2.249  mean 0  std 1
  G: min -2.035  max 2.428  mean 0  std 1
  B: min -1.804  max 2.64  mean 0  std 1

VAL batch, predicted:
    shape: (16,3,224,224)       dtype: float32
  R: min -2.118 max 2.249  mean 0  std 1
  G: min -2.035  max 2.428  mean 0  std 1
  B: min -1.804  max 2.64  mean 0  std 1

Will train and val stats differ? Why or why not?
Difference	Effect on stats
Different 16 images (random vs first 16)	Changes all the stats. With only 16 images, this is probably the biggest effect.
ColorJitter (train only)	Brightness and contrast go up or down at random, so on average the mean barely moves, but individual images get pushed brighter or darker.
Crop (train is often tighter)	Train shows more animal and less background, which shifts the average colour a little.

So the honest prediction is: slightly different, mostly because they're different photos, not because of a systematic difference.
